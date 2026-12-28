package main

import (
	"context"
	"encoding/json"
	"log"
	"net/http"
	"net/url"
	"time"

	"tailscale.com/ipn"
	"tailscale.com/ipn/ipnstate"
	"tailscale.com/tailcfg"
)

type backend interface {
	Status(context.Context) (*ipnstate.Status, error)
	EditPrefs(context.Context, *ipn.MaskedPrefs) (*ipn.Prefs, error)
}

type controller struct {
	backend    backend
	policy     policy
	lease      *lease
	verify     func(context.Context, exit) error
	chosen     exit
	failed     map[tailcfg.StableNodeID]time.Time
	next       time.Time
	last       string
	selectedAt time.Time
}

func (c *controller) check(ctx context.Context, e exit) bool {
	st, err := c.backend.Status(ctx)
	return err == nil && selected(st, e) && st.CurrentTailnet != nil && st.CurrentTailnet.MagicDNSSuffix == c.policy.tailnet
}

func (c *controller) block(reason string) {
	c.lease.revoke(reason)
	if reason != c.last {
		log.Print(reason)
		c.last = reason
	}
}

func (c *controller) run(ctx context.Context) {
	defer c.lease.revoke("stopping")
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	for {
		bounded, cancel := deadline(ctx)
		c.tick(bounded, time.Now())
		cancel()
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

func (c *controller) tick(ctx context.Context, now time.Time) {
	st, err := c.backend.Status(ctx)
	if err != nil || st == nil {
		c.block("Tailscale unavailable")
		return
	}
	if st.BackendState != "Running" {
		c.block("Tailscale: " + st.BackendState)
		return
	}
	if st.CurrentTailnet == nil || st.CurrentTailnet.MagicDNSSuffix != c.policy.tailnet {
		c.block("unexpected tailnet")
		return
	}
	options := c.policy.candidates(st, c.chosen, c.failed, now)
	if len(options) == 0 {
		c.block("no eligible Mullvad relay")
		return
	}
	e := options[0]
	if c.chosen != e || !selected(st, e) {
		if c.chosen == e && !c.selectedAt.IsZero() && now.Sub(c.selectedAt) > 25*time.Second {
			c.cooldown(e, now)
			c.block("exit selection timed out")
			return
		}
		c.block("selecting " + e.name)
		if c.chosen != e || c.selectedAt.IsZero() {
			c.selectedAt = now
		}
		c.chosen = e
		c.next = time.Time{}
		_, err := c.backend.EditPrefs(ctx, &ipn.MaskedPrefs{
			Prefs:         ipn.Prefs{ExitNodeID: e.id, ShieldsUp: true, RouteAll: false, CorpDNS: false, ExitNodeAllowLANAccess: false},
			ExitNodeIDSet: true, ExitNodeIPSet: true, ExitNodeAllowLANAccessSet: true, ShieldsUpSet: true, RouteAllSet: true, CorpDNSSet: true,
		})
		if err != nil {
			c.cooldown(e, now)
			c.block("unable to select Mullvad exit")
		}
		return
	}
	c.selectedAt = time.Time{}
	if active, _, _ := c.lease.read(); active != nil && now.Before(c.next) {
		return
	}
	if err := c.verify(ctx, e); err != nil {
		c.block(err.Error())
		c.cooldown(e, now)
		ctx2, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		if after, err2 := c.backend.Status(ctx2); err2 == nil && after != nil {
			for _, peer := range after.Peer {
				if peer != nil && peer.ID == e.id {
					log.Printf("tunnel status: handshake=%t sent=%t received=%t warnings=%d", !peer.LastHandshake.IsZero(), peer.TxBytes > 0, peer.RxBytes > 0, len(after.Health))
				}
			}
		}
		return
	}
	if !c.check(ctx, e) {
		c.block("relay changed during verification")
		return
	}
	c.lease.grant(e)
	c.next = now.Add(60 * time.Second)
	if c.last != "verified" {
		log.Print("verified " + e.name)
		c.last = "verified"
	}
}
func (c *controller) cooldown(e exit, now time.Time) {
	if c.failed == nil {
		c.failed = make(map[tailcfg.StableNodeID]time.Time)
	}
	c.failed[e.id] = now.Add(90 * time.Second)
	c.chosen = exit{}
}

// admin is bound only to pod loopback. A human operator can discover
// eligible server names here without credentials or a tailnet-wide dump.
func (c *controller) admin(w http.ResponseWriter, r *http.Request) {
	if r.Method != "GET" || r.URL.Path != "/relays" {
		c.login(w, r)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()
	st, err := c.backend.Status(ctx)
	if err != nil {
		http.Error(w, "Tailscale unavailable", 503)
		return
	}
	policy := c.policy
	policy.pin = ""
	names := []string{}
	for _, e := range policy.candidates(st, exit{}, nil, time.Now()) {
		names = append(names, e.name)
	}
	_, ready, _ := c.lease.read()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"country": policy.country, "preferred_city": policy.prefer, "pin": c.policy.pin,
		"verified": ready.name, "online": names,
	})
}

func (c *controller) login(w http.ResponseWriter, r *http.Request) {
	// Loopback and kubectl port-forward only. Never return an enrollment
	// link in metrics, normal proxy responses or logs.
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Referrer-Policy", "no-referrer")
	if r.Method != "GET" || r.URL.Path != "/connect" {
		http.NotFound(w, r)
		return
	}
	st, err := c.backend.Status(r.Context())
	if err != nil || st == nil || st.BackendState != "NeedsLogin" {
		http.NotFound(w, r)
		return
	}
	u, err := url.Parse(st.AuthURL)
	if err != nil || u.Scheme != "https" || u.Host != "login.tailscale.com" || u.User != nil || u.Path == "" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Location", u.String())
	w.WriteHeader(http.StatusSeeOther)
}
