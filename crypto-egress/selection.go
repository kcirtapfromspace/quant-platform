package main

import (
	"cmp"
	"errors"
	"regexp"
	"slices"
	"strings"
	"time"

	"tailscale.com/ipn/ipnstate"
	"tailscale.com/tailcfg"
)

// Match the provider's fully-qualified namespace, never a friendly display
// name, a tailnet machine with a similar hostname or a suggested exit.
var (
	mullvadName = regexp.MustCompile("^[a-z]{2}-[a-z0-9]{3}-[a-z0-9-]+[.]mullvad[.]ts[.]net$")
	countryCode = regexp.MustCompile("^[A-Z]{2}$")
	cityCode    = regexp.MustCompile("^[A-Z0-9]{3}$")
)

type policy struct {
	country string
	prefer  string
	pin     string
	tailnet string
}

func (p policy) validate() error {
	if !countryCode.MatchString(p.country) || (p.prefer != "" && !cityCode.MatchString(p.prefer)) || p.tailnet == "" {
		return errors.New("invalid country, city code or tailnet")
	}
	if p.pin != "" && (!mullvadName.MatchString(p.pin) || !strings.HasPrefix(p.pin, strings.ToLower(p.country)+"-")) {
		return errors.New("pin must be a full Mullvad DNS name in the selected country")
	}
	return nil
}

type exit struct {
	id        tailcfg.StableNodeID
	name      string
	country   string
	preferred bool
}

func (p policy) candidates(s *ipnstate.Status, current exit, blocked map[tailcfg.StableNodeID]time.Time, now time.Time) []exit {
	if s == nil || s.BackendState != "Running" || s.CurrentTailnet == nil || s.CurrentTailnet.MagicDNSSuffix != p.tailnet {
		return nil
	}
	var choices []exit
	prefix := strings.ToLower(p.country) + "-"
	for _, peer := range s.Peer {
		if peer == nil || peer.ID == "" || peer.Expired || !peer.ExitNodeOption || !peer.Online || peer.Location == nil || blocked[peer.ID].After(now) {
			continue
		}
		n := strings.TrimSuffix(strings.ToLower(peer.DNSName), ".")
		if !mullvadName.MatchString(n) || !strings.HasPrefix(n, prefix) || !strings.EqualFold(peer.Location.CountryCode, p.country) || peer.Location.Country == "" || (p.pin != "" && p.pin != n) {
			continue
		}
		choices = append(choices, exit{peer.ID, n, peer.Location.Country, p.prefer != "" && strings.HasPrefix(n, prefix+strings.ToLower(p.prefer)+"-")})
	}
	// Stick to the current healthy relay so that trading clients keep a
	// stable source as the set of available peers changes.
	rank := func(e exit) int {
		if e == current {
			return 0
		}
		if e.preferred {
			return 1
		}
		return 2
	}
	slices.SortFunc(choices, func(a, b exit) int { return cmp.Or(cmp.Compare(rank(a), rank(b)), strings.Compare(a.name, b.name)) })
	return choices
}

func selected(s *ipnstate.Status, e exit) bool {
	if e.id == "" || s == nil || s.BackendState != "Running" || s.ExitNodeStatus == nil || !s.ExitNodeStatus.Online || s.ExitNodeStatus.ID != e.id {
		return false
	}
	for _, peer := range s.Peer {
		if peer != nil && peer.ID == e.id && !peer.Expired && peer.ExitNode && peer.ExitNodeOption && peer.Online &&
			peer.Location != nil && peer.Location.Country == e.country && strings.HasPrefix(e.name, strings.ToLower(peer.Location.CountryCode)+"-") &&
			strings.TrimSuffix(strings.ToLower(peer.DNSName), ".") == e.name {
			return true
		}
	}
	return false
}
