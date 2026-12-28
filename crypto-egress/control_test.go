package main

import (
	"context"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"tailscale.com/ipn"
	"tailscale.com/ipn/ipnstate"
	"tailscale.com/tailcfg"
	"tailscale.com/types/key"
)

const domain = "test.ts.net"

var swiss = policy{country: "CH", prefer: "ZRH", tailnet: domain}
var zurich = exit{id: "a", name: "ch-zrh-wg-001.mullvad.ts.net", country: "Switzerland", preferred: true}
var geneva = exit{id: "b", name: "ch-gva-wg-002.mullvad.ts.net", country: "Switzerland"}

func status(exits ...exit) *ipnstate.Status {
	s := &ipnstate.Status{BackendState: "Running", CurrentTailnet: &ipnstate.TailnetStatus{MagicDNSSuffix: domain}, Peer: map[key.NodePublic]*ipnstate.PeerStatus{}}
	for _, e := range exits {
		s.Peer[key.NewNode().Public()] = &ipnstate.PeerStatus{ID: e.id, DNSName: e.name + ".", Online: true, ExitNodeOption: true, Location: &tailcfg.Location{Country: e.country, CountryCode: strings.ToUpper(e.name[:2])}}
	}
	return s
}
func active(s *ipnstate.Status, id tailcfg.StableNodeID) {
	s.ExitNodeStatus = &ipnstate.ExitNodeStatus{ID: id, Online: true}
	for _, p := range s.Peer {
		p.ExitNode = p.ID == id
	}
}

func TestCountryAndPin(t *testing.T) {
	abroad := exit{id: "c", name: "se-sto-wg-001.mullvad.ts.net", country: "Sweden"}
	impostor := exit{id: "d", name: "ch-zrh-wg-001.mullvad.ts.net.test.ts.net", country: "Switzerland"}
	s := status(impostor, abroad, geneva, zurich)
	now := time.Now()
	a := swiss.candidates(s, exit{}, nil, now)
	if len(a) != 2 || a[0] != zurich || a[1] != geneva {
		t.Fatal(a)
	}
	if a := swiss.candidates(s, geneva, nil, now); a[0] != geneva {
		t.Fatal("moved a healthy session")
	}
	cooldown := map[tailcfg.StableNodeID]time.Time{"a": now.Add(time.Minute)}
	if a := swiss.candidates(s, zurich, cooldown, now); len(a) != 1 || a[0] != geneva {
		t.Fatal(a)
	}
	pin := swiss
	pin.pin = zurich.name
	if pin.validate() != nil || len(pin.candidates(s, exit{}, cooldown, now)) != 0 {
		t.Fatal("pinned server fell back")
	}
	if a := pin.candidates(s, exit{}, cooldown, now.Add(time.Minute)); len(a) != 1 || a[0] != zurich {
		t.Fatal(a)
	}
	for _, bad := range []string{impostor.name, abroad.name, "auto", "ch-zrh-wg-001", "ch-zrh-wg-001.mullvad.ts.net:443"} {
		pin.pin = bad
		if pin.validate() == nil {
			t.Errorf("accepted pin %q", bad)
		}
	}
	for _, p := range s.Peer {
		if p.ID == zurich.id {
			p.Location.CountryCode = "SE"
		}
		if p.ID == geneva.id {
			p.Expired = true
		}
	}
	if len(swiss.candidates(s, exit{}, nil, now)) != 0 {
		t.Fatal("accepted expired, foreign or mislabelled relay")
	}
}

func TestExitCheck(t *testing.T) {
	id := identity{Exit: true, Host: "ch-zrh-wg-001", Country: "Switzerland"}
	if !id.matches(zurich) || id.matches(geneva) {
		t.Fatal("wrong server")
	}
	id.Exit = false
	if id.matches(zurich) {
		t.Fatal("accepted direct connection")
	}
	id.Exit = true
	id.Country = "Sweden"
	if id.matches(zurich) {
		t.Fatal("accepted wrong country")
	}
	s := status(zurich)
	active(s, zurich.id)
	if !selected(s, zurich) {
		t.Fatal("missing chosen server")
	}
	s.ExitNodeStatus.Online = false
	if selected(s, zurich) {
		t.Fatal("accepted offline server")
	}
	s.ExitNodeStatus.Online = true
	s.ExitNodeStatus.ID = geneva.id
	if selected(s, zurich) {
		t.Fatal("accepted wrong relay")
	}
}

type fakeBackend struct {
	st    *ipnstate.Status
	prefs *ipn.MaskedPrefs
	err   error
}

func (f *fakeBackend) Status(context.Context) (*ipnstate.Status, error) { return f.st, f.err }
func (f *fakeBackend) EditPrefs(_ context.Context, m *ipn.MaskedPrefs) (*ipn.Prefs, error) {
	f.prefs = m
	active(f.st, m.ExitNodeID)
	return &m.Prefs, nil
}

func TestVerifiedLifecycle(t *testing.T) {
	f := &fakeBackend{st: status(zurich, geneva)}
	var l lease
	defer l.revoke("done")
	var fail bool
	c := controller{backend: f, policy: swiss, lease: &l, verify: func(_ context.Context, e exit) error {
		if fail {
			return errors.New("provider rejected")
		}
		return nil
	}}
	now := time.Now()
	tick := func(seconds int) context.Context {
		c.tick(t.Context(), now.Add(time.Duration(seconds)*time.Second))
		ctx, _, _ := l.read()
		return ctx
	}
	if tick(0) != nil || f.prefs == nil || f.prefs.ExitNodeID != zurich.id || !f.prefs.ShieldsUp || f.prefs.RouteAll || f.prefs.ExitNodeAllowLANAccess || f.prefs.CorpDNS {
		t.Fatal("startup must be closed and isolated")
	}
	live := tick(5)
	if live == nil || live.Err() != nil || tick(20) != live {
		t.Fatal("no verified session")
	}
	fail = true
	if tick(70) != nil || live.Err() == nil {
		t.Fatal("verification failure left a live lease")
	}
	fail = false
	if tick(71) != nil || f.prefs.ExitNodeID != geneva.id {
		t.Fatal("did not select the other Swiss exit safely")
	}
	other := tick(76)
	if other == nil {
		t.Fatal("no verified replacement")
	}
	f.err = errors.New("offline")
	if tick(80) != nil || other.Err() == nil {
		t.Fatal("backend error left connections open")
	}
	f.err = nil
	f.st.CurrentTailnet.MagicDNSSuffix = "wrong.ts.net"
	if tick(90) != nil {
		t.Fatal("wrong network")
	}
}

func TestChangedDuringVerification(t *testing.T) {
	f := &fakeBackend{st: status(zurich, geneva)}
	var l lease
	defer l.revoke("done")
	c := controller{backend: f, policy: swiss, lease: &l, verify: func(context.Context, exit) error { active(f.st, geneva.id); return nil }}
	for range 2 {
		c.tick(t.Context(), time.Now())
	}
	if ctx, _, _ := l.read(); ctx != nil {
		t.Fatal("authorized stale verification")
	}
}

func TestPrivateRelayInventory(t *testing.T) {
	f := &fakeBackend{st: status(zurich, geneva, exit{id: "c", name: "se-sto-wg-001.mullvad.ts.net", country: "Sweden"})}
	f.st.AuthURL = "https://login.tailscale.com/a/fake-secret"
	var l lease
	l.grant(zurich)
	defer l.revoke("done")
	c := controller{backend: f, policy: swiss, lease: &l}
	c.policy.pin = zurich.name
	w := httptest.NewRecorder()
	c.admin(w, httptest.NewRequest("GET", "/relays", nil))
	s := w.Body.String()
	if w.Code != 200 || !strings.Contains(s, zurich.name) || !strings.Contains(s, geneva.name) || strings.Contains(s, "se-sto") || strings.Contains(s, "fake-secret") {
		t.Fatal("incomplete or unsafe relay list")
	}
	p := proxy{}
	w = httptest.NewRecorder()
	p.health(w, httptest.NewRequest("GET", "/relays", nil))
	if w.Code != 404 {
		t.Fatal("relay list available on public probe port")
	}
}

func TestEnrollmentRedirectIsBoundToProviderAndLoginState(t *testing.T) {
	f := &fakeBackend{st: status()}
	c := controller{backend: f}
	f.st.BackendState = "NeedsLogin"
	for _, test := range []struct {
		url  string
		want int
	}{
		{"http://login.tailscale.com/a/fake", 404},
		{"https://login.tailscale.com.evil.example/a/fake", 404},
		{"https://user@login.tailscale.com/a/fake", 404},
		{"https://login.tailscale.com/a/fake", 303},
	} {
		f.st.AuthURL = test.url
		resp := httptest.NewRecorder()
		c.login(resp, httptest.NewRequest("GET", "/connect", nil))
		if resp.Code != test.want || resp.Header().Get("Cache-Control") != "no-store" || strings.Contains(resp.Body.String(), "fake") {
			t.Fatal("unsafe enrollment redirect")
		}
	}
	f.st.BackendState = "Running"
	resp := httptest.NewRecorder()
	c.login(resp, httptest.NewRequest("GET", "/connect", nil))
	if resp.Code != 404 || resp.Header().Get("Location") != "" {
		t.Fatal("enrollment still available")
	}
}
