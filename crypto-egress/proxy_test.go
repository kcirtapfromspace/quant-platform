package main

import (
	"bufio"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

func TestLeaseExpiresAndRenews(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var l lease
		l.grant(zurich)
		original, _, _ := l.read()
		time.Sleep(freshness - time.Second)
		l.grant(zurich)
		time.Sleep(2 * time.Second)
		if current, _, _ := l.read(); current != original || original.Err() != nil {
			t.Fatal("renewal dropped a connection")
		}
		time.Sleep(freshness)
		synctest.Wait()
		if current, _, _ := l.read(); current != nil || original.Err() == nil {
			t.Fatal("stale lease still active")
		}
		l.grant(zurich)
		newCtx, _, _ := l.read()
		l.grant(geneva)
		if newCtx.Err() == nil {
			t.Fatal("previous relay still in use")
		}
		l.revoke("done")
	})
}

func TestActiveConnectionsOutliveTheIdleLimit(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		upstream, server := net.Pipe()
		client, downstream := net.Pipe()
		defer upstream.Close()
		defer server.Close()
		defer client.Close()
		defer downstream.Close()
		writer := activityWriter{upstream, downstream}
		if err := writer.touch(); err != nil {
			t.Fatal(err)
		}
		for range 6 {
			time.Sleep(idleTimeout - time.Second)
			reply := make(chan error, 1)
			go func() { _, err := writer.Write([]byte{42}); reply <- err }()
			b := make([]byte, 1)
			if _, err := server.Read(b); err != nil || b[0] != 42 {
				t.Fatal("lost request", err)
			}
			if err := <-reply; err != nil {
				t.Fatal(err)
			}
		}
		time.Sleep(idleTimeout + time.Second)
		synctest.Wait()
		for _, conn := range []net.Conn{upstream, downstream} {
			_, err := conn.Read(make([]byte, 1))
			var e net.Error
			if !errors.As(err, &e) || !e.Timeout() {
				t.Fatal("idle connection still in use", err)
			}
		}
	})
}

func TestDNSAndAddressGuard(t *testing.T) {
	var calls atomic.Int32
	deny := func(_ context.Context, to netip.AddrPort) (net.Conn, error) {
		if to.String() != "10.64.0.1:53" {
			t.Errorf("resolver escaped to %v", to)
		}
		calls.Add(1)
		return nil, errDenied
	}
	lookup := resolver(deny, deny)
	if _, err := lookup.LookupNetIP(t.Context(), "ip4", "arb1.arbitrum.io."); err == nil || calls.Load() == 0 {
		t.Fatal("resolver did not fail closed")
	}
	for _, ip := range []string{"0.0.0.0", "127.0.0.1", "10.64.0.1", "169.254.169.254", "100.100.100.100", "172.16.1.5", "192.168.0.1", "::1", "::ffff:1.1.1.1", "fd00::25", "192.0.2.2", "198.18.0.5", "224.1.2.3", "255.255.255.255"} {
		if public(netip.MustParseAddr(ip)) {
			t.Errorf("allowed %s", ip)
		}
	}
	if !public(netip.MustParseAddr("1.1.1.1")) {
		t.Fatal("denied public IPv4")
	}
	tun := tunnel{resolve: func(context.Context, string, string) ([]netip.Addr, error) {
		return []netip.Addr{netip.MustParseAddr("1.1.1.1"), netip.MustParseAddr("10.0.0.3")}, nil
	}, dial: func(context.Context, netip.AddrPort) (net.Conn, error) {
		t.Fatal("dialled a mixed DNS answer")
		return nil, nil
	}}
	if _, err := tun.open(t.Context(), "arb1.arbitrum.io"); !errors.Is(err, errDenied) {
		t.Fatal(err)
	}
}

func TestOnlyExactConnectTargets(t *testing.T) {
	p := proxy{slots: make(chan struct{}, 1)}
	p.lease.grant(zurich)
	defer p.lease.revoke("done")
	p.check = func(context.Context, exit) bool { t.Fatal("invalid request reached network"); return false }
	for _, target := range []string{"arb1.arbitrum.io", "arb1.arbitrum.io:80", "arb1.arbitrum.io:0443", "arb1.arbitrum.io.:443", "arb1.arbitrum.io.other:443", "127.0.0.1:443", "169.254.169.254:443", "[::1]:443", "am.i.mullvad.net:443", "publicnode.com:443", "ethereum-sepolia-rpc.publicnode.com:443", "base-rpc.publicnode.com:8545", "wallet-trader.quant-wallet:8081", "evil@arb1.arbitrum.io:443"} {
		req := &http.Request{Method: "CONNECT", ProtoMajor: 1, Host: target, RequestURI: target}
		w := httptest.NewRecorder()
		p.ServeHTTP(w, req)
		if w.Code != 403 {
			t.Errorf("%s: %d", target, w.Code)
		}
	}
	for _, req := range []*http.Request{
		httptest.NewRequest("GET", "https://arb1.arbitrum.io/", nil),
		httptest.NewRequest("CONNECT", "arb1.arbitrum.io:443", strings.NewReader("message")),
		{Method: "CONNECT", ProtoMajor: 1, Host: "arb1.arbitrum.io:443", RequestURI: "example.org:443"},
	} {
		w := httptest.NewRecorder()
		p.ServeHTTP(w, req)
		if w.Code != 403 {
			t.Fatal(w.Code)
		}
	}
	p.lease.revoke("offline")
	for address := range destinations {
		w := httptest.NewRecorder()
		p.ServeHTTP(w, httptest.NewRequest("CONNECT", address, nil))
		if w.Code != 503 {
			t.Fatal(w.Code)
		}
	}
}

func TestChangeWhileDialling(t *testing.T) {
	p := proxy{slots: make(chan struct{}, 1)}
	p.lease.grant(zurich)
	defer p.lease.revoke("done")
	checks := 0
	p.check = func(context.Context, exit) bool { checks++; return checks == 1 }
	a, b := net.Pipe()
	defer b.Close()
	p.open = func(context.Context, string) (net.Conn, error) { return a, nil }
	w := httptest.NewRecorder()
	p.ServeHTTP(w, httptest.NewRequest("CONNECT", "arb1.arbitrum.io:443", nil))
	if w.Code != 503 || checks != 2 || p.opened.Load() != 0 {
		t.Fatal("unconfirmed session accepted")
	}
	b.SetReadDeadline(time.Now().Add(time.Second))
	if _, err := b.Read(make([]byte, 1)); !errors.Is(err, io.EOF) {
		t.Fatal("upstream left open")
	}
}

// Drive the real HTTP parser and hijack path with pipelined bytes so a
// CONNECT implementation that loses buffered ClientHello bytes fails here.
func TestRevokeClosesBothEnds(t *testing.T) {
	p := proxy{slots: make(chan struct{}, 1)}
	a, b := net.Pipe()
	defer b.Close()
	p.open = func(_ context.Context, h string) (net.Conn, error) {
		if h != "arb1.arbitrum.io" {
			t.Errorf("unexpected target %s", h)
		}
		return a, nil
	}
	p.check = func(_ context.Context, e exit) bool { return e == zurich }
	p.lease.grant(zurich)
	defer p.lease.revoke("done")
	srv := httptest.NewServer(&p)
	defer srv.Close()
	c, err := net.DialTimeout("tcp", srv.Listener.Addr().String(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	until := time.Now().Add(4 * time.Second)
	c.SetDeadline(until)
	b.SetDeadline(until)
	_, err = io.WriteString(c, "CONNECT arb1.arbitrum.io:443 HTTP/1.1\r\nHost: arb1.arbitrum.io:443\r\n\r\nhello")
	if err != nil {
		t.Fatal(err)
	}
	r := bufio.NewReader(c)
	resp, err := http.ReadResponse(r, &http.Request{Method: "CONNECT"})
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("CONNECT: %v, %v", resp, err)
	}
	buf := make([]byte, 5)
	if _, err := io.ReadFull(b, buf); err != nil || string(buf) != "hello" {
		t.Fatal("lost buffered data", err)
	}
	if _, err := io.WriteString(b, "reply"); err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadFull(r, buf); err != nil || string(buf) != "reply" {
		t.Fatal("lost response", err)
	}
	p.lease.revoke("offline")
	for _, end := range []io.Reader{b, r} {
		if _, err := end.Read(buf); !errors.Is(err, io.EOF) {
			t.Fatal("session did not close", err)
		}
	}
	w := httptest.NewRecorder()
	p.health(w, httptest.NewRequest("GET", "/metrics", nil))
	out := w.Body.String()
	if !strings.Contains(out, "quant_crypto_egress_ready 0") || !strings.Contains(out, `{venue="arbitrum"} 1`) || strings.Contains(out, "hello") || strings.Contains(out, "arb1.") {
		t.Fatal(out)
	}
}
