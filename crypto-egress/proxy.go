package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Only CONNECT to these exact TLS authorities. Neither credentials nor
// requests inside TLS are visible to the gateway.
var destinations = map[string]string{
	"arb1.arbitrum.io:443":            "arbitrum",
	"api.exchange.coinbase.com:443":   "coinbase",
	"arbitrum-api.gmxinfra.io:443":    "gmx",
	"ethereum-rpc.publicnode.com:443": "ethereum",
	"base-rpc.publicnode.com:443":     "base",
}

const freshness = 90 * time.Second

type lease struct {
	sync.Mutex
	relay  exit
	ctx    context.Context
	cancel context.CancelFunc
	timer  *time.Timer
	until  time.Time
	reason string
}

func (l *lease) revoke(reason string) {
	l.Lock()
	defer l.Unlock()
	if l.timer != nil {
		l.timer.Stop()
	}
	if l.cancel != nil {
		l.cancel()
	}
	l.relay = exit{}
	l.ctx = nil
	l.cancel = nil
	l.timer = nil
	l.reason = reason
}

func (l *lease) grant(e exit) {
	l.Lock()
	defer l.Unlock()
	if l.ctx == nil || l.relay != e || l.ctx.Err() != nil || !time.Now().Before(l.until) {
		if l.cancel != nil {
			l.cancel()
		}
		l.ctx, l.cancel = context.WithCancel(context.Background())
	}
	if l.timer != nil {
		l.timer.Stop()
	}
	l.relay = e
	l.until = time.Now().Add(freshness)
	l.timer = time.AfterFunc(freshness, l.cancel)
	l.reason = "verified"
}

func (l *lease) read() (context.Context, exit, string) {
	l.Lock()
	defer l.Unlock()
	if l.ctx == nil {
		return nil, exit{}, l.reason
	}
	if l.ctx.Err() != nil || !time.Now().Before(l.until) {
		return nil, exit{}, "verification expired"
	}
	return l.ctx, l.relay, l.reason
}

type proxy struct {
	lease                   lease
	slots                   chan struct{}
	open                    func(context.Context, string) (net.Conn, error)
	check                   func(context.Context, exit) bool
	opened, denied, failed  atomic.Uint64
	arbitrum, coinbase, gmx atomic.Uint64
	ethereum, base          atomic.Uint64
}

func (p *proxy) health(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	if r.URL.Path == "/livez" {
		w.WriteHeader(200)
		return
	}
	if r.URL.Path == "/metrics" {
		p.metrics(w)
		return
	}
	if r.URL.Path != "/readyz" {
		http.NotFound(w, r)
		return
	}
	ctx, relay, reason := p.lease.read()
	w.Header().Set("Content-Type", "application/json")
	if ctx == nil {
		w.WriteHeader(503)
	}
	json.NewEncoder(w).Encode(map[string]any{"ready": ctx != nil, "relay": relay.name, "status": reason, "tunnels": p.opened.Load(), "rejected": p.denied.Load(), "failed": p.failed.Load(), "active": len(p.slots)})
}

func (p *proxy) metrics(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	ctx, _, _ := p.lease.read()
	ready := 0
	if ctx != nil {
		ready = 1
	}
	fmt.Fprintf(w, "# TYPE quant_crypto_egress_ready gauge\nquant_crypto_egress_ready %d\n", ready)
	fmt.Fprintf(w, "# TYPE quant_crypto_egress_active gauge\nquant_crypto_egress_active %d\n", len(p.slots))
	fmt.Fprintln(w, "# TYPE quant_crypto_egress_tunnels_total counter")
	for _, item := range []struct {
		venue string
		n     uint64
	}{
		{"arbitrum", p.arbitrum.Load()}, {"coinbase", p.coinbase.Load()}, {"gmx", p.gmx.Load()},
		{"ethereum", p.ethereum.Load()}, {"base", p.base.Load()},
	} {
		fmt.Fprintf(w, "quant_crypto_egress_tunnels_total{venue=%q} %d\n", item.venue, item.n)
	}
	fmt.Fprintf(w, "# TYPE quant_crypto_egress_rejected_total counter\nquant_crypto_egress_rejected_total %d\n", p.denied.Load())
	fmt.Fprintf(w, "# TYPE quant_crypto_egress_failures_total counter\nquant_crypto_egress_failures_total %d\n", p.failed.Load())
}

func (p *proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != "CONNECT" || r.ProtoMajor != 1 || destinations[r.Host] == "" || r.RequestURI != r.Host || r.ContentLength != 0 || len(r.TransferEncoding) > 0 {
		p.denied.Add(1)
		http.Error(w, "prohibited destination", http.StatusForbidden)
		return
	}
	unavailable := func() { p.failed.Add(1); http.Error(w, "crypto exit unavailable", http.StatusServiceUnavailable) }
	lease, e, _ := p.lease.read()
	if lease == nil {
		unavailable()
		return
	}
	select {
	case p.slots <- struct{}{}:
		defer func() { <-p.slots }()
	default:
		unavailable()
		return
	}
	ctx, cancel := deadline(lease)
	defer cancel()
	stop := context.AfterFunc(r.Context(), cancel)
	defer stop()
	if !p.check(ctx, e) {
		unavailable()
		return
	}
	up, err := p.open(ctx, strings.TrimSuffix(r.Host, ":443"))
	if err != nil {
		unavailable()
		return
	}
	defer up.Close()
	if ctx.Err() != nil || !p.check(ctx, e) || lease.Err() != nil {
		unavailable()
		return
	}
	downstream, rw, err := http.NewResponseController(w).Hijack()
	if err != nil {
		return
	}
	defer downstream.Close()
	// Hijacked sockets outlive http.Server.Shutdown. A lease revocation
	// (including expiry during an outage) must also end existing sessions.
	end := context.AfterFunc(lease, func() { downstream.Close(); up.Close() })
	defer end()
	toClient := activityWriter{downstream, up}
	toVenue := activityWriter{up, downstream}
	if err := toClient.touch(); err != nil {
		return
	}
	if _, err := rw.WriteString("HTTP/1.1 200 Connection Established\r\n\r\n"); err != nil || rw.Flush() != nil {
		return
	}
	p.opened.Add(1)
	switch destinations[r.Host] {
	case "arbitrum":
		p.arbitrum.Add(1)
	case "coinbase":
		p.coinbase.Add(1)
	case "gmx":
		p.gmx.Add(1)
	case "ethereum":
		p.ethereum.Add(1)
	case "base":
		p.base.Add(1)
	}
	done := make(chan struct{}, 2)
	go func() { io.Copy(toVenue, rw.Reader); done <- struct{}{} }()
	go func() { io.Copy(toClient, up); done <- struct{}{} }()
	<-done
}

// Limit idle peers without cutting through a request on a reused TLS
// connection. A lease revocation still closes both sockets immediately.
const idleTimeout = 2 * time.Minute

type activityWriter struct{ dst, peer net.Conn }

func (w activityWriter) touch() error {
	until := time.Now().Add(idleTimeout)
	if err := w.peer.SetDeadline(until); err != nil {
		return err
	}
	return w.dst.SetDeadline(until)
}
func (w activityWriter) Write(b []byte) (int, error) {
	if err := w.touch(); err != nil {
		return 0, err
	}
	return w.dst.Write(b)
}
