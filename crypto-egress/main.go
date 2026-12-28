package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"tailscale.com/tsnet"
	"tailscale.com/types/logger"
)

func main() {
	var p policy
	flag.StringVar(&p.country, "country", "CH", "required ISO country code")
	flag.StringVar(&p.prefer, "prefer-city", "ZRH", "preferred city code within country")
	flag.StringVar(&p.pin, "exit", "", "optional exact Mullvad FQDN, disables failover")
	flag.StringVar(&p.tailnet, "tailnet", "", "required tailnet DNS suffix")
	state := flag.String("state", "/state", "private persistent Tailscale state directory")
	flag.Parse()
	p.country = strings.ToUpper(p.country)
	p.prefer = strings.ToUpper(p.prefer)
	p.pin = strings.TrimSuffix(strings.ToLower(p.pin), ".")
	if err := p.validate(); err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	// No auth key in the image, command line, environment or manifests.
	for _, name := range []string{"TS_AUTHKEY", "TS_AUTH_KEY", "TS_CLIENT_ID", "TS_CLIENT_SECRET", "TS_ID_TOKEN", "TS_AUDIENCE", "TSNET_FORCE_LOGIN"} {
		os.Unsetenv(name)
	}
	node := &tsnet.Server{Hostname: "quant-crypto-egress", Dir: *state, Logf: logger.Discard, UserLogf: logger.Discard}
	if err := node.Start(); err != nil {
		log.Fatal("Tailscale startup failed; check private state storage")
	}
	defer node.Close()
	lc, err := node.LocalClient()
	if err != nil {
		log.Fatal("no Tailscale local client")
	}
	dial := wire(node, false)
	t := tunnel{dial, resolver(dial, wire(node, true)).LookupNetIP}
	proxy := &proxy{slots: make(chan struct{}, 48), open: t.open}
	c := &controller{backend: lc, policy: p, lease: &proxy.lease, verify: t.verify}
	proxy.check = c.check
	proxy.lease.revoke("starting")
	go c.run(ctx)
	for addr, handler := range map[string]http.Handler{
		":3128": proxy, ":9090": http.HandlerFunc(proxy.health), "127.0.0.1:9081": http.HandlerFunc(c.admin),
	} {
		srv := &http.Server{Addr: addr, Handler: handler, ReadHeaderTimeout: 5 * time.Second, IdleTimeout: 15 * time.Second, WriteTimeout: 20 * time.Second, MaxHeaderBytes: 8192, ErrorLog: log.New(os.Stderr, "http ", 0)}
		defer srv.Close()
		go func() {
			if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
				log.Print("cannot start listener on " + addr)
				stop()
			}
		}()
	}
	<-ctx.Done()
	proxy.lease.revoke("stopping")
}
