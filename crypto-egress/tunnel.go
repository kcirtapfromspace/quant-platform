package main

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/netip"
	"strings"
	"time"

	"tailscale.com/tsnet"
)

var errDenied = errors.New("no verified route")

type dialIP func(context.Context, netip.AddrPort) (net.Conn, error)

// General-purpose tsnet.Server.Dial can choose a host socket. Bind all
// crypto traffic and DNS to the userspace WireGuard stack explicitly.
func wire(s *tsnet.Server, udp bool) dialIP {
	d := s.Sys().Dialer.Get()
	return func(ctx context.Context, dst netip.AddrPort) (net.Conn, error) {
		dial := d.NetstackDialTCP
		if udp {
			dial = d.NetstackDialUDP
		}
		if dial == nil || d.UseNetstackForIP == nil || !d.UseNetstackForIP(dst.Addr()) {
			return nil, errDenied
		}
		return dial(ctx, dst)
	}
}

// Query Mullvad's in-tunnel resolver. Use TCP for truncated UDP replies.
// Ignore every nameserver in the host's resolv.conf, even on retry.
func resolver(tcp, udp dialIP) *net.Resolver {
	server := netip.MustParseAddrPort("10.64.0.1:53")
	return &net.Resolver{PreferGo: true, StrictErrors: true, Dial: func(ctx context.Context, network, _ string) (net.Conn, error) {
		switch network {
		case "udp", "udp4":
			return udp(ctx, server)
		case "tcp", "tcp4":
			return tcp(ctx, server)
		}
		return nil, errDenied
	}}
}

var nonInternet = []netip.Prefix{
	netip.MustParsePrefix("0.0.0.0/8"), netip.MustParsePrefix("100.64.0.0/10"),
	netip.MustParsePrefix("192.0.0.0/24"), netip.MustParsePrefix("192.0.2.0/24"),
	netip.MustParsePrefix("192.88.99.0/24"), netip.MustParsePrefix("198.18.0.0/15"),
	netip.MustParsePrefix("198.51.100.0/24"), netip.MustParsePrefix("203.0.113.0/24"),
	netip.MustParsePrefix("240.0.0.0/4"),
}

func public(a netip.Addr) bool {
	if !a.Is4() || !a.IsGlobalUnicast() || a.IsPrivate() {
		return false
	}
	for _, p := range nonInternet {
		if p.Contains(a) {
			return false
		}
	}
	return true
}

type lookup func(context.Context, string, string) ([]netip.Addr, error)
type tunnel struct {
	dial    dialIP
	resolve lookup
}

func (t tunnel) open(ctx context.Context, host string) (net.Conn, error) {
	ips, err := t.resolve(ctx, "ip4", host+".")
	if err != nil || len(ips) == 0 {
		return nil, fmt.Errorf("tunnel DNS unavailable (%T)", err)
	}
	for _, a := range ips {
		if !public(a) {
			return nil, errDenied
		}
	}
	for _, a := range ips {
		c, err := t.dial(ctx, netip.AddrPortFrom(a, 443))
		if err == nil {
			return c, nil
		}
		if ctx.Err() != nil {
			break
		}
	}
	return nil, errors.New("tunnel connection failed")
}

type identity struct {
	Exit    bool   `json:"mullvad_exit_ip"`
	Host    string `json:"mullvad_exit_ip_hostname"`
	Country string `json:"country"`
}

func (i identity) matches(e exit) bool {
	name := strings.TrimSuffix(strings.ToLower(i.Host), ".")
	host := strings.TrimSuffix(name, ".relays.mullvad.net")
	return i.Exit && host != "" && strings.EqualFold(i.Country, e.country) && host+".mullvad.ts.net" == e.name
}

func (t tunnel) verify(ctx context.Context, e exit) error {
	const host = "am.i.mullvad.net"
	transport := &http.Transport{DisableKeepAlives: true, DialContext: func(ctx context.Context, _, addr string) (net.Conn, error) {
		if addr != host+":443" {
			return nil, errDenied
		}
		bounded, cancel := deadline(ctx)
		defer cancel()
		return t.open(bounded, host)
	}, TLSClientConfig: &tls.Config{MinVersion: tls.VersionTLS12}}
	// RoundTrip does not follow redirects. Never log a body, IP or auth URL.
	req, err := http.NewRequestWithContext(ctx, "GET", "https://"+host+"/json", nil)
	if err != nil {
		return errDenied
	}
	resp, err := transport.RoundTrip(req)
	if err != nil {
		if errors.Is(err, errDenied) {
			return errDenied
		}
		if strings.HasPrefix(err.Error(), "tunnel ") {
			return err
		}
		return fmt.Errorf("verification connection failed (%T)", err)
	}
	defer resp.Body.Close()
	var id identity
	if resp.StatusCode != 200 {
		return fmt.Errorf("verification HTTP %d", resp.StatusCode)
	}
	if json.NewDecoder(io.LimitReader(resp.Body, 8192)).Decode(&id) != nil {
		return errors.New("invalid verification response")
	}
	if !id.matches(e) {
		log.Printf("verification: exit=%t countryMatch=%t hasName=%t", id.Exit, strings.EqualFold(id.Country, e.country), id.Host != "")
		return errors.New("Mullvad did not confirm the chosen server and country")
	}
	return nil
}

func deadline(parent context.Context) (context.Context, context.CancelFunc) {
	return context.WithTimeout(parent, 12*time.Second)
}
