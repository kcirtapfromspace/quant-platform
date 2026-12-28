# Crypto egress

The Rust API and wallet use `quant-crypto-egress` for public crypto requests.
The only proxy is `http://crypto-egress.quant-egress.svc.cluster.local:3128`.
It accepts HTTP/1.1 CONNECT for five exact TLS destinations.

| Destination | Used for |
| --- | --- |
| `arbitrum-api.gmxinfra.io:443` | GMX market data and funding |
| `arb1.arbitrum.io:443` | Arbitrum reads and, only in a separately authorized wallet process, submission |
| `api.exchange.coinbase.com:443` | Quotes and historical candles |
| `ethereum-rpc.publicnode.com:443` | Balances of the connected wallets on Ethereum, read only |
| `base-rpc.publicnode.com:443` | Balances of the connected wallets on Base, read only |

PublicNode is a public service without an account. It sees the addresses of the wallets that are
connected on the dashboard, and the gateway's exit address. `quant-api` asks it only when
`CRYPTO_NETWORKS` names the network.

The gateway sees CONNECT authorities and encrypted byte streams. Clients verify
the destination certificates. Crypto clients ignore the machine's proxy settings,
disable HTTP and redirects, and have no direct route on error. A different RPC
or quote host needs a reviewed allowlist change. An unavailable gateway stops
public crypto refreshes. Locally cached data can still be displayed.

The API deployment also sets an HTTPS proxy for legacy clients. Stock feeds and
the internal wallet service are excluded. Wallet control messages use the
internal service directly and reject redirects. The development-only
`loopback-fixtures` feature is for single-origin HTTP tests on literal
`127.0.0.1`. Leave it out of release builds. A standalone API outside the
cluster needs connectivity to the gateway for crypto. Stock-only use needs
no gateway.

## How it fails closed

- One persistent Tailscale identity runs in userspace with no host tunnel,
  subnet routes, exit LAN access, or inbound tailnet service. The pod only
  needs the identity volume and a trusted CA bundle.
- The gateway requires the expected tailnet, an online, unexpired exit peer
  under `mullvad.ts.net`, and matching country metadata. It checks the
  selected peer before and after each connection.
- Destination DNS uses Mullvad's resolver inside WireGuard. The gateway
  accepts only public IPv4 answers. DNS, verification and destination
  connections use netstack directly. The normal Tailscale host dialer is
  reserved for coordination and tunnel transport.
- The gateway checks `https://am.i.mullvad.net/json` over that same path at
  startup, after a relay change and about once a minute. It requires an
  exact server match, a matching country, and a positive Mullvad exit
  result. A failure revokes current tunnels. Verification expires after 90
  seconds even if the controller stalls. A failed server cools down for 90
  seconds. Idle connections close after two minutes.
- `--country=CH --prefer-city=ZRH` selects a Swiss relay, preferring Zürich.
  A healthy selection stays in use. A full `--exit` hostname disables
  failover. Only an authorized operator should change the country.
  An exit address cannot establish eligibility to use a trading venue.

Deployment and operator instructions live in the cluster repository under
`infra/quant-crypto-egress/`. The private operator endpoint is loopback-only.
Never put an enrollment URL, Tailscale key, exchange token, or a wallet key in
the image or logs.

## Verify and build

Run the following from this directory with Go, Docker, and a trusted Linux CA
bundle. Keep the image directory separate from the repository and device state.
The Tailscale module is pinned because `Server.Sys` exposes an unstable API.
Retest the no-route behavior and provider check before upgrading it.

```sh
go mod verify
go vet -tags ts_omit_logtail ./...
go test -race -tags ts_omit_logtail ./...

out=$(mktemp -d)
cp Dockerfile "$out/"
cp "$CA_BUNDLE" "$out/ca-certificates.crt"
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -mod=readonly \
  -tags ts_omit_logtail -trimpath -ldflags='-s -w' -o "$out/crypto-egress" .
docker build --platform linux/arm64 --load -t "quant-crypto-egress:$TAG" "$out"
```

Use a unique tag for the private registry. Record its content digest in the
gateway kustomization. Keep the same state volume across releases. The
application and gateway images have separate release lifecycles.

From `../quant-rs`, run `cargo test --locked --workspace` and
`cargo clippy --locked --workspace --all-targets -- -D warnings`. The
transport tests exercise a refusing CONNECT proxy, a closed proxy and a
listening destination. They never contact a real exchange. Run
`NO_PROXY='*' cargo test --locked -p quant-crypto-egress` to exercise the
explicit proxy under an ambient bypass rule.
