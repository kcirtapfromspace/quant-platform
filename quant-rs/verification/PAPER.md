# Paper trading and local replay

## Inspect one local session

Run from `quant-rs` with the historical database used for the [paired study](study/README.md). This example uses a new ledger in a temporary directory. The command `run once` always uses local fills. Supplying an OMS database preserves the account and risk history. Without it the book is in memory and the command checks the previous metrics file when present.

```sh
cargo build --locked -p quant-cli
QUANT="${CARGO_TARGET_DIR:-target}/debug/quant"
BOOK="$(mktemp -d)"
DB="$HOME/.quant/universe_v2.duckdb"
"$QUANT" run once --db "$DB" --oms-db "$BOOK/ledger.db" \
  --as-of 2025-12-31 --cash 10000 --one-way-cost-bps 10 \
  --signals momentum,bollinger,trend --symbols AAPL,MSFT,NVDA,AMZN,META,GOOGL,GS,XOM \
  --metrics-file "$BOOK/metrics.prom" --state-file "$BOOK/run_e_state.json"
"$QUANT" run status --oms-db "$BOOK/ledger.db"
```

The eight-symbol example uses default risk parity. The position cap leaves approximately 20% in cash. Running it twice on the same session must not create another batch. Use `--optimizer mean_variance` on a separate research book to examine cost-aware targets. The CLI exposes the forecast horizon, scale, risk penalty and total or active risk. The optimizer assumes no borrowing or shorting. It rejects a sector cap without sector membership data.

With a nonempty local `QUANT_API_KEY` set in the environment, inspect the book on the loopback interface. Keep credentials out of shell history and captures.

```sh
RUN_E_STATE_PATH="$BOOK/run_e_state.json" "$QUANT" serve --bind 127.0.0.1 \
  --db "$DB" --oms-db "$BOOK/ledger.db" --metrics-file "$BOOK/metrics.prom"
```

The dashboard distinguishes price dates from recording times and simulated fills from broker activity. Gaps in risk, P&L and execution data stay unknown. A stale risk snapshot cannot give clearance. Signal counts describe model observations. The single portfolio has no per-signal accounting.

## Before enabling a paper broker

- Use a single writer and a dedicated persistent ledger for each account and mode. Preserve the existing database and its transaction files before a migration. A new broker book requires a reconciled flat account. Foreign holdings, changed identities and incomplete legacy metadata require investigation.
- `run loop` uses local simulation when all three Alpaca settings are absent. Broker execution requires `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` and `ALPACA_PAPER=true` together. Partial settings and live mode fail closed. The reviewed checks use broker doubles. Connectivity, permissions, fills and broker fee schedules require separate sandbox acceptance.
- The [paper deployment](../../k8s/hypothesis-validation/paper-trading.yaml) sets 16:35 New York time after the [price import](../../k8s/hypothesis-validation/price-import-cronjob.yaml) starts at 16:30. The standalone CLI default is 16:05. The loop checks for complete same-session data and can retry missing data before a session is claimed. It assumes weekday sessions with a fixed 16:00 New York close. There is no exchange holiday or early-close calendar.
- Buys reserve settled cash, buying power and gross capacity without sale proceeds. The default one-way cost estimate is 10 bp. Local fills deduct costs. Broker purchases use day limits at or below the reference mark and can expire. Exits and required trims can bypass the order minimum. Market sells can fill at adverse prices. See the [broker order contract](https://docs.alpaca.markets/us/reference/postorder) and [fractional share rules](https://docs.alpaca.markets/us/v1.1/docs/fractional-trading).
- The metrics scraper expects `quant-metrics-secret`, key `token`, in the same namespace. Configure `QUANT_METRICS_TOKEN` separately from `QUANT_API_KEY`. A metrics bearer token works only on `/metrics`. Without a valid distinct token that endpoint still requires the normal API key. Never put the API key into the scrape configuration.

## Stopping and closing by hand

The dashboard can stop trading, cancel an open order and close a position. A stop is the account setting `suspend_trade` at Alpaca, so it holds for every program and every restart until a person lifts it. The runner checks it as `trade_suspended_by_user` and places nothing while it is set. It is independent of the loss limits: lifting it does not clear a halt.

A position closed by hand differs from the runner's ledger. The next session then ends with "unreconciled position" and places no orders until the ledger is corrected.

## How execution is recorded

Local simulation reserves cash before trading. It rejects a fee or cash change that would vanish in floating-point arithmetic, a monetary rounding error over $0.0000001 per step, or a quantity rounding error of half a nanoshare or more. These are precision guards on the accepted inputs. The [verification guide](README.md) describes the numeric limits. A rejected batch leaves the local session available for a corrected retry. The session claim, simulated orders and fills, positions, cash and risk entries commit together.

Paper broker submission claims the session **before** the first POST. A lost acknowledgement therefore cannot authorize a second submission. A terminal report must cover quantities already observed and agree with the terms of the order. The runner checks positions, available cash and NAV before accepting the account snapshot. It uses the broker's balances. An execution callback on its own does not refresh account cash or authorize another batch.

The SQLite ledger adds a `pending_fills` table when opened for writing. Older ledgers stay readable without migration on a read-only connection. Preserve the database and WAL together. Avoid downgrading a writer with pending executions. Early callbacks remain in that table until a matching acknowledgement or validated terminal report commits them. Two callbacks with one execution ID and different payloads block recovery. A stale writer must reload before retrying. The storeless API keeps its history only in memory.

## If execution is blocked

1. Preserve the ledger, outstanding client order IDs, account identity, market session, risk metadata and timestamps. Stop competing writers. Compare reports by client ID, broker ID, symbol, side, quantity and cumulative fill. Check positions, cash and open orders directly with the broker.
2. Treat a lost acknowledgement, a missing lookup or an ambiguous HTTP 422 response as unresolved. Never issue the same trade under another ID to clear it. The runner waits for matching terminal reports and a consistent position snapshot. A crash after persisting an intent but before transmission can require manual resolution. Negative cash, unknown positions and conflicting IDs also require review.
3. The default daily stop applies at or below −3% from day-start equity, and can expire on a new session. An 8% drawdown from the observed high-water mark latches the hard stop, including across restarts. Investigate marks, cash movements and reconciled fills before any manual reset. There is no automatic hard-stop reset. Preserve the ledger and the high-water mark.
4. A completed or possibly submitted batch is never automatically replayed. A limit order may remain open, partially fill or expire. Reconcile again with authoritative records before permitting the next batch. These controls prioritize avoiding duplicate exposure and do not guarantee execution.
