# Quant Infrastructure

Quantitative trading platform — data ingestion, signal processing, risk engine, portfolio construction, OMS, and backtesting.

## Current Rust workflow

The active workspace is in [quant-rs](quant-rs/). Start with the [paper trading guide](quant-rs/verification/PAPER.md) to run the CLI on a local book, or the [paired allocation study](quant-rs/verification/study/README.md) to compare portfolios after costs. The historical Python instructions below describe the older stack.

From `quant-rs`, run `cargo test --workspace --locked` for the Rust suite. The [verification guide](quant-rs/verification/README.md) maps Kani and Verus proofs to the code they cover and explains how to rerun the TLA+ models and [offline crash campaign](quant-rs/verification/antithesis/README.md). Risk parity remains the default while we evaluate the [alternative allocator](quant-rs/verification/study/README.md).

## Architecture

```
quant/
├── config.py          # env-var config + universe loader
├── data/              # market data ingestion (yfinance → DuckDB / TimescaleDB)
├── features/          # feature engine with registry and Redis cache
├── signals/           # signal registry and strategy framework
├── risk/              # position sizing, exposure limits, circuit breaker
├── portfolio/         # alpha combination, portfolio optimisation, rebalancing
├── oms/               # order management system + broker adapters
├── backtest/          # vectorised backtesting engine (Rust core)
├── monitoring/        # Prometheus metrics instrumentation
└── db/                # SQLAlchemy models + session factory (PostgreSQL)

quant-rs/              # Rust compute kernels (required)
├── quant-features/    # Technical indicators: RSI, MACD, Bollinger Bands, etc.
├── quant-risk/        # Position sizing, exposure limits, circuit breaker
├── quant-signals/     # Momentum, mean-reversion, trend-following kernels
├── quant-backtest/    # Vectorised backtest loop + performance metrics
├── quant-strategy/    # The strategies, and one replay that treats all of them the same
├── quant-forecast/    # Chances that a position in a coin meets its liquidation, stop or target
├── quant-recorder/    # Records dYdX's public order book and trades for BTC and ETH
└── src/               # PyO3 extension module (quant_rs Python package)
```

Infrastructure:

- **TimescaleDB** — time-series OHLCV storage
- **Redis** — feature cache, signal pub/sub
- **MinIO** — parquet data lake, backtest results, model artifacts
- **DuckDB** — local OLAP for backtesting
- **Prometheus + Grafana** — observability stack (`monitoring/`)

---

## Prerequisites

| Tool | Minimum version | Install |
|------|----------------|---------|
| Python | 3.10 | [python.org](https://python.org) |
| Rust | 1.93.1 | [Pinned toolchain](quant-rs/rust-toolchain.toml) via [Rustup](https://rustup.rs/) |
| maturin | latest | `pip install maturin` |
| uv | latest | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Docker + Compose | Docker 24 | [docker.com](https://docker.com) |
| pre-commit | 3.7 | installed via `uv` below |

> **Rust is required.** All hot-path compute (feature indicators, risk kernels,
> signal scoring, backtest loop) runs in the `quant_rs` extension built from
> `quant-rs/` via PyO3 + maturin.

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone <repo-url>
cd quant-infrastructure

# Copy env file and fill in any custom values
cp .env.example .env
```

### 2. Install Python dependencies and build the Rust extension

```bash
# With uv (recommended)
uv sync --extra dev

# Or with pip
pip install -e ".[dev]"
```

Build and install the `quant_rs` Rust extension (required):

```bash
cd quant-rs
maturin develop --release
cd ..
```

### 3. Start the local dev stack

```bash
docker compose up -d
```

Services started:

| Service | URL |
|---------|-----|
| TimescaleDB | `localhost:5432` |
| Redis | `localhost:6379` |
| MinIO API | `http://localhost:9000` |
| MinIO Console | `http://localhost:9001` (admin/minioadmin) |

Wait for services to be healthy:

```bash
docker compose ps
```

### 4. Run database migrations

```bash
uv run alembic upgrade head
```

### 5. Install pre-commit hooks

```bash
uv run pre-commit install
```

### 6. Run tests

```bash
uv run pytest
```

---

## Development Workflow

### Running linters manually

```bash
# Lint
uv run ruff check quant/

# Format
uv run ruff format quant/

# Type check
uv run mypy quant/
```

### Creating a new Alembic migration

```bash
# Auto-generate from model changes
uv run alembic revision --autogenerate -m "add my_table"

# Edit the generated file in alembic/versions/
# Then apply
uv run alembic upgrade head
```

### Rolling back a migration

```bash
uv run alembic downgrade -1
```

---

### Adding a strategy

A strategy is one entry in `quant-rs/quant-strategy/src/catalogue.rs`: a name, its rule in words, how
often it decides, and a function that turns past prices into the share of the account for each
stock. The dashboard then shows it next to the others, with the same start, the same costs and no
sight of later prices.

Set `since` to the day on which you write it, and do not change the rule afterwards. Its results
before that day are hindsight. A better rule is a new strategy.

### Crypto network access

The API and wallet use the [crypto gateway](crypto-egress/) for GMX,
Arbitrum and Coinbase. It verifies a Swiss Mullvad exit before opening
a tunnel. An outage pauses public crypto requests. Check gateway
readiness before investigating missing prices or restarting a trader.
The wallet's live switch remains separate.

### Strategies for crypto

The rules for BTC and ETH are in `quant-rs/quant-strategy/src/coins.rs`. Each one has an account of
its own with play money, and trades in it without being asked: once a day, right after midnight UTC,
at GMX's live prices with its fees and the network fee. Nothing goes to a blockchain.

- A strategy sells everything and stops when it is 25% below its highest value. It stays in cash
  until a person resumes it.
- "Everything to cash" on the dashboard stops all of them and closes every position at once.
- Once a month, a quarter of the new gains is saved, out of the strategy's reach.

Two more are in `quant-rs/quant-strategy/src/hourly.rs`, for BTC, ETH and SOL. They decide with
Coinbase's prices of every hour, because GMX does not tell how much was traded, and trade at GMX's.

- The wave decides every hour. It lets its gains work instead of saving a part of them.
- "Your moments" asks a person when a price breaks out of its range. Taking the moment opens one
  position together with its stop, which is looked at with every new price. A moment without an
  answer is missed after two hours. What the rule alone would have made of each moment is kept too,
  so that the answers can be compared. **This rule is not proven.**

`quant-api` needs `CRYPTO_DB_PATH`; the accounts are files next to that one.

| Setting | Default | Meaning |
|---------|---------|---------|
| `CRYPTO_STRATEGY_START` | `5000` | Play money of each strategy. `0` turns them off. |
| `CRYPTO_STRATEGY_LOSS_LIMIT` | `0.25` | The fall from the highest value that stops a strategy. |

### The Crypto page

`/crypto` on the dashboard is the one page for all crypto accounts. The list of accounts has two
parts, real money and play money. They are never added together, and the page always names the one
that it shows.

- The graph has the value of the account and, below it on the same time axis, what would be lost if
  the price hit every stop, and what is in positions without a stop.
- The chart of a coin marks each entry and exit at its time, each stop as a line with the steps that
  it took, and each target as an area. A strategy without a target says so.
- `/crypto/real`, `/crypto/wallet`, `/crypto/play`, `/crypto/gmx`, `/crypto/dydx` and
  `/crypto/<strategy>` show one account or one sum, and a coin can follow, as in `/crypto/play/ETH`.
- "Connect a wallet" takes a pasted address, or asks a wallet in the browser for its addresses with
  `eth_requestAccounts`. The page asks a wallet for nothing else: no signature, no transaction, no
  approval, no other network. A test in `frontend/tests/crypto.spec.ts` watches over that.

### The log of forecasts for BTC and ETH

At 00, 06, 12 and 18 UTC `quant-api` writes down how likely each coin is to reach the liquidation of
a position at 2x to 20x, and three pairs of a stop and a target, within 1, 3 and 7 days. Next to
these chances are those of three simpler methods. **Nothing trades on them, and the dashboard does
not show them:** in the test of 2024 to 2026 they were clearly better than a textbook formula only for
one day ahead. The log is there to find out whether they hold for days that nobody had seen.

- The method is `quant-rs/quant-forecast`. It never changes, and a test compares it with the answers
  of the research code. A better method gets a new name and a log of its own.
- A forecast is written within an hour of its time, or never. Both coins are written, or none.
- The file is `forecasts.db`, next to the one of `CRYPTO_DB_PATH`. It also has Coinbase's prices of
  every 15 minutes since 2020. The first start fetches them, in about ten minutes.
- `GET /api/v1/crypto/forecasts?since=<seconds>` returns the log. The figure
  `quant_forecast_last_timestamp_seconds` tells the monitoring when it stops.

### The history of the crypto accounts

`quant-api` writes down about every five minutes what each crypto account is worth and what is at
risk: the dollars long and short, what would be lost if the price went to every stop, and what is in
positions without a stop. The file is `history.db`, next to the one of `CRYPTO_DB_PATH`. After 60
days one line for each hour is kept.

- A line is left out when the prices are old. A gap is honest, a guess is not.
- A wallet is read at one block of the chain, with its positions and orders at GMX. Money that moves
  into a position therefore stays part of the wallet. Money that the owner moves in or out is written
  down as such, so it is neither a gain nor a loss.
- For the time before the first line, the books of an account tell its value only while it had no
  positions. Such points are marked as worked out.

`/api/v1/crypto/balances/{account}?range=day|week|month|all` returns it, thinned for a screen. The
accounts `real` and `play` are the sums of each kind. The two are never added together.

### Real wallets to look at

The dashboard shows the wallet of `CRYPTO_WALLET`, which the trading program uses, and up to 20 more
that a person connects. Only their public addresses are known here, so none of them can be used.

- The addresses are in `wallets.db`, next to the file of `CRYPTO_DB_PATH`, together with the names
  and the order. They are in no log, no monitoring figure and no alert.
- A wallet's history begins when it is connected. Removing the wallet deletes its history, unless the
  person keeps it for later.
- Each network is one question to a public node: ETH and the well-known tokens in
  `quant-rs/quant-api/src/networks.rs`, at GMX's prices. Other tokens, NFTs and deposits in other
  apps are not counted. The dashboard says so.
- A network that is off or silent is named next to the value. While one is silent, the history has a
  gap.

Arbitrum is always on. `CRYPTO_NETWORKS=ethereum,base` turns on the others. The
[crypto gateway](crypto-egress/) has to let their nodes through first, `ethereum-rpc.publicnode.com:443`
and `base-rpc.publicnode.com:443`. Their operator then sees the addresses.

### Stops and targets

A position that a person opens with play money can have a stop, a target, or both. They can also be
set later. At dYdX's prices a stop is needed from the start.

- A stop is at least 0.3% away from the price, and in front of the price at which GMX itself would
  close the position. A new position loses at most 5% of its account there. A stop may follow the
  price, as those of the breakouts do. Later it can only be moved closer.
- A target is an area between two prices on the winning side. When the price reaches its nearer edge,
  the server only shows it, closes half, or closes all: the person chooses. It acts once.
- The server looks every 5 seconds. A price that jumps over a stop or a target is taken as it is.

The rules of the strategies have no targets. Instead `way_out` of a position is the price at which its
rule gets out at the next decision, whatever other prices do. It is worked out with the rule itself
after each decision. It is missing where the rule cannot say it yet.

### A second paper account, at dYdX's prices

"By hand, dYdX's prices" on the Crypto page is a paper account for BTC, ETH and SOL with the prices
and rules of dYdX. It is play money and stays that: dYdX's perpetuals are not open to people in the
United States.
There is no key, no wallet and no code that could send an order, and none may be added.

- An order is filled with the orders that wait in dYdX's order book at that moment, one after the
  other, and is refused when there are too few. The fee is the one that dYdX's chain names.
- A position needs a stop. Its size follows from what the stop may lose: 1% of the account unless a
  person chooses otherwise, and never more than 5%. A stop behind the price at which dYdX itself would
  close the position is refused.
- Stops, funding and forced closes go by dYdX's oracle price, which can be 0.2% away from the book.
  They work only while `quant-api` runs.
- The order book, the large orders and the volume are shown as information. **Nobody has tested
  whether they tell where the price goes.**

It is off until `DYDX_MARKET_DATA` is `direct`. `quant-api` then asks `indexer.dydx.trade` and one
public node of the chain without any proxy, even if `HTTPS_PROXY` is set: dYdX's terms forbid a VPN as
a way around its rules on where people live. If dYdX refuses to answer, the page says so, and
`quant-api` stops asking until it is started again.

| Setting | Default | Meaning |
|---------|---------|---------|
| `DYDX_MARKET_DATA` | `off` | `direct` starts the account. It needs `CRYPTO_DB_PATH`; its file is `dydx.db` next to that one. |
| `DYDX_START` | `5000` | Play money of a new account. |
| `DYDX_MAX_LEVERAGE` | `10` | The highest leverage. A market can allow less. |

### What the crowd expects

Next to each position on GMX, and where the leverage of the real wallet is chosen, the Crypto page says
how likely the price is to reach the stop and the price at which GMX closes the position before the
month is over. These are the odds of the monthly questions "What price will Bitcoin hit?" and "What
price will Ethereum hit?" at Polymarket, where people bet money on the answer.

- Between two prices that one can bet on, the chance follows from how far a price without direction
  gets in the time that is left. Beyond the last one the page says "below" its chance.
- In the last three days of a month the questions about the next one are used, once there are any.
- **How good they are:** 2,388 such odds from 26 months until November 2026 were about right. Of what
  they called 9%, 22%, 39% and 80% likely, 8%, 18%, 44% and 76% came true. In the first four days of a
  month they were somewhat too low: 60% came true in 70% of cases. Betting a simple formula against them
  lost money, so they are no source of gains.
- They are only shown. No program trades on them. A rule often closes a position sooner, so its own
  chance to reach the stop is smaller.

It is off until `CROWD_ODDS` is `direct`. `quant-api` then asks `gamma-api.polymarket.com` without any
proxy, at most every two minutes, and only while somebody looks at the page. Odds older than an hour
are not shown.

### A real wallet

`quant-wallet` trades one wallet on Arbitrum with real money, by the rule `wallet_shares` in
`hourly.rs`: the wave for BTC and ETH. It is a program of its own because it holds the private key.
Every hour it decides, and swaps between USDC, BTC and ETH on Uniswap when a coin is off by more
than a fifth of the wallet. Smaller swaps cost more than they brought in past prices. It cannot send
money to any other address: there is no code for it. It borrows nothing until its owner gives it
leverage, see below. Of a position that its owner has opened by hand on GMX it can change the stop
and the take-profit, and close it. It bets on falling prices only after its owner has allowed it,
see below.

- It only watches and logs what it would do, until it gets `--live`.
- A swap has to pay at least 99.2% of Coinbase's price, or nothing is sent. When it sells everything,
  98% are enough.
- It sells everything and stops when the wallet is 25% below its highest value. Money that the owner
  puts in or takes out does not count as a gain or a loss.
- Buying is limited to $60 at once and $100 in 24 hours (`WALLET_MOST_PER_BUY`,
  `WALLET_MOST_PER_DAY`), so a larger deposit is put to work over days. What was sent and can still
  happen counts too. Selling has no limit.
- A transaction that does not arrive is not sent again later, when prices or the owner's wishes can be
  others. After 20 seconds, or at once if the owner has changed what the rule may do or wants cash,
  another one with the same number, which does nothing, takes it back. The chain takes only one of the
  two. Until it has, the program does nothing else, so nothing can come later that nobody knows of.
- If the chain has used the number, the program looks up by what: also the owner can have sent
  something at the same moment. If no node can say it for an hour, the program goes on. Then it opens
  nothing for a day, and whatever appears there is still its own. What is missing then counts as a loss.
- Ether for the fees of GMX is bought on top of those limits, for a few dollars. When the rule wants a
  new position, the wallet first gets the ether for its opening, its stop and its end, at twice what the
  network takes then. Only with that, and with what is left then, the opening is decided. What was
  fetched stays ether for an hour. If nobody knows what GMX's orders cost, or if its stop would cost more
  than $1.50, nothing is opened, and the rest goes on.
- A stop or a close is sent as soon as there is enough ether for it alone. If GMX's keepers would cost
  more than $2, it waits for the next look. That does not count as a failure.
- Each close or stop that GMX refuses costs a fee. After 9 of them for a coin within an hour, or 18
  within six hours, the program waits. An order that no keeper tried does not count.
- Below the ether for two sales, which follows what the network takes, it is filled up before anything
  is sold. Of the coins, ether is sold last, because the others need some of it.
- After three failures only coins are sold whose own transactions did not fail.
- The dashboard can tell it "to cash", "trade again", "allow shorts" or not, how much leverage it may
  use, "buy this breakout" and "change this position on GMX", and nothing else.
  `quant-api` needs `WALLET_TRADER_URL` and `WALLET_TRADER_TOKEN` for that.

"Allow shorts" lets the rule open shorts on GMX when prices fall. It is off in a new wallet. **In our
test with past prices, shorts did not pass:** they made the result worse from 2020 to 2023, and better
since 2024.

- A short is half as large as a coin would be at the same strength of the wave: at most half of the
  wallet for each coin, so together at most all of it. It has as many dollars behind it as it is
  large. It counts as buying in the limits above. Rising prices need no position: plain coins cost
  less.
- Each short gets a stop at GMX, 20% above its entry, for a time when the program is down. The rule
  itself leaves long before that. If somebody removes the stop or moves it further away, the program
  sets it again.
- The table `bets` says which positions belong to the program, how large they can be by its orders,
  when they were last added to, and how much is behind them. A position that is not so is the owner's
  from then on, also when somebody only took dollars out of it. The rule leaves it alone, and the stop
  that waits there stays until the owner removes it. Where the owner already has
  the same position, the rule opens none.
- GMX can make a position smaller by itself when a market owes its traders too much. Such a one stays
  the program's. GMX makes and carries out that order in one transaction, and an order of a person is
  there before, so its events tell the two apart. Until they can be read, the program opens nothing,
  and after a day it leaves the position to the owner. What the program's own stop closes does not
  make the rest the owner's, also if they have changed that stop.
- When a short ends at its stop, or because the owner closed it, the rule opens no other one in that
  coin before the next hour. What it brought is read from GMX's events, so money that the owner moves
  at the same time counts neither as a loss nor as a gain. If the events cannot be read or do not show
  all of it, the program buys nothing for ten minutes and asks again. Then all that is missing counts
  as lost.
- An opening gets at most 0.5% less than the price, or GMX refuses it and the dollars come back. The
  rule then waits for the next hour. If no keeper does it, the program takes the order back.
- "To cash", the loss limit and "no more shorts" close them. The wallet is in cash only after that. A
  part that the owner wanted to close gives way to that, and what it left is closed too.
- While a position of the program has no stop at GMX, or GMX has frozen it, nothing else is done for ten
  minutes, except a sale that the rule wants anyway and that can pay for the stop. Nothing else is opened
  until it has one, however long that takes.

"Leverage" says how many times as large as the wallet its positions may be together, from 1 to 25.
It is 1 in a new wallet, and then nothing is borrowed. **In our test with past prices only 1.5
passed, but for one thing: GMX closed one small position.** At 3 and more the wallet fell 25% within
nearly every year, and then it sells everything and stops. At 25 that took six days. Below about
$300 the fees of GMX eat what leverage brings, and with higher fees above that too.

- The rule decides as before, and every share is that many times as large. Rising coins stay plain
  coins as far as the money goes, because those cost nothing to hold and nobody can close them. Only
  what is more than that, and every short, is on GMX. `quant-wallet/src/trader/leverage.rs` splits it.
- Behind a position is a tenth of its size and $1 more, because GMX closes one that has less than $1.
  From 10 times on it is less than a tenth, or the wallet could not pay for it. What is behind one
  position can be lost in full, and no more than that.
- The stop waits at 60% of the way from the entry to where GMX closes the position, or 20% from the
  entry if that is nearer. It follows when holding the position has cost so much that GMX would close
  it earlier.
- A position that borrows much more than the owner allows now is closed. So less leverage counts
  within minutes, and 1 closes all that was ever opened or made larger with borrowed money, if it is
  still over 5% larger than what is behind it. In the next hour the rule opens what it wants without.
- Nothing is opened that makes all positions together larger than that multiple, after what the opening
  and its stop cost at the fees of that moment, and also if GMX opens it at the worst price that the
  order allows. They can become a little larger when prices move, or while one is not far enough off to
  be worth a change. Nothing is added to a position while its stop is missing. A breakout that the owner buys comes on top.
- The limits for buying count the dollars that go behind a position, not its size.

A breakout of BTC or ETH upwards can be bought with the wallet for two hours, next to that rule
and apart from its coins. **The rule behind it is not proven.**

- The dashboard sends only the coin and the hour. The wallet fetches the prices from Coinbase
  itself, and refuses what did not break out, is too old, or fell back.
- It buys what loses 1% of the wallet at the stop, within the limits above and the USDC that is free,
  and nothing below $5. A coin has one breakout at a time, and asking twice buys once.
- The stop is one normal day's move below the entry and follows the price, four of them behind the
  best one. It looks about every 10 seconds, and sells when two looks in a row are below the stop.
- **The stop is not an order that waits on the chain.** The program has to run, and Coinbase, the
  Arbitrum node and Uniswap have to answer. If the price jumps, it sells for less than the stop. It
  does not sell while Uniswap pays over 2% less than Coinbase, while the network fee could be over
  $2, or for up to 5 minutes after three sales failed. The metric
  `quant_wallet_moment_past_its_stop_seconds` tells for how long that has been so.
- What the owner puts into the wallet belongs to the rule. What they take out comes from the
  rule's coins first, and then from the breakout's.

The owner's positions in BTC and ETH on GMX can be made smaller or safer from the dashboard: set, move
or remove one stop and one take-profit for all of the position, or close a part or all of it.

- Nothing happens to them by itself. One press makes at most one order, and it is never tried again. If the
  ether is short, the program first unwraps a little of its own WETH.
- The dashboard sends the position's key, the kind of change, and a price or a part. The program reads
  the position from the chain and checks the rest. A stop has to be on the losing side of the price
  and before the liquidation.
- Every order that it can make for them closes a part or all of a position that is there now, and pays
  the wallet itself.
- A stop is an order at GMX, so it also works while the program is down. GMX's keepers carry it out.
  It has no limit for the price, like a stop from GMX's own page, so it also works in a crash, and
  then sells for less than the stop. **GMX does not promise that a stop is carried out.** A
  liquidation can come first.
- A close and a take-profit get at most 1% less than the price. Otherwise GMX cancels a close, and
  freezes a take-profit until it is moved. The page shows both.
- A part that is closed leaves the collateral in the position, so its leverage only falls.
- An order locks a fee for GMX's keepers, about three times what they need. GMX gives the rest back.
- "To cash" does not close positions that the owner opened. What GMX pays for them counts as money that the owner put in.
- GMX replaces its contracts a few times a year. Then changes are refused, with the reason, until
  the addresses in `quant-wallet/src/gmx.rs` are updated. Orders that wait at GMX still work.
- `quant_wallet_positions_without_a_stop` counts the positions that have no stop.

Run it where nobody else gets in, by the digest of its image, with the key, the address and the token
as files (see `quant-wallet --help`).

## Monitoring Stack

The Prometheus + Grafana observability stack lives in `monitoring/`.

```bash
cd monitoring
docker compose up -d
```

| Service | URL |
|---------|-----|
| Prometheus | `http://localhost:9090` |
| Grafana | `http://localhost:3000` (admin/changeme) |
| Alertmanager | `http://localhost:9093` |
| Pushgateway | `http://localhost:9091` |

---

## CI/CD

The repository lives on [Nerudo](https://nerudo.dev/kcirtapfromspace/quant-platform). GitHub
receives a read-only copy of `main` after each landing. Pushing a branch to Nerudo opens a pull
request. The workflow in this checkout defines two required jobs.

1. **Rust** runs formatting, Clippy, workspace tests and the [verification suite](quant-rs/verification/README.md).
2. **Web** builds the trading frontend and the dashboard.

The proof step requires the `checks` target of the [ARM64 runner image](.nerudo/ci/Dockerfile).
An owner must update the runner digest. Changes to the workflow or its image require a
maintainer passkey. After landing, the deploy job publishes images to the cluster's registry.
See [the landing rules](nerudo.toml) and [the CI workflow](.nerudo/workflows/ci.yml).

---

## Environment Variables

All variables are documented in `.env.example`. Key ones:

| Variable | Description |
|----------|-------------|
| `DATABASE_URL` | PostgreSQL DSN for SQLAlchemy / Alembic |
| `REDIS_URL` | Redis connection URL |
| `S3_ENDPOINT_URL` | MinIO / S3 endpoint |
| `S3_ACCESS_KEY_ID` | MinIO access key |
| `S3_SECRET_ACCESS_KEY` | MinIO secret key |
| `QUANT_DB_PATH` | Local DuckDB file path |
| `QUANT_ENV` | `development` / `test` / `production` |
