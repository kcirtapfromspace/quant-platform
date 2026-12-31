//! The paper account and live prices, as Alpaca last reported them.
//!
//! Background tasks ask Alpaca, keep its newest answer here and push changes to the open
//! dashboards. When Alpaca does not answer, the last answer stays, together with the problem.

use std::{
    collections::BTreeSet,
    fmt::Write,
    sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard},
    time::Duration,
};

use axum::{extract::State, http::header, response::IntoResponse, routing::get, Router};
use chrono::{DateTime, FixedOffset, NaiveDate, NaiveTime, Utc};
use quant_oms::{SqliteStateStore, PROGRAM_SINCE};
use serde::Serialize;
use tokio::time::sleep;
use tracing::{info, warn};

use crate::{
    alpaca::{Account, Alpaca, Clock, History, Order, Position, Snapshot, TradingDay},
    crypto::{ClosedBy, CoinView, CryptoView, StopReason, StrategyView},
    ws::WsEvent,
    AppState,
};

// Together about 70 requests a minute while the market is open. Alpaca allows 200.
const ACCOUNT_PAUSE: Duration = Duration::from_secs(5);
const PRICES_PAUSE: Duration = Duration::from_secs(3);
const CLOSED_PAUSE: Duration = Duration::from_secs(60);
const RETRY_PAUSE: Duration = Duration::from_secs(10);
const DAILY_PAUSE: Duration = Duration::from_secs(600);

/// One failed request is no news. After this long without an answer the dashboard says so. It is
/// more than the pause while the market is closed.
const PATIENCE: chrono::Duration = chrono::Duration::seconds(90);

/// The daily import starts at 16:30 in New York. By this time a day's prices have to be there.
const PRICES_DUE: NaiveTime = NaiveTime::from_hms_opt(18, 0, 0).unwrap();

const VOLATILITY_DAYS: usize = 30;
const TRADING_DAYS_A_YEAR: f64 = 252.0;

// ── What the dashboard gets ───────────────────────────────────────────────────

/// Answer of `/api/v1/account`. Times are in milliseconds.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AccountView {
    /// Whether this server has a key for Alpaca.
    pub connected: bool,
    pub updated_at: Option<i64>,
    /// Why the values are old, if they are.
    pub problem: Option<String>,
    pub market: Option<MarketView>,
    pub summary: Option<SummaryView>,
    pub positions: Vec<PositionView>,
    pub orders: Vec<OrderView>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MarketView {
    pub open: bool,
    pub next_open: i64,
    pub next_close: i64,
}

/// Ratios are fractions: 0.08 is 8%.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SummaryView {
    pub value: f64,
    pub cash: f64,
    pub buying_power: f64,
    /// Since the close of the trading day before.
    pub day_change: f64,
    pub day_change_ratio: f64,
    pub unrealized_pnl: f64,
    pub gross_exposure: f64,
    pub net_exposure: f64,
    pub n_long: usize,
    pub n_short: usize,
    /// Alpaca does not accept orders for this account.
    pub blocked: bool,
    /// A person stopped trading: Alpaca refuses new orders until that is lifted.
    pub stopped: bool,
    /// From the values at the end of each day. Missing until Alpaca has sent them.
    pub past: Option<PastView>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PastView {
    pub highest: f64,
    /// Missing when the account has never been worth more than now.
    pub highest_on: Option<NaiveDate>,
    /// How far the value is below the highest.
    pub drawdown: f64,
    pub max_drawdown: f64,
    /// Over 30 trading days, for a year. Missing for a younger account.
    pub volatility: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PositionView {
    pub symbol: String,
    pub quantity: f64,
    pub avg_cost: f64,
    pub market_price: f64,
    pub market_value: f64,
    pub unrealized_pnl: f64,
    pub day_pnl: f64,
    /// Share of the account's value.
    pub weight: f64,
    /// An order that closes it is waiting.
    pub closing: bool,
}

/// The same shape as an item of `/api/v1/orders`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OrderView {
    pub id: String,
    pub symbol: String,
    pub side: String,
    pub r#type: String,
    pub quantity: f64,
    pub filled_quantity: f64,
    pub limit_price: Option<f64>,
    pub fill_price: Option<f64>,
    pub status: String,
    /// It can still be filled, or cancelled.
    pub open: bool,
    pub created_at: i64,
    pub filled_at: Option<i64>,
}

/// Answer of `/api/v1/market/live`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct PricesView {
    pub updated_at: Option<i64>,
    pub prices: Vec<LivePrice>,
}

/// The last trade of a stock on IEX, on a day whose session has started.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LivePrice {
    pub symbol: String,
    pub date: NaiveDate,
    pub price: f64,
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    /// Missing unless the market is open and there are offers on both sides. Outside its hours the
    /// few offers are far from the real price.
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    /// The day before and its last trade on IEX. The stored close is more exact.
    pub previous_date: Option<NaiveDate>,
    pub previous_close: Option<f64>,
}

// ── What is known ─────────────────────────────────────────────────────────────

#[derive(Default)]
pub struct Live(RwLock<Known>);

#[derive(Default)]
struct Known {
    account: AccountView,
    prices: PricesView,
    /// The account's value at the end of each day, oldest first.
    closes: Vec<(NaiveDate, f64)>,
    symbols: Vec<String>,
    /// Trading days that should be in the store by now, and are not.
    missing_days: Option<usize>,
    days_checked_at: Option<i64>,
    program: Option<Program>,
    program_unreadable: bool,
}

/// How the program that trades stocks is doing, from its own books.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Program {
    /// There are prices of a day that it has not decided with.
    behind: bool,
    /// It reached a loss limit and places no orders.
    halted: bool,
}

impl Live {
    // Nothing panics while it holds the lock, so a poisoned one is still good.
    fn read(&self) -> RwLockReadGuard<'_, Known> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, Known> {
        self.0.write().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn account(&self) -> AccountView {
        self.read().account.clone()
    }

    pub fn prices(&self) -> PricesView {
        self.read().prices.clone()
    }

    fn market_open(&self) -> bool {
        matches!(&self.read().account.market, Some(market) if market.open)
    }

    /// Keeps the account. Returns it if a dashboard has to know about it.
    fn keep_account(&self, mut account: AccountView) -> Option<AccountView> {
        let mut known = self.write();
        let updated_at = account.updated_at.take();
        known.account.updated_at = None;
        let changed = known.account != account;
        account.updated_at = updated_at;
        known.account = account;
        changed.then(|| known.account.clone())
    }

    /// Keeps the prices. Returns those that differ from before.
    fn keep_prices(&self, prices: Vec<LivePrice>, now: i64) -> Vec<LivePrice> {
        let mut known = self.write();
        let changed = prices
            .iter()
            .filter(|price| !known.prices.prices.contains(price))
            .cloned()
            .collect();
        known.prices = PricesView {
            updated_at: Some(now),
            prices,
        };
        changed
    }

    fn account_failed(&self, problem: String, now: DateTime<Utc>) -> Option<AccountView> {
        let mut account = self.account();
        let recent = account
            .updated_at
            .is_some_and(|at| now.timestamp_millis() - at < PATIENCE.num_milliseconds());
        if recent {
            return None;
        }
        account.problem = Some(problem);
        self.keep_account(account)
    }
}

// ── Asking ────────────────────────────────────────────────────────────────────

/// Starts asking Alpaca, for as long as the server runs.
pub fn start(state: Arc<AppState>, alpaca: Alpaca) {
    state.live.write().account.connected = true;
    state.controls.connect(alpaca.clone());
    tokio::spawn(async move {
        // Each builds on the one before: the account needs its past, and the prices need to know
        // which stocks are stored and held.
        let mut daily = Health::new("the trading days and the account's past");
        daily.note(&refresh_daily(&state, &alpaca).await);
        let mut account = Health::new("the account");
        try_account(&state, &alpaca, &mut account).await;
        tokio::join!(
            watch_daily(&state, &alpaca, daily),
            watch_account(&state, &alpaca, account),
            watch_prices(&state, &alpaca),
        );
    });
}

/// Logs a failure when it starts and when it ends, not at every try.
struct Health {
    what: &'static str,
    failing: bool,
}

impl Health {
    fn new(what: &'static str) -> Self {
        Self {
            what,
            failing: false,
        }
    }

    fn note(&mut self, result: &anyhow::Result<()>) {
        match result {
            Err(problem) if !self.failing => warn!("cannot refresh {}: {problem:#}", self.what),
            Ok(()) if self.failing => info!("refreshing {} works again", self.what),
            _ => {}
        }
        self.failing = result.is_err();
    }
}

async fn watch_daily(state: &AppState, alpaca: &Alpaca, mut health: Health) {
    loop {
        sleep(if health.failing {
            CLOSED_PAUSE
        } else {
            DAILY_PAUSE
        })
        .await;
        health.note(&refresh_daily(state, alpaca).await);
    }
}

async fn watch_account(state: &AppState, alpaca: &Alpaca, mut health: Health) {
    loop {
        sleep(pause(state, &health, ACCOUNT_PAUSE)).await;
        try_account(state, alpaca, &mut health).await;
    }
}

async fn try_account(state: &AppState, alpaca: &Alpaca, health: &mut Health) {
    let result = refresh_account(state, alpaca).await;
    if let Err(problem) = &result {
        if let Some(account) = state.live.account_failed(problem.to_string(), Utc::now()) {
            let _ = state.broadcast_tx.send(WsEvent::Account(Box::new(account)));
        }
    }
    health.note(&result);
}

async fn watch_prices(state: &AppState, alpaca: &Alpaca) {
    let mut health = Health::new("live prices");
    loop {
        health.note(&refresh_prices(state, alpaca).await);
        sleep(pause(state, &health, PRICES_PAUSE)).await;
    }
}

fn pause(state: &AppState, health: &Health, open: Duration) -> Duration {
    if health.failing {
        RETRY_PAUSE
    } else if state.live.market_open() {
        open
    } else {
        CLOSED_PAUSE
    }
}

pub(crate) async fn refresh_account(state: &AppState, alpaca: &Alpaca) -> anyhow::Result<()> {
    let (clock, account, positions, orders) = tokio::try_join!(
        alpaca.clock(),
        alpaca.account(),
        alpaca.positions(),
        alpaca.orders()
    )?;
    let view = account_view(clock, account, positions, orders, &state.live.read().closes);
    if let Some(changed) = state.live.keep_account(view) {
        let _ = state.broadcast_tx.send(WsEvent::Account(Box::new(changed)));
    }
    Ok(())
}

async fn refresh_prices(state: &AppState, alpaca: &Alpaca) -> anyhow::Result<()> {
    let symbols: Vec<String> = {
        let known = state.live.read();
        let held = known.account.positions.iter().map(|p| &p.symbol);
        let all: BTreeSet<&String> = known.symbols.iter().chain(held).collect();
        // One symbol that Alpaca does not understand would cost the answer for all of them.
        all.into_iter()
            .filter(|symbol| symbol.chars().all(|c| c.is_ascii_uppercase() || c == '.'))
            .cloned()
            .collect()
    };
    let mut prices: Vec<LivePrice> = if symbols.is_empty() {
        Vec::new()
    } else {
        let snapshots = alpaca.snapshots(&symbols).await?;
        let open = state.live.market_open();
        snapshots
            .into_iter()
            .filter_map(|(symbol, snapshot)| live_price(symbol, snapshot, open))
            .collect()
    };
    prices.sort_by(|a, b| a.symbol.cmp(&b.symbol));
    let changed = state
        .live
        .keep_prices(prices, Utc::now().timestamp_millis());
    if !changed.is_empty() {
        let _ = state.broadcast_tx.send(WsEvent::Prices(changed));
    }
    Ok(())
}

async fn refresh_daily(state: &AppState, alpaca: &Alpaca) -> anyhow::Result<()> {
    let db_path = state.db_path.clone();
    let stored = tokio::task::spawn_blocking(move || {
        quant_data::MarketDataStore::open_read_only(&db_path)?.latest_bars()
    })
    .await??;
    let newest = stored.iter().map(|quote| quote.bar.date).max();
    let ledger = state.oms_db_path.clone();
    let program = tokio::task::spawn_blocking(move || match ledger {
        Some(path) => program(&path, newest).map_err(|error| {
            warn!("cannot read the books of the stock program: {error:#}");
        }),
        None => Ok(None),
    })
    .await?;
    {
        let mut known = state.live.write();
        known.symbols = stored.into_iter().map(|quote| quote.bar.symbol).collect();
        known.program_unreadable = program.is_err();
        // What was known stays. Unreadable books must not look like a program without a halt.
        if let Ok(program) = program {
            known.program = program;
        }
    }

    let (clock, history) = tokio::try_join!(alpaca.clock(), alpaca.history())?;
    state.live.write().closes = closes(&history);

    let missing = match newest {
        Some(newest) => {
            let days = alpaca
                .trading_days(newest, clock.timestamp.date_naive())
                .await?;
            Some(missing_days(&days, newest, clock.timestamp))
        }
        None => None,
    };
    let mut known = state.live.write();
    known.missing_days = missing;
    known.days_checked_at = Some(Utc::now().timestamp_millis());
    Ok(())
}

/// None when no program has started with these books.
fn program(ledger: &str, newest: Option<NaiveDate>) -> anyhow::Result<Option<Program>> {
    let store = SqliteStateStore::open_read_only(ledger)?;
    let day = |key: &str| -> anyhow::Result<Option<NaiveDate>> {
        Ok(store
            .load_metadata(key)?
            .map(|day| day.parse())
            .transpose()?)
    };
    let Some(since) = day(PROGRAM_SINCE)? else {
        return Ok(None);
    };
    let last = day("last_rebalance_at")?;
    let halt = store.load_metadata("risk_halted")?;
    Ok(Some(Program {
        behind: newest.is_some_and(|newest| newest >= since && last.is_none_or(|l| l < newest)),
        halted: halt.is_some_and(|halt| halt != "none"),
    }))
}

// ── Understanding the answers ─────────────────────────────────────────────────

fn account_view(
    clock: Clock,
    account: Account,
    positions: Vec<Position>,
    orders: Vec<Order>,
    closes: &[(NaiveDate, f64)],
) -> AccountView {
    let mut positions: Vec<PositionView> = positions
        .into_iter()
        .map(|position| PositionView {
            weight: ratio(position.market_value, account.equity),
            closing: orders.iter().any(|order| order.closes(&position)),
            symbol: position.symbol,
            quantity: position.qty,
            avg_cost: position.avg_entry_price,
            market_price: position.current_price,
            market_value: position.market_value,
            unrealized_pnl: position.unrealized_pl,
            day_pnl: position.unrealized_intraday_pl,
        })
        .collect();
    positions.sort_by(|a, b| b.market_value.abs().total_cmp(&a.market_value.abs()));

    let day_change = account.equity - account.last_equity;
    let summary = SummaryView {
        value: account.equity,
        cash: account.cash,
        buying_power: account.buying_power,
        day_change,
        day_change_ratio: ratio(day_change, account.last_equity),
        unrealized_pnl: positions.iter().map(|p| p.unrealized_pnl).sum(),
        gross_exposure: positions.iter().map(|p| p.market_value.abs()).sum(),
        net_exposure: positions.iter().map(|p| p.market_value).sum(),
        n_long: positions.iter().filter(|p| p.quantity > 0.0).count(),
        n_short: positions.iter().filter(|p| p.quantity < 0.0).count(),
        blocked: account.status != "ACTIVE" || account.trading_blocked || account.account_blocked,
        stopped: account.trade_suspended_by_user,
        past: past(closes, account.equity),
    };
    AccountView {
        connected: true,
        updated_at: Some(Utc::now().timestamp_millis()),
        problem: None,
        market: Some(MarketView {
            open: clock.is_open,
            next_open: clock.next_open.timestamp_millis(),
            next_close: clock.next_close.timestamp_millis(),
        }),
        summary: Some(summary),
        positions,
        orders: orders.into_iter().map(order_view).collect(),
    }
}

fn order_view(order: Order) -> OrderView {
    OrderView {
        open: order.is_open(),
        id: order.id,
        symbol: order.symbol,
        side: order.side,
        r#type: order.kind,
        quantity: order.qty.unwrap_or(order.filled_qty),
        filled_quantity: order.filled_qty,
        limit_price: order.limit_price,
        fill_price: order.filled_avg_price,
        status: order.status,
        created_at: order.created_at.timestamp_millis(),
        filled_at: order.filled_at.map(|at| at.timestamp_millis()),
    }
}

fn ratio(part: f64, whole: f64) -> f64 {
    if whole > 0.0 {
        part / whole
    } else {
        0.0
    }
}

/// The account's value at the end of each day. Days before it had any are left out.
fn closes(history: &History) -> Vec<(NaiveDate, f64)> {
    let days = history.timestamp.iter().zip(&history.equity);
    days.filter_map(|(&seconds, &equity)| {
        // An evening in New York can be the next day in UTC, but never five hours earlier.
        let evening = DateTime::from_timestamp(seconds, 0)? - chrono::Duration::hours(5);
        Some((evening.date_naive(), equity.filter(|value| *value > 0.0)?))
    })
    .collect()
}

fn past(closes: &[(NaiveDate, f64)], value: f64) -> Option<PastView> {
    if closes.is_empty() {
        return None;
    }
    let (mut highest, mut highest_on, mut max_drawdown) = (0.0_f64, None, 0.0_f64);
    let now = (None, value);
    for (day, value) in closes.iter().map(|&(day, v)| (Some(day), v)).chain([now]) {
        if value > highest {
            (highest, highest_on) = (value, day);
        }
        max_drawdown = max_drawdown.max(1.0 - value / highest);
    }
    Some(PastView {
        highest,
        highest_on,
        drawdown: 1.0 - value / highest,
        max_drawdown,
        volatility: volatility(closes),
    })
}

fn volatility(closes: &[(NaiveDate, f64)]) -> Option<f64> {
    let recent = &closes[closes.len().checked_sub(VOLATILITY_DAYS + 1)?..];
    let returns: Vec<f64> = recent.windows(2).map(|w| w[1].1 / w[0].1 - 1.0).collect();
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    let squares: f64 = returns.iter().map(|r| (r - mean).powi(2)).sum();
    let variance = squares / (returns.len() - 1) as f64;
    Some((variance * TRADING_DAYS_A_YEAR).sqrt())
}

fn live_price(symbol: String, snapshot: Snapshot, market_open: bool) -> Option<LivePrice> {
    let trade = snapshot.latest_trade?;
    // IEX trades from 8:00 to 17:00 in New York, which is within one day in UTC too.
    let date = trade.time.date_naive();
    // The few trades before the market opens say little, and there is no bar for them yet.
    let today = snapshot
        .daily_bar
        .filter(|bar| bar.start.date_naive() == date)?;
    let offers = snapshot
        .latest_quote
        .filter(|quote| market_open && quote.bid > 0.0 && quote.ask >= quote.bid);
    let previous = snapshot.prev_daily_bar;
    Some(LivePrice {
        symbol,
        date,
        price: trade.price,
        time: trade.time.timestamp_millis(),
        open: today.open,
        high: today.high.max(trade.price),
        low: today.low.min(trade.price),
        bid: offers.as_ref().map(|quote| quote.bid),
        ask: offers.as_ref().map(|quote| quote.ask),
        previous_date: previous.as_ref().map(|bar| bar.start.date_naive()),
        previous_close: previous.as_ref().map(|bar| bar.close),
    })
}

/// How many trading days after the newest stored one have to be in the store by now.
fn missing_days(days: &[TradingDay], newest: NaiveDate, now: DateTime<FixedOffset>) -> usize {
    let due = |date: NaiveDate| date.and_time(PRICES_DUE) <= now.naive_local();
    days.iter()
        .filter(|day| day.date > newest && due(day.date))
        .count()
}

// ── Monitoring ────────────────────────────────────────────────────────────────

/// Serves the figures that the cluster's monitoring watches. They need no key, so they name no
/// amounts and no stocks. The port is not part of the service, only the cluster can reach it.
pub async fn serve_metrics(state: Arc<AppState>, port: u16) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await?;
    info!("metrics on port {port}");
    let app = Router::new()
        .route("/metrics", get(metrics))
        .with_state(state);
    axum::serve(listener, app).await?;
    Ok(())
}

pub async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let format = "text/plain; version=0.0.4; charset=utf-8";
    let mut text = render(&state.live.read(), &state.crypto.view());
    text += &state.dydx.metrics();
    text += &state.balances.metrics();
    text += &state.forecasts.metrics();
    ([(header::CONTENT_TYPE, format)], text)
}

fn flag(value: bool) -> f64 {
    f64::from(u8::from(value))
}

fn render(known: &Known, crypto: &CryptoView) -> String {
    let mut text = String::new();
    let mut gauge = |name: &str, help: &str, values: &[(&str, Option<f64>)]| {
        let _ = writeln!(text, "# HELP {name} {help}\n# TYPE {name} gauge");
        for (labels, value) in values {
            if let Some(value) = value {
                let _ = writeln!(text, "{name}{labels} {value}");
            }
        }
    };
    let seconds = |millis: Option<i64>| Some(millis.unwrap_or(0) as f64 / 1000.0);

    if known.account.connected {
        gauge(
            "quant_alpaca_last_success_timestamp_seconds",
            "When Alpaca last answered. 0 means never since the start.",
            &[
                ("{what=\"account\"}", seconds(known.account.updated_at)),
                ("{what=\"prices\"}", seconds(known.prices.updated_at)),
                ("{what=\"days\"}", seconds(known.days_checked_at)),
            ],
        );
    }
    gauge(
        "quant_prices_missing_days",
        "Finished trading days that the price store lacks.",
        &[("", known.missing_days.map(|days| days as f64))],
    );
    let program = known.program;
    gauge(
        "quant_stock_program_behind",
        "Whether there are prices of a day that the stock program has not decided with.",
        &[("", program.map(|program| flag(program.behind)))],
    );
    gauge(
        "quant_stock_program_halted",
        "Whether the stock program reached a loss limit and places no orders.",
        &[("", program.map(|program| flag(program.halted)))],
    );
    gauge(
        "quant_stock_program_unreadable",
        "Whether the books of the stock program cannot be read, so the figures above can be old.",
        &[("", Some(flag(known.program_unreadable)))],
    );
    let market = known.account.market.as_ref();
    gauge(
        "quant_market_open",
        "Whether the US stock market is open.",
        &[("", market.map(|market| flag(market.open)))],
    );
    let summary = known.account.summary.as_ref();
    gauge(
        "quant_account_day_change_ratio",
        "Change of the paper account since the previous close, as a fraction.",
        &[("", summary.map(|s| s.day_change_ratio))],
    );
    gauge(
        "quant_account_drawdown_ratio",
        "How far the paper account is below its highest value, as a fraction.",
        &[("", summary.and_then(|s| Some(s.past.as_ref()?.drawdown)))],
    );
    gauge(
        "quant_account_exposure_ratio",
        "Value of all positions as a fraction of the account.",
        &[("", summary.map(|s| ratio(s.gross_exposure, s.value)))],
    );
    gauge(
        "quant_account_positions",
        "Open positions.",
        &[("", summary.map(|s| (s.n_long + s.n_short) as f64))],
    );
    gauge(
        "quant_account_blocked",
        "Whether Alpaca refuses orders for the account.",
        &[("", summary.map(|s| flag(s.blocked || s.stopped)))],
    );

    if crypto.active {
        gauge(
            "quant_crypto_last_success_timestamp_seconds",
            "When the crypto account was last valued at GMX's prices. 0 means never since the start.",
            &[("", seconds(crypto.updated_at))],
        );
        let both_ways = |name: &str, value: fn(&CoinView) -> [f64; 2]| {
            let one = |coin: &CoinView| {
                let label = |way: &str| format!("{{symbol=\"{}\",way=\"{way}\"}}", coin.symbol);
                let [long, short] = value(coin);
                [(label("long"), long), (label("short"), short)]
            };
            (
                name.to_owned(),
                crypto.coins.iter().flat_map(one).collect::<Vec<_>>(),
            )
        };
        for ((name, values), help) in [
            (
                both_ways("quant_crypto_holding_cost_yearly_ratio", |c| [c.cost_long, c.cost_short]),
                "What holding a position on GMX costs in a year, as a fraction. Negative: it earns.",
            ),
            (
                both_ways("quant_crypto_room_dollars", |c| [c.room_long, c.room_short]),
                "Dollars that can still be opened on GMX.",
            ),
        ] {
            let values: Vec<_> = (values.iter()).map(|(label, v)| (label.as_str(), Some(*v))).collect();
            gauge(&name, help, &values);
        }
        let account = crypto.account.as_ref();
        gauge(
            "quant_crypto_drawdown_ratio",
            "How far the crypto account is below its highest value, as a fraction.",
            &[("", account.map(|account| account.drawdown))],
        );
        gauge(
            "quant_crypto_positions",
            "Open crypto positions.",
            &[("", account.map(|_| crypto.positions.len() as f64))],
        );
        let nearest = crypto
            .positions
            .iter()
            .filter_map(|p| Some((p.liquidation_price? / p.price - 1.0).abs()))
            .reduce(f64::min);
        gauge(
            "quant_crypto_forced_close_distance_ratio",
            "The smallest price move that makes GMX close a position, as a fraction.",
            &[("", nearest)],
        );
        let forced = crypto
            .trades
            .iter()
            .filter(|t| t.closed_by == ClosedBy::Gmx);
        gauge(
            "quant_crypto_last_forced_close_timestamp_seconds",
            "When GMX's rules last closed a position. 0 means never.",
            &[("", seconds(forced.map(|t| t.closed_at).max()))],
        );
    }
    if !crypto.strategies.is_empty() {
        let labels: Vec<String> = (crypto.strategies.iter())
            .map(|strategy| format!("{{strategy=\"{}\"}}", strategy.key))
            .collect();
        let mut each = |name: &str, help: &str, value: fn(&StrategyView) -> Option<f64>| {
            let values: Vec<(&str, Option<f64>)> = (labels.iter().zip(&crypto.strategies))
                .map(|(label, strategy)| (label.as_str(), value(strategy)))
                .collect();
            gauge(name, help, &values);
        };
        each(
            "quant_crypto_strategy_stopped",
            "Whether a crypto strategy stays in cash until a person resumes it.",
            |s| Some(flag(s.stopped.is_some())),
        );
        each(
            "quant_crypto_strategy_drawdown_ratio",
            "How far a crypto strategy is below its highest value, as a fraction.",
            |s| s.account.as_ref().map(|account| account.drawdown),
        );
        each(
            "quant_crypto_strategy_decided_timestamp_seconds",
            "The end of the last day or hour that a crypto strategy has decided with. 0 means none.",
            |s| Some(s.decided.map_or(0.0, |until| until.end() as f64 / 1000.0)),
        );
        let moments = crypto.strategies.iter().find_map(|s| s.moments.as_ref());
        gauge(
            "quant_crypto_moments_waiting",
            "Moments that wait for a person to take or to skip them.",
            &[("", moments.map(|moments| moments.waiting.len() as f64))],
        );
        let lost = |s: &&StrategyView| s.stopped.is_some_and(|stop| stop.by == StopReason::Loss);
        gauge(
            "quant_crypto_strategies_stopped_by_loss",
            "Crypto strategies that stopped because they lost too much.",
            &[(
                "",
                Some(crypto.strategies.iter().filter(lost).count() as f64),
            )],
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn date(text: &str) -> NaiveDate {
        text.parse().unwrap()
    }

    #[test]
    fn the_stock_program_is_behind_only_on_days_that_it_was_there_for() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("ledger.db");
        let ledger = path.to_str().unwrap();
        assert!(program(ledger, None).is_err());
        let store = SqliteStateStore::new(ledger).unwrap();
        let newest = |day| program(ledger, Some(date(day))).unwrap();
        assert_eq!(newest("2026-12-28"), None);

        store.save_metadata(PROGRAM_SINCE, "2026-12-27").unwrap();
        let state = |behind, halted| Some(Program { behind, halted });
        assert_eq!(program(ledger, None).unwrap(), state(false, false));
        assert_eq!(newest("2026-12-24"), state(false, false));
        assert_eq!(newest("2026-12-28"), state(true, false));
        store
            .save_metadata("last_rebalance_at", "2026-12-28")
            .unwrap();
        store.save_metadata("risk_halted", "none").unwrap();
        assert_eq!(newest("2026-12-28"), state(false, false));
        assert_eq!(newest("2026-12-29"), state(true, false));
        store.save_metadata("risk_halted", "drawdown").unwrap();
        assert_eq!(newest("2026-12-29"), state(true, true));
    }

    fn snapshot(change: impl FnOnce(&mut Value)) -> Option<LivePrice> {
        let mut answer = json!({
            "latestTrade": {"p": 142.5, "t": "2026-12-28T15:04:05.123456789Z"},
            "latestQuote": {"bp": 142.45, "ap": 142.55, "t": "2026-12-28T15:04:06Z"},
            "dailyBar": {"t": "2026-12-28T05:00:00Z", "o": 141.0, "h": 142.4, "l": 140.2, "c": 142.4},
            "prevDailyBar": {"t": "2026-12-24T05:00:00Z", "o": 140.0, "h": 143.6, "l": 139.9, "c": 141.85},
        });
        change(&mut answer);
        live_price("NVDA".into(), serde_json::from_value(answer).unwrap(), true)
    }

    #[test]
    fn a_live_price_belongs_to_a_session_that_has_started() {
        let price = snapshot(|_| {}).unwrap();
        assert_eq!(price.date, date("2026-12-28"));
        assert_eq!((price.price, price.open), (142.5, 141.0));
        // The last trade can be newer than the bar.
        assert_eq!((price.high, price.low), (142.5, 140.2));
        assert_eq!((price.bid, price.ask), (Some(142.45), Some(142.55)));
        assert_eq!(price.previous_date, Some(date("2026-12-24")));
        assert_eq!(price.previous_close, Some(141.85));

        // Before the market opens, the newest bar is that of the day before.
        let early = snapshot(|s| {
            s["latestTrade"]["t"] = json!("2026-12-28T13:10:00Z");
            s["dailyBar"] = s["prevDailyBar"].clone();
        });
        assert_eq!(early, None);
        assert_eq!(snapshot(|s| s["latestTrade"] = Value::Null), None);
    }

    #[test]
    fn a_side_without_offers_hides_the_quote() {
        let price = snapshot(|s| s["latestQuote"]["ap"] = json!(0)).unwrap();
        assert_eq!((price.bid, price.ask), (None, None));
        let price = snapshot(|s| s["latestQuote"] = Value::Null).unwrap();
        assert_eq!((price.bid, price.ask), (None, None));
    }

    #[test]
    fn a_day_is_missing_only_after_its_import_is_due() {
        let days: Vec<TradingDay> = serde_json::from_value(json!([
            {"date": "2026-12-24", "close": "13:00"},
            {"date": "2026-12-28", "close": "16:00"},
            {"date": "2026-12-29", "close": "16:00"},
        ]))
        .unwrap();
        let missing = |newest, now| missing_days(&days, date(newest), now_in_new_york(now));
        // Christmas and the weekend are no trading days.
        assert_eq!(missing("2026-12-24", "2026-12-27T23:00:00-05:00"), 0);
        assert_eq!(missing("2026-12-24", "2026-12-28T17:59:59-05:00"), 0);
        assert_eq!(missing("2026-12-24", "2026-12-28T18:00:00-05:00"), 1);
        assert_eq!(missing("2026-12-28", "2026-12-28T18:00:00-05:00"), 0);
        assert_eq!(missing("2026-12-24", "2026-12-29T20:00:00-05:00"), 2);
    }

    fn now_in_new_york(text: &str) -> DateTime<FixedOffset> {
        DateTime::parse_from_rfc3339(text).unwrap()
    }

    #[test]
    fn the_past_starts_when_the_account_had_money_and_uses_new_york_days() {
        let history = History {
            // 20:00 in New York is midnight in UTC. The last one is at 17:00.
            timestamp: vec![1_774_569_600, 1_774_656_000, 1_798_149_600],
            equity: vec![Some(0.0), Some(100_000.0), Some(109_951.6)],
        };
        assert_eq!(
            closes(&history),
            [
                (date("2026-03-27"), 100_000.0),
                (date("2026-12-24"), 109_951.6)
            ]
        );
    }

    #[test]
    fn the_past_knows_the_highest_value_and_the_falls_from_it() {
        let day = |n: u32| NaiveDate::from_ymd_opt(2026, 6, n).unwrap();
        let closes = [
            (day(1), 100.0),
            (day(2), 80.0),
            (day(3), 125.0),
            (day(4), 120.0),
        ];
        let now = past(&closes, 110.0).unwrap();
        assert_eq!((now.highest, now.highest_on), (125.0, Some(day(3))));
        assert!((now.drawdown - 0.12).abs() < 1e-12);
        assert!((now.max_drawdown - 0.2).abs() < 1e-12);
        assert_eq!(now.volatility, None);

        let best = past(&closes, 130.0).unwrap();
        assert_eq!((best.highest, best.highest_on), (130.0, None));
        assert_eq!(best.drawdown, 0.0);
        assert_eq!(past(&[], 130.0), None);
    }

    #[test]
    fn volatility_needs_thirty_returns() {
        let days = |n: usize| -> Vec<(NaiveDate, f64)> {
            // Up 1% and down 1% in turns.
            let mut value = 100.0;
            (0..n)
                .map(|i| {
                    value *= if i % 2 == 0 { 1.01 } else { 0.99 };
                    (date("2026-01-01") + chrono::Duration::days(i as i64), value)
                })
                .collect()
        };
        assert_eq!(volatility(&days(30)), None);
        let expected = 0.01 * (30.0_f64 / 29.0).sqrt() * 252.0_f64.sqrt();
        assert!((volatility(&days(31)).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn an_outage_is_told_after_a_while_and_keeps_the_last_values() {
        let live = Live::default();
        let now = Utc::now();
        let answered = AccountView {
            connected: true,
            updated_at: Some(now.timestamp_millis()),
            ..AccountView::default()
        };
        assert!(live.keep_account(answered.clone()).is_some());
        // The same answer again is no news, but its time counts.
        let later = AccountView {
            updated_at: Some(now.timestamp_millis() + 5000),
            ..answered
        };
        assert!(live.keep_account(later.clone()).is_none());
        assert_eq!(live.account(), later);

        let failed =
            |after| live.account_failed("down".into(), now + chrono::Duration::seconds(after));
        assert_eq!(failed(94), None);
        let told = failed(96).unwrap();
        assert_eq!(told.problem.as_deref(), Some("down"));
        assert_eq!(told.updated_at, later.updated_at);
        assert_eq!(failed(100), None, "told once");
        assert_eq!(live.keep_account(later).unwrap().problem, None);
    }

    #[test]
    fn only_changed_prices_are_news() {
        let live = Live::default();
        let first = snapshot(|_| {}).unwrap();
        let second = LivePrice {
            symbol: "AMD".into(),
            ..first.clone()
        };
        let news = live.keep_prices(vec![first.clone(), second.clone()], 1);
        assert_eq!(news.len(), 2);
        let moved = LivePrice {
            price: 143.0,
            ..second
        };
        let news = live.keep_prices(vec![first.clone(), moved.clone()], 2);
        assert_eq!(news, std::slice::from_ref(&moved));
        assert_eq!(live.prices().prices, [first, moved]);
        assert_eq!(live.prices().updated_at, Some(2));
    }
}
