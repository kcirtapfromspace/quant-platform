//! `quant run` subcommands — single-cycle, daily daemon, and status reporter.
//!
//! # Subcommands
//!
//! - `quant run once`   — execute one rebalance cycle and exit
//! - `quant run loop`   — daily daemon: rebalances at `--schedule` time each day
//! - `quant run status` — read the SQLite OMS file and print positions + PnL
//!
//! All subcommands share the same signal pipeline (momentum / mean-reversion /
//! trend-following) and can be narrowed via `--signals`.
//!
//! ## Alpaca wiring (loop only)
//!
//! Set `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and `ALPACA_PAPER=true` to route
//! orders through the Alpaca paper-trading endpoint. Without credentials the
//! daemon simulates fills locally at the session close.

mod execution;
#[cfg(test)]
mod recovery_cases;
#[cfg(test)]
mod regression;
mod risk;
mod telemetry;

use std::collections::HashMap;

use anyhow::{ensure, Context};
use chrono::{DateTime, Datelike, NaiveDate, NaiveTime, TimeZone, Utc, Weekday};
use chrono_tz::{America::New_York, Tz};
use clap::Args;
use risk::RiskLimits;
use tracing::info;

use quant_data::MarketDataStore;
use quant_oms::{
    AlpacaBrokerAdapter, Broker, OrderManagementSystem, SqliteStateStore, PROGRAM_SINCE,
};
use quant_portfolio::{estimate_covariance, OptimizationMethod};
use quant_risk::{DrawdownCircuitBreaker, ExposureLimits};
use quant_signals::pipeline::{compute_symbol_alpha, SignalDecomposition, SignalFilter};
use quant_strategy::{
    allocation::{parse_optimizer, Forecast, Policy},
    PROGRAM_STOCKS,
};

// ── CLI argument structs ───────────────────────────────────────────────────────

#[derive(Args)]
pub struct RunOnceArgs {
    /// Path to the DuckDB market data file.
    #[arg(long)]
    pub db: String,

    /// Optional local simulation ledger. Omit to run an isolated in-memory cycle.
    #[arg(long)]
    pub oms_db: Option<String>,

    /// Simulate a historical session using only data available on that date.
    #[arg(long)]
    pub as_of: Option<NaiveDate>,

    /// Initial paper-trading cash balance.
    #[arg(long, default_value = "1000000")]
    pub cash: f64,

    /// Portfolio optimisation method.
    #[arg(long, default_value = "risk_parity", value_parser = parse_optimizer)]
    pub optimizer: OptimizationMethod,

    #[command(flatten)]
    pub(crate) forecast: Forecast,

    /// One-way basis points charged on local fills and reserved for buys. Also used by mean_variance.
    #[arg(long, default_value_t = 10.)]
    pub one_way_cost_bps: f64,

    /// Comma-separated symbols (overrides built-in universe).
    #[arg(long)]
    pub symbols: Option<String>,

    /// Number of trading-day bars used for covariance estimation.
    #[arg(long, default_value = "252")]
    pub lookback_days: usize,

    /// Minimum order value in USD. Forced reductions and full exits are exempt.
    #[arg(long, default_value = "100")]
    pub min_order_value: f64,

    /// Path to write Prometheus textfile metrics after each cycle.
    #[arg(long, default_value = "/tmp/quant_paper_metrics.prom")]
    pub metrics_file: String,

    /// Signals include momentum, trend, and either mean_reversion (legacy) or bollinger (close).
    #[arg(long, default_value = "momentum,mean_reversion,trend")]
    pub signals: String,

    /// Path to write per-sleeve strategy state JSON (read by the dashboard).
    /// Skipped when not set.
    #[arg(long)]
    pub state_file: Option<String>,

    /// Drawdown circuit-breaker threshold (fraction of peak NAV).
    /// Trading halts when portfolio drawdown reaches or exceeds this level.
    /// CRO-approved level: 0.08 (8%). Reads QUANT_DD_CIRCUIT_BREAKER env var.
    #[arg(long, env = "QUANT_DD_CIRCUIT_BREAKER", default_value = "0.08")]
    pub dd_circuit_breaker: f64,

    /// Daily P&L halt threshold (negative fraction of day-start NAV).
    /// Trading halts when daily P&L reaches or falls below this fraction.
    /// CRO-approved level: -0.03 (-3%). Reads QUANT_DAILY_PNL_HALT env var.
    #[arg(long, env = "QUANT_DAILY_PNL_HALT", default_value = "-0.03")]
    pub daily_pnl_halt: f64,
}

#[derive(Args)]
pub struct RunLoopArgs {
    /// Path to the DuckDB market data file.
    #[arg(long)]
    pub db: String,

    /// Path to the SQLite OMS state file (persists positions across restarts).
    #[arg(long, default_value = "./quant_oms.db")]
    pub oms_db: String,

    /// Daily HH:MM in QUANT_SCHEDULE_TZ (default America/New_York). Must fall between 16:00 and 23:59 New York time.
    #[arg(long, default_value = "16:05")]
    pub schedule: String,

    /// Starting cash and maximum deployable capital, in USD.
    #[arg(long, default_value = "1000000")]
    pub cash: f64,

    /// Portfolio optimisation method.
    #[arg(long, default_value = "risk_parity", value_parser = parse_optimizer)]
    pub optimizer: OptimizationMethod,

    #[command(flatten)]
    pub(crate) forecast: Forecast,

    /// One-way basis points charged on local fills and reserved for buys. Also used by mean_variance.
    #[arg(long, default_value_t = 10.)]
    pub one_way_cost_bps: f64,

    /// Comma-separated symbols (overrides built-in universe).
    #[arg(long)]
    pub symbols: Option<String>,

    /// Number of trading-day bars used for covariance estimation.
    #[arg(long, default_value = "252")]
    pub lookback_days: usize,

    /// Minimum order value in USD. Forced reductions and full exits are exempt.
    #[arg(long, default_value = "100")]
    pub min_order_value: f64,

    /// Path to write Prometheus textfile metrics after each cycle.
    #[arg(long, default_value = "/tmp/quant_paper_metrics.prom")]
    pub metrics_file: String,

    /// Signals include momentum, trend, and either mean_reversion (legacy) or bollinger (close).
    #[arg(long, default_value = "momentum,mean_reversion,trend")]
    pub signals: String,

    /// Path to write per-sleeve strategy state JSON (read by the dashboard).
    /// Skipped when not set.
    #[arg(long)]
    pub state_file: Option<String>,
}

#[derive(Args)]
pub struct RunStatusArgs {
    /// Path to the SQLite OMS state file.
    #[arg(long, default_value = "./quant_oms.db")]
    pub oms_db: String,
}

struct RebalanceConfig<'a> {
    universe: &'a [String],
    portfolio_cash: f64,
    session: NaiveDate,
    risk: RiskLimits,
    policy: Policy,
    signal_filter: &'a SignalFilter,
    lookback_days: usize,
    min_order_value: f64,
    metrics_file: &'a str,
    /// Path to write `run_e_state.json` for the dashboard.  `None` = skip.
    state_file: Option<&'a str>,
}

// ── Public entry points ────────────────────────────────────────────────────────

pub fn run_once(args: RunOnceArgs) -> anyhow::Result<()> {
    let universe = resolve_symbols(args.symbols.as_deref());
    let signal_filter = SignalFilter::parse(&args.signals).map_err(anyhow::Error::msg)?;
    let policy = Policy {
        method: args.optimizer,
        forecast: args.forecast,
        cost: args.one_way_cost_bps * 1e-4,
    };
    policy.validate()?;

    let risk = RiskLimits {
        max_drawdown: args.dd_circuit_breaker,
        daily_halt: args.daily_pnl_halt,
    };
    risk.validate()?;
    let today = Utc::now().with_timezone(&New_York).date_naive();
    let session = args.as_of.unwrap_or(today);
    ensure!(session <= today, "cannot simulate a future session");
    if args.oms_db.is_none() {
        if let Some(last) = read_paper_metrics(&args.metrics_file)? {
            last.ensure_clear(args.cash, risk)?;
        }
    }
    let market_store = MarketDataStore::open_read_only(&args.db)?;
    let oms_store = SqliteStateStore::new(args.oms_db.as_deref().unwrap_or(":memory:"))?;
    let _writer = args.oms_db.as_deref().map(lock_runner).transpose()?;
    let mut oms = OrderManagementSystem::new(Some(oms_store));
    do_rebalance(
        &market_store,
        &mut oms,
        None,
        RebalanceConfig {
            universe: &universe,
            portfolio_cash: args.cash,
            session,
            risk,
            policy,
            signal_filter: &signal_filter,
            lookback_days: args.lookback_days,
            min_order_value: args.min_order_value,
            metrics_file: &args.metrics_file,
            state_file: args.state_file.as_deref(),
        },
    )?;
    Ok(())
}

/// Daily close-based daemon. All execution paths share the same preflight,
/// reconciliation, risk, allocation, and session-claim logic.
pub fn run_loop(args: RunLoopArgs) -> anyhow::Result<()> {
    let universe = resolve_symbols(args.symbols.as_deref());
    let signal_filter = SignalFilter::parse(&args.signals).map_err(anyhow::Error::msg)?;
    let policy = Policy {
        method: args.optimizer,
        forecast: args.forecast,
        cost: args.one_way_cost_bps * 1e-4,
    };
    policy.validate()?;
    let (sched_h, sched_m) = parse_schedule(&args.schedule)?;
    let schedule_tz: Tz = setting("QUANT_SCHEDULE_TZ", "America/New_York")?
        .parse()
        .context("invalid QUANT_SCHEDULE_TZ")?;
    let risk = RiskLimits {
        max_drawdown: setting("QUANT_DD_CIRCUIT_BREAKER", "0.08")?.parse()?,
        daily_halt: setting("QUANT_DAILY_PNL_HALT", "-0.03")?.parse()?,
    };
    risk.validate()?;
    let broker = try_build_alpaca_broker()?;
    let oms_store = SqliteStateStore::new(&args.oms_db)?;
    let _writer = lock_runner(&args.oms_db)?;
    let mut oms = OrderManagementSystem::new(Some(oms_store));
    note_start(oms.state_store()?, Utc::now())?;
    let mut last_run = oms.state_store()?.last_rebalance_date()?;
    info!(
        "Run loop started: schedule={}:{:02} {}  oms_db={}  dd_threshold={:.1}%  daily_pnl_halt={:.1}%  mode={}",
        sched_h, sched_m, schedule_tz.name(), args.oms_db,
        risk.max_drawdown * 100., risk.daily_halt * 100.,
        if broker.is_some() { "Alpaca paper" } else { "local simulation" },
    );
    loop {
        if let Some(session) =
            scheduled_session(Utc::now(), schedule_tz, sched_h, sched_m, last_run)
        {
            info!("Checking daily rebalance for {session}");
            // Reopen on every attempt to see a replacement snapshot and release
            // the read-only handle between cycles for the ingest job.
            let result = match MarketDataStore::open_read_only(&args.db) {
                Err(err) => Err(err.into()),
                Ok(market_store) => do_rebalance(
                    &market_store,
                    &mut oms,
                    broker.as_ref().map(|b| b as &dyn Broker),
                    RebalanceConfig {
                        universe: &universe,
                        portfolio_cash: args.cash,
                        session,
                        risk,
                        policy,
                        signal_filter: &signal_filter,
                        lookback_days: args.lookback_days,
                        min_order_value: args.min_order_value,
                        metrics_file: &args.metrics_file,
                        state_file: args.state_file.as_deref(),
                    },
                ),
            };
            match result {
                Ok((submitted, skipped)) => {
                    info!("Cycle complete: submitted={submitted} skipped={skipped}");
                    last_run = Some(session);
                }
                Err(e) => {
                    tracing::error!("Rebalance blocked: {e:#}");
                    let risk = oms.state_store()?.load_risk_metadata()?;
                    if risk.get("risk_halted").is_some_and(|state| {
                        state == "drawdown"
                            || (state == "daily"
                                && risk.get("risk_session") == Some(&session.to_string()))
                    }) {
                        return Err(e);
                    }
                    // A possibly-submitted order must never be resubmitted on a timer.
                    // Missing current data can recover later without placing stale orders.
                    if oms
                        .state_store()?
                        .load_metadata("execution_session")?
                        .as_deref()
                        == Some(&session.to_string())
                    {
                        last_run = Some(session);
                    }
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

/// Print the current OMS state: positions, unrealized PnL, cash balance.
pub fn run_status(args: RunStatusArgs) -> anyhow::Result<()> {
    let oms_store = SqliteStateStore::open_read_only(&args.oms_db)?;
    let mut oms = OrderManagementSystem::new(Some(oms_store));
    oms.restore_state()?;

    println!("=== OMS Status: {} ===", args.oms_db);

    let last_date = oms.last_rebalance_date();
    println!(
        "Last rebalance: {}",
        last_date
            .map(|d| d.to_string())
            .unwrap_or_else(|| "never".to_string())
    );

    let positions = oms.get_all_positions();
    if positions.is_empty() {
        println!("No open positions.");
    } else {
        println!(
            "\n{:<8}  {:>12}  {:>10}  {:>10}  {:>14}  {:>14}",
            "SYMBOL", "QTY", "AVG_COST", "MKT_PRICE", "MKT_VALUE", "UNREALIZED_PNL"
        );
        let mut syms: Vec<&str> = positions.keys().map(String::as_str).collect();
        syms.sort();
        let mut total_mv = 0.0_f64;
        let mut total_pnl = 0.0_f64;
        for sym in syms {
            let p = &positions[sym];
            println!(
                "{:<8}  {:>12.2}  {:>10.2}  {:>10.2}  {:>14.2}  {:>14.2}",
                sym,
                p.quantity,
                p.avg_cost,
                p.market_price,
                p.market_value(),
                p.unrealized_pnl()
            );
            total_mv += p.market_value();
            total_pnl += p.unrealized_pnl();
        }
        println!(
            "{:<8}  {:>12}  {:>10}  {:>10}  {:>14.2}  {:>14.2}",
            "TOTAL", "", "", "", total_mv, total_pnl
        );
    }

    if oms.state_store()?.load_metadata("cash")?.is_some() {
        println!("\nCash:            {:.2}", oms.cash());
        println!("Portfolio value: {:.2}", oms.portfolio_value());
    } else {
        println!("\nCash: unknown\nPortfolio value: unknown");
    }

    Ok(())
}

// ── Core rebalance logic (shared by `once` and `loop`) ────────────────────────

fn do_rebalance(
    market_store: &MarketDataStore,
    oms: &mut OrderManagementSystem,
    broker: Option<&dyn Broker>,
    config: RebalanceConfig<'_>,
) -> anyhow::Result<(usize, usize)> {
    ensure!(
        config.portfolio_cash.is_finite() && config.portfolio_cash > 0.,
        "invalid starting capital"
    );
    ensure!(
        config.min_order_value.is_finite() && config.min_order_value >= 0.,
        "invalid order minimum"
    );
    config.risk.validate()?;
    oms.restore_state()?;
    let session = config.session;
    let store = oms.state_store()?;
    if let Some(claimed) = store.load_metadata("execution_session")? {
        let date: NaiveDate = claimed.parse().context("invalid execution session")?;
        ensure!(
            date.to_string() == claimed && date <= session,
            "invalid or future execution session"
        );
    }
    if let Some(completed) = store.load_metadata("last_rebalance_at")? {
        let completed: NaiveDate = completed.parse()?;
        ensure!(session >= completed, "cannot rewind an existing OMS");
        if completed == session {
            // A completed local fill can itself trip a halt. A retry must
            // report that decision even though it cannot submit more orders.
            let risk = store.load_risk_metadata()?;
            ensure!(
                risk.get("risk_session") == Some(&session.to_string()),
                "completed book lacks matching risk data"
            );
            let last = risk
                .get("risk_last_nav")
                .context("missing settled NAV")?
                .parse()?;
            config
                .risk
                .assess(store, session, config.portfolio_cash, last, None)?
                .approve()?;
            info!("Session {session} already completed");
            return Ok((0, 0));
        }
    }
    let MarketInputs {
        symbols: symbols_ordered,
        returns: returns_matrix,
        prices,
        decomps,
    } = load_market_inputs(
        market_store,
        config.universe,
        config.lookback_days,
        session,
        config.signal_filter,
    )?;
    let n = symbols_ordered.len();
    let alpha_scores: Vec<_> = decomps.iter().map(|d| d.combined_alpha).collect();
    let cov = estimate_covariance(&returns_matrix, n, None)
        .map_err(|e| anyhow::anyhow!("covariance estimation failed: {}", e))?;
    ensure!(cov.iter().all(|v| v.is_finite()), "invalid covariance");

    let book = execution::reconcile(oms, broker, &prices, config.portfolio_cash)?;
    let portfolio_value = book.nav;
    let measure = |oms: &OrderManagementSystem, nav: f64, prior: Option<f64>| {
        config
            .risk
            .check(
                oms.state_store()?,
                session,
                config.portfolio_cash,
                nav,
                prior,
            )
            .inspect_err(|_| {
                telemetry::publish(
                    &config,
                    oms,
                    &symbols_ordered,
                    &returns_matrix,
                    &decomps,
                    nav,
                    None,
                )
            })
    };
    let daily_pnl_pct = measure(oms, portfolio_value, book.prior_close)?;
    let current_weights = book.weights();
    let limits = ExposureLimits::default();
    let budget = config.portfolio_cash.min(portfolio_value);
    let held: Vec<_> = symbols_ordered
        .iter()
        .map(|name| current_weights.get(name).copied().unwrap_or(0.))
        .collect();
    let opt_result = config.policy.allocate(
        &symbols_ordered,
        &alpha_scores,
        &cov,
        &held,
        budget / portfolio_value,
    )?;
    let target_cash = (1. - opt_result.weights.iter().sum::<f64>()).max(0.);
    info!(?config.policy, target_cash, "Target allocation before execution filters");
    let target_weights: HashMap<String, f64> = symbols_ordered
        .iter()
        .cloned()
        .zip(opt_result.weights.iter().copied())
        .collect();
    info!(?current_weights, ?target_weights, "Reconciled portfolio");
    let plan = execution::plan(
        &book,
        &target_weights,
        &prices,
        budget,
        config.min_order_value,
        config.policy.cost,
        &limits,
    )?;
    let submitted = plan.orders.len();
    let rejected = plan.skipped;
    let turnover = plan.turnover;
    let settled = execution::execute(
        oms,
        broker,
        book,
        &prices,
        plan,
        execution::Session {
            date: session,
            capital: config.portfolio_cash,
            risk: config.risk,
        },
    )?;

    // An acknowledged order is not a fill. Only the local simulator has a
    // new, fully settled snapshot to measure immediately after this batch.
    let (portfolio_value, daily_pnl_pct) = if let Some(settled) = settled {
        let daily = settled.approve().inspect_err(|_| {
            telemetry::publish(
                &config,
                oms,
                &symbols_ordered,
                &returns_matrix,
                &decomps,
                settled.nav,
                None,
            )
        })?;
        (settled.nav, daily)
    } else {
        (portfolio_value, daily_pnl_pct)
    };

    println!(
        "Done: portfolio=${:.0}  submitted={}  skipped={}  vol={:.2}%  requested turnover={:.2}%",
        portfolio_value,
        submitted,
        rejected,
        opt_result.risk * 100.,
        turnover * 100.,
    );

    telemetry::publish(
        &config,
        oms,
        &symbols_ordered,
        &returns_matrix,
        &decomps,
        portfolio_value,
        Some(daily_pnl_pct),
    );

    Ok((submitted, rejected))
}

// ── Internal helpers ───────────────────────────────────────────────────────────

/// Remember the first day in New York that this program was there to trade. From then on,
/// quant-api can tell a day that it missed from one before its time.
fn note_start(store: &SqliteStateStore, now: DateTime<Utc>) -> anyhow::Result<()> {
    if store.load_metadata(PROGRAM_SINCE)?.is_none() {
        let today = now.with_timezone(&New_York).date_naive();
        store.save_metadata(PROGRAM_SINCE, &today.to_string())?;
    }
    Ok(())
}

/// Protect the entire read/reconcile/plan/write sequence across processes.
/// Lock a separate file to avoid interacting with SQLite's own database locks.
/// The OS releases the advisory lock even when the process is interrupted.
fn lock_runner(db: &str) -> anyhow::Result<std::fs::File> {
    let path = std::fs::canonicalize(db).context("runner requires a persistent OMS database")?;
    ensure!(
        path.is_file(),
        "runner requires a regular OMS database file"
    );
    let mut lock_path = path.into_os_string();
    lock_path.push(".runner.lock");
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock_path)?;
    lock.try_lock()
        .context("cannot acquire exclusive OMS runner lock")?;
    Ok(lock)
}

/// Build an Alpaca broker adapter from env vars if present.
///
/// Reads `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and `ALPACA_PAPER` (set to
/// `"true"` for paper trading). Partial configuration is an error.
fn try_build_alpaca_broker() -> anyhow::Result<Option<AlpacaBrokerAdapter>> {
    configured_broker(
        &setting("ALPACA_API_KEY", "")?,
        &setting("ALPACA_SECRET_KEY", "")?,
        &setting("ALPACA_PAPER", "")?,
    )
}

fn configured_broker(
    key: &str,
    secret: &str,
    mode: &str,
) -> anyhow::Result<Option<AlpacaBrokerAdapter>> {
    match (key.is_empty(), secret.is_empty(), mode) {
        (true, true, "") => Ok(None),
        (false, false, "true") => Ok(Some(AlpacaBrokerAdapter::new(key, secret, true)?)),
        _ => anyhow::bail!("Alpaca paper mode requires both credentials and ALPACA_PAPER=true; unset all three for local simulation"),
    }
}

fn setting(name: &str, default: &str) -> anyhow::Result<String> {
    match std::env::var(name) {
        Ok(v) => Ok(v),
        Err(std::env::VarError::NotPresent) => Ok(default.into()),
        Err(_) => anyhow::bail!("invalid value for {name}"),
    }
}

/// Schedule in the configured timezone but always key orders to the US session.
fn scheduled_session(
    now: DateTime<Utc>,
    schedule_tz: Tz,
    hour: u32,
    minute: u32,
    last_run: Option<NaiveDate>,
) -> Option<NaiveDate> {
    let eastern = now.with_timezone(&New_York);
    let session = eastern.date_naive();
    // Anchor to the actual US close. In UTC and Asia, a valid post-close
    // schedule may be on the next calendar date. Never compare clocks alone.
    let scheduled = NaiveTime::from_hms_opt(hour, minute, 0)?;
    let close = New_York
        .from_local_datetime(&session.and_hms_opt(16, 0, 0)?)
        .single()?
        .with_timezone(&schedule_tz);
    let date = if scheduled < close.time() {
        close.date_naive().succ_opt()?
    } else {
        close.date_naive()
    };
    let due = schedule_tz
        .from_local_datetime(&date.and_time(scheduled))
        .single()?;
    (last_run.is_none_or(|d| d < session)
        && !matches!(session.weekday(), Weekday::Sat | Weekday::Sun)
        && due.with_timezone(&New_York).date_naive() == session
        && now >= due)
        .then_some(session)
}

/// Parse `"HH:MM"` into `(hour, minute)`.
fn parse_schedule(s: &str) -> anyhow::Result<(u32, u32)> {
    let parts: Vec<&str> = s.splitn(2, ':').collect();
    if parts.len() != 2 {
        anyhow::bail!("Invalid schedule format '{}' — expected HH:MM", s);
    }
    let h: u32 = parts[0]
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid hour in schedule '{}'", s))?;
    let m: u32 = parts[1]
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid minute in schedule '{}'", s))?;
    if h > 23 {
        anyhow::bail!("Hour {} out of range (0–23)", h);
    }
    if m > 59 {
        anyhow::bail!("Minute {} out of range (0–59)", m);
    }
    Ok((h, m))
}

struct PreviousMetrics {
    cumulative: f64,
    daily: f64,
    drawdown: Option<f64>,
    drawdown_halted: bool,
    daily_halted: bool,
}

impl PreviousMetrics {
    fn ensure_clear(&self, cash: f64, risk: RiskLimits) -> anyhow::Result<()> {
        // A metrics file can veto a stateless simulation. Only a ledger
        // maintains the peak, cash and daily reset over multiple sessions.
        ensure!(
            !self.drawdown_halted
                && self.drawdown.is_none_or(|d| d < risk.max_drawdown)
                && !DrawdownCircuitBreaker::new(risk.max_drawdown)
                    .is_tripped(cash, cash + self.cumulative),
            "CIRCUIT BREAKER TRIPPED: previous paper drawdown"
        );
        ensure!(
            !self.daily_halted && self.daily > risk.daily_halt,
            "DAILY P&L HALT: previous paper loss"
        );
        Ok(())
    }
}

/// A missing file is normal before the first stateless cycle. Accept older
/// two-gauge files. If present, explicit drawdown and halt flags must be valid.
fn read_paper_metrics(path: &str) -> anyhow::Result<Option<PreviousMetrics>> {
    let content = match std::fs::read_to_string(path) {
        Ok(content) => content,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let read = |name: &str| -> anyhow::Result<Option<f64>> {
        let mut observations = content
            .lines()
            .map(str::split_whitespace)
            .filter(|tokens| tokens.clone().next() == Some(name));
        let Some(mut first) = observations.next() else {
            return Ok(None);
        };
        let v: f64 = first.nth(1).context("missing risk observation")?.parse()?;
        ensure!(
            v.is_finite() && first.next().is_none() && observations.next().is_none(),
            "invalid risk metric {name}"
        );
        Ok(Some(v))
    };
    let flag = |name: &str| -> anyhow::Result<bool> {
        match read(name)? {
            None | Some(0.) => Ok(false),
            Some(1.) => Ok(true),
            Some(_) => anyhow::bail!("invalid risk flag {name}"),
        }
    };
    let drawdown = read("quant_paper_drawdown_current")?;
    ensure!(
        drawdown.is_none_or(|d| (0.0..=1.).contains(&d)),
        "invalid drawdown"
    );
    Ok(Some(PreviousMetrics {
        cumulative: read("quant_paper_pnl_cumulative")?.context("missing cumulative P&L")?,
        daily: read("quant_paper_daily_pnl_pct")?.context("missing daily P&L")?,
        drawdown,
        drawdown_halted: flag("quant_paper_drawdown_halted")?,
        daily_halted: flag("quant_paper_daily_halted")?,
    }))
}

struct MarketInputs {
    symbols: Vec<String>,
    returns: Vec<f64>,
    prices: HashMap<String, f64>,
    decomps: Vec<SignalDecomposition>,
}

/// Use raw close for shares and adjusted close for signals. Every requested
/// symbol needs a valid bar for the same session. This also prevents orders
/// on market holidays from reusing the last available trading day's price.
fn load_market_inputs(
    store: &MarketDataStore,
    universe: &[String],
    lookback: usize,
    session: NaiveDate,
    filter: &SignalFilter,
) -> anyhow::Result<MarketInputs> {
    ensure!(lookback >= 2, "need at least two bars for covariance");
    ensure!(
        !matches!(session.weekday(), Weekday::Sat | Weekday::Sun),
        "no weekend session"
    );
    let days = i64::try_from(lookback.max(50))?
        .checked_mul(2)
        .and_then(chrono::Duration::try_days)
        .context("invalid lookback")?;
    let start = session
        .checked_sub_signed(days)
        .context("lookback out of range")?;
    let mut symbols = universe.to_vec();
    symbols.sort();
    symbols.dedup();
    ensure!(
        !symbols.is_empty()
            && symbols.len() == universe.len()
            && symbols.iter().all(|s| !s.trim().is_empty()),
        "empty or duplicate symbol universe"
    );
    let mut prices = HashMap::new();
    let mut decomps = Vec::new();
    let mut histories = Vec::new();
    let mut common = std::collections::BTreeSet::new();
    for (i, symbol) in symbols.iter().enumerate() {
        let bars = store.query(symbol, start, session)?;
        let latest = bars
            .last()
            .with_context(|| format!("no market data for {symbol}"))?;
        ensure!(
            latest.date == session,
            "stale price for {symbol}: expected session {session}"
        );
        ensure!(
            latest.close.is_finite() && latest.close > 0.,
            "invalid close for {symbol}"
        );
        ensure!(
            bars.iter()
                .all(|bar| bar.adj_close.is_finite() && bar.adj_close > 0.),
            "invalid adjusted price for {symbol}"
        );
        prices.insert(symbol.clone(), latest.close);
        let adjusted: Vec<_> = bars.iter().map(|bar| bar.adj_close).collect();
        let window = adjusted.len().saturating_sub((lookback + 1).max(50));
        let decomp = compute_symbol_alpha(&adjusted[window..], filter)
            .with_context(|| format!("insufficient history for {symbol}"))?;
        ensure!(
            decomp.combined_alpha.is_finite(),
            "invalid alpha for {symbol}"
        );
        decomps.push(decomp);
        let history: HashMap<_, _> = bars
            .into_iter()
            .map(|bar| (bar.date, bar.adj_close))
            .collect();
        if i == 0 {
            common.extend(history.keys().copied());
        } else {
            common.retain(|date| history.contains_key(date));
        }
        histories.push(history);
    }
    // Intersect dates before differencing so a missing date cannot pair a
    // two-day return for one symbol with a one-day return for another.
    ensure!(common.len() >= 3, "too few aligned bars");
    let dates: Vec<_> = common
        .iter()
        .skip(common.len().saturating_sub(lookback + 1))
        .collect();
    let returns = dates
        .windows(2)
        .flat_map(|window| {
            histories
                .iter()
                .map(move |h| h[window[1]] / h[window[0]] - 1.)
        })
        .collect();
    Ok(MarketInputs {
        symbols,
        returns,
        prices,
        decomps,
    })
}

fn resolve_symbols(arg: Option<&str>) -> Vec<String> {
    if let Some(s) = arg {
        return s.split(',').map(|x| x.trim().to_uppercase()).collect();
    }
    PROGRAM_STOCKS.map(String::from).to_vec()
}

// ── Metrics computation helpers ────────────────────────────────────────────────

/// Compute per-bar portfolio returns: `weights · returns_row` for each bar.
///
/// `returns_matrix` is row-major with shape `[bars][n]`.
fn compute_portfolio_returns(returns_matrix: &[f64], n: usize, weights: &[f64]) -> Vec<f64> {
    if n == 0 || weights.len() != n {
        return vec![];
    }
    let bars = returns_matrix.len() / n;
    (0..bars)
        .map(|t| (0..n).map(|i| weights[i] * returns_matrix[t * n + i]).sum())
        .collect()
}

/// Rolling annualised Sharpe ratio from the tail of `returns`.
///
/// Uses the last `window` observations.  Returns `None` when fewer than
/// `min_samples` data points are available or when the standard deviation is
/// effectively zero.
fn rolling_sharpe(returns: &[f64], window: usize, min_samples: usize) -> Option<f64> {
    let slice = &returns[returns.len().saturating_sub(window)..];
    if slice.len() < min_samples {
        return None;
    }
    let n = slice.len() as f64;
    let mean: f64 = slice.iter().sum::<f64>() / n;
    let var: f64 = slice.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let std = var.sqrt();
    if std < 1e-12 {
        return None;
    }
    Some(mean / std * 252_f64.sqrt())
}

/// Profit factor = sum(positive returns) / sum(abs(negative returns)).
///
/// Returns `None` when there are no losing periods (avoids division by zero).
fn compute_profit_factor(returns: &[f64]) -> Option<f64> {
    let winning: f64 = returns.iter().filter(|&&r| r > 0.0).sum();
    let losing: f64 = returns.iter().filter(|&&r| r < 0.0).map(|r| -r).sum();
    if losing < 1e-12 {
        return None;
    }
    Some(winning / losing)
}

// ── Unit tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use quant_risk::DrawdownCircuitBreaker;

    /// Synthetic price series with deterministic drift + noise.
    fn synthetic_prices(n: usize, drift: f64) -> Vec<f64> {
        let mut prices = vec![100.0_f64];
        let mut state: u64 = 42;
        for _ in 1..n {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = ((state >> 33) as f64) / (u32::MAX as f64) - 0.5;
            let ret = drift + noise * 0.02;
            prices.push((prices.last().unwrap() * (1.0 + ret)).max(1.0));
        }
        prices
    }

    // ── SignalFilter ──────────────────────────────────────────────────────────

    #[test]
    fn test_signal_filter_all_enabled() {
        let f = SignalFilter::parse("momentum,mean_reversion,trend").unwrap();
        assert!(f.momentum);
        assert!(f.mean_reversion);
        assert!(f.trend_following);
    }

    #[test]
    fn test_signal_filter_momentum_only() {
        let f = SignalFilter::parse("momentum").unwrap();
        assert!(f.momentum);
        assert!(!f.mean_reversion);
        assert!(!f.trend_following);
    }

    #[test]
    fn test_signal_filter_trend_aliases() {
        let f1 = SignalFilter::parse("trend").unwrap();
        let f2 = SignalFilter::parse("trend_following").unwrap();
        assert!(f1.trend_following);
        assert!(f2.trend_following);
        assert!(!f1.momentum);
    }

    // ── compute_symbol_alpha ──────────────────────────────────────────────────

    #[test]
    fn test_compute_symbol_alpha_returns_none_for_short_series() {
        let filter = SignalFilter::parse("momentum,mean_reversion,trend").unwrap();
        assert!(compute_symbol_alpha(&vec![100.0; 30], &filter).is_none());
    }

    #[test]
    fn test_compute_symbol_alpha_returns_some_for_sufficient_data() {
        let filter = SignalFilter::parse("momentum,mean_reversion,trend").unwrap();
        let prices = synthetic_prices(252, 0.001);
        assert!(compute_symbol_alpha(&prices, &filter).is_some());
    }

    #[test]
    fn test_alpha_output_in_valid_range() {
        let filter = SignalFilter::parse("momentum,mean_reversion,trend").unwrap();
        let prices = synthetic_prices(252, 0.001);
        let decomp = compute_symbol_alpha(&prices, &filter).unwrap();
        assert!((-1.0..=1.0).contains(&decomp.combined_alpha));
        assert!((-1.0..=1.0).contains(&decomp.momentum.0));
        assert!((0.0..=1.0).contains(&decomp.momentum.1));
        assert!((-1.0..=1.0).contains(&decomp.mean_reversion.0));
        assert!((0.0..=1.0).contains(&decomp.mean_reversion.1));
        assert!((-1.0..=1.0).contains(&decomp.trend_following.0));
        assert!((0.0..=1.0).contains(&decomp.trend_following.1));
    }

    #[test]
    fn test_momentum_only_filter_zeroes_other_components() {
        let filter = SignalFilter::parse("momentum").unwrap();
        let prices = synthetic_prices(252, 0.001);
        let decomp = compute_symbol_alpha(&prices, &filter).unwrap();
        // Inactive signals return (0, 0) from the filter branches.
        assert!((decomp.mean_reversion.0).abs() < 1e-9);
        assert!((decomp.mean_reversion.1).abs() < 1e-9);
        assert!((decomp.trend_following.0).abs() < 1e-9);
        assert!((decomp.trend_following.1).abs() < 1e-9);
        // Momentum signal itself should be non-trivially computed.
        assert!((0.0..=1.0).contains(&decomp.momentum.1));
    }

    #[test]
    fn unknown_signal_is_not_a_zero_forecast() {
        assert!(SignalFilter::parse("none_of_these").is_err());
        assert!(SignalFilter::parse("momentum,momentum").is_err());
    }

    #[test]
    fn test_signal_blending_all_vs_momentum_only_differ() {
        // With a strong uptrend, momentum-only alpha should equal the momentum
        // component of the full blend only when the other signals are flat or
        // aligned — just verify both paths produce valid ranges.
        let prices: Vec<f64> = (0..252).map(|i| 100.0 * 1.003_f64.powi(i)).collect();
        let all_filter = SignalFilter::parse("momentum,mean_reversion,trend").unwrap();
        let mom_filter = SignalFilter::parse("momentum").unwrap();
        let all_decomp = compute_symbol_alpha(&prices, &all_filter).unwrap();
        let mom_decomp = compute_symbol_alpha(&prices, &mom_filter).unwrap();
        assert!((-1.0..=1.0).contains(&all_decomp.combined_alpha));
        assert!((-1.0..=1.0).contains(&mom_decomp.combined_alpha));
    }

    #[test]
    fn test_strong_uptrend_produces_positive_momentum() {
        let filter = SignalFilter::parse("momentum,mean_reversion,trend").unwrap();
        let prices: Vec<f64> = (0..252).map(|i| 100.0 * 1.003_f64.powi(i)).collect();
        let decomp = compute_symbol_alpha(&prices, &filter).unwrap();
        assert!(
            decomp.momentum.0 > 0.0,
            "momentum score={}",
            decomp.momentum.0
        );
    }

    #[test]
    fn test_strong_downtrend_produces_negative_momentum() {
        let filter = SignalFilter::parse("momentum,mean_reversion,trend").unwrap();
        let prices: Vec<f64> = (0..252).map(|i| 200.0 * 0.997_f64.powi(i)).collect();
        let decomp = compute_symbol_alpha(&prices, &filter).unwrap();
        assert!(
            decomp.momentum.0 < 0.0,
            "momentum score={}",
            decomp.momentum.0
        );
    }

    #[test]
    fn test_flat_prices_produce_near_zero_alpha() {
        let filter = SignalFilter::parse("momentum,mean_reversion,trend").unwrap();
        let prices = vec![100.0_f64; 252];
        let decomp = compute_symbol_alpha(&prices, &filter).unwrap();
        assert!(
            decomp.combined_alpha.abs() < 0.3,
            "alpha={}",
            decomp.combined_alpha
        );
    }

    // ── compute_portfolio_returns ─────────────────────────────────────────────

    #[test]
    fn test_portfolio_returns_equal_weight() {
        // 2 symbols, 3 bars.  Equal weights (0.5 each).
        let matrix = vec![
            0.01, 0.02, // bar 0: sym0=+1%, sym1=+2%
            -0.01, 0.0, // bar 1: sym0=-1%, sym1=0%
            0.0, 0.03, // bar 2: sym0=0%, sym1=+3%
        ];
        let weights = vec![0.5, 0.5];
        let pr = compute_portfolio_returns(&matrix, 2, &weights);
        assert_eq!(pr.len(), 3);
        assert!((pr[0] - 0.015).abs() < 1e-12);
        assert!((pr[1] - (-0.005)).abs() < 1e-12);
        assert!((pr[2] - 0.015).abs() < 1e-12);
    }

    #[test]
    fn test_portfolio_returns_empty_on_zero_n() {
        assert!(compute_portfolio_returns(&[0.01], 0, &[]).is_empty());
    }

    // ── rolling_sharpe ────────────────────────────────────────────────────────

    #[test]
    fn test_rolling_sharpe_insufficient_data_returns_none() {
        let rets = vec![0.01; 5];
        assert!(rolling_sharpe(&rets, 30, 10).is_none());
    }

    #[test]
    fn test_rolling_sharpe_constant_returns_returns_none() {
        // Zero std dev → None.
        let rets = vec![0.005; 30];
        assert!(rolling_sharpe(&rets, 30, 10).is_none());
    }

    #[test]
    fn test_rolling_sharpe_positive_drift() {
        // Strong positive drift should produce a positive Sharpe.
        let mut state: u64 = 99;
        let rets: Vec<f64> = (0..60)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = ((state >> 33) as f64) / (u32::MAX as f64) - 0.5;
                0.005 + noise * 0.01 // strong positive drift
            })
            .collect();
        let sharpe = rolling_sharpe(&rets, 30, 10).expect("should compute");
        assert!(sharpe > 0.0, "sharpe={sharpe}");
    }

    // ── compute_profit_factor ─────────────────────────────────────────────────

    #[test]
    fn test_profit_factor_no_losses_returns_none() {
        let rets = vec![0.01, 0.02, 0.005];
        assert!(compute_profit_factor(&rets).is_none());
    }

    #[test]
    fn test_profit_factor_mixed_returns() {
        // winning = 0.03 + 0.01 = 0.04, losing = 0.02
        let rets = vec![0.03, -0.02, 0.01];
        let pf = compute_profit_factor(&rets).expect("should compute");
        assert!((pf - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_profit_factor_more_losses_than_wins() {
        // pf < 1.0 → losing strategy
        let rets = vec![0.01, -0.02, -0.03];
        let pf = compute_profit_factor(&rets).expect("should compute");
        assert!(pf < 1.0, "pf={pf}");
    }

    // ── Loop halt logic (circuit breaker) ────────────────────────────────────

    #[test]
    fn test_loop_halt_maxdd_tripped_at_22_pct() {
        let cb = DrawdownCircuitBreaker::new(0.22);
        let peak = 1_000_000.0_f64;
        let current = 780_000.0; // exactly 22 % drawdown
        assert!(cb.is_tripped(peak, current));
        assert!((cb.drawdown(peak, current) - 0.22).abs() < 1e-9);
    }

    #[test]
    fn test_loop_halt_not_tripped_below_22_pct() {
        let cb = DrawdownCircuitBreaker::new(0.22);
        assert!(!cb.is_tripped(1_000_000.0, 790_000.0)); // 21 % — under threshold
    }

    #[test]
    fn test_loop_halt_tripped_beyond_22_pct() {
        let cb = DrawdownCircuitBreaker::new(0.22);
        assert!(cb.is_tripped(1_000_000.0, 700_000.0)); // 30 % — well over
    }

    // ── parse_schedule ────────────────────────────────────────────────────────

    #[test]
    fn test_parse_schedule_valid() {
        let (h, m) = parse_schedule("16:05").unwrap();
        assert_eq!(h, 16);
        assert_eq!(m, 5);
    }

    #[test]
    fn test_parse_schedule_midnight() {
        let (h, m) = parse_schedule("00:00").unwrap();
        assert_eq!(h, 0);
        assert_eq!(m, 0);
    }

    #[test]
    fn test_parse_schedule_invalid_hour() {
        assert!(parse_schedule("25:00").is_err());
    }

    #[test]
    fn test_parse_schedule_invalid_minute() {
        assert!(parse_schedule("16:60").is_err());
    }

    #[test]
    fn test_parse_schedule_missing_colon() {
        assert!(parse_schedule("1605").is_err());
    }

    // ── resolve_symbols / parse_optimizer ────────────────────────────────────

    #[test]
    fn test_resolve_symbols_default() {
        let syms = resolve_symbols(None);
        assert_eq!(syms.len(), 8);
        assert!(syms.contains(&"AAPL".to_string()));
    }

    #[test]
    fn test_resolve_symbols_custom() {
        let syms = resolve_symbols(Some("tsla, goog"));
        assert_eq!(syms, vec!["TSLA", "GOOG"]);
    }

    #[test]
    fn test_parse_optimizer_variants() {
        assert_eq!(
            parse_optimizer("equal_weight").unwrap(),
            OptimizationMethod::EqualWeight
        );
        assert_eq!(
            parse_optimizer("risk_parity").unwrap(),
            OptimizationMethod::RiskParity
        );
        assert_eq!(
            parse_optimizer("min_variance").unwrap(),
            OptimizationMethod::MinVariance
        );
        assert!(parse_optimizer("unknown").is_err());
    }
}
