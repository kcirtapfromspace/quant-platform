//! `quant wf` — real-data walk-forward backtest for CRO gate validation.
//!
//! Generates signals using the same pipeline as `quant run once`
//! (RSI/momentum + Bollinger Band/mean-reversion + MACD/trend-following),
//! then runs an expanding walk-forward on real OHLCV data from DuckDB.
//!
//! # CRO gate spec (CEO-approved)
//! Default config: IS=90d, OOS=30d, step=30d, expanding=true, 64 folds.
//! Gate thresholds: Sharpe ≥ 0.60, PF ≥ 1.10, MaxDD < 20.00%, WFE ≥ 0.20.
//!
//! # No-lookahead guarantee
//! The original positive-score policy uses causal prefixes. Explicit optimizers
//! use the paper runner's rolling feature window ending at the previous close.

mod policy;
use quant_portfolio::OptimizationMethod;
use quant_strategy::allocation::{parse_optimizer, Forecast};

use quant_signals::pipeline::SignalFilter as SignalFlags;
use std::{collections::HashSet, path::Path};

use chrono::NaiveDate;
use clap::Args;
use serde_json::{json, Value};
use tracing::info;

use quant_backtest::{
    try_run_walk_forward, PortfolioBacktestConfig, WalkForwardConfig, WalkForwardResult,
};
use quant_data::MarketDataStore;

// ── CRO gate thresholds (CEO-approved recalibrated values) ───────────────────
// Source: CEO gate decision referenced in QUA-49, QUA-58, QUA-85 gate reviews.
// IMPORTANT: these are the *minimum* pass thresholds. Strategy-specific targets
// (e.g. QUA-92 aspirational PF ≥ 1.26) are higher — a PASS here is necessary
// but not sufficient for CRO sign-off on a specific strategy upgrade.

const GATE_SHARPE: f64 = 0.60;
const GATE_PF: f64 = 1.10;
const GATE_MAXDD: f64 = 0.2000; // 20.00 %
const GATE_WFE: f64 = 0.20;

// ── CLI args ──────────────────────────────────────────────────────────────────

/// Arguments for `quant wf`.
#[derive(Args)]
pub struct WfArgs {
    /// Path to the DuckDB market data file.
    #[arg(long)]
    pub db: String,

    /// Comma-separated symbols to include.  Defaults to the 50-symbol S&P 500 universe.
    #[arg(long)]
    pub symbols: Option<String>,

    /// Path to a plain-text file with one ticker per line (whitespace/empty lines ignored).
    /// Takes precedence over `--symbols` when both are provided.
    #[arg(long)]
    pub universe_file: Option<String>,

    /// In-sample window length in trading-day bars (default: 90).
    #[arg(long, default_value = "90")]
    pub is_days: usize,

    /// Out-of-sample window per fold in bars (default: 30).
    #[arg(long, default_value = "30")]
    pub oos_days: usize,

    /// Step between folds. Must equal --oos-days to avoid gaps or overlapping returns.
    #[arg(long, default_value = "30")]
    pub step_days: usize,

    /// Requested complete folds (default: 64). A shorter history cannot pass the gate.
    #[arg(long, default_value = "64")]
    pub n_folds: usize,

    /// Start date for data range (YYYY-MM-DD).  Defaults to earliest available.
    #[arg(long)]
    pub start: Option<String>,

    /// End date for data range (YYYY-MM-DD).  Defaults to today.
    #[arg(long)]
    pub end: Option<String>,

    /// One-way commission fraction (default: 0.001 = 10 bps).
    #[arg(long, default_value = "0.001")]
    pub commission: f64,

    /// Starting portfolio value (default: 1 000 000).
    #[arg(long, default_value = "1000000")]
    pub initial_capital: f64,

    /// Rebalance the portfolio every N bars (default: 21 ≈ monthly).
    #[arg(long, default_value = "21")]
    pub rebalance_every: usize,

    /// Optional paper allocation policy. Omit for the legacy positive-score reference.
    #[arg(long, value_parser = parse_optimizer)]
    pub optimizer: Option<OptimizationMethod>,

    /// Optional reference policy using the same dates, signal set and fees unless overridden.
    #[arg(long, value_parser = parse_optimizer, requires = "optimizer")]
    pub control_optimizer: Option<OptimizationMethod>,

    /// Scale the risk-parity control to the candidate's invested fraction at each rebalance.
    #[arg(
        long,
        requires = "control_optimizer",
        conflicts_with = "control_signals"
    )]
    pub match_control_exposure: bool,

    /// Override the control signals to isolate a signal change under one policy.
    #[arg(long, requires = "optimizer")]
    pub control_signals: Option<String>,

    /// Moving block length in bars for an explicitly requested paired comparison.
    #[arg(long, default_value_t = 21)]
    pub block_bars: usize,

    /// Maximum number of prior returns for explicit optimizers.
    #[arg(long, default_value_t = 252)]
    pub lookback_days: usize,

    #[command(flatten)]
    pub(crate) forecast: Forecast,

    /// Write full results to this JSON file.
    #[arg(long)]
    pub output_json: Option<String>,

    /// Exit with an error after writing the report if the gate fails.
    #[arg(long)]
    pub require_pass: bool,

    /// Signals include momentum, trend, and either mean_reversion (legacy) or bollinger (close).
    #[arg(long, default_value = "momentum,mean_reversion,trend")]
    pub signals: String,
}

// ── Entry point ───────────────────────────────────────────────────────────────

pub fn run_wf(args: WfArgs) -> anyhow::Result<()> {
    let mut missing_symbols = Vec::new();
    let result = evaluate(&args, &mut missing_symbols);
    // A failed attempt must not leave a previous passing report at this path.
    if let Some(path) = &args.output_json {
        let doc = match &result {
            Ok(report) => report.to_json(&args, &missing_symbols),
            Err(err) => json!({
                "status": "invalid",
                "error": err.to_string(),
                "data": {"missing_symbols": missing_symbols},
                "gate": {"overall_pass": false},
            }),
        };
        write_json(path, &args, &doc)?;
        println!("Results written to {path}");
    }
    let report = result?;
    report.print(&args, &missing_symbols);
    if args.require_pass && !report.gate.overall_pass {
        anyhow::bail!(
            "walk-forward gate failed: {}",
            report.gate.failures.join(", ")
        );
    }
    Ok(())
}

struct Report {
    symbols: Vec<String>,
    dates: Vec<NaiveDate>,
    result: WalkForwardResult,
    gate: Gate,
    comparison: Option<Value>,
}

fn evaluate(args: &WfArgs, missing: &mut Vec<String>) -> anyhow::Result<Report> {
    let wf = WalkForwardConfig {
        is_days: args.is_days,
        oos_days: args.oos_days,
        step_days: args.step_days,
        expanding: true,
        n_folds: args.n_folds,
    };
    wf.validate().map_err(anyhow::Error::msg)?;
    let bt = PortfolioBacktestConfig {
        initial_capital: args.initial_capital,
        commission_pct: args.commission,
        rebalance_every: args.rebalance_every,
    };
    let flags = SignalFlags::parse(&args.signals).map_err(anyhow::Error::msg)?;
    let parse = |name: &str, date: &str| {
        NaiveDate::parse_from_str(date, "%Y-%m-%d")
            .map_err(|e| anyhow::anyhow!("invalid --{name} '{date}': {e}"))
    };
    let start = args
        .start
        .as_deref()
        .map(|s| parse("start", s))
        .transpose()?
        .unwrap_or_else(|| NaiveDate::from_ymd_opt(1900, 1, 1).unwrap());
    let end = args
        .end
        .as_deref()
        .map(|s| parse("end", s))
        .transpose()?
        .unwrap_or_else(|| chrono::Local::now().date_naive());
    anyhow::ensure!(start <= end, "--start must not be later than --end");

    let mut universe = resolve_universe(args)?;
    let store = MarketDataStore::open_read_only(&args.db)?;
    let available: HashSet<_> = store.symbols()?.into_iter().collect();
    missing.extend(universe.iter().filter(|s| !available.contains(*s)).cloned());
    if !missing.is_empty() {
        // Permit exploratory runs on a subset of the built-in demo list only.
        // Explicitly requested universes must match the data exactly.
        anyhow::ensure!(
            args.symbols.is_none()
                && args.universe_file.is_none()
                && missing.len() < universe.len(),
            "requested symbols missing from data: {}",
            missing.join(", ")
        );
        universe.retain(|s| available.contains(s));
        tracing::warn!(
            "incomplete default universe, gate blocked; absent: {}",
            missing.join(", ")
        );
    }
    let (symbols, prices, dates) = load_and_align(&store, &universe, start, end)?;
    let required = args.is_days + args.oos_days;
    anyhow::ensure!(
        dates.len() >= required,
        "insufficient bars: have {}, need at least {required} for one complete fold",
        dates.len()
    );
    info!(
        "Replaying {} symbols × {} aligned bars, {}-bar rebalance interval",
        symbols.len(),
        dates.len(),
        bt.rebalance_every
    );
    let returns = build_returns(&prices, symbols.len(), dates.len());
    let (result, comparison) = if let Some(method) = args.optimizer {
        let panel = policy::Panel {
            symbols: &symbols,
            prices: &prices,
            returns: &returns,
            windows: &wf,
            replay: &bt,
        };
        if args.match_control_exposure {
            anyhow::ensure!(
                args.control_optimizer == Some(OptimizationMethod::RiskParity),
                "exposure matching requires --control-optimizer risk_parity"
            );
        }
        let result = panel.simulate(args, method, &flags, None)?;
        let comparison = if args.control_optimizer.is_some() || args.control_signals.is_some() {
            let name = args.control_optimizer.unwrap_or(method);
            let signals = args.control_signals.as_deref().unwrap_or(&args.signals);
            let control_flags = SignalFlags::parse(signals).map_err(anyhow::Error::msg)?;
            let control = panel.simulate(
                args,
                name,
                &control_flags,
                args.match_control_exposure.then_some(&result),
            )?;
            Some(policy::compare(
                &result,
                &control,
                name,
                signals,
                args.block_bars,
            )?)
        } else {
            None
        };
        (result, comparison)
    } else {
        let signals = build_signals(&prices, symbols.len(), dates.len(), &flags);
        let result = try_run_walk_forward(&symbols, &returns, &signals, &wf, &bt)
            .map_err(anyhow::Error::msg)?;
        (result, None)
    };
    let gate = Gate::check(&result, args.n_folds, missing);
    Ok(Report {
        symbols,
        dates,
        result,
        comparison,
        gate,
    })
}

// ── Signal generation ──────────────────────────────────────────────────────────

/// Compute signal values for all assets and all bars.
///
/// Signal at bar `t` for asset `j` uses features that are causal at bar `t`.
/// Returns a flat `[n_bars × n_assets]` row-major matrix.
pub(crate) fn build_signals(
    adj_close: &[f64],
    n_assets: usize,
    n_bars: usize,
    flags: &SignalFlags,
) -> Vec<f64> {
    let mut signals = vec![0.0_f64; n_bars * n_assets];

    for j in 0..n_assets {
        // Extract price series for asset j.
        let prices: Vec<f64> = (0..n_bars).map(|t| adj_close[t * n_assets + j]).collect();

        let indicators = quant_signals::pipeline::Indicators::new(&prices);
        for t in 0..n_bars {
            if let Some(d) = indicators.at(t, flags) {
                signals[t * n_assets + j] = d.combined_alpha;
            }
        }
    }
    signals
}

// ── Data loading ───────────────────────────────────────────────────────────────

/// Require exactly the same strictly increasing observed dates across assets.
/// Intersecting grids can drop a crash or splice multiple days into one bar.
/// This checks the observed panel, not an external exchange calendar.
pub(crate) fn load_and_align(
    store: &MarketDataStore,
    universe: &[String],
    start: NaiveDate,
    end: NaiveDate,
) -> anyhow::Result<(Vec<String>, Vec<f64>, Vec<NaiveDate>)> {
    anyhow::ensure!(!universe.is_empty(), "empty universe");
    let mut symbols: Vec<_> = universe.iter().map(|s| s.trim().to_uppercase()).collect();
    symbols.sort();
    anyhow::ensure!(!symbols[0].is_empty(), "empty symbol");
    for pair in symbols.windows(2) {
        anyhow::ensure!(pair[0] != pair[1], "duplicate symbol: {}", pair[0]);
    }
    let mut dates = Vec::new();
    let mut prices = Vec::new();
    for (j, symbol) in symbols.iter().enumerate() {
        let records = store.query(symbol, start, end)?;
        anyhow::ensure!(
            !records.is_empty(),
            "no data for {symbol} between {start} and {end}"
        );
        if j == 0 {
            dates = records.iter().map(|r| r.date).collect();
            prices.resize(symbols.len() * dates.len(), 0.0);
        }
        anyhow::ensure!(
            records.len() == dates.len(),
            "unaligned date grid for {symbol}: {} bars vs {} for {}; choose a common data range",
            records.len(),
            dates.len(),
            symbols[0]
        );
        for (i, r) in records.iter().enumerate() {
            anyhow::ensure!(r.date == dates[i] && (start..=end).contains(&r.date) && (i == 0 || r.date > dates[i-1]),
                "invalid or unaligned date for {symbol} at row {i}: got {}, expected {} in increasing order", r.date, dates[i]);
            anyhow::ensure!(
                r.adj_close.is_finite() && r.adj_close > 0.0,
                "invalid adjusted close for {symbol} on {}",
                r.date
            );
            prices[i * symbols.len() + j] = r.adj_close;
        }
    }
    Ok((symbols, prices, dates))
}

/// Compute returns from a flat adj-close matrix.
///
/// Returns a flat `[n_bars × n_assets]` matrix where bar 0 = 0.0.
pub(crate) fn build_returns(adj_close: &[f64], n_assets: usize, n_bars: usize) -> Vec<f64> {
    let mut rets = vec![0.0_f64; n_bars * n_assets];
    for t in 1..n_bars {
        for j in 0..n_assets {
            let prev = adj_close[(t - 1) * n_assets + j];
            let cur = adj_close[t * n_assets + j];
            rets[t * n_assets + j] = cur / prev - 1.;
        }
    }
    rets
}

/// Resolve the trading universe from CLI args.
///
/// Priority: `--universe-file` > `--symbols` > built-in 50-symbol default.
pub(crate) fn resolve_universe(args: &WfArgs) -> anyhow::Result<Vec<String>> {
    if let Some(path) = &args.universe_file {
        let content = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("failed to read --universe-file '{}': {}", path, e))?;
        let symbols: Vec<String> = content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|s| s.to_uppercase())
            .collect();
        if symbols.is_empty() {
            anyhow::bail!("--universe-file '{}' contained no valid tickers", path);
        }
        return Ok(symbols);
    }
    let symbols = resolve_symbols(args.symbols.as_deref());
    anyhow::ensure!(
        !symbols.iter().any(String::is_empty),
        "empty symbol in --symbols"
    );
    Ok(symbols)
}

fn resolve_symbols(arg: Option<&str>) -> Vec<String> {
    if let Some(s) = arg {
        return s.split(',').map(|x| x.trim().to_uppercase()).collect();
    }
    // Legacy 50-symbol list. An exact historical reproduction needs its own dated universe.
    vec![
        "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "BRK.B", "UNH", "LLY", "JPM", "V",
        "AVGO", "XOM", "PG", "MA", "HD", "COST", "JNJ", "MRK", "ABBV", "CVX", "CRM", "BAC", "NFLX",
        "PEP", "ADBE", "WMT", "TMO", "AMD", "ACN", "CSCO", "ABT", "DIS", "MCD", "WFC", "CAT",
        "DHR", "INTC", "VZ", "INTU", "CMCSA", "NKE", "AMGN", "IBM", "TXN", "GE", "HON", "RTX",
        "AXP",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

// ── Output helpers ────────────────────────────────────────────────────────────

#[derive(serde::Serialize)]
struct Gate {
    universe_pass: bool,
    folds_pass: bool,
    sharpe_pass: bool,
    pf_pass: bool,
    maxdd_pass: bool,
    wfe_pass: bool,
    overall_pass: bool,
    failures: Vec<&'static str>,
}

impl Gate {
    fn check(r: &WalkForwardResult, requested: usize, missing: &[String]) -> Self {
        let universe_pass = missing.is_empty();
        let folds_pass = r.n_folds_completed == requested && requested > 0;
        let sharpe_pass = r.oos_sharpe.is_finite() && r.oos_sharpe >= GATE_SHARPE;
        // A ratio with no losses has an undefined denominator. Keep it visible
        // as a diagnostic but never substitute a capped value for a gate.
        let pf_pass = r.oos_profit_factor.is_finite() && r.oos_profit_factor >= GATE_PF;
        let maxdd_pass = r.oos_max_drawdown < GATE_MAXDD - 1e-12;
        let wfe_pass = r.wfe.is_finite() && r.wfe >= GATE_WFE;
        let failures: Vec<_> = [
            (universe_pass, "missing symbols"),
            (folds_pass, "incomplete folds"),
            (sharpe_pass, "OOS Sharpe"),
            (pf_pass, "OOS profit factor"),
            (maxdd_pass, "continuous OOS drawdown"),
            (wfe_pass, "walk-forward efficiency"),
        ]
        .into_iter()
        .filter_map(|(passes, name)| (!passes).then_some(name))
        .collect();
        Self {
            universe_pass,
            folds_pass,
            sharpe_pass,
            pf_pass,
            maxdd_pass,
            wfe_pass,
            overall_pass: failures.is_empty(),
            failures,
        }
    }
}

impl Report {
    fn print(&self, args: &WfArgs, missing: &[String]) {
        let r = &self.result;
        let path = &r.oos_path;
        let dates = &self.dates;
        println!("Walk-forward results — continuous out-of-sample portfolio");
        println!(
            "  Average invested fraction {:.2}%",
            100. * policy::mean_invested(r)
        );
        if let Some(method) = args.optimizer {
            println!(
                "  Policy {method:?}, {}-bar history, 10% position cap",
                args.lookback_days
            );
        } else {
            println!("  Reference policy uses normalized positive scores");
        }
        if let Some(delta) = &self.comparison {
            if args.match_control_exposure {
                println!("  Matched control exposure at every OOS rebalance");
            }
            println!(
                "  Paired mean daily return difference vs {} = {} (95% block interval {})",
                delta["control_optimizer"], delta["mean_daily_delta"], delta["percentile_95"]
            );
        }
        println!(
            "  Universe: {} symbols × {} bars ({} → {})",
            self.symbols.len(),
            dates.len(),
            dates[0],
            dates[dates.len() - 1]
        );
        if !missing.is_empty() {
            println!("  Missing symbols: {}", missing.join(", "));
        }
        println!(
            "  Folds completed: {} / {} requested",
            r.n_folds_completed, args.n_folds
        );
        println!(
            "  OOS: {} bars ({} → {})",
            path.net_returns.len(),
            dates[r.oos_start],
            dates[r.oos_start + path.net_returns.len() - 1]
        );
        println!(
            "  OOS Sharpe: {:.3} (gate ≥ {GATE_SHARPE:.2})",
            r.oos_sharpe
        );
        println!(
            "  OOS Profit Factor: {} (gate ≥ {GATE_PF:.2}, finite)",
            metric(r.oos_profit_factor)
        );
        println!(
            "  OOS MaxDD (continuous): {:.2}% (gate < {:.2}%)",
            r.oos_max_drawdown * 100.,
            GATE_MAXDD * 100.
        );
        println!(
            "  Worst local fold drawdown: {:.2}% (diagnostic only)",
            r.worst_fold_drawdown * 100.
        );
        println!(
            "  WFE: {} ({} defined folds, gate ≥ {GATE_WFE:.2})",
            metric(r.wfe),
            r.wfe_valid_folds
        );
        println!(
            "  Rebalances: {}, average one-way turnover: {:.2}%",
            path.n_rebalances,
            path.avg_turnover * 100.
        );
        println!("  Trades use prior scores and drifted holdings. Each traded leg pays {:.2} bp at bar end.", args.commission * 10000.);
        if r.folds.len() <= 20 {
            println!("  Fold  IS Sharpe  OOS Sharpe  Local DD    OOS PF      WFE");
            for f in &r.folds {
                println!(
                    "  {:>4}  {:>9.3}  {:>10.3}  {:>7.2}%  {:>8}  {:>7}",
                    f.fold_idx,
                    f.is_sharpe,
                    f.oos_sharpe,
                    f.oos_max_drawdown * 100.,
                    metric(f.oos_profit_factor),
                    metric(f.wfe_ratio)
                );
            }
        }
        if self.gate.overall_pass {
            println!("  OVERALL: PASS (baseline thresholds only)");
        } else {
            println!("  OVERALL: FAIL ({})", self.gate.failures.join(", "));
        }
    }

    fn to_json(&self, args: &WfArgs, missing: &[String]) -> Value {
        let r = &self.result;
        let path = &r.oos_path;
        let dates = &self.dates;
        let folds: Vec<_> = r
            .folds
            .iter()
            .map(|f| {
                let start = r.oos_start + f.fold_idx * args.oos_days;
                json!({
                    "fold": f.fold_idx, "is_sharpe": f.is_sharpe,
                    "oos_start": dates[start], "oos_end": dates[start + args.oos_days - 1],
                    "oos_sharpe": f.oos_sharpe, "oos_profit_factor": f.oos_profit_factor,
                    "oos_max_drawdown": f.oos_max_drawdown, "wfe_ratio": f.wfe_ratio,
                })
            })
            .collect();
        let history: Vec<_> = path.net_returns.iter().enumerate().map(|(i,ret)| json!({
            "date": dates[r.oos_start+i], "fold": i / args.oos_days,
            "net_return": ret, "equity": path.equity_curve[i], "drawdown": -path.drawdown_curve[i],
            "turnover": path.turnover[i], "commission_fraction": path.commission[i],
            "invested":path.asset_attribution.iter().map(|a|a.weight_series[i]).sum::<f64>(),
        })).collect();
        // JSON encodes non-finite ratios as null. Never fabricate a zero WFE
        // or finite PF for an undefined denominator.
        json!({
            "status": "completed",
            "strategy":args.optimizer.map_or(json!("conviction_weighted_positive_scores"),|m|json!(m)),
            "comparison": self.comparison,
            "matched_control_exposure_at_rebalance": args.match_control_exposure,
            "config": {
                "is_days": args.is_days, "oos_days": args.oos_days, "step_days": args.step_days,
                "expanding": true, "n_folds": args.n_folds, "commission": args.commission,
                "rebalance_every": args.rebalance_every, "initial_capital": args.initial_capital,
                "signals": args.signals, "optimizer":args.optimizer,
                "lookback_days":args.optimizer.map(|_|args.lookback_days),
                "forecast":if args.optimizer==Some(OptimizationMethod::MeanVariance)
                    || args.control_optimizer==Some(OptimizationMethod::MeanVariance) {Some(args.forecast)} else {None},
            },
            "method": {
                "metrics": "continuous OOS net bar returns; local drawdowns are diagnostics",
                "signals": "conviction-weighted composite after 50 price observations",
                "allocation": if args.optimizer.is_some() {"paper target policy applied to full NAV with residual cash and a 10% cap at rebalance"} else {"prior positive scores normalized at rebalances, hold if none"},
                "execution":"frictionless target fills at prior close before proportional fees. No minimum orders, spread, slippage, session halts or settlement constraints",
                "costs": "commission times absolute changes in drifted asset weights, deducted pro rata at bar end",
                "turnover": "half the absolute traded asset weights, excluding cash",
                "wfe": "mean fold Sharpe ratio OOS/IS where IS Sharpe > 0",
            },
            "data": {
                "n_symbols": self.symbols.len(), "symbols": self.symbols,
                "missing_symbols": missing, "n_bars": dates.len(),
                "start": dates.first(), "end": dates.last(),
                "oos_start": dates[r.oos_start], "oos_end": dates[r.oos_start + path.net_returns.len()-1],
            },
            "aggregate": {
                "n_folds_completed": r.n_folds_completed, "n_oos_bars": path.net_returns.len(),
                "oos_sharpe": r.oos_sharpe, "oos_profit_factor": r.oos_profit_factor,
                "oos_profit_factor_defined": r.oos_profit_factor.is_finite(),
                "oos_max_drawdown": r.oos_max_drawdown, "worst_fold_drawdown": r.worst_fold_drawdown,
                "wfe": r.wfe, "wfe_valid_folds": r.wfe_valid_folds,
                "total_return": path.total_return, "n_rebalances": path.n_rebalances,
                "avg_turnover": path.avg_turnover,
                "mean_invested": policy::mean_invested(r),
                "traded_notional_nav_units":2. * path.turnover.iter().sum::<f64>(),
                "sum_commission_fractions":path.commission.iter().sum::<f64>(),
            },
            "baseline_thresholds": {
                "min_sharpe": GATE_SHARPE, "min_profit_factor": GATE_PF,
                "max_drawdown_exclusive": GATE_MAXDD, "min_wfe": GATE_WFE,
            },
            "gate": self.gate, "folds": folds, "oos_history": history,
        })
    }
}

fn metric(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.3}")
    } else {
        "N/A".into()
    }
}

fn write_json(path: &str, args: &WfArgs, doc: &Value) -> anyhow::Result<()> {
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    let report = Path::new(path);
    for source in std::iter::once(&args.db).chain(args.universe_file.iter()) {
        let input = Path::new(source);
        anyhow::ensure!(
            report != input
                && !(report.exists()
                    && input.exists()
                    && report.canonicalize()? == input.canonicalize()?),
            "--output-json must not replace an input file"
        );
    }
    // Publish in one rename, so other readers cannot see truncated evidence.
    let temp = report.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| {
        serde_json::to_writer_pretty(&mut file, doc)?;
        file.flush()?;
        fs::rename(&temp, report)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn args() -> WfArgs {
        WfArgs {
            db: "dummy.duckdb".into(),
            symbols: None,
            universe_file: None,
            is_days: 90,
            oos_days: 30,
            step_days: 30,
            n_folds: 64,
            start: None,
            end: None,
            commission: 0.001,
            initial_capital: 1_000_000.0,
            rebalance_every: 21,
            output_json: None,
            require_pass: false,
            optimizer: None,
            control_optimizer: None,
            match_control_exposure: false,
            control_signals: None,
            forecast: Forecast::default(),
            lookback_days: 252,
            block_bars: 21,
            signals: "momentum,mean_reversion,trend".into(),
        }
    }

    #[test]
    fn test_resolve_symbols_default_returns_50() {
        let syms = resolve_symbols(None);
        assert_eq!(syms.len(), 50);
        assert!(syms.contains(&"AAPL".to_string()));
        assert!(syms.contains(&"MSFT".to_string()));
    }

    #[test]
    fn test_resolve_symbols_custom_parses_and_uppercases() {
        let syms = resolve_symbols(Some("aapl, goog, tsla"));
        assert_eq!(syms, vec!["AAPL", "GOOG", "TSLA"]);
    }

    #[test]
    fn test_resolve_universe_falls_back_to_symbols_when_no_file() {
        let args = WfArgs {
            symbols: Some("SPY,QQQ".into()),
            universe_file: None,
            ..args()
        };
        let syms = resolve_universe(&args).unwrap();
        assert_eq!(syms, vec!["SPY", "QQQ"]);
    }

    #[test]
    fn test_resolve_universe_reads_universe_file() {
        use std::io::Write as _;
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(tmp, "# comment").unwrap();
        writeln!(tmp, "aapl").unwrap();
        writeln!(tmp, "  goog  ").unwrap();
        writeln!(tmp).unwrap(); // blank line
        writeln!(tmp, "MSFT").unwrap();
        let args = WfArgs {
            symbols: Some("IGNORED".into()),
            universe_file: Some(tmp.path().to_string_lossy().into_owned()),
            ..args()
        };
        let syms = resolve_universe(&args).unwrap();
        assert_eq!(syms, vec!["AAPL", "GOOG", "MSFT"]);
    }

    #[test]
    fn test_resolve_universe_file_missing_errors() {
        let args = WfArgs {
            symbols: None,
            universe_file: Some("/nonexistent/universe.txt".into()),
            ..args()
        };
        assert!(resolve_universe(&args).is_err());
    }

    #[test]
    fn test_resolve_universe_empty_file_errors() {
        use std::io::Write as _;
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(tmp, "# only comments").unwrap();
        writeln!(tmp, "  ").unwrap();
        let args = WfArgs {
            symbols: None,
            universe_file: Some(tmp.path().to_string_lossy().into_owned()),
            ..args()
        };
        assert!(resolve_universe(&args).is_err());
    }

    fn row(symbol: &str, day: u64, price: f64) -> quant_data::OhlcvRecord {
        quant_data::OhlcvRecord {
            symbol: symbol.into(),
            date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap() + chrono::Days::new(day),
            open: price,
            high: price,
            low: price,
            close: price,
            adj_close: price,
            volume: 1000.,
        }
    }

    #[test]
    fn rejects_unknown_signals_and_checks_prefix_causality() {
        for invalid in ["", "trend,trend_following", "momentum,bogus", "trend,"] {
            assert!(SignalFlags::parse(invalid).is_err());
        }
        let flags = SignalFlags::parse("Momentum, mean_reversion, trend").unwrap();
        let mut prices: Vec<_> = (0..80).map(|t| 100. + 5. * (t as f64 / 4.).sin()).collect();
        let before = build_signals(&prices[..70], 1, 70, &flags);
        prices[70..].fill(10000.);
        let after = build_signals(&prices, 1, prices.len(), &flags);
        assert_eq!(before, after[..70]);
        assert!(before.iter().any(|s| s.abs() > 1e-5));
    }

    #[test]
    fn rejects_misaligned_grids_missing_symbols_and_nonpositive_prices() {
        let store = MarketDataStore::open(":memory:").unwrap();
        store
            .upsert(&[
                row("A", 0, 1.),
                row("A", 1, 2.),
                row("B", 0, 1.),
                row("B", 2, 3.),
                row("C", 0, 0.),
            ])
            .unwrap();
        let start = row("A", 0, 1.).date;
        let end = row("B", 2, 3.).date;
        for symbols in [
            vec!["A".into(), "B".into()],
            vec!["A".into(), "a".into()],
            vec!["C".into()],
            vec!["X".into()],
        ] {
            assert!(load_and_align(&store, &symbols, start, end).is_err());
        }
        let (_, prices, dates) = load_and_align(&store, &["A".into()], start, end).unwrap();
        assert_eq!(prices, [1., 2.]);
        assert_eq!(dates.len(), 2);
    }

    #[test]
    fn history_contains_cross_fold_losses_and_gate_uses_full_path() {
        let symbols = vec!["A".to_string()];
        let args = WfArgs {
            is_days: 2,
            oos_days: 2,
            step_days: 2,
            n_folds: 2,
            commission: 0.,
            initial_capital: 100.,
            ..args()
        };
        let result = try_run_walk_forward(
            &symbols,
            &[0., 0., -0.12, 0., -0.12, 0.],
            &[1.; 6],
            &WalkForwardConfig {
                is_days: 2,
                oos_days: 2,
                step_days: 2,
                n_folds: 2,
                expanding: true,
            },
            &PortfolioBacktestConfig {
                initial_capital: 100.,
                commission_pct: 0.,
                rebalance_every: 21,
            },
        )
        .unwrap();
        let gate = Gate::check(&result, 2, &[]);
        assert!(!gate.maxdd_pass && !gate.overall_pass);
        let report = Report {
            symbols,
            dates: (0..6).map(|i| row("A", i, 1.).date).collect(),
            result,
            comparison: None,
            gate,
        };
        let doc = report.to_json(&args, &[]);
        let aggregate = &doc["aggregate"];
        assert!((aggregate["oos_max_drawdown"].as_f64().unwrap() - 0.2256).abs() < 1e-12);
        assert!((aggregate["worst_fold_drawdown"].as_f64().unwrap() - 0.12).abs() < 1e-12);
        assert!(aggregate["wfe"].is_null());
        assert_eq!(doc["oos_history"].as_array().unwrap().len(), 4);
        assert_eq!(doc["oos_history"][0]["date"], "2024-01-03");
        assert_eq!(doc["oos_history"][2]["date"], "2024-01-05");
        assert_eq!(doc["oos_history"][2]["fold"], 1);
        assert_eq!(doc["gate"]["maxdd_pass"], false);
    }

    #[test]
    fn invalid_runs_fail_closed_without_creating_or_overwriting_input() {
        let temp = tempfile::tempdir().unwrap();
        let db = temp.path().join("missing.duckdb");
        let out = temp.path().join("result.json");
        std::fs::write(&out, r#"{"gate":{"overall_pass":true}}"#).unwrap();
        let bad = WfArgs {
            db: db.display().to_string(),
            output_json: Some(out.display().to_string()),
            ..args()
        };
        assert!(run_wf(bad).is_err());
        assert!(!db.exists());
        let doc: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
        assert_eq!(doc["gate"]["overall_pass"], false);
        assert_eq!(doc["status"], "invalid");
        let source = WfArgs {
            db: out.display().to_string(),
            ..args()
        };
        assert!(write_json(&source.db, &source, &json!({})).is_err());
        let unchanged: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
        assert_eq!(doc, unchanged);
    }

    #[test]
    fn incomplete_coverage_and_universe_are_visible_in_the_saved_report() {
        let tmp = tempfile::tempdir().unwrap();
        let db = tmp.path().join("prices.duckdb");
        let out = tmp.path().join("report.json");
        let store = MarketDataStore::open(&db).unwrap();
        let bars: Vec<_> = (0..120).map(|i| row("AAPL", i, 100. + i as f64)).collect();
        store.upsert(&bars).unwrap();
        drop(store);
        let config = || WfArgs {
            db: db.display().to_string(),
            output_json: Some(out.display().to_string()),
            commission: 0.,
            n_folds: 2,
            ..args()
        };
        let load = || serde_json::from_slice::<Value>(&std::fs::read(&out).unwrap()).unwrap();
        let input = std::fs::read(&db).unwrap();
        run_wf(config()).unwrap();
        let doc = load();
        assert_eq!(doc["status"], "completed");
        assert_eq!(doc["data"]["missing_symbols"].as_array().unwrap().len(), 49);
        assert_eq!(doc["gate"]["universe_pass"], false);
        assert_eq!(doc["gate"]["folds_pass"], false);
        assert_eq!(doc["gate"]["overall_pass"], false);
        assert_eq!(doc["aggregate"]["n_folds_completed"], 1);
        assert_eq!(doc["aggregate"]["oos_profit_factor_defined"], false);
        assert!(doc["aggregate"]["oos_profit_factor"].is_null());
        assert!(run_wf(WfArgs {
            require_pass: true,
            ..config()
        })
        .is_err());
        assert_eq!(load(), doc);
        assert!(run_wf(WfArgs {
            symbols: Some("AAPL,MSFT".into()),
            ..config()
        })
        .is_err());
        assert_eq!(load()["data"]["missing_symbols"], json!(["MSFT"]));
        assert_eq!(load()["status"], "invalid");
        assert_eq!(std::fs::read(&db).unwrap(), input);
    }
}
