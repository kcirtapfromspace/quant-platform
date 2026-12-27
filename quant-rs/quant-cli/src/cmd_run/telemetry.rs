//! Publish a single observed OMS snapshot. Metrics and signal state are
//! individually replaced using a closed staging file on the same filesystem.

use super::{
    compute_portfolio_returns, compute_profit_factor, rolling_sharpe, RebalanceConfig,
    SignalDecomposition, SignalFilter,
};
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, NaiveDate, Utc};
use quant_oms::OrderManagementSystem;
use serde_json::json;
use std::{
    fmt::Write as _,
    fs,
    io::Write as _,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};
use tracing::warn;

fn atomic_replace(path: &Path, bytes: &[u8]) -> Result<()> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let (tmp, mut file) = loop {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_file_name(format!(".quant-{}-{id}.tmp", std::process::id()));
        match fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)
        {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let result = (|| -> Result<()> {
        if let Ok(old) = fs::metadata(path) {
            if old.is_file() {
                file.set_permissions(old.permissions())?;
            }
        }
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

struct Observation {
    session: NaiveDate,
    timestamp: DateTime<Utc>,
    nav: f64,
    initial_nav: f64,
    day_start: f64,
    peak: f64,
    max_drawdown: f64,
    halt: String,
    weights: Vec<(String, f64)>,
}

impl Observation {
    fn read(
        expected_session: NaiveDate,
        oms: &OrderManagementSystem,
        symbols: &[String],
        nav: f64,
        checked_return: Option<f64>,
    ) -> Result<Self> {
        let values = oms.state_store()?.load_risk_metadata()?;
        let read = |key: &str| values.get(key).with_context(|| format!("missing {key}"));
        let number = |key: &str| -> Result<f64> {
            let x: f64 = read(key)?.parse()?;
            ensure!(x.is_finite(), "invalid {key}");
            Ok(x)
        };
        let session = read("risk_session")?.parse()?;
        let timestamp = read("risk_updated_at")?.parse()?;
        let initial_nav = number("risk_initial_nav")?;
        let day_start = number("risk_day_start_nav")?;
        let peak = number("risk_peak_nav")?;
        let max_drawdown = number("risk_max_drawdown")?;
        let halt = read("risk_halted")?.clone();
        ensure!(
            session == expected_session
                && nav > 0.
                && nav == number("risk_last_nav")?
                && day_start > 0.
                && initial_nav > 0.
                && peak >= nav.max(initial_nav)
                && (0.0..=1.0).contains(&max_drawdown),
            "unverified risk snapshot"
        );
        let daily = (nav - day_start) / day_start;
        ensure!(
            daily.is_finite()
                && match checked_return {
                    Some(observed) =>
                        halt == "none"
                            && (observed - daily).abs() <= 4. * f64::EPSILON * daily.abs().max(1.),
                    None => matches!(halt.as_str(), "daily" | "drawdown"),
                },
            "risk snapshot does not match this cycle"
        );
        let weights = symbols
            .iter()
            .map(|symbol| {
                let value = oms.get_position(symbol).map_or(0., |p| p.market_value());
                (symbol.clone(), value / nav)
            })
            .collect();
        Ok(Self {
            session,
            timestamp,
            nav,
            initial_nav,
            day_start,
            peak,
            max_drawdown,
            halt,
            weights,
        })
    }

    fn holdings(&self) -> usize {
        self.weights
            .iter()
            .filter(|(_, weight)| *weight != 0.)
            .count()
    }
}

/// The error path only publishes when a measured halt was persisted for this
/// session. A missing balance or failed read never writes a fabricated zero.
pub(super) fn publish(
    config: &RebalanceConfig<'_>,
    oms: &OrderManagementSystem,
    symbols: &[String],
    returns: &[f64],
    decomps: &[SignalDecomposition],
    nav: f64,
    checked_return: Option<f64>,
) {
    let observation = match Observation::read(config.session, oms, symbols, nav, checked_return) {
        Ok(observation) => observation,
        Err(e) => {
            warn!("Cannot verify current risk observation: {e}");
            return;
        }
    };
    if let Err(e) = write_paper_metrics(config.metrics_file, &observation, returns) {
        warn!("Failed to publish paper metrics: {e}");
    }
    if let Some(path) = config.state_file {
        if Path::new(path) == Path::new(config.metrics_file) {
            warn!("Cannot replace paper metrics with strategy state at the same path");
        } else if let Err(e) = write_run_e_state(path, &observation, decomps, config.signal_filter)
        {
            warn!("Failed to publish strategy snapshot: {e}");
        }
    }
}

fn write_paper_metrics(path: &str, obs: &Observation, returns: &[f64]) -> Result<()> {
    let weights: Vec<_> = obs.weights.iter().map(|(_, w)| *w).collect();
    let gross = obs.nav * weights.iter().map(|w| w.abs()).sum::<f64>();
    let daily = obs.nav - obs.day_start;
    let drawdown = (obs.peak - obs.nav) / obs.peak;
    let mut text = String::new();
    let mut gauge = |name: &str, help: &str, value: f64| -> Result<()> {
        writeln!(
            text,
            "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {value}"
        )?;
        Ok(())
    };
    gauge(
        "quant_paper_risk_updated_at_seconds",
        "Time of this observed risk snapshot in Unix seconds",
        obs.timestamp.timestamp() as f64,
    )?;
    gauge(
        "quant_paper_portfolio_value_dollars",
        "Reconciled portfolio NAV in USD",
        obs.nav,
    )?;
    gauge(
        "quant_paper_pnl_cumulative",
        "NAV less initial observed equity in USD, unadjusted for external cash flows",
        obs.nav - obs.initial_nav,
    )?;
    gauge(
        "quant_paper_daily_pnl_dollars",
        "NAV change since day start in USD",
        daily,
    )?;
    gauge(
        "quant_paper_daily_pnl_pct",
        "NAV change as a fraction of measured day-start NAV",
        daily / obs.day_start,
    )?;
    gauge(
        "quant_paper_drawdown_current",
        "Current loss as a fraction of peak NAV",
        drawdown,
    )?;
    gauge(
        "quant_max_drawdown",
        "Largest observed decline from peak NAV as a positive fraction",
        obs.max_drawdown,
    )?;
    gauge(
        "quant_paper_daily_halted",
        "One while a daily loss halt is latched",
        u8::from(obs.halt == "daily") as f64,
    )?;
    gauge(
        "quant_paper_drawdown_halted",
        "One while a drawdown halt is latched",
        u8::from(obs.halt == "drawdown") as f64,
    )?;
    gauge(
        "quant_paper_positions_open",
        "Confirmed nonzero positions",
        obs.holdings() as f64,
    )?;
    gauge(
        "quant_paper_gross_exposure_usd",
        "Absolute market value of confirmed positions in USD",
        gross,
    )?;

    // Today's static weights applied to past data are a hypothetical diagnostic.
    // Never publish these as an observed paper trading performance history.
    let hypothetical = compute_portfolio_returns(returns, weights.len(), &weights);
    for (period, min_samples) in [(30, 10), (7, 3)] {
        gauge(
            &format!("quant_paper_hypothetical_sharpe_{period}d"),
            "Hypothetical annualized Sharpe using today's fixed weights on historical returns",
            rolling_sharpe(&hypothetical, period, min_samples).unwrap_or(f64::NAN),
        )?;
    }
    gauge(
        "quant_paper_hypothetical_profit_factor",
        "Hypothetical ratio of gains to losses using today's fixed weights on historical returns",
        compute_profit_factor(&hypothetical).unwrap_or(f64::NAN),
    )?;
    writeln!(text, "# HELP quant_paper_position_weight Confirmed position market value divided by NAV\n# TYPE quant_paper_position_weight gauge")?;
    for (symbol, weight) in &obs.weights {
        let label = symbol
            .replace('\\', "\\\\")
            .replace('\n', "\\n")
            .replace('"', "\\\"");
        writeln!(
            text,
            "quant_paper_position_weight{{symbol=\"{label}\"}} {weight}"
        )?;
    }
    atomic_replace(Path::new(path), text.as_bytes())
}

fn write_run_e_state(
    path: &str,
    obs: &Observation,
    decomps: &[SignalDecomposition],
    filter: &SignalFilter,
) -> Result<()> {
    let n = decomps.len();
    ensure!(
        n > 0 && n == obs.weights.len(),
        "incomplete signal observations"
    );
    let mut strategies = Vec::new();
    let mut include =
        |key: &str, name: &str, pair: fn(&SignalDecomposition) -> (f64, f64)| -> Result<()> {
            let mut confidence = 0.;
            let mut score = 0.;
            let mut signal_count = 0;
            for d in decomps {
                let (s, c) = pair(d);
                ensure!(
                    s.is_finite() && (0.0..=1.0).contains(&c),
                    "invalid signal observation"
                );
                confidence += c;
                score += s * c;
                signal_count += usize::from(s * c > 0.05);
            }
            let mean = score / n as f64;
            let regime = if mean > 0.10 {
                "bull"
            } else if mean < -0.10 {
                "bear"
            } else {
                "sideways"
            };
            strategies.push(json!({
                "strategy_key": key, "name": name, "category": "Time-series",
                "status": if obs.halt == "none" { "active" } else { "halted" },
                "regime": regime, "signal_confidence": confidence / n as f64,
                "signal_count": signal_count, "daily_pnl": null, "positions": null,
            }));
            Ok(())
        };
    if filter.momentum {
        include("momentum_us_equity", "Momentum US Equity", |d| d.momentum)?;
    }
    if filter.bollinger {
        include(
            "bollinger_us_equity",
            "Bollinger Reversion US Equity",
            |d| d.mean_reversion,
        )?;
    } else if filter.mean_reversion {
        include(
            "mean_reversion_us_equity",
            "Mean Reversion US Equity (legacy proxy)",
            |d| d.mean_reversion,
        )?;
    }
    if filter.trend_following {
        include(
            "trend_following_us_equity",
            "Trend Following US Equity",
            |d| d.trend_following,
        )?;
    }
    let state = json!({
        "schema_version": 2, "timestamp": obs.timestamp, "as_of": obs.session,
        "n_symbols": n, "portfolio_positions": obs.holdings(), "strategies": strategies,
    });
    atomic_replace(Path::new(path), &serde_json::to_vec_pretty(&state)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd_run::{read_paper_metrics, RiskLimits};
    use std::io::Read;

    fn fixture() -> Observation {
        Observation {
            session: "2026-03-31".parse().unwrap(),
            timestamp: "2026-04-01T01:00:00Z".parse().unwrap(),
            nav: 10_670.,
            initial_nav: 10_000.,
            day_start: 11_000.,
            peak: 11_000.,
            max_drawdown: 0.03,
            halt: "daily".into(),
            weights: vec![("AAA".into(), 0.0), ("BBB".into(), 0.05)],
        }
    }

    #[test]
    fn current_daily_loss_and_drawdown_are_exported_when_orders_are_halted() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("paper.prom");
        let path = file.to_str().unwrap();
        let oms = OrderManagementSystem::new_in_memory().unwrap();
        let store = oms.state_store().unwrap();
        let risk = RiskLimits {
            max_drawdown: 0.08,
            daily_halt: -0.03,
        };
        let session = fixture().session;
        let symbols = vec!["AAA".into()];
        assert!(Observation::read(session, &oms, &symbols, 10_670., None).is_err());
        assert!(risk
            .check(store, session, 10_000., 10_670., Some(11_000.))
            .is_err());
        let obs = Observation::read(session, &oms, &symbols, 10_670., None).unwrap();
        write_paper_metrics(path, &obs, &[0.1; 12]).unwrap();
        let saved = read_paper_metrics(path).unwrap().unwrap();
        assert_eq!((saved.cumulative, saved.daily), (-330., -0.03));
        assert!(saved.ensure_clear(10_000., risk).is_err());
        let metrics = fs::read_to_string(path).unwrap();
        for line in [
            "quant_paper_daily_pnl_dollars -330",
            "quant_paper_daily_halted 1",
            "quant_paper_drawdown_halted 0",
            "quant_paper_drawdown_current 0.03",
        ] {
            assert!(metrics.lines().any(|l| l == line), "missing {line}");
        }
        assert!(metrics.contains("quant_paper_hypothetical_sharpe_30d"));
        assert!(!metrics.contains("quant_paper_sharpe_rolling"));
        assert!(!metrics.contains("quant_paper_profit_factor"));
        assert!(risk
            .check(store, session, 10_000., 10_120., Some(11_000.))
            .is_err());
        let obs = Observation::read(session, &oms, &symbols, 10_120., None).unwrap();
        write_paper_metrics(path, &obs, &[]).unwrap();
        let updated = fs::read_to_string(path).unwrap();
        assert!(updated
            .lines()
            .any(|l| l == "quant_paper_drawdown_current 0.08"));
        assert!(updated
            .lines()
            .any(|l| l == "quant_paper_drawdown_halted 1"));
        assert!(
            Observation::read(session.succ_opt().unwrap(), &oms, &symbols, 10_120., None).is_err()
        );
        assert!(Observation::read(session, &oms, &symbols, 10_000., None).is_err());
    }

    #[test]
    fn strategy_file_distinguishes_enabled_signals_from_confirmed_holdings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run_e_state.json");
        let data = vec![
            SignalDecomposition {
                momentum: (0.7, 0.8),
                mean_reversion: (0., 0.),
                trend_following: (0., 0.),
                combined_alpha: 0.56,
            };
            2
        ];
        write_run_e_state(
            path.to_str().unwrap(),
            &fixture(),
            &data,
            &SignalFilter::parse("momentum").unwrap(),
        )
        .unwrap();
        let snapshot: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        assert_eq!(snapshot["schema_version"], 2);
        assert_eq!(snapshot["as_of"], "2026-03-31");
        assert_eq!(snapshot["timestamp"], "2026-04-01T01:00:00Z");
        assert_eq!(snapshot["portfolio_positions"], 1);
        assert_eq!(snapshot["strategies"].as_array().unwrap().len(), 1);
        let signal = &snapshot["strategies"][0];
        assert_eq!(signal["status"], "halted");
        assert_eq!(signal["signal_count"], 2);
        assert_eq!(signal["signal_confidence"], 0.8);
        assert!(signal["daily_pnl"].is_null());
        assert!(signal["positions"].is_null());
        assert!(snapshot.get("sharpe_30d").is_none());
        assert!(snapshot.get("profit_factor").is_none());
    }

    #[test]
    fn replacing_a_file_preserves_in_progress_reads_and_cleans_up_failed_writes() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("snapshot");
        atomic_replace(&file, b"old").unwrap();
        let mut prior = fs::File::open(&file).unwrap();
        atomic_replace(&file, b"new").unwrap();
        let mut old = String::new();
        prior.read_to_string(&mut old).unwrap();
        assert_eq!(old, "old");
        assert_eq!(fs::read_to_string(&file).unwrap(), "new");
        let invalid = dir.path().join("directory");
        fs::create_dir(&invalid).unwrap();
        assert!(atomic_replace(&invalid, b"ignored").is_err());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }
}
