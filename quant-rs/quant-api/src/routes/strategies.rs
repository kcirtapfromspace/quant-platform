//! Strategy summaries come only from the runner's last published snapshot.
//! The runner trades a single combined portfolio, so holdings and P&L cannot
//! yet be attributed to its individual signals.

use std::{collections::HashSet, ffi::OsString, path::PathBuf, sync::Arc};

use anyhow::{ensure, Context};
use axum::{extract::State, Json};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};

use crate::{error::ApiResult, AppState};

#[derive(Serialize)]
pub struct StrategyStateView {
    pub strategy_key: String,
    pub name: String,
    pub status: String,
    pub regime: String,
    pub signal_confidence: f64,
    pub daily_pnl: Option<f64>,
    pub positions: Option<usize>,
    pub category: String,
    /// Number of symbols with a positive confidence-weighted score over 0.05.
    pub signal_count: usize,
    pub n_symbols: usize,
    /// Count for the combined portfolio, never per-strategy attribution.
    pub portfolio_positions: Option<usize>,
    pub source: &'static str,
    pub as_of: Option<NaiveDate>,
    pub generated_at: DateTime<Utc>,
}

#[derive(Deserialize)]
struct Snapshot {
    schema_version: Option<u32>,
    timestamp: DateTime<Utc>,
    as_of: Option<NaiveDate>,
    n_symbols: usize,
    portfolio_positions: Option<usize>,
    strategies: Vec<Signal>,
}

#[derive(Deserialize)]
struct Signal {
    strategy_key: String,
    name: String,
    status: String,
    regime: String,
    signal_confidence: f64,
    category: String,
    signal_count: Option<usize>,
    // An earlier writer called the signal count "positions". Its daily_pnl
    // was always a placeholder zero and is intentionally never deserialized.
    positions: Option<usize>,
}

fn decode_snapshot(data: &[u8]) -> anyhow::Result<Vec<StrategyStateView>> {
    let snapshot: Snapshot = serde_json::from_slice(data)?;
    let (source, as_of, portfolio_positions) = match snapshot.schema_version {
        None => ("run_e_state_legacy", None, None),
        Some(2) => {
            let date = snapshot.as_of.context("missing strategy session")?;
            let count = snapshot
                .portfolio_positions
                .context("missing holdings count")?;
            ensure!(count <= snapshot.n_symbols, "invalid holdings count");
            ("run_e_state", Some(date), Some(count))
        }
        Some(_) => anyhow::bail!("unknown strategy snapshot version"),
    };
    let mut keys = HashSet::new();
    let mut views = Vec::new();
    for signal in snapshot.strategies {
        // Version 1 manufactured a halted zero-confidence record for each
        // disabled signal. Only its enabled signals represent observations.
        if snapshot.schema_version.is_none() && signal.status == "halted" {
            continue;
        }
        let signal_count = if snapshot.schema_version.is_none() {
            signal.positions
        } else {
            signal.signal_count
        }
        .context("missing signal count")?;
        ensure!(
            !signal.strategy_key.trim().is_empty()
                && keys.insert(signal.strategy_key.clone())
                && !signal.name.trim().is_empty()
                && snapshot.n_symbols > 0
                && signal_count <= snapshot.n_symbols
                && (0.0..=1.0).contains(&signal.signal_confidence),
            "invalid or duplicate strategy observation"
        );
        views.push(StrategyStateView {
            strategy_key: signal.strategy_key,
            name: signal.name,
            status: signal.status,
            regime: signal.regime,
            signal_confidence: signal.signal_confidence,
            daily_pnl: None,
            positions: None,
            category: signal.category,
            signal_count,
            n_symbols: snapshot.n_symbols,
            portfolio_positions,
            source,
            as_of,
            generated_at: snapshot.timestamp,
        });
    }
    Ok(views)
}

fn snapshot_path(metrics_file: &str, override_path: Option<OsString>) -> PathBuf {
    override_path
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(metrics_file).with_file_name("run_e_state.json"))
}

async fn read_snapshot(path: PathBuf) -> anyhow::Result<Vec<StrategyStateView>> {
    let data = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).context("strategy snapshot unavailable"),
    };
    decode_snapshot(&data).context("invalid strategy snapshot")
}

pub async fn get_strategies(
    State(state): State<Arc<AppState>>,
) -> ApiResult<Json<Vec<StrategyStateView>>> {
    let path = snapshot_path(&state.metrics_file, state.strategy_file.clone());
    Ok(Json(read_snapshot(path).await?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn snapshot() -> Value {
        json!({
            "schema_version": 2,
            "timestamp": "2026-04-01T01:00:00Z",
            "as_of": "2026-03-31",
            "n_symbols": 8,
            "portfolio_positions": 5,
            "strategies": [{
                "strategy_key": "momentum_us_equity", "name": "Momentum US Equity",
                "status": "active", "regime": "bull", "signal_confidence": 0.43,
                "category": "Time-series", "daily_pnl": null, "positions": null,
                "signal_count": 3,
            }],
        })
    }

    #[tokio::test]
    async fn missing_file_is_empty_and_later_publication_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let metrics = dir.path().join("metrics.prom");
        let path = snapshot_path(metrics.to_str().unwrap(), None);
        assert_eq!(path, dir.path().join("run_e_state.json"));
        assert!(read_snapshot(path.clone()).await.unwrap().is_empty());
        std::fs::write(&path, snapshot().to_string()).unwrap();
        let rows = read_snapshot(path.clone()).await.unwrap();
        let view = serde_json::to_value(&rows).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(view[0]["source"], "run_e_state");
        assert_eq!(view[0]["as_of"], "2026-03-31");
        assert_eq!(view[0]["generated_at"], "2026-04-01T01:00:00Z");
        assert_eq!(view[0]["portfolio_positions"], 5);
        assert_eq!(view[0]["signal_count"], 3);
        assert_eq!(view[0]["daily_pnl"], Value::Null);
        assert_eq!(view[0]["positions"], Value::Null);
        std::fs::write(&path, b"{").unwrap();
        assert!(read_snapshot(path).await.is_err());
    }

    #[test]
    fn legacy_zeros_are_never_treated_as_observed_pnl_or_holdings() {
        let mut legacy = snapshot();
        let state = legacy.as_object_mut().unwrap();
        for key in ["schema_version", "as_of", "portfolio_positions"] {
            state.remove(key);
        }
        let signal = &mut state["strategies"][0];
        signal["daily_pnl"] = json!(0.0);
        signal["positions"] = json!(3);
        signal.as_object_mut().unwrap().remove("signal_count");
        let rows = decode_snapshot(legacy.to_string().as_bytes()).unwrap();
        assert_eq!(rows[0].source, "run_e_state_legacy");
        assert_eq!(rows[0].daily_pnl, None);
        assert_eq!(rows[0].positions, None);
        assert_eq!(rows[0].signal_count, 3);
        assert_eq!(rows[0].portfolio_positions, None);
        assert_eq!(rows[0].as_of, None);
    }

    #[test]
    fn override_wins_and_invalid_counts_or_duplicate_keys_are_rejected() {
        assert_eq!(
            snapshot_path("m.prom", Some("specific.json".into())),
            PathBuf::from("specific.json")
        );
        assert_eq!(
            snapshot_path("m.prom", Some("".into())),
            PathBuf::from("run_e_state.json")
        );
        let mut invalid = snapshot();
        invalid["strategies"][0]["signal_count"] = json!(9);
        assert!(decode_snapshot(invalid.to_string().as_bytes()).is_err());
        let mut duplicate = snapshot();
        let rows = duplicate["strategies"].as_array_mut().unwrap();
        rows.push(rows[0].clone());
        assert!(decode_snapshot(duplicate.to_string().as_bytes()).is_err());
    }
}
