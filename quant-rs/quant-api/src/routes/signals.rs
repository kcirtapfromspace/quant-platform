//! Ranked default signal diagnostics. These are scores, never target orders.
use crate::{error::ApiResult, AppState};
use axum::{extract::State, Json};
use chrono::NaiveDate;
use quant_signals::pipeline::{Indicators, SignalFilter, DEFAULT_SIGNALS};
use serde::Serialize;
use std::sync::Arc;

const LOOKBACK: usize = 252;

#[derive(Serialize)]
pub struct SignalView {
    pub symbol: String,
    pub date: NaiveDate,
    pub as_of: NaiveDate,
    pub source: &'static str,
    pub signals: &'static str,
    pub momentum_score: f64,
    pub momentum_confidence: f64,
    pub mean_reversion_score: f64,
    pub mean_reversion_confidence: f64,
    pub trend_score: f64,
    pub trend_confidence: f64,
    pub combined_target: f64,
    pub rsi: Option<f64>,
}

pub async fn get_signals(State(state): State<Arc<AppState>>) -> ApiResult<Json<Vec<SignalView>>> {
    let db_path = state.db_path.clone();
    let views = tokio::task::spawn_blocking(move || {
        let store = quant_data::MarketDataStore::open_read_only(&db_path)?;
        let filter = SignalFilter::parse(DEFAULT_SIGNALS).map_err(anyhow::Error::msg)?;
        let panel = store.recent_bars((LOOKBACK * 2) as i64)?;
        let today = chrono::Utc::now().date_naive();
        let mut views = Vec::new();
        for history in panel.chunk_by(|a, b| a.symbol == b.symbol) {
            let bars = &history[..history.partition_point(|b| b.date <= today)];
            let Some(last) = bars.last() else { continue };
            let closes: Vec<_> = bars[bars.len().saturating_sub(LOOKBACK + 1)..]
                .iter()
                .map(|b| b.adj_close)
                .collect();
            if closes.len() < LOOKBACK || !closes.iter().all(|v| v.is_finite() && *v > 0.) {
                continue;
            }
            let indicators = Indicators::new(&closes);
            let Some(d) = indicators.at(closes.len() - 1, &filter) else {
                continue;
            };
            views.push(SignalView {
                symbol: last.symbol.clone(),
                date: last.date,
                as_of: last.date,
                source: "default_signal_diagnostic",
                signals: DEFAULT_SIGNALS,
                momentum_score: d.momentum.0,
                momentum_confidence: d.momentum.1,
                mean_reversion_score: d.mean_reversion.0,
                mean_reversion_confidence: d.mean_reversion.1,
                trend_score: d.trend_following.0,
                trend_confidence: d.trend_following.1,
                combined_target: d.combined_alpha,
                rsi: indicators.latest_rsi(),
            });
        }
        views.sort_by(|a, b| b.combined_target.abs().total_cmp(&a.combined_target.abs()));
        Ok::<_, anyhow::Error>(views)
    })
    .await??;
    Ok(Json(views))
}
