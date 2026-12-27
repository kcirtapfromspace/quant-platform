use axum::{
    extract::{Path, Query, State},
    Json,
};
use chrono::Local;
use quant_data::{LatestBar, OhlcvRecord};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::{error::ApiResult, AppState};

#[derive(Deserialize)]
pub struct HistoryParams {
    range: Option<String>,
}

#[derive(Deserialize)]
pub struct OhlcvParams {
    symbol: Option<String>,
    interval: Option<String>,
}

/// OHLCV bar shaped for the frontend chart (Unix timestamps, adj_close as close).
#[derive(Serialize)]
pub struct OhlcvBarView {
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

fn range_days(range: &str) -> i64 {
    match range {
        "1mo" => 30,
        "3mo" => 90,
        "6mo" => 180,
        "1y" => 365,
        "2y" => 730,
        "5y" => 1825,
        _ => 180,
    }
}

fn interval_days(interval: &str) -> i64 {
    match interval {
        "1m" => 5,
        "5m" => 14,
        "15m" => 30,
        "1h" => 90,
        "1d" => 365,
        _ => 180,
    }
}

fn ohlcv_view_from_records(records: Vec<OhlcvRecord>) -> Vec<OhlcvBarView> {
    records
        .into_iter()
        .map(|r| {
            // The close is adjusted for dividends and splits, so the rest of the bar has to be
            // too: otherwise old bars close outside their own high and low.
            let adjust = if r.close > 0.0 {
                r.adj_close / r.close
            } else {
                1.0
            };
            OhlcvBarView {
                time: r.date.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp(),
                open: r.open * adjust,
                high: r.high * adjust,
                low: r.low * adjust,
                close: r.adj_close,
                volume: r.volume,
            }
        })
        .collect()
}

pub async fn get_history(
    State(state): State<Arc<AppState>>,
    Path(symbol): Path<String>,
    Query(params): Query<HistoryParams>,
) -> ApiResult<Json<Vec<OhlcvBarView>>> {
    let db_path = state.db_path.clone();
    let range = params.range.unwrap_or_else(|| "6mo".to_string());

    let bars = tokio::task::spawn_blocking(move || {
        let store = quant_data::MarketDataStore::open_read_only(&db_path)?;
        // Match the quote and diagnostic date on historical snapshots.
        let today = Local::now().date_naive();
        let end = store.latest_date(&symbol)?.unwrap_or(today).min(today);
        let days = range_days(&range);
        let start = end - chrono::Duration::days(days);
        let records = store.query(&symbol.to_uppercase(), start, end)?;
        Ok::<_, anyhow::Error>(ohlcv_view_from_records(records))
    })
    .await??;

    Ok(Json(bars))
}

/// The newest bar of every symbol, with the close before it.
pub async fn get_quotes(State(state): State<Arc<AppState>>) -> ApiResult<Json<Vec<LatestBar>>> {
    let db_path = state.db_path.clone();

    let quotes = tokio::task::spawn_blocking(move || {
        quant_data::MarketDataStore::open_read_only(&db_path)?.latest_bars()
    })
    .await?
    .map_err(anyhow::Error::from)?;

    Ok(Json(quotes))
}

pub async fn get_ohlcv(
    State(state): State<Arc<AppState>>,
    Query(params): Query<OhlcvParams>,
) -> ApiResult<Json<Vec<OhlcvBarView>>> {
    let db_path = state.db_path.clone();
    let symbol = params.symbol.unwrap_or_else(|| "AAPL".to_string());
    let interval = params.interval.unwrap_or_else(|| "5m".to_string());

    let bars = tokio::task::spawn_blocking(move || {
        let store = quant_data::MarketDataStore::open_read_only(&db_path)?;
        // Match the quote and diagnostic date on historical snapshots.
        let today = Local::now().date_naive();
        let end = store.latest_date(&symbol)?.unwrap_or(today).min(today);
        let days = interval_days(&interval);
        let start = end - chrono::Duration::days(days);
        let records = store.query(&symbol.to_uppercase(), start, end)?;
        Ok::<_, anyhow::Error>(ohlcv_view_from_records(records))
    })
    .await??;

    Ok(Json(bars))
}

pub async fn get_watchlist(State(state): State<Arc<AppState>>) -> ApiResult<Json<Vec<String>>> {
    let db_path = state.db_path.clone();

    let symbols = tokio::task::spawn_blocking(move || {
        let store = quant_data::MarketDataStore::open_read_only(&db_path)?;
        let mut symbols = store.symbols()?;
        symbols.sort();
        symbols.dedup();
        Ok::<_, anyhow::Error>(symbols)
    })
    .await??;

    Ok(Json(symbols))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_whole_bar_is_adjusted_like_its_close() {
        let bars = ohlcv_view_from_records(vec![OhlcvRecord {
            symbol: "AAPL".to_string(),
            date: chrono::NaiveDate::from_ymd_opt(2024, 1, 5).unwrap(),
            open: 100.0,
            high: 110.0,
            low: 90.0,
            close: 100.0,
            volume: 1000.0,
            adj_close: 50.0,
        }]);
        let bar = &bars[0];
        assert_eq!(
            [bar.open, bar.high, bar.low, bar.close, bar.volume],
            [50.0, 55.0, 45.0, 50.0, 1000.0]
        );
    }
}
