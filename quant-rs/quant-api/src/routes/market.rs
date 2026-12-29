use axum::{
    extract::{Path, Query, State},
    Json,
};
use chrono::{DateTime, Days, Local, NaiveDate, NaiveTime, TimeDelta, Timelike, Utc};
use chrono_tz::America::New_York;
use quant_data::{LatestBar, OhlcvRecord};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::Arc};

use crate::{
    alpaca::{DailyBar, Every, Prices},
    error::{ApiError, ApiResult},
    AppState,
};

/// Alpaca's free plan has prices after 15 minutes.
const DELAY: TimeDelta = TimeDelta::minutes(16);
/// A bit more than the two years for which E*TRADE says what happened.
const DAYS_BACK: u64 = 740;
const HOURS_BACK: u64 = 8;
const MOST_SYMBOLS: usize = 100;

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

#[derive(Deserialize)]
pub struct PastParams {
    /// With commas between them.
    symbols: String,
    every: Every,
}

/// What a stock cost at the end of a day or an hour.
#[derive(Debug, PartialEq, Serialize)]
pub struct Close {
    /// In milliseconds.
    pub at: i64,
    /// For a share of today.
    pub close: f64,
    /// How many shares of today one share of that day has become. Only for days.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shares: Option<f64>,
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

/// Past prices of any stocks that trade in the United States, also of those that the store does not
/// have: two years of days, or a week of hours. A stock that nobody knows is missing in the answer.
pub async fn get_past(
    State(state): State<Arc<AppState>>,
    Query(PastParams { symbols, every }): Query<PastParams>,
) -> ApiResult<Json<HashMap<String, Vec<Close>>>> {
    let mut symbols: Vec<String> = symbols
        .split(',')
        // One symbol that Alpaca does not understand would cost the answer for all of them.
        .filter(|s| (1..=10).contains(&s.len()))
        .filter(|s| s.chars().all(|c| c.is_ascii_uppercase() || c == '.'))
        .map(str::to_string)
        .collect();
    symbols.sort();
    symbols.dedup();
    if symbols.len() > MOST_SYMBOLS {
        return Err(ApiError::Refused("These are too many stocks.".into()));
    }
    if symbols.is_empty() {
        return Ok(Json(HashMap::new()));
    }
    let Some(alpaca) = state.controls.alpaca() else {
        let text = "Past prices come from Alpaca, and it is not connected.";
        return Err(ApiError::Unavailable(text.into()));
    };
    let until = Utc::now() - DELAY;
    let back = match every {
        Every::Day => DAYS_BACK,
        Every::Hour => HOURS_BACK,
    };
    let from = until.date_naive() - Days::new(back);
    let ask = |prices| alpaca.bars(&symbols, every, prices, from, until);
    let answers = match every {
        Every::Hour => ask(Prices::ForSharesOfToday)
            .await
            .map(|hours| (hours, HashMap::new())),
        Every::Day => tokio::try_join!(ask(Prices::ForSharesOfToday), ask(Prices::Paid)),
    };
    let (of_today, mut paid) = answers.map_err(|error| {
        tracing::warn!("no past prices: {error:#}");
        ApiError::Unavailable(format!("{error}."))
    })?;
    let closes = of_today.into_iter().map(|(symbol, bars)| {
        let paid = paid.remove(&symbol).unwrap_or_default();
        let closes = match every {
            Every::Day => days(&bars, &paid, until),
            Every::Hour => hours(&bars, until),
        };
        (symbol, closes)
    });
    Ok(Json(closes.collect()))
}

fn days(bars: &[DailyBar], paid: &[DailyBar], until: DateTime<Utc>) -> Vec<Close> {
    let paid: HashMap<NaiveDate, f64> = paid
        .iter()
        .map(|bar| (bar.start.date_naive(), bar.close))
        .collect();
    let closing = NaiveTime::from_hms_opt(16, 0, 0).expect("a time");
    bars.iter()
        .filter(|bar| bar.close > 0.0)
        .filter_map(|bar| {
            let day = bar.start.date_naive();
            let end = day
                .and_time(closing)
                .and_local_timezone(New_York)
                .single()?;
            Some(Close {
                at: end.with_timezone(&Utc).min(until).timestamp_millis(),
                close: bar.close,
                shares: paid.get(&day).map(|paid| four_digits(paid / bar.close)),
            })
        })
        .collect()
}

/// Both prices are rounded, so 10 for 1 comes out as 10.0003.
fn four_digits(ratio: f64) -> f64 {
    let scale = 10_f64.powi(3 - ratio.log10().floor() as i32);
    (ratio * scale).round() / scale
}

/// Only those of a session.
fn hours(bars: &[DailyBar], until: DateTime<Utc>) -> Vec<Close> {
    bars.iter()
        .filter(|bar| bar.close > 0.0)
        .filter(|bar| (9..16).contains(&bar.start.with_timezone(&New_York).hour()))
        .map(|bar| Close {
            at: (bar.start + TimeDelta::hours(1))
                .min(until)
                .timestamp_millis(),
            close: bar.close,
            shares: None,
        })
        .collect()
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
    fn a_split_is_a_round_number() {
        assert_eq!(four_digits(900.43 / 90.04), 10.0);
        assert_eq!(four_digits(1.0), 1.0);
        assert_eq!(four_digits(100.0 / 66.67), 1.5);
        assert_eq!(four_digits(0.05), 0.05);
    }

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
