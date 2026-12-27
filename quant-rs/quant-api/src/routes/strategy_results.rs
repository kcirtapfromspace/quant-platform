//! What every strategy would have done with the stored prices, all by the same rules.
//!
//! These are replays with play money. [`super::strategies`] has what the trading program reports.

use std::{sync::Arc, time::SystemTime};

use axum::{body::Bytes, extract::State, http::header, response::IntoResponse};
use chrono::NaiveDate;
use quant_strategy::{catalogue, replay, Book, Panel, COST};
use serde::Serialize;
use tokio::sync::Mutex;

use crate::{error::ApiResult, AppState};

/// The last answer, and the state of the price file that it was made from.
pub type Remembered = Mutex<Option<(Version, Bytes)>>;
type Version = (SystemTime, u64);

#[derive(Serialize)]
struct Results {
    start: NaiveDate,
    /// The last day with prices.
    as_of: NaiveDate,
    /// Of each trade, as a fraction of its value.
    cost: f64,
    /// The days of all `values`.
    days: Vec<NaiveDate>,
    /// Stocks without enough prices. No strategy can hold them.
    left_out: Vec<String>,
    strategies: Vec<Entry>,
}

#[derive(Serialize)]
struct Entry {
    key: &'static str,
    name: &'static str,
    rule: &'static str,
    /// Results count after this day. Those before it are hindsight.
    since: NaiveDate,
    every: usize,
    book: Option<Book>,
    /// Why there is no book.
    problem: Option<String>,
}

pub async fn get_results(State(state): State<Arc<AppState>>) -> ApiResult<impl IntoResponse> {
    let file = tokio::fs::metadata(&state.db_path).await?;
    let version = (file.modified()?, file.len());
    // Whoever comes while they are calculated waits for the same results.
    let mut remembered = state.strategy_results.lock().await;
    let answer = match &*remembered {
        Some((of, answer)) if *of == version => answer.clone(),
        _ => {
            let db_path = state.db_path.clone();
            let answer = tokio::task::spawn_blocking(move || calculate(&db_path)).await??;
            remembered.insert((version, answer.into())).1.clone()
        }
    };
    Ok(([(header::CONTENT_TYPE, "application/json")], answer))
}

fn calculate(db_path: &str) -> anyhow::Result<String> {
    let bars = quant_data::MarketDataStore::open_read_only(db_path)?.all_bars()?;
    let panel = Panel::new(&bars)?;
    drop(bars);
    let strategies = (catalogue().iter())
        .map(|strategy| {
            let (book, problem) = match replay(strategy, &panel) {
                Ok(mut book) => {
                    for value in &mut book.values {
                        *value = (*value * 1e4).round() / 1e4;
                    }
                    (Some(book), None)
                }
                Err(problem) => {
                    tracing::warn!("strategy {}: {problem:#}", strategy.key);
                    (None, Some(format!("{problem:#}")))
                }
            };
            Entry {
                key: strategy.key,
                name: strategy.name,
                rule: strategy.rule,
                since: strategy.since,
                every: strategy.every,
                book,
                problem,
            }
        })
        .collect();
    let days = panel.days().to_vec();
    Ok(serde_json::to_string(&Results {
        start: days[0],
        as_of: days[days.len() - 1],
        cost: COST,
        days,
        left_out: panel.left_out,
        strategies,
    })?)
}
