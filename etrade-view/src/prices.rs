//! What stocks cost, now and in the last two years, for the times without a login at E*TRADE.
//!
//! They come from the dashboard's own server, through the gate. The gate lets this one question
//! through and nothing else, so this program needs no key for it.

use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, PoisonError, RwLock},
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use chrono::{DateTime, NaiveDate, Utc};
use chrono_tz::America::New_York;
use reqwest::Url;
use serde::Deserialize;
use tracing::warn;

const PATIENCE: Duration = Duration::from_secs(60);
// In milliseconds.
const MINUTE: i64 = 60_000;
const HOURS_ARE_GOOD_FOR: i64 = 10 * MINUTE;
const DAYS_ARE_GOOD_FOR: i64 = 6 * 60 * MINUTE;
const AFTER_A_PROBLEM: i64 = 2 * MINUTE;
/// A stock that has not traded for longer than this has no price.
const OLDEST: i64 = 10 * 24 * 60 * MINUTE;

/// At the end of a day or an hour.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Close {
    pub at: i64,
    /// For a share of today.
    pub close: f64,
    /// How many shares of today one share of that day has become.
    pub shares: Option<f64>,
}

/// The oldest first, by symbol.
pub type Closes = HashMap<String, Vec<Close>>;

/// Two years of days, and a week of hours.
#[derive(Clone, Debug, Default)]
pub struct Known {
    pub days: Arc<Closes>,
    pub hours: Arc<Closes>,
}

#[derive(Default)]
struct State {
    known: Known,
    symbols: BTreeSet<String>,
    days_from: i64,
    hours_from: i64,
    /// Not before this time.
    next: i64,
}

pub struct Prices {
    http: reqwest::Client,
    address: Url,
    state: RwLock<State>,
}

impl Prices {
    pub fn new(address: &str) -> Result<Self> {
        Ok(Self {
            http: reqwest::Client::builder()
                .no_proxy()
                .timeout(PATIENCE)
                .build()?,
            address: address.parse().context("PRICES is not an address")?,
            state: RwLock::default(),
        })
    }

    #[cfg(test)]
    pub fn made_up(known: Known) -> Self {
        let prices = Self::new("http://nowhere").unwrap();
        prices.state.write().unwrap().known = known;
        prices.state.write().unwrap().next = i64::MAX;
        prices
    }

    pub fn known(&self) -> Known {
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        state.known.clone()
    }

    /// Asks for what is missing or old. After a problem the last prices stay, with their times.
    pub async fn refresh(&self, symbols: BTreeSet<String>, now: i64) {
        let (days, hours) = {
            let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
            let new = !symbols.is_subset(&state.symbols);
            if symbols.is_empty() || now < state.next {
                return;
            }
            (
                new || now - state.days_from > DAYS_ARE_GOOD_FOR
                    || day_of(now) != day_of(state.days_from),
                new || now - state.hours_from > HOURS_ARE_GOOD_FOR,
            )
        };
        if !days && !hours {
            return;
        }
        let found = async {
            let days = match days {
                true => Some(self.ask(&symbols, "day").await?),
                false => None,
            };
            anyhow::Ok((days, self.ask(&symbols, "hour").await?))
        };
        let found = found.await;
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        match found {
            Ok((days, hours)) => {
                if let Some(days) = days {
                    state.known.days = Arc::new(days);
                    state.days_from = now;
                }
                state.known.hours = Arc::new(hours);
                state.hours_from = now;
                state.symbols = symbols;
            }
            Err(error) => {
                warn!("no prices: {error:#}");
                state.next = now + AFTER_A_PROBLEM;
            }
        }
    }

    async fn ask(&self, symbols: &BTreeSet<String>, every: &str) -> Result<Closes> {
        let mut address = self.address.clone();
        let symbols: Vec<&str> = symbols.iter().map(String::as_str).collect();
        address
            .query_pairs_mut()
            .append_pair("symbols", &symbols.join(","))
            .append_pair("every", every);
        let answer = self.http.get(address).send().await;
        let answer = answer.map_err(reqwest::Error::without_url)?;
        ensure!(answer.status().is_success(), "error {}", answer.status());
        let text = answer.text().await.map_err(reqwest::Error::without_url)?;
        let mut closes: Closes = serde_json::from_str(&text)?;
        for closes in closes.values_mut() {
            closes.retain(|c| c.close.is_finite() && c.close > 0.0);
            closes.sort_by_key(|c| c.at);
        }
        Ok(closes)
    }
}

impl Known {
    /// The last price until then.
    pub fn at(&self, symbol: &str, at: i64) -> Option<Close> {
        let last = |closes: &Closes| {
            let closes = closes.get(symbol)?;
            let next = closes.partition_point(|c| c.at <= at);
            closes.get(next.checked_sub(1)?).copied()
        };
        let found = [last(&self.hours), last(&self.days)];
        let newest = found.into_iter().flatten().max_by_key(|c| c.at)?;
        Some(newest).filter(|c| at - c.at <= OLDEST)
    }

    /// The price at the end of the last day before that one.
    pub fn before(&self, symbol: &str, day: NaiveDate) -> Option<f64> {
        let closes = self.days.get(symbol)?;
        let next = closes.partition_point(|c| day_of(c.at) < day);
        Some(closes[next.checked_sub(1)?].close)
    }

    /// How many shares of today one share of that day has become. 1 without a split.
    pub fn shares(&self, symbol: &str, day: NaiveDate) -> f64 {
        let closes = self.days.get(symbol).map_or(&[][..], Vec::as_slice);
        let next = closes.partition_point(|c| day_of(c.at) < day);
        // A split is there from the morning on, so a day without prices belongs to the next one.
        let ratio = closes.get(next).and_then(|c| c.shares);
        ratio.unwrap_or(1.0)
    }

    /// The end of each day, and of each hour in the days for which there are hours.
    pub fn times(&self) -> Vec<i64> {
        let hours: BTreeSet<i64> = self.hours.values().flatten().map(|c| c.at).collect();
        let first = hours.first().map(|at| day_of(*at));
        let days = self.days.values().flatten().map(|c| c.at);
        let days = days.filter(|at| first.is_none_or(|first| day_of(*at) < first));
        let mut times: BTreeSet<i64> = days.collect();
        times.extend(hours);
        times.into_iter().collect()
    }
}

/// The day in New York.
pub fn day_of(at: i64) -> NaiveDate {
    let time = DateTime::<Utc>::from_timestamp_millis(at).unwrap_or_default();
    time.with_timezone(&New_York).date_naive()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: i64 = 24 * 60 * MINUTE;
    /// 16:00 in New York on Monday, 28 December 2026.
    const MONDAY: i64 = 1_798_491_600_000;

    fn close(at: i64, close: f64, shares: Option<f64>) -> Close {
        Close { at, close, shares }
    }

    #[test]
    fn finds_the_last_price_until_then() {
        let days = vec![
            close(MONDAY - 3 * DAY, 10.0, Some(2.0)),
            close(MONDAY, 12.0, Some(1.0)),
        ];
        let hours = vec![
            close(MONDAY - 60 * MINUTE, 11.0, None),
            close(MONDAY, 12.0, None),
        ];
        let known = Known {
            days: Arc::new([("AAA".into(), days)].into()),
            hours: Arc::new([("AAA".into(), hours)].into()),
        };
        let price = |at| known.at("AAA", at).map(|c| c.close);
        assert_eq!(price(MONDAY - 4 * DAY), None);
        assert_eq!(price(MONDAY - DAY), Some(10.0));
        assert_eq!(price(MONDAY - MINUTE), Some(11.0));
        assert_eq!(price(MONDAY + DAY), Some(12.0));
        assert_eq!(price(MONDAY + 11 * DAY), None);
        assert_eq!(known.before("AAA", day_of(MONDAY)), Some(10.0));
        assert_eq!(known.before("AAA", day_of(MONDAY - 3 * DAY)), None);
        let shares = |at| known.shares("AAA", day_of(at));
        assert_eq!(
            [
                shares(MONDAY - 3 * DAY),
                shares(MONDAY - 2 * DAY),
                shares(MONDAY + DAY)
            ],
            [2.0, 1.0, 1.0]
        );
        assert_eq!(
            known.times(),
            [MONDAY - 3 * DAY, MONDAY - 60 * MINUTE, MONDAY]
        );
    }

    #[tokio::test]
    async fn asks_once_and_again_when_there_is_something_new() {
        use axum::{extract::RawQuery, routing::get, Json, Router};
        use std::sync::Mutex;
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = asked.clone();
        let answer = move |RawQuery(query): RawQuery| async move {
            seen.lock().unwrap().push(query.unwrap());
            Json(serde_json::json!({ "AAA": [{ "at": MONDAY, "close": 5.0 }] }))
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}/prices", listener.local_addr().unwrap());
        let app = Router::new().route("/prices", get(answer));
        tokio::spawn(async move { axum::serve(listener, app).await });
        let prices = Prices::new(&address).unwrap();
        let set = |all: &[&str]| all.iter().map(|s| (*s).to_owned()).collect::<BTreeSet<_>>();
        let count = || std::mem::take(&mut *asked.lock().unwrap()).len();

        prices.refresh(set(&[]), MONDAY).await;
        assert_eq!(count(), 0);
        prices.refresh(set(&["AAA", "BRK.B"]), MONDAY).await;
        assert_eq!(
            *asked.lock().unwrap(),
            [
                "symbols=AAA%2CBRK.B&every=day",
                "symbols=AAA%2CBRK.B&every=hour"
            ]
        );
        count();
        assert_eq!(prices.known().at("AAA", MONDAY).unwrap().close, 5.0);
        prices.refresh(set(&["AAA"]), MONDAY + MINUTE).await;
        assert_eq!(count(), 0);
        prices.refresh(set(&["AAA"]), MONDAY + 11 * MINUTE).await;
        assert_eq!(count(), 1, "only the hours are old");
        prices
            .refresh(set(&["AAA", "CCC"]), MONDAY + 12 * MINUTE)
            .await;
        assert_eq!(count(), 2);
        prices
            .refresh(set(&["AAA"]), MONDAY + 9 * 60 * MINUTE)
            .await;
        assert_eq!(count(), 2, "a new day in New York");
    }
}
