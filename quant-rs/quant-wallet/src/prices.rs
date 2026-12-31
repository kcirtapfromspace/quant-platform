//! Prices from Coinbase: the hours that the wallet's rule decides with and that show whether a price
//! broke out, and the price of now, which every swap on Uniswap is measured against.

use std::{collections::BTreeMap, time::Duration};

use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Utc};
use quant_strategy::{
    coins::COINS,
    hourly::{Hour, HOURS_NEEDED},
};
use serde::Deserialize;
use tokio::time::sleep;

pub const COINBASE: &str = "https://api.exchange.coinbase.com";
/// In milliseconds.
pub const HOUR: i64 = 3_600_000;
/// Coinbase sends at most this many hours at once.
const AT_ONCE: i64 = 300;
/// In hours. Coinbase is closed for a while now and then.
const LONGEST_BREAK: usize = 12;
const PAUSE: Duration = Duration::from_millis(150);
/// In seconds.
const OLDEST_PRICE: i64 = 60;

pub struct Coinbase {
    http: reqwest::Client,
    address: String,
}

#[derive(Deserialize)]
struct Ticker {
    bid: String,
    ask: String,
    time: DateTime<Utc>,
}

impl Coinbase {
    pub fn new(address: String) -> Result<Self> {
        let http = quant_crypto_egress::client(&[&address])?
            .timeout(Duration::from_secs(20))
            // Coinbase refuses requests without a name.
            .user_agent("price-history")
            .build()?;
        Ok(Self { http, address })
    }

    async fn get(&self, page: &str) -> Result<reqwest::Response> {
        let answer = self.http.get(page).send().await;
        (answer.and_then(reqwest::Response::error_for_status)).context("Coinbase does not answer")
    }

    /// The price of each of [`COINS`] in dollars, now.
    pub async fn now(&self) -> Result<[f64; COINS.len()]> {
        let mut prices = [0.0; COINS.len()];
        for (price, symbol) in prices.iter_mut().zip(COINS) {
            let page = format!("{}/products/{symbol}-USD/ticker", self.address);
            let answer = self.get(&page).await?;
            let Ticker { bid, ask, time } = answer.json().await?;
            let (bid, ask): (f64, f64) = (bid.parse()?, ask.parse()?);
            ensure!(
                bid > 0.0 && ask >= bid && ask / bid < 1.005,
                "Coinbase has no clear price for {symbol}"
            );
            ensure!(
                (Utc::now() - time).num_seconds().abs() <= OLDEST_PRICE,
                "Coinbase's price for {symbol} is old"
            );
            *price = (bid + ask) / 2.0;
        }
        Ok(prices)
    }

    /// The hours of a coin that both rules need. The last one ended at `end`, in milliseconds.
    pub async fn hours(&self, symbol: &str, end: i64) -> Result<Vec<Hour>> {
        let first = end - HOURS_NEEDED as i64 * HOUR;
        let (mut hours, mut from) = (BTreeMap::new(), first);
        while from < end {
            let to = (from + (AT_ONCE - 1) * HOUR).min(end - HOUR);
            let [start, stop] = [from, to].map(|time| {
                let time = DateTime::from_timestamp_millis(time).unwrap_or_default();
                time.format("%Y-%m-%dT%H:%M:%SZ").to_string()
            });
            let page = format!(
                "{}/products/{symbol}-USD/candles?granularity=3600&start={start}&end={stop}",
                self.address
            );
            let answer = self.get(&page).await?;
            // Time, low, high, open, close, and the volume in coins.
            for [time, low, high, _, close, volume] in answer.json::<Vec<[f64; 6]>>().await? {
                let hour = Hour {
                    high,
                    low,
                    close,
                    volume: volume * close,
                };
                hours.insert(time as i64 * 1000, hour);
            }
            from = to + HOUR;
            sleep(PAUSE).await;
        }
        unbroken(&hours, first, end).with_context(|| format!("the hourly prices of {symbol}"))
    }
}

/// Every hour between two times. In one that Coinbase leaves out, the price stays and nothing is
/// traded. But the last one, with which a rule decides, must be there.
fn unbroken(hours: &BTreeMap<i64, Hour>, first: i64, end: i64) -> Result<Vec<Hour>> {
    ensure!(hours.contains_key(&(end - HOUR)), "the last one is missing");
    let (mut all, mut gap): (Vec<Hour>, _) = (Vec::with_capacity(HOURS_NEEDED), 0);
    for time in (first..end).step_by(HOUR as usize) {
        let hour = match hours.get(&time) {
            Some(hour) => {
                gap = 0;
                *hour
            }
            None => {
                gap += 1;
                let close = all.last().context("the first one is missing")?.close;
                Hour {
                    high: close,
                    low: close,
                    close,
                    volume: 0.0,
                }
            }
        };
        ensure!(gap <= LONGEST_BREAK, "too many are missing");
        ensure!(
            hour.low > 0.0
                && (hour.low..=hour.high).contains(&hour.close)
                && hour.high.is_finite()
                && hour.volume >= 0.0,
            "one is impossible"
        );
        all.push(hour);
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_hour_that_is_left_out_keeps_the_price_but_the_last_one_must_be_there() {
        let hour = |close: f64| Hour {
            high: close,
            low: close,
            close,
            volume: 1.0,
        };
        let look = |there: &[i64], hours: i64| {
            let there = there.iter().map(|n| (n * HOUR, hour(1.0 + *n as f64)));
            let hours = unbroken(&there.collect(), 0, hours * HOUR)?;
            anyhow::Ok(hours.iter().map(|hour| hour.close).collect::<Vec<_>>())
        };
        assert_eq!(look(&[0, 1, 3], 4).unwrap(), [1.0, 2.0, 2.0, 4.0]);
        assert_eq!(look(&[0, 13], 14).unwrap().len(), 14);
        assert!(look(&[0, 14], 15).is_err());
        assert!(look(&[0, 1, 2], 4).is_err() && look(&[1, 2, 3], 4).is_err());
        assert!(look(&[-1, 0], 1).is_ok(), "the price must be above 0");
        let broken = BTreeMap::from([(0, hour(f64::NAN))]);
        assert!(unbroken(&broken, 0, HOUR).is_err());
    }
}
