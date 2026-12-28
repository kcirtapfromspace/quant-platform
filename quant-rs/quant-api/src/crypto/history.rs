//! Daily prices from before GMX has any. The strategies look back further than GMX does.
//!
//! They come from Coinbase once, and stay in the file of the account: the past does not change.

use std::{collections::BTreeMap, collections::HashMap, path::Path, time::Duration};

use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Days, NaiveDate};
use quant_strategy::coins::{Closes, COINS, FIRST_DAY};
use rusqlite::{params, Connection};
use tokio::time::sleep;
use tracing::{info, warn};

use crate::gmx::Candle;

pub(super) const COINBASE: &str = "https://api.exchange.coinbase.com";
/// GMX has prices from this day on.
const GMX_BEGINS: NaiveDate = NaiveDate::from_ymd_opt(2021, 10, 25).expect("a valid day");
/// Coinbase sends at most this many days at once.
const DAYS_AT_ONCE: u64 = 300;
/// Coinbase had no price for ETH on a few of its first days. More than this is a broken history.
const LONGEST_GAP: usize = 3;
const PAUSE: Duration = Duration::from_millis(200);
const PAUSE_AFTER_TROUBLE: Duration = Duration::from_secs(60);

const TABLE: &str = "CREATE TABLE IF NOT EXISTS earlier_days (
    symbol TEXT NOT NULL, day TEXT NOT NULL, close REAL NOT NULL, PRIMARY KEY (symbol, day)
);";

type Prices = BTreeMap<NaiveDate, f64>;
pub(super) type Earlier = HashMap<String, Prices>;

/// Reads the prices from the file, or from Coinbase the first time. Tries until it has them.
pub(super) async fn fetch(address: Option<String>, path: &Path) -> Earlier {
    let address = address.unwrap_or_else(|| COINBASE.into());
    let mut told = false;
    loop {
        match read_or_ask(&address, path).await {
            Ok(earlier) => return earlier,
            Err(error) if !told => {
                warn!("no earlier prices for the crypto strategies yet: {error:#}");
                told = true;
            }
            Err(_) => {}
        }
        sleep(PAUSE_AFTER_TROUBLE).await;
    }
}

async fn read_or_ask(address: &str, path: &Path) -> Result<Earlier> {
    let mut earlier = Earlier::new();
    for symbol in COINS {
        let mut days = read(path, symbol)?;
        if days.is_empty() {
            days = ask(address, symbol).await?;
            write(path, symbol, &days)?;
            info!("fetched {} earlier prices for {symbol}", days.len());
        }
        earlier.insert(symbol.into(), days);
    }
    Ok(earlier)
}

async fn ask(address: &str, symbol: &str) -> Result<Prices> {
    let http = quant_crypto_egress::client(&[address])?
        .timeout(Duration::from_secs(20))
        // Coinbase refuses requests without a name.
        .user_agent("price-history")
        .build()?;
    let mut days = Prices::new();
    let mut first = FIRST_DAY;
    while first < GMX_BEGINS {
        let last = (first + Days::new(DAYS_AT_ONCE - 1)).min(GMX_BEGINS - Days::new(1));
        let page = format!(
            "{address}/products/{symbol}-USD/candles?granularity=86400\
             &start={first}T00:00:00Z&end={last}T00:00:00Z"
        );
        let answer = http.get(page).send().await?.error_for_status()?;
        // Time, low, high, open, close, volume.
        for [time, _, _, _, close, _] in answer.json::<Vec<[f64; 6]>>().await? {
            let day = date(time as i64)?;
            if (first..=last).contains(&day) {
                days.insert(day, close);
            }
        }
        first = last + Days::new(1);
        sleep(PAUSE).await;
    }
    // Checked before they are stored, because they are never asked for again.
    fill(&days, FIRST_DAY, GMX_BEGINS - Days::new(1))
        .with_context(|| format!("the earlier prices of {symbol}"))?;
    Ok(days)
}

fn date(seconds: i64) -> Result<NaiveDate> {
    let time = DateTime::from_timestamp(seconds, 0).context("an impossible time")?;
    Ok(time.date_naive())
}

fn read(path: &Path, symbol: &str) -> Result<Prices> {
    let file = Connection::open(path)?;
    file.execute_batch(TABLE)?;
    let mut query = file.prepare("SELECT day, close FROM earlier_days WHERE symbol = ?1")?;
    let days = query.query_map([symbol], |row| Ok((row.get::<_, String>(0)?, row.get(1)?)))?;
    days.map(|day| {
        let (day, close) = day?;
        Ok((day.parse()?, close))
    })
    .collect()
}

fn write(path: &Path, symbol: &str, days: &Prices) -> Result<()> {
    let mut file = Connection::open(path)?;
    let change = file.transaction()?;
    for (day, close) in days {
        change.execute(
            "INSERT INTO earlier_days VALUES (?1, ?2, ?3)",
            params![symbol, day.to_string(), close],
        )?;
    }
    Ok(change.commit()?)
}

/// A price for every day. A day without one keeps the price of the day before.
fn fill(days: &Prices, first: NaiveDate, last: NaiveDate) -> Result<Vec<f64>> {
    let (mut prices, mut close, mut missing) = (Vec::new(), None, 0);
    for day in first.iter_days().take_while(|day| *day <= last) {
        missing = if days.contains_key(&day) {
            0
        } else {
            missing + 1
        };
        close = days.get(&day).copied().or(close);
        let price = close.with_context(|| format!("there is no price for {day}"))?;
        ensure!(missing <= LONGEST_GAP, "there are no prices around {day}");
        ensure!(
            price.is_finite() && price > 0.0,
            "the price of {day} is impossible"
        );
        prices.push(price);
    }
    Ok(prices)
}

/// The closes of all finished days: the earlier ones, and then those of GMX.
pub(super) fn closes(
    earlier: &Earlier,
    gmx: &HashMap<&'static str, Vec<Candle>>,
) -> Result<Closes> {
    let mut last = None;
    let mut all = Vec::new();
    for symbol in COINS {
        let mut days = earlier
            .get(symbol)
            .with_context(|| format!("no earlier prices for {symbol}"))?
            .clone();
        let candles = gmx
            .get(symbol)
            .with_context(|| format!("no prices for {symbol}"))?;
        // The last one is not finished.
        let (today, finished) = candles.split_last().context("GMX sent no days")?;
        for candle in finished {
            let day = date(candle.time)?;
            if day >= GMX_BEGINS {
                days.insert(day, candle.close);
            }
        }
        let until = date(today.time)? - Days::new(1);
        ensure!(
            *last.get_or_insert(until) == until,
            "GMX's days do not end together"
        );
        all.push(days);
    }
    let last = last.context("there are no coins")?;
    let closes = (all.iter().map(|days| fill(days, FIRST_DAY, last))).collect::<Result<_>>()?;
    Ok(Closes {
        days: FIRST_DAY
            .iter_days()
            .take_while(|day| *day <= last)
            .collect(),
        closes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(text: &str) -> NaiveDate {
        text.parse().unwrap()
    }

    #[test]
    fn a_short_gap_keeps_the_last_price_and_a_long_one_is_refused() {
        let mut days = Prices::from([(day("2020-01-01"), 1.0), (day("2020-01-05"), 5.0)]);
        let all = |days: &Prices| fill(days, day("2020-01-01"), day("2020-01-05"));
        assert_eq!(all(&days).unwrap(), [1.0, 1.0, 1.0, 1.0, 5.0]);
        assert!(fill(&days, day("2019-12-31"), day("2020-01-05")).is_err());
        assert!(fill(&days, day("2020-01-01"), day("2020-01-09")).is_err());
        days.insert(day("2020-01-02"), 0.0);
        assert!(all(&days).is_err());
    }

    #[test]
    fn gmx_continues_the_earlier_prices_without_today() {
        let earlier: Prices = (FIRST_DAY.iter_days().take_while(|day| *day < GMX_BEGINS))
            .map(|day| (day, 10.0))
            .collect();
        let earlier = Earlier::from(COINS.map(|symbol| (symbol.into(), earlier.clone())));
        let candles = |days: u64| -> Vec<Candle> {
            (0..days)
                .map(|n| Candle {
                    time: (GMX_BEGINS + Days::new(n))
                        .and_time(Default::default())
                        .and_utc()
                        .timestamp(),
                    open: 0.0,
                    high: 0.0,
                    low: 0.0,
                    close: 20.0 + n as f64,
                })
                .collect()
        };
        let mut gmx = HashMap::from(COINS.map(|symbol| (symbol, candles(3))));
        let all = closes(&earlier, &gmx).unwrap();
        assert_eq!(all.days.last(), Some(&day("2021-10-26")));
        for closes in &all.closes {
            assert_eq!(closes.len(), all.days.len());
            assert_eq!(closes[closes.len() - 3..], [10.0, 20.0, 21.0]);
        }
        // One coin is a day behind the other, just after midnight.
        gmx.insert(COINS[1], candles(2));
        assert!(closes(&earlier, &gmx).is_err());
    }
}
