//! Hourly prices and volume from Coinbase, for the rules that decide every hour. GMX tells no
//! volume.
//!
//! They are fetched anew after a start, and after that once in an hour.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use anyhow::{ensure, Context, Result};
use chrono::DateTime;
use quant_strategy::hourly::{Hour, HOURLY_COINS, HOURS_NEEDED};
use serde::Serialize;
use tokio::time::sleep;
use tracing::{info, warn};

use super::{history::COINBASE, now};

/// In milliseconds.
pub(super) const HOUR: i64 = 3_600_000;
/// Coinbase sends at most this many hours at once.
const AT_ONCE: i64 = 300;
/// Coinbase is closed for an hour now and then. More than this is a broken history.
const LONGEST_GAP: i64 = 12;
/// An hour needs a moment to be complete.
const AFTER_THE_HOUR: i64 = 20_000;
/// Between two questions about the same coin. Coinbase answers about ten questions in a second.
const PAUSE: Duration = Duration::from_millis(300);
const NOT_YET: Duration = Duration::from_secs(15);
const PAUSE_AFTER_TROUBLE: Duration = Duration::from_secs(60);
/// What the chart of a moment shows.
const SHOWN: usize = 14 * 24;

/// Finished hours, without a gap.
#[derive(Clone, Debug)]
pub(super) struct Hours {
    /// When the last one ended.
    pub end: i64,
    /// A list for each of [`HOURLY_COINS`], all of the same length.
    pub coins: [Vec<Hour>; HOURLY_COINS.len()],
}

/// One hour for a chart.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct HourBar {
    /// When it began, in seconds.
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

impl Hours {
    /// How many there are of each coin.
    pub fn len(&self) -> usize {
        self.coins[0].len()
    }

    /// The position of the hour that ended then.
    pub fn at(&self, end: i64) -> Option<usize> {
        let back = usize::try_from((self.end - end) / HOUR).ok()?;
        (self.len()).checked_sub(1 + back)
    }

    pub fn bars(&self, symbol: &str) -> Option<Vec<HourBar>> {
        let coin = HOURLY_COINS.iter().position(|coin| *coin == symbol)?;
        let hours = &self.coins[coin];
        let first = hours.len().saturating_sub(SHOWN).max(1);
        let bars = (first..hours.len()).map(|i| {
            let Hour {
                high,
                low,
                close,
                volume,
            } = hours[i];
            HourBar {
                time: (self.end - (hours.len() - i) as i64 * HOUR) / 1000,
                // Trading never stops, so an hour begins where the last one ended.
                open: hours[i - 1].close,
                high: high.max(hours[i - 1].close),
                low: low.min(hours[i - 1].close),
                close,
                volume,
            }
        });
        Some(bars.collect())
    }

    /// The same with newer ones, and without those that no rule needs any more.
    fn with(&self, news: Self) -> Self {
        let mut coins = self.coins.clone();
        for (all, news) in coins.iter_mut().zip(news.coins) {
            all.extend(news);
            all.drain(..all.len().saturating_sub(HOURS_NEEDED));
        }
        Self {
            end: news.end,
            coins,
        }
    }
}

/// Tells about every new hour, for as long as this server runs.
pub(super) async fn follow(address: Option<String>, tell: impl Fn(Arc<Hours>)) {
    let address = address.unwrap_or_else(|| COINBASE.into());
    let mut known: Option<Arc<Hours>> = None;
    let mut told = false;
    loop {
        let pause = match news(&address, known.as_deref()).await {
            Ok(Some(hours)) => {
                if known.is_none() {
                    info!("fetched {} hours of prices", hours.len());
                }
                told = false;
                let hours = Arc::new(hours);
                tell(hours.clone());
                let next = hours.end + HOUR + AFTER_THE_HOUR - now();
                known = Some(hours);
                Duration::from_millis(next.max(0) as u64).max(PAUSE)
            }
            Ok(None) => NOT_YET,
            Err(error) => {
                if !told {
                    warn!("no hourly prices for the crypto strategies: {error:#}");
                    told = true;
                }
                PAUSE_AFTER_TROUBLE
            }
        };
        sleep(pause).await;
    }
}

/// All hours up to now, or none if the last one is not there yet.
async fn news(address: &str, known: Option<&Hours>) -> Result<Option<Hours>> {
    let now = now();
    let last = now / HOUR * HOUR;
    let first = known.map_or(last - HOURS_NEEDED as i64 * HOUR, |hours| hours.end);
    let http = quant_crypto_egress::client(&[address])?
        .timeout(Duration::from_secs(20))
        // Coinbase refuses requests without a name.
        .user_agent("price-history")
        .build()?;
    let mut coins: [Vec<Hour>; HOURLY_COINS.len()] = Default::default();
    let ask = |coin: usize| ask(&http, address, HOURLY_COINS[coin], first, now);
    let (bitcoin, ether, solana) = tokio::try_join!(ask(0), ask(1), ask(2))?;
    for (n, found) in [bitcoin, ether, solana].iter().enumerate() {
        let before = known.and_then(|hours| hours.coins[n].last());
        coins[n] = fill(found, first, last, before.map(|hour| hour.close))
            .with_context(|| format!("the hourly prices of {}", HOURLY_COINS[n]))?;
    }
    // A coin can be a moment behind the others.
    let ready = coins.iter().map(Vec::len).min().unwrap_or_default();
    if ready == 0 {
        return Ok(None);
    }
    for hours in &mut coins {
        hours.truncate(ready);
    }
    let news = Hours {
        end: first + ready as i64 * HOUR,
        coins,
    };
    Ok(Some(match known {
        Some(known) => known.with(news),
        None => news,
    }))
}

/// The hours between two times by when they began. The last one can be unfinished.
async fn ask(
    http: &reqwest::Client,
    address: &str,
    symbol: &str,
    first: i64,
    now: i64,
) -> Result<BTreeMap<i64, Hour>> {
    let mut hours = BTreeMap::new();
    let mut from = first;
    while from <= now {
        let to = (from + (AT_ONCE - 1) * HOUR).min(now);
        let [start, end] = [from, to].map(|time| {
            DateTime::from_timestamp_millis(time)
                .map(|time| time.format("%Y-%m-%dT%H:%M:%SZ").to_string())
                .unwrap_or_default()
        });
        let page = format!(
            "{address}/products/{symbol}-USD/candles?granularity=3600&start={start}&end={end}"
        );
        let answer = http.get(page).send().await?.error_for_status()?;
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
        from += AT_ONCE * HOUR;
        if from <= now {
            sleep(PAUSE).await;
        }
    }
    Ok(hours)
}

/// The finished hours without a gap, up to the last one that is there. In an hour that Coinbase
/// leaves out, the price stays and nothing is traded. That is known once there is a later hour.
fn fill(
    found: &BTreeMap<i64, Hour>,
    first: i64,
    last: i64,
    mut close: Option<f64>,
) -> Result<Vec<Hour>> {
    let newest = found.keys().next_back().copied().unwrap_or(i64::MIN);
    let (mut hours, mut missing) = (Vec::new(), 0);
    for time in (first..last).step_by(HOUR as usize) {
        let hour = match (found.get(&time), close) {
            (Some(hour), _) => {
                missing = 0;
                *hour
            }
            (None, _) if time > newest => break,
            (None, Some(close)) => {
                missing += 1;
                Hour {
                    high: close,
                    low: close,
                    close,
                    volume: 0.0,
                }
            }
            (None, None) => anyhow::bail!("the first hour is missing"),
        };
        ensure!(
            missing <= LONGEST_GAP,
            "more than {LONGEST_GAP} are missing"
        );
        let Hour {
            high,
            low,
            close: price,
            volume,
        } = hour;
        ensure!(
            low > 0.0 && low <= price && price <= high && high.is_finite() && volume >= 0.0,
            "an hour is impossible"
        );
        close = Some(price);
        hours.push(hour);
    }
    Ok(hours)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hour(close: f64) -> Hour {
        Hour {
            high: close,
            low: close,
            close,
            volume: 1.0,
        }
    }

    fn at(hours: &[i64]) -> BTreeMap<i64, Hour> {
        (hours.iter())
            .map(|n| (n * HOUR, hour(1.0 + *n as f64)))
            .collect()
    }

    fn closes(hours: Result<Vec<Hour>>) -> Vec<f64> {
        hours.unwrap().iter().map(|hour| hour.close).collect()
    }

    #[test]
    fn an_hour_that_is_left_out_keeps_the_price_and_a_late_one_is_waited_for() {
        assert_eq!(
            closes(fill(&at(&[0, 1, 3]), 0, 4 * HOUR, None)),
            [1.0, 2.0, 2.0, 4.0]
        );
        // Nobody knows yet whether the last one is late or left out.
        assert_eq!(closes(fill(&at(&[0, 1]), 0, 3 * HOUR, None)), [1.0, 2.0]);
        // The hour that has just begun tells, but it is not finished itself.
        assert_eq!(
            closes(fill(&at(&[0, 1, 3]), 0, 3 * HOUR, None)),
            [1.0, 2.0, 2.0]
        );
        assert_eq!(
            closes(fill(&at(&[3]), 2 * HOUR, 4 * HOUR, Some(9.0))),
            [9.0, 4.0]
        );
        assert!(closes(fill(&at(&[]), 0, 4 * HOUR, Some(9.0))).is_empty());
        assert!(fill(&at(&[3]), 0, 4 * HOUR, None).is_err());
        assert!(fill(&at(&[0, 20]), 0, 21 * HOUR, None).is_err());
        let mut broken = at(&[0, 1]);
        broken.insert(HOUR, hour(0.0));
        assert!(fill(&broken, 0, 2 * HOUR, None).is_err());
    }

    #[test]
    fn newer_hours_continue_the_older_ones() {
        let hours = |end: i64, closes: &[f64]| Hours {
            end: end * HOUR,
            coins: std::array::from_fn(|_| closes.iter().map(|close| hour(*close)).collect()),
        };
        let all = hours(2, &[1.0, 2.0]).with(hours(4, &[3.0, 4.0]));
        assert_eq!((all.end, all.len()), (4 * HOUR, 4));
        assert_eq!((all.at(4 * HOUR), all.at(HOUR)), (Some(3), Some(0)));
        assert_eq!((all.at(0), all.at(5 * HOUR)), (None, None));
        let long = hours(9_000, &vec![1.0; HOURS_NEEDED]).with(hours(9_001, &[2.0]));
        assert_eq!((long.len(), long.end), (HOURS_NEEDED, 9_001 * HOUR));
        let bars = all.bars("SOL").unwrap();
        assert_eq!(bars.len(), 3);
        let last = bars[2];
        assert_eq!(
            (last.time, last.open, last.low, last.close),
            (3 * 3600, 3.0, 3.0, 4.0)
        );
        assert!(all.bars("DOGE").is_none());
    }
}
