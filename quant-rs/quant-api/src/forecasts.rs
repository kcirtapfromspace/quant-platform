//! Writes down every six hours how likely BTC and ETH are to reach certain prices, before anyone
//! knows. Later the log shows whether such chances can be trusted. Nothing trades on them.
//!
//! The chances come from [`quant_forecast`]. The prices are quarters of an hour from Coinbase since
//! 2020, which are kept in the same file. The first start fetches all of them, in about ten
//! minutes. A forecast that is not there within an hour is missing for good: written later, it
//! would prove nothing.

use std::{
    path::Path,
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError},
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Utc};
use quant_forecast::{Bar, Forecast, BAR, METHOD};
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use tokio::time::sleep;
use tracing::{info, warn};

use crate::{crypto::COINBASE, AppState};

const COINS: [&str; 2] = ["BTC", "ETH"];
/// The first price, 2020-01-01. In seconds, like all times here.
const FIRST: i64 = 1_577_836_800;
const SIX_HOURS: i64 = 6 * 3600;
/// A forecast counts only if it is written this soon.
const LATEST: i64 = 3600;
/// The last quarter of an hour needs a moment to be complete.
const AFTER: i64 = 60;
/// Coinbase sends at most this many bars at once.
const AT_ONCE: i64 = 300;
/// The last day is asked for again every time, in case Coinbase corrected it.
const AGAIN: i64 = 96 * BAR;
/// Coinbase is closed for some minutes now and then, and the price stays. What happened in a longer
/// break is unknown.
const LONGEST_BREAK: usize = 12;
/// Between two questions. Coinbase answers about ten in a second, and the strategies ask too.
const PAUSE: Duration = Duration::from_millis(if cfg!(test) { 0 } else { 300 });
const PAUSE_AFTER_TROUBLE: Duration = Duration::from_secs(60);

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS bars (
    coin TEXT NOT NULL, start INTEGER NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
    close REAL NOT NULL, PRIMARY KEY (coin, start)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS forecasts (
    method TEXT NOT NULL, coin TEXT NOT NULL, at INTEGER NOT NULL, made INTEGER NOT NULL,
    forecast TEXT NOT NULL, PRIMARY KEY (method, coin, at)
) WITHOUT ROWID;";

/// The log of this server, if it keeps one.
#[derive(Default)]
pub struct Forecasts(OnceLock<Mutex<Connection>>);

/// One line of the log.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Line {
    pub method: String,
    pub coin: String,
    /// The moment that the forecast looks ahead from.
    pub at: i64,
    /// When it was written.
    pub made: i64,
    pub forecast: Forecast,
}

/// Opens the file and writes to it in the background.
pub fn start(state: Arc<AppState>, path: &Path) -> Result<()> {
    let http = client(COINBASE)?;
    ensure!(
        state.forecasts.0.set(Mutex::new(open(path)?)).is_ok(),
        "the log of the forecasts is already open"
    );
    info!("log of the forecasts in {}", path.display());
    tokio::spawn(async move {
        let mut told = false;
        loop {
            let due = now() / SIX_HOURS * SIX_HOURS;
            sleep(seconds(due + AFTER - now())).await;
            let done = async {
                state.forecasts.fetch(&http, COINBASE, FIRST, due).await?;
                write_down(&state, due).await
            };
            match done.await {
                Ok(()) => {
                    told = false;
                    sleep(seconds(due + SIX_HOURS - now())).await;
                }
                Err(error) => {
                    if !told {
                        warn!("no forecast yet: {error:#}");
                        told = true;
                    }
                    sleep(PAUSE_AFTER_TROUBLE).await;
                }
            }
        }
    });
    Ok(())
}

fn now() -> i64 {
    Utc::now().timestamp()
}

fn seconds(count: i64) -> Duration {
    Duration::from_secs(count.try_into().unwrap_or(0))
}

fn client(address: &str) -> Result<reqwest::Client> {
    Ok(quant_crypto_egress::client(&[address])?
        .timeout(Duration::from_secs(20))
        // Coinbase refuses requests without a name.
        .user_agent("price-history")
        .build()?)
}

fn open(path: &Path) -> Result<Connection> {
    let file = Connection::open(path)
        .with_context(|| format!("cannot open the log of the forecasts {}", path.display()))?;
    file.execute_batch(TABLES)?;
    Ok(file)
}

/// Works out what is due and writes it down, unless it is there already or too late.
async fn write_down(state: &Arc<AppState>, due: i64) -> Result<()> {
    let state = state.clone();
    // Reading the prices and counting takes about a second.
    tokio::task::spawn_blocking(move || state.forecasts.write_down(due, now)).await?
}

impl Forecasts {
    fn file(&self) -> Result<MutexGuard<'_, Connection>> {
        let file = self.0.get().context("this server writes no forecasts")?;
        Ok(file.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Gets the prices up to a time. Each page is kept at once, so a restart goes on from there.
    async fn fetch(
        &self,
        http: &reqwest::Client,
        address: &str,
        first: i64,
        until: i64,
    ) -> Result<()> {
        for coin in COINS {
            let newest: Option<i64> = self.file()?.query_row(
                "SELECT max(start) FROM bars WHERE coin = ?1",
                [coin],
                |row| row.get(0),
            )?;
            let mut from = newest.map_or(first, |newest| (newest - AGAIN).max(first));
            while from < until {
                let to = (from + AT_ONCE * BAR).min(until);
                let bars = ask(http, address, coin, from, to).await?;
                self.keep(coin, &bars)?;
                from = to;
                sleep(PAUSE).await;
            }
        }
        Ok(())
    }

    fn keep(&self, coin: &str, bars: &[(i64, Bar)]) -> Result<()> {
        let mut file = self.file()?;
        let change = file.transaction()?;
        for (start, bar) in bars {
            change.execute(
                "INSERT OR REPLACE INTO bars VALUES (?1, ?2, ?3, ?4, ?5)",
                params![coin, start, bar.high, bar.low, bar.close],
            )?;
        }
        Ok(change.commit()?)
    }

    fn write_down(&self, due: i64, now: impl Fn() -> i64) -> Result<()> {
        let there = "SELECT 1 FROM forecasts WHERE method = ?1 AND at = ?2";
        let there = self
            .file()?
            .query_row(there, params![METHOD, due], |_| Ok(()))
            .optional()?;
        if there.is_some() || now() - due > LATEST {
            return Ok(());
        }
        let mut lines = Vec::new();
        for coin in COINS {
            let (first, bars) = self.bars(coin, due)?;
            let forecast = quant_forecast::forecast(first, &bars)
                .with_context(|| format!("no forecast for {coin}"))?;
            lines.push((coin, serde_json::to_string(&forecast)?));
        }
        let made = now();
        ensure!(made - due <= LATEST, "the forecast took too long");
        // Both coins, or none.
        let mut file = self.file()?;
        let change = file.transaction()?;
        for (coin, forecast) in lines {
            change.execute(
                "INSERT INTO forecasts VALUES (?1, ?2, ?3, ?4, ?5)",
                params![METHOD, coin, due, made, forecast],
            )?;
        }
        change.commit()?;
        info!("wrote down a forecast, {} s after its time", made - due);
        Ok(())
    }

    /// All prices of a coin before a time, and when they begin.
    fn bars(&self, coin: &str, until: i64) -> Result<(i64, Vec<Option<Bar>>)> {
        let file = self.file()?;
        let mut query = file.prepare(
            "SELECT start, high, low, close FROM bars WHERE coin = ?1 AND start < ?2
             ORDER BY start",
        )?;
        let known = query.query_map(params![coin, until], |row| {
            let bar = Bar {
                high: row.get(1)?,
                low: row.get(2)?,
                close: row.get(3)?,
            };
            Ok((row.get(0)?, bar))
        })?;
        let known = known.collect::<Result<Vec<(i64, Bar)>, _>>()?;
        let (first, last) = known.first().zip(known.last()).context("no prices yet")?;
        ensure!(
            last.0 + BAR == until,
            "Coinbase does not have the last price of {coin} yet"
        );
        Ok((first.0, without_short_breaks(&known)))
    }

    /// The log from a time on, oldest first.
    pub fn lines(&self, since: i64) -> Result<Vec<Line>> {
        let file = self.file()?;
        let mut query = file.prepare(
            "SELECT method, coin, at, made, forecast FROM forecasts WHERE at >= ?1
             ORDER BY at, coin, method",
        )?;
        let mut rows = query.query([since])?;
        let mut lines = Vec::new();
        while let Some(row) = rows.next()? {
            lines.push(Line {
                method: row.get(0)?,
                coin: row.get(1)?,
                at: row.get(2)?,
                made: row.get(3)?,
                forecast: serde_json::from_str(&row.get::<_, String>(4)?)?,
            });
        }
        Ok(lines)
    }

    /// When the newest forecast was for, for the monitoring.
    pub fn metrics(&self) -> String {
        let Ok(file) = self.file() else {
            return String::new();
        };
        let newest: Option<i64> = file
            .query_row("SELECT max(at) FROM forecasts", [], |row| row.get(0))
            .unwrap_or_default();
        let name = "quant_forecast_last_timestamp_seconds";
        format!(
            "# HELP {name} The time of the newest forecast in the log. 0 means that there is none.\n\
             # TYPE {name} gauge\n{name} {}\n",
            newest.unwrap_or(0)
        )
    }
}

/// The bars that begin from `from` to before `to`.
async fn ask(
    http: &reqwest::Client,
    address: &str,
    coin: &str,
    from: i64,
    to: i64,
) -> Result<Vec<(i64, Bar)>> {
    let [start, end] = [from, to - BAR].map(|time| {
        DateTime::from_timestamp(time, 0)
            .map(|time| time.format("%Y-%m-%dT%H:%M:%SZ").to_string())
            .unwrap_or_default()
    });
    let page =
        format!("{address}/products/{coin}-USD/candles?granularity={BAR}&start={start}&end={end}");
    let answer = http.get(page).send().await?.error_for_status()?;
    let mut bars = Vec::new();
    // Time, low, high, open, close, volume.
    for [time, low, high, _, close, _] in answer.json::<Vec<[f64; 6]>>().await? {
        let start = time as i64;
        ensure!(
            low > 0.0 && low <= close && close <= high && high.is_finite(),
            "a price of {coin} is impossible"
        );
        if (from..to).contains(&start) && start % BAR == 0 {
            bars.push((start, Bar { high, low, close }));
        }
    }
    Ok(bars)
}

/// A place for every bar. In a short break the price stays, and a long one is left empty.
fn without_short_breaks(known: &[(i64, Bar)]) -> Vec<Option<Bar>> {
    let mut bars: Vec<Option<Bar>> = Vec::with_capacity(known.len());
    let mut before: Option<(i64, f64)> = None;
    for (start, bar) in known {
        if let Some((last, close)) = before {
            let missing = ((start - last) / BAR - 1) as usize;
            let same = Bar {
                high: close,
                low: close,
                close,
            };
            let filled = (missing <= LONGEST_BREAK).then_some(same);
            bars.extend(std::iter::repeat_n(filled, missing));
        }
        bars.push(Some(*bar));
        before = Some((*start, bar.close));
    }
    bars
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{extract::Query, routing::get, Json, Router};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const DAY: i64 = 86_400;
    const DUE: i64 = FIRST + 520 * DAY;

    #[derive(serde::Deserialize)]
    struct Span {
        granularity: i64,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    }

    static PAGES: AtomicUsize = AtomicUsize::new(0);

    /// Prices that go up and down. Some are missing. Newest first, as Coinbase sends them.
    async fn candles(Query(span): Query<Span>) -> Json<Vec<[f64; 6]>> {
        PAGES.fetch_add(1, Ordering::Relaxed);
        assert_eq!(span.granularity, BAR);
        let (start, end) = (span.start.timestamp(), span.end.timestamp());
        assert!((end - start) / BAR < AT_ONCE);
        let price = |time: i64| {
            let n = (time / BAR) as f64;
            100.0 * (0.05 * (n / 9.0).sin() + 0.2 * (n / 1_500.0).sin()).exp()
        };
        let bars = (0..=(end - start) / BAR).rev().map(|n| start + n * BAR);
        let bars = bars.filter(|time| time / BAR % 10_000 != 0).map(|time| {
            let (open, close) = (price(time), price(time + BAR));
            let (low, high) = (open.min(close) * 0.999, open.max(close) * 1.001);
            [time as f64, low, high, open, close, 1.0]
        });
        Json(bars.collect())
    }

    async fn coinbase() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route("/products/{product}/candles", get(candles));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        address
    }

    fn log(path: &Path) -> Forecasts {
        let log = Forecasts::default();
        log.0.set(Mutex::new(open(path).unwrap())).unwrap();
        log
    }

    #[tokio::test]
    async fn a_forecast_is_written_once_in_time_and_never_later() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("forecasts.db");
        let forecasts = log(&path);
        assert!(forecasts.metrics().ends_with("_seconds 0\n"));
        let address = coinbase().await;
        let http = client(&address).unwrap();

        // The last price is not there yet.
        let early = DUE - BAR;
        forecasts
            .fetch(&http, &address, FIRST, early)
            .await
            .unwrap();
        let error = forecasts.write_down(DUE, || DUE + 60).unwrap_err();
        assert!(error.to_string().contains("last price"), "{error:#}");
        assert!(forecasts.lines(0).unwrap().is_empty());

        let pages = PAGES.load(Ordering::Relaxed);
        forecasts.fetch(&http, &address, FIRST, DUE).await.unwrap();
        assert_eq!(PAGES.load(Ordering::Relaxed) - pages, COINS.len());

        // Too late, at the start and at the end of the work.
        forecasts.write_down(DUE, || DUE + LATEST + 1).unwrap();
        let asked = AtomicUsize::new(0);
        let slow = || DUE + asked.fetch_add(1, Ordering::Relaxed) as i64 * (LATEST + 1);
        assert!(forecasts.write_down(DUE, slow).is_err());
        assert!(forecasts.lines(0).unwrap().is_empty());

        forecasts.write_down(DUE, || DUE + 70).unwrap();
        forecasts.write_down(DUE, || DUE + 900).unwrap();
        // It is still there after a restart.
        drop(forecasts);
        let forecasts = log(&path);
        let lines = forecasts.lines(0).unwrap();
        let what: Vec<_> = (lines.iter())
            .map(|line| (line.coin.as_str(), line.at, line.made))
            .collect();
        assert_eq!(what, [("BTC", DUE, DUE + 70), ("ETH", DUE, DUE + 70)]);
        assert!(lines[0].forecast.card[2][4] > 0.0);
        assert!(forecasts.lines(DUE + 1).unwrap().is_empty());
        assert!(forecasts.metrics().ends_with(&format!(" {DUE}\n")));
    }

    #[test]
    fn a_short_break_keeps_the_price_and_a_long_one_stays_empty() {
        let bar = |close: f64| Bar {
            high: close,
            low: close,
            close,
        };
        let at = |n: i64, close: f64| (n * BAR, bar(close));
        let bars = without_short_breaks(&[at(0, 1.0), at(1, 2.0), at(3, 3.0), at(20, 4.0)]);
        assert_eq!(bars.len(), 21);
        assert_eq!(bars[1..4], [Some(bar(2.0)), Some(bar(2.0)), Some(bar(3.0))]);
        assert!(bars[4..20].iter().all(Option::is_none));
        assert_eq!(bars[20], Some(bar(4.0)));
    }

    #[test]
    fn a_server_without_a_log_says_so() {
        let none = Forecasts::default();
        assert!(none.lines(0).is_err());
        assert!(none.metrics().is_empty());
    }
}
