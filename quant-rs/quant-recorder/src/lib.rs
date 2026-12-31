//! Records what dYdX shows everyone about BTC and ETH, word for word: every change of the order
//! book, every trade, and the oracle's prices and the funding.
//!
//! Nobody gives this history away, so a rule for short trades can only be tested on what was
//! recorded. The recorder needs no key, knows no wallet, and cannot send an order. It asks dYdX
//! directly and never through a gateway, for the reason in `quant-api/src/dydx/indexer.rs`.
//!
//! It writes one gzip file an hour, `dydx/<day>/<hour>-<start>.jsonl.gz`, with one JSON object a
//! line. `r` is the time of arrival in microseconds since 1970, and the rest is one of:
//!
//! - `m`: a message, exactly as dYdX sent it.
//! - `book`, `b`, `a`: the whole order book of a market as `[price, size]`, at the start of a file.
//! - `mark`: `open` when a connection starts, `lost` when it ends, and `stop` when the recorder
//!   ends. Between the last message before `lost` and the next `subscribed`, nothing is known.
//!
//! The lines are in the order in which dYdX numbered its messages, not always in that of `r`.

mod book;
mod feed;
mod tape;

use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use tokio::sync::{mpsc, watch};

pub(crate) const MARKETS: [&str; 2] = ["BTC-USD", "ETH-USD"];

/// Something that happened, with its time of arrival in microseconds since 1970.
#[derive(Debug)]
pub(crate) struct Event {
    pub at: i64,
    pub what: What,
}

#[derive(Debug)]
pub(crate) enum What {
    Open,
    Message(String),
    Lost(String),
}

pub(crate) fn now() -> i64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |time| time.as_micros() as i64)
}

/// Records into `folder` until the program is told to stop. A lost connection is opened again. A
/// file that cannot be written ends the recorder, so that somebody notices.
pub async fn run(folder: &Path) -> Result<()> {
    let (stop, stopped) = watch::channel(false);
    let mut tasks = tokio::task::JoinSet::<Result<()>>::new();
    // Room for half a minute, so a slow disk does not falsify the times of arrival. A slower one
    // costs the connection, and that is marked.
    let (send, mut receive) = mpsc::channel::<Event>(10_000);
    let mut tape = tape::Tape::new(folder)?;
    tasks.spawn_blocking(move || {
        while let Some(event) = receive.blocking_recv() {
            tape.take(event).context("could not record")?;
        }
        tape.finish(now())
    });
    tasks.spawn(feed::listen(feed::STREAM, send, stopped));

    // The first task to end has failed, because they all go on until the program stops.
    let failed = tokio::select! {
        ended = tasks.join_next() => ended,
        () = told_to_stop() => None,
    };
    let _ = stop.send(true);
    if let Some(ended) = failed {
        ended??;
        anyhow::bail!("a part of the recorder ended by itself");
    }
    let rest = async {
        while let Some(ended) = tasks.join_next().await {
            ended??;
        }
        Ok(())
    };
    tokio::time::timeout(Duration::from_secs(20), rest)
        .await
        .context("the files were not finished in time")?
}

async fn told_to_stop() {
    use tokio::signal::unix::{signal, SignalKind};
    let Ok(mut terminate) = signal(SignalKind::terminate()) else {
        return std::future::pending().await;
    };
    tokio::select! {
        _ = terminate.recv() => {}
        _ = tokio::signal::ctrl_c() => {}
    }
}
