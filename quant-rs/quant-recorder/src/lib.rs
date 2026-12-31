//! Records what Coinbase shows everyone about BTC and ETH: the order book and the trades of its
//! small US futures, complete and word for word, and beside them the ten best prices and the
//! trades of the coins themselves.
//!
//! Nobody sells or gives away this history, so a rule for short trades can only be tested on what
//! was recorded. The recorder needs no key, has no account, and cannot send an order.
//!
//! Each feed writes one gzip file an hour, `<feed>/<day>/<hour>-<start>.jsonl.gz`, with one JSON
//! object a line. `r` is the time of arrival in microseconds since 1970, and the rest is one of:
//!
//! - `m`: a message, exactly as Coinbase sent it.
//! - `p`, `t`, `b`, `a`: the best bids and asks of a coin as `[price, size]`, at Coinbase's time `t`.
//! - `book`, `t`, `b`, `a`: the whole order book, at the start of a file.
//! - `product`: price, funding and open interest of a future, once a minute.
//! - `mark`: `open` when a connection starts, `lost` when it ends, and `stop` when the recorder
//!   ends. Between `lost` and the next snapshot, nothing is known.

mod book;
mod feed;
mod tape;

use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use tokio::sync::{mpsc, watch};

/// What is recorded over one connection.
#[derive(Clone, Copy, Debug)]
pub struct Feed {
    pub name: &'static str,
    pub products: &'static [&'static str],
    /// Keep every message of the order book. If not, keep the best prices each time they change.
    pub whole_book: bool,
    /// Ask once a minute for funding and open interest too.
    pub is_future: bool,
}

/// A connection of its own for each, so that the busy one does not hold up the other.
pub const FEEDS: [Feed; 2] = [
    Feed {
        name: "futures",
        products: &["BIP-20DEC30-CDE", "ETP-20DEC30-CDE"],
        whole_book: true,
        is_future: true,
    },
    Feed {
        name: "spot",
        products: &["BTC-USD", "ETH-USD"],
        whole_book: false,
        is_future: false,
    },
];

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
    Product(String),
    Lost(String),
}

pub(crate) fn now() -> i64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |time| time.as_micros() as i64)
}

/// Records all feeds into `folder` until the program is told to stop. A lost connection is
/// opened again. A file that cannot be written ends the recorder, so that somebody notices.
pub async fn run(folder: &Path) -> Result<()> {
    let (stop, stopped) = watch::channel(false);
    let mut tasks = tokio::task::JoinSet::<Result<()>>::new();
    for feed in FEEDS {
        // Room for minutes of messages, so a slow disk does not falsify the times of arrival.
        let (send, mut receive) = mpsc::channel::<Event>(10_000);
        let mut tape = tape::Tape::new(folder, feed)?;
        tasks.spawn_blocking(move || {
            while let Some(event) = receive.blocking_recv() {
                tape.take(event)
                    .with_context(|| format!("could not record {}", feed.name))?;
            }
            tape.finish(now())
        });
        if feed.is_future {
            tasks.spawn(feed::ask_every_minute(feed, send.clone(), stopped.clone()));
        }
        tasks.spawn(feed::listen(feed, feed::STREAM, send, stopped.clone()));
    }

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
