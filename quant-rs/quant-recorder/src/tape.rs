//! Writes the recording to its files. Knows nothing of the network, so it can be tested without one.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::DateTime;
use flate2::{write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::book::{Book, Changes};
use crate::{Event, What, MARKETS};

const HOUR: i64 = 3_600_000_000;
/// A crash costs at most this much of the recording, in microseconds.
const FLUSH: i64 = 5_000_000;

pub struct Tape {
    folder: PathBuf,
    /// Touched while messages arrive and every market has a book. The cluster watches its age.
    alive: PathBuf,
    file: Option<Open>,
    flushed: i64,
    /// The books of this connection.
    books: HashMap<String, Book>,
}

struct Open {
    hour: i64,
    out: GzEncoder<BufWriter<File>>,
    messages: u64,
    crossed: u64,
    lost: u64,
}

#[derive(Deserialize)]
struct Message {
    r#type: String,
    #[serde(default)]
    channel: String,
    #[serde(default)]
    id: String,
    #[serde(default)]
    contents: Value,
}

impl Tape {
    pub fn new(folder: &Path) -> Result<Self> {
        fs::create_dir_all(folder).with_context(|| format!("cannot write to {folder:?}"))?;
        let alive = folder.join("alive");
        // One left by the last run would pass this one off as healthy.
        if alive.exists() {
            fs::remove_file(&alive)?;
        }
        Ok(Self {
            folder: folder.join("dydx"),
            alive,
            file: None,
            flushed: 0,
            books: HashMap::new(),
        })
    }

    pub fn take(&mut self, event: Event) -> Result<()> {
        let Event { at, what } = event;
        // Before a new file could start with them: these books are no longer right.
        let is_cut = !matches!(what, What::Message(_));
        if is_cut {
            self.books.clear();
        }
        let books = &mut self.books;
        let open = match &mut self.file {
            Some(open) if open.hour >= at.div_euclid(HOUR) => open,
            file => {
                if let Some(open) = file.take() {
                    open.end()?;
                }
                file.insert(Open::start(&self.folder, at, books)?)
            }
        };
        match what {
            What::Open => open.line(&json!({ "r": at, "mark": "open" }))?,
            What::Lost(reason) => {
                open.line(&json!({ "r": at, "mark": "lost", "why": reason }))?;
                open.lost += 1;
            }
            What::Message(text) => {
                // Checked before it is written, so that every line of the file is sound.
                let message: Message = serde_json::from_str(&text).context("not a message")?;
                // A line break can only stand between two JSON tokens, so it can go.
                let text = text.replace(['\n', '\r'], "");
                writeln!(open.out, r#"{{"r":{at},"m":{text}}}"#)?;
                open.messages += 1;
                if message.channel == "v4_orderbook" {
                    if message.r#type == "subscribed" {
                        books.insert(message.id.clone(), Book::default());
                    }
                    // Changes before the first message about a book belong to no book.
                    if let Some(book) = books.get_mut(&message.id) {
                        book.change(Changes::deserialize(message.contents)?)?;
                        open.crossed += u64::from(book.is_crossed());
                    }
                }
            }
        }
        // The clock can be set back, so the distance counts in both directions.
        if is_cut || (at - self.flushed).abs() >= FLUSH {
            open.out.flush()?;
            // Only now is it on the disk, and a full disk is noticed.
            open.out.get_ref().get_ref().sync_data()?;
            self.flushed = at;
            if MARKETS.iter().all(|market| books.contains_key(*market)) {
                fs::write(&self.alive, at.to_string())?;
            }
        }
        Ok(())
    }

    /// Ends the recording in good order.
    pub fn finish(mut self, at: i64) -> Result<()> {
        let Some(mut open) = self.file.take() else {
            return Ok(());
        };
        open.line(&json!({ "r": at, "mark": "stop" }))?;
        open.end()
    }
}

impl Open {
    /// Every hour has a file of its own, which starts with the whole books.
    fn start(folder: &Path, at: i64, books: &HashMap<String, Book>) -> Result<Self> {
        let time = DateTime::from_timestamp_micros(at).context("no such time")?;
        let folder = folder.join(time.format("%Y-%m-%d").to_string());
        fs::create_dir_all(&folder)?;
        let path = folder.join(format!("{}.jsonl.gz", time.format("%H-%H%M%S%3f")));
        // Never over an older recording.
        let file = File::create_new(&path).with_context(|| format!("cannot create {path:?}"))?;
        let mut open = Self {
            hour: at.div_euclid(HOUR),
            out: GzEncoder::new(BufWriter::new(file), Compression::default()),
            messages: 0,
            crossed: 0,
            lost: 0,
        };
        for (market, book) in books {
            let (b, a) = book.levels();
            open.line(&json!({ "r": at, "book": market, "b": b, "a": a }))?;
        }
        Ok(open)
    }

    fn line(&mut self, value: &impl Serialize) -> Result<()> {
        serde_json::to_writer(&mut self.out, value)?;
        self.out.write_all(b"\n")?;
        Ok(())
    }

    fn end(self) -> Result<()> {
        let file = self.out.finish()?.into_inner();
        let file = file.map_err(|error| error.into_error())?;
        file.sync_all()?;
        tracing::info!(
            "a file written: {} messages, {:.1} MB, {} times crossed, {} times lost",
            self.messages,
            file.metadata()?.len() as f64 / 1e6,
            self.crossed,
            self.lost,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};

    use flate2::read::GzDecoder;

    use super::*;

    /// 2026-12-31 16:59:50 UTC.
    const START: i64 = 1_798_736_390_000_000;
    const SECOND: i64 = 1_000_000;

    fn first(market: &str) -> String {
        let contents = json!({
            "bids": [{ "price": "10", "size": "1" }],
            "asks": [{ "price": "15", "size": "2" }],
        });
        json!({ "type": "subscribed", "message_id": 1, "channel": "v4_orderbook",
                "id": market, "contents": contents })
        .to_string()
    }

    fn later(market: &str, contents: Value) -> String {
        json!({ "type": "channel_data", "message_id": 2, "channel": "v4_orderbook",
                "id": market, "version": "1.0.0", "contents": contents })
        .to_string()
    }

    fn record(tape: &mut Tape, after: i64, what: What) {
        let at = START + after;
        tape.take(Event { at, what }).unwrap();
    }

    fn message(tape: &mut Tape, after: i64, text: impl Into<String>) {
        record(tape, after, What::Message(text.into()));
    }

    /// The files in order, each as its lines. A file cut off by a crash ends early.
    fn files(folder: &Path) -> Vec<Vec<Value>> {
        let mut paths: Vec<PathBuf> = fs::read_dir(folder.join("dydx"))
            .unwrap()
            .flat_map(|day| fs::read_dir(day.unwrap().path()).unwrap())
            .map(|file| file.unwrap().path())
            .collect();
        paths.sort();
        let read = |path: &PathBuf| {
            BufReader::new(GzDecoder::new(File::open(path).unwrap()))
                .lines()
                .map_while(Result::ok)
                .map(|line| serde_json::from_str(&line).unwrap())
                .collect()
        };
        paths.iter().map(read).collect()
    }

    #[test]
    fn messages_are_kept_word_for_word_and_a_new_hour_starts_with_the_book() {
        let folder = tempfile::tempdir().unwrap();
        let mut tape = Tape::new(folder.path()).unwrap();
        let sent = first("BTC-USD");
        record(&mut tape, 0, What::Open);
        message(&mut tape, 1, &sent);
        let change = json!({ "bids": [["10", "0"], ["5", "7"]] });
        message(&mut tape, 2, later("BTC-USD", change));
        let trade = "{\n\"type\": \"channel_data\", \"channel\": \"v4_trades\"}";
        message(&mut tape, 20 * SECOND, trade);
        tape.finish(START + 21 * SECOND).unwrap();

        let files = files(folder.path());
        assert_eq!(files.len(), 2);
        assert_eq!(files[0][0], json!({ "r": START, "mark": "open" }));
        let sent: Value = serde_json::from_str(&sent).unwrap();
        assert_eq!(files[0][1], json!({ "r": START + 1, "m": sent }));
        assert_eq!(files[0].len(), 3);
        let at = START + 20 * SECOND;
        let book = json!({ "r": at, "book": "BTC-USD", "b": [["5", "7"]], "a": [["15", "2"]] });
        assert_eq!(files[1][0], book);
        assert_eq!(files[1][1]["m"]["channel"], "v4_trades");
        assert_eq!(files[1][2]["mark"], "stop");
    }

    #[test]
    fn after_a_lost_connection_no_old_book_is_passed_off_as_new() {
        let folder = tempfile::tempdir().unwrap();
        let mut tape = Tape::new(folder.path()).unwrap();
        message(&mut tape, 0, first("BTC-USD"));
        let nothing = || later("BTC-USD", json!({}));
        message(&mut tape, 5 * SECOND, nothing());
        let alive = folder.path().join("alive");
        assert!(!alive.exists(), "one book is missing");
        message(&mut tape, 6 * SECOND, first("ETH-USD"));
        // At the full hour, when a new file would start with the books.
        record(&mut tape, 11 * SECOND, What::Lost("gone".into()));
        assert!(!alive.exists());
        message(&mut tape, 30 * SECOND, nothing());
        assert!(!alive.exists());
        for market in MARKETS {
            message(&mut tape, 40 * SECOND, first(market));
        }
        assert!(!alive.exists());
        message(&mut tape, 46 * SECOND, nothing());
        let touched = (START + 46 * SECOND).to_string();
        assert_eq!(fs::read_to_string(&alive).unwrap(), touched);
        tape.finish(START + 47 * SECOND).unwrap();
        assert_eq!(files(folder.path())[1][0]["why"], "gone");
        // A new start does not look healthy yet.
        Tape::new(folder.path()).unwrap();
        assert!(!alive.exists());
    }

    #[test]
    fn a_crash_costs_only_the_last_seconds() {
        let folder = tempfile::tempdir().unwrap();
        let mut tape = Tape::new(folder.path()).unwrap();
        for second in [0, 1, 2, 5, 6] {
            message(&mut tape, second * SECOND, r#"{"type":"connected"}"#);
        }
        std::mem::forget(tape);
        assert_eq!(files(folder.path())[0].len(), 4);
    }

    #[test]
    fn a_recording_that_cannot_be_written_is_an_error() {
        let folder = tempfile::tempdir().unwrap();
        let mut tape = Tape::new(folder.path()).unwrap();
        fs::write(folder.path().join("dydx"), "in the way").unwrap();
        let what = What::Open;
        assert!(tape.take(Event { at: START, what }).is_err());
    }
}
