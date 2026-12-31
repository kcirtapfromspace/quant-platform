//! Writes one feed to its files. Knows nothing of the network, so it can be tested without one.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::DateTime;
use flate2::{write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::book::{Book, Level, Update};
use crate::{Event, Feed, What};

const HOUR: i64 = 3_600_000_000;
/// A crash costs at most this much of the recording, in microseconds.
const FLUSH: i64 = 5_000_000;
/// How many of the best prices are kept of a coin whose whole book is not.
const DEPTH: usize = 10;

pub struct Tape {
    feed: Feed,
    folder: PathBuf,
    /// Touched while messages arrive and every product has a book. The cluster watches its age.
    alive: PathBuf,
    file: Option<Open>,
    flushed: i64,
    /// The books of this connection.
    books: HashMap<String, Book>,
    /// The best prices written last.
    best: HashMap<String, (Vec<Level>, Vec<Level>)>,
}

struct Open {
    hour: i64,
    out: GzEncoder<BufWriter<File>>,
    messages: u64,
    crossed: u64,
    lost: u64,
}

#[derive(Deserialize)]
struct Message<'a> {
    channel: &'a str,
    timestamp: &'a str,
    #[serde(borrow)]
    events: &'a RawValue,
}

#[derive(Deserialize)]
struct Change {
    r#type: String,
    product_id: String,
    updates: Vec<Update>,
}

#[derive(Serialize)]
struct Prices<'a> {
    r: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    p: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    book: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    t: Option<&'a str>,
    b: Vec<&'a Level>,
    a: Vec<&'a Level>,
}

impl Tape {
    pub fn new(folder: &Path, feed: Feed) -> Result<Self> {
        let alive = folder.join("alive");
        fs::create_dir_all(&alive).with_context(|| format!("cannot write to {alive:?}"))?;
        let alive = alive.join(feed.name);
        // One left by the last run would pass this one off as healthy.
        if alive.exists() {
            fs::remove_file(&alive)?;
        }
        Ok(Self {
            feed,
            folder: folder.join(feed.name),
            alive,
            file: None,
            flushed: 0,
            books: HashMap::new(),
            best: HashMap::new(),
        })
    }

    pub fn take(&mut self, event: Event) -> Result<()> {
        let Event { at, what } = event;
        // Before a new file could start with them: these books are no longer right.
        let is_cut = matches!(what, What::Open | What::Lost(_));
        if is_cut {
            self.books.clear();
            self.best.clear();
        }
        self.start_file(at)?;
        match what {
            What::Open => self.mark(at, "open", None)?,
            What::Lost(reason) => {
                self.mark(at, "lost", Some(&reason))?;
                self.open()?.lost += 1;
            }
            What::Product(text) => {
                serde_json::from_str::<serde::de::IgnoredAny>(&text).context("not JSON")?;
                self.raw(at, "product", &text)?;
            }
            What::Message(text) => self.message(at, &text)?,
        }
        // The clock can be set back, so the distance counts in both directions.
        if is_cut || (at - self.flushed).abs() >= FLUSH {
            let out = &mut self.open()?.out;
            out.flush()?;
            // Only now is it on the disk, and a full disk is noticed.
            out.get_ref().get_ref().sync_data()?;
            self.flushed = at;
            if self
                .feed
                .products
                .iter()
                .all(|id| self.books.contains_key(*id))
            {
                fs::write(&self.alive, at.to_string())?;
            }
        }
        Ok(())
    }

    /// Ends the recording in good order.
    pub fn finish(mut self, at: i64) -> Result<()> {
        if self.file.is_some() {
            self.mark(at, "stop", None)?;
        }
        self.end_file()
    }

    fn message(&mut self, at: i64, text: &str) -> Result<()> {
        let message: Message = serde_json::from_str(text).context("not a message")?;
        self.open()?.messages += 1;
        let is_book = message.channel == "l2_data";
        if self.feed.whole_book || !is_book {
            self.raw(at, "m", text)?;
        }
        if !is_book {
            return Ok(());
        }
        let changes: Vec<Change> = serde_json::from_str(message.events.get())?;
        for change in changes {
            let id = change.product_id;
            if change.r#type == "snapshot" {
                self.books.insert(id.clone(), Book::default());
            }
            // Changes before the first snapshot belong to no book.
            let Some(book) = self.books.get_mut(&id) else {
                continue;
            };
            book.change(change.updates)?;
            let open = self.file.as_mut().context("no file")?;
            open.crossed += u64::from(book.is_crossed());
            if self.feed.whole_book {
                continue;
            }
            let (b, a) = book.best(DEPTH);
            let same = self.best.get(&id).is_some_and(|(bids, asks)| {
                bids.iter().eq(b.iter().copied()) && asks.iter().eq(a.iter().copied())
            });
            if !same {
                let copy = |side: &[&Level]| side.iter().map(|level| (*level).clone()).collect();
                let best = (copy(&b), copy(&a));
                let (p, t) = (Some(id.as_str()), Some(message.timestamp));
                line(
                    &mut open.out,
                    &Prices {
                        r: at,
                        p,
                        book: None,
                        t,
                        b,
                        a,
                    },
                )?;
                self.best.insert(id, best);
            }
        }
        Ok(())
    }

    fn open(&mut self) -> Result<&mut Open> {
        self.file.as_mut().context("no file")
    }

    /// Writes JSON as it came. A line break can only stand between two JSON tokens, so it can go.
    fn raw(&mut self, at: i64, name: &str, text: &str) -> Result<()> {
        let text = text.replace(['\n', '\r'], "");
        writeln!(self.open()?.out, r#"{{"r":{at},"{name}":{text}}}"#)?;
        Ok(())
    }

    fn mark(&mut self, at: i64, mark: &str, why: Option<&str>) -> Result<()> {
        let value = serde_json::json!({ "r": at, "mark": mark, "why": why });
        line(&mut self.open()?.out, &value)
    }

    /// Every hour has a file of its own, which starts with the whole book.
    fn start_file(&mut self, at: i64) -> Result<()> {
        let hour = at.div_euclid(HOUR);
        if self.file.as_ref().is_some_and(|file| file.hour >= hour) {
            return Ok(());
        }
        self.end_file()?;
        let time = DateTime::from_timestamp_micros(at).context("no such time")?;
        let folder = self.folder.join(time.format("%Y-%m-%d").to_string());
        fs::create_dir_all(&folder)?;
        let path = folder.join(format!("{}.jsonl.gz", time.format("%H-%H%M%S%3f")));
        // Never over an older recording.
        let file = File::create_new(&path).with_context(|| format!("cannot create {path:?}"))?;
        let mut out = GzEncoder::new(BufWriter::new(file), Compression::default());
        if self.feed.whole_book {
            for (id, book) in &self.books {
                let (b, a) = book.best(usize::MAX);
                let book = Some(id.as_str());
                line(
                    &mut out,
                    &Prices {
                        r: at,
                        p: None,
                        book,
                        t: None,
                        b,
                        a,
                    },
                )?;
            }
        }
        self.best.clear();
        self.file = Some(Open {
            hour,
            out,
            messages: 0,
            crossed: 0,
            lost: 0,
        });
        Ok(())
    }

    fn end_file(&mut self) -> Result<()> {
        let Some(open) = self.file.take() else {
            return Ok(());
        };
        let file = open
            .out
            .finish()?
            .into_inner()
            .map_err(|error| error.into_error())?;
        file.sync_all()?;
        tracing::info!(
            "{}: an hour written: {} messages, {:.1} MB, {} times crossed, {} times lost",
            self.feed.name,
            open.messages,
            file.metadata()?.len() as f64 / 1e6,
            open.crossed,
            open.lost,
        );
        Ok(())
    }
}

fn line(out: &mut impl Write, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *out, value)?;
    out.write_all(b"\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};

    use flate2::read::GzDecoder;
    use serde_json::{json, Value};

    use super::*;
    use crate::FEEDS;

    /// 2026-12-31 16:59:50 UTC.
    const START: i64 = 1_798_736_390_000_000;
    const SECOND: i64 = 1_000_000;

    fn message(kind: &str, product: &str, levels: &[(&str, &str, &str)]) -> What {
        let updates: Vec<Value> = levels
            .iter()
            .map(|(side, price, size)| {
                json!({ "side": side, "event_time": "2026-12-31T16:59:49.7Z",
                        "price_level": price, "new_quantity": size })
            })
            .collect();
        let events = json!([{ "type": kind, "product_id": product, "updates": updates }]);
        What::Message(
            json!({ "channel": "l2_data", "timestamp": "2026-12-31T16:59:49.9Z",
                    "sequence_num": 0, "events": events })
            .to_string(),
        )
    }

    fn record(tape: &mut Tape, after: i64, what: What) {
        tape.take(Event {
            at: START + after,
            what,
        })
        .unwrap();
    }

    /// The files of a feed in order, each as its lines. A file cut off by a crash ends early.
    fn files(folder: &Path, feed: Feed) -> Vec<Vec<Value>> {
        let mut paths: Vec<PathBuf> = fs::read_dir(folder.join(feed.name))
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
    fn futures_are_kept_word_for_word_and_a_new_hour_starts_with_the_book() {
        let folder = tempfile::tempdir().unwrap();
        let feed = FEEDS[0];
        let mut tape = Tape::new(folder.path(), feed).unwrap();
        let first = message(
            "snapshot",
            "BIP-20DEC30-CDE",
            &[("bid", "10", "1"), ("offer", "15", "2")],
        );
        let What::Message(sent) = &first else {
            unreachable!()
        };
        let sent: Value = serde_json::from_str(sent).unwrap();
        record(&mut tape, 0, What::Open);
        record(&mut tape, 1, first);
        record(
            &mut tape,
            2,
            message(
                "update",
                "BIP-20DEC30-CDE",
                &[("bid", "10", "0"), ("bid", "5", "7")],
            ),
        );
        record(
            &mut tape,
            20 * SECOND,
            What::Product("{\n\"price\": \"12\"}".into()),
        );
        tape.finish(START + 21 * SECOND).unwrap();

        let files = files(folder.path(), feed);
        assert_eq!(files.len(), 2);
        assert_eq!(
            files[0][0],
            json!({ "r": START, "mark": "open", "why": null })
        );
        assert_eq!(files[0][1], json!({ "r": START + 1, "m": sent }));
        assert_eq!(files[0].len(), 3);
        let later = START + 20 * SECOND;
        let book =
            json!({ "r": later, "book": "BIP-20DEC30-CDE", "b": [["5", "7"]], "a": [["15", "2"]] });
        assert_eq!(files[1][0], book);
        assert_eq!(
            files[1][1],
            json!({ "r": later, "product": { "price": "12" } })
        );
        assert_eq!(files[1][2]["mark"], "stop");
    }

    #[test]
    fn of_a_coin_only_changes_of_the_best_prices_are_kept() {
        let folder = tempfile::tempdir().unwrap();
        let feed = FEEDS[1];
        let mut tape = Tape::new(folder.path(), feed).unwrap();
        let prices: Vec<String> = (1..=12).map(|price| price.to_string()).collect();
        let mut levels: Vec<_> = prices
            .iter()
            .map(|price| ("bid", price.as_str(), "1"))
            .collect();
        levels.push(("offer", "13", "1"));
        record(&mut tape, 0, message("snapshot", "BTC-USD", &levels));
        record(
            &mut tape,
            1,
            message("update", "BTC-USD", &[("bid", "2", "9")]),
        );
        record(
            &mut tape,
            2,
            message("update", "BTC-USD", &[("bid", "12", "9")]),
        );
        let trade = json!({ "channel": "market_trades", "timestamp": "", "events": [] });
        record(&mut tape, 3, What::Message(trade.to_string()));
        tape.finish(START + 4).unwrap();

        let files = files(folder.path(), feed);
        let times: Vec<i64> = files[0]
            .iter()
            .map(|line| line["r"].as_i64().unwrap() - START)
            .collect();
        assert_eq!(times, [0, 2, 3, 4]);
        assert_eq!(files[0][0]["b"].as_array().unwrap().len(), DEPTH);
        assert_eq!(files[0][1]["b"][0], json!(["12", "9"]));
        assert_eq!(files[0][2]["m"], trade);
    }

    #[test]
    fn after_a_lost_connection_no_old_book_is_passed_off_as_new() {
        let folder = tempfile::tempdir().unwrap();
        let feed = FEEDS[0];
        let mut tape = Tape::new(folder.path(), feed).unwrap();
        for product in feed.products {
            record(
                &mut tape,
                0,
                message("snapshot", product, &[("bid", "10", "1")]),
            );
        }
        record(&mut tape, 6 * SECOND, What::Product("{}".into()));
        let alive = folder.path().join("alive/futures");
        assert_eq!(
            fs::read_to_string(&alive).unwrap(),
            (START + 6 * SECOND).to_string()
        );
        fs::remove_file(&alive).unwrap();

        record(&mut tape, 7 * SECOND, What::Lost("gone".into()));
        record(
            &mut tape,
            8 * SECOND,
            message("update", "BIP-20DEC30-CDE", &[("bid", "11", "1")]),
        );
        record(&mut tape, 30 * SECOND, What::Product("{}".into()));
        assert!(!alive.exists());
        tape.finish(START + 31 * SECOND).unwrap();
        let files = files(folder.path(), feed);
        assert_eq!(files[0].last().unwrap()["m"]["channel"], "l2_data");
        assert!(files[1].iter().all(|line| line.get("book").is_none()));
    }

    #[test]
    fn a_crash_costs_only_the_last_seconds() {
        let folder = tempfile::tempdir().unwrap();
        let feed = FEEDS[0];
        let mut tape = Tape::new(folder.path(), feed).unwrap();
        for second in [0, 1, 2, 5, 6] {
            record(&mut tape, second * SECOND, What::Product("{}".into()));
        }
        std::mem::forget(tape);
        assert_eq!(files(folder.path(), feed)[0].len(), 4);
    }

    #[test]
    fn a_book_lost_at_the_full_hour_does_not_start_the_next_file() {
        let folder = tempfile::tempdir().unwrap();
        let feed = FEEDS[0];
        let mut tape = Tape::new(folder.path(), feed).unwrap();
        let book = message("snapshot", "BIP-20DEC30-CDE", &[("bid", "10", "1")]);
        record(&mut tape, 0, book);
        record(&mut tape, 11 * SECOND, What::Lost("gone".into()));
        tape.finish(START + 12 * SECOND).unwrap();
        assert_eq!(files(folder.path(), feed)[1][0]["mark"], "lost");
    }

    #[test]
    fn a_new_start_does_not_look_healthy_yet() {
        let folder = tempfile::tempdir().unwrap();
        let alive = folder.path().join("alive/spot");
        fs::create_dir_all(alive.parent().unwrap()).unwrap();
        fs::write(&alive, "1").unwrap();
        Tape::new(folder.path(), FEEDS[1]).unwrap();
        assert!(!alive.exists());
    }

    #[test]
    fn a_recording_that_cannot_be_written_is_an_error() {
        let folder = tempfile::tempdir().unwrap();
        let mut tape = Tape::new(folder.path(), FEEDS[0]).unwrap();
        fs::write(folder.path().join("futures"), "in the way").unwrap();
        assert!(tape
            .take(Event {
                at: START,
                what: What::Open
            })
            .is_err());
    }
}
