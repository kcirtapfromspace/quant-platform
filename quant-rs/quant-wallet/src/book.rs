//! What the trader has to remember, in one SQLite file. The money itself is on the chain, and is
//! counted there every time.

use std::{path::Path, str::FromStr};

use anyhow::{Context, Result};
use chrono::NaiveDate;
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::Serialize;

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS facts (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS targets (
    day TEXT NOT NULL, symbol TEXT NOT NULL, share REAL NOT NULL, done INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, symbol)
);
CREATE TABLE IF NOT EXISTS sent (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at INTEGER NOT NULL, why TEXT NOT NULL, symbol TEXT, bought INTEGER, value REAL NOT NULL,
    nonce INTEGER NOT NULL, hash TEXT NOT NULL, raw TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'waits', price REAL, fee REAL NOT NULL DEFAULT 0
);";

pub struct Book {
    file: Connection,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum StopReason {
    Person,
    Loss,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Stop {
    /// In milliseconds, like all times here.
    pub at: i64,
    pub by: StopReason,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Target {
    pub symbol: String,
    /// Of the wallet's value.
    pub share: f64,
    #[serde(skip)]
    pub done: bool,
}

/// A change of coins into dollars or back.
#[derive(Clone, Debug, PartialEq)]
pub struct Trade {
    pub symbol: String,
    pub bought: bool,
    /// In dollars.
    pub value: f64,
}

/// A transaction that is on its way.
#[derive(Clone, Debug, PartialEq)]
pub struct Sent {
    pub id: i64,
    pub at: i64,
    pub why: String,
    /// Missing for what only prepares a trade.
    pub trade: Option<Trade>,
    pub nonce: u64,
    pub hash: String,
    pub raw: String,
}

/// A finished trade.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Order {
    pub at: i64,
    pub symbol: String,
    pub bought: bool,
    pub value: f64,
    pub price: f64,
    /// Of the network, in dollars.
    pub fee: f64,
    pub hash: String,
}

/// How a transaction ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    /// With the price of a coin, if it was a trade.
    Worked(Option<f64>),
    /// The chain took the fee and changed nothing else.
    Failed,
    /// It never got into the chain, and can no longer do anything there.
    Lost,
}

impl Book {
    pub fn open(path: &Path) -> Result<Self> {
        let file = Connection::open(path).with_context(|| format!("{}", path.display()))?;
        // The file is all that knows of a transaction between its signature and its receipt.
        file.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;")?;
        file.execute_batch(TABLES)?;
        Ok(Self { file })
    }

    pub fn fact<T: FromStr>(&self, name: &str) -> Result<Option<T>>
    where
        T::Err: std::error::Error + Send + Sync + 'static,
    {
        let query = "SELECT value FROM facts WHERE name = ?1";
        let text: Option<String> = (self.file)
            .query_row(query, [name], |row| row.get(0))
            .optional()?;
        let value = text.map(|text| text.parse()).transpose();
        value.with_context(|| format!("the file has a broken {name}"))
    }

    pub fn note(&self, name: &str, value: impl ToString) -> Result<()> {
        let change = "INSERT OR REPLACE INTO facts VALUES (?1, ?2)";
        self.file
            .execute(change, params![name, value.to_string()])?;
        Ok(())
    }

    /// All of them or, after a crash, none.
    pub fn note_together(&mut self, facts: &[(&str, String)]) -> Result<()> {
        let change = self.file.transaction()?;
        for (name, value) in facts {
            change.execute(
                "INSERT OR REPLACE INTO facts VALUES (?1, ?2)",
                params![name, value],
            )?;
        }
        Ok(change.commit()?)
    }

    // ── Decisions ─────────────────────────────────────────────────────────────

    /// The last finished day that it decided with.
    pub fn decided(&self) -> Result<Option<NaiveDate>> {
        self.fact("decided")
    }

    pub fn decide(&mut self, day: NaiveDate, shares: &[(&str, f64)]) -> Result<()> {
        let change = self.file.transaction()?;
        for (symbol, share) in shares {
            change.execute(
                "INSERT OR REPLACE INTO targets (day, symbol, share) VALUES (?1, ?2, ?3)",
                params![day.to_string(), symbol, share],
            )?;
        }
        change.execute(
            "INSERT OR REPLACE INTO facts VALUES ('decided', ?1)",
            [day.to_string()],
        )?;
        Ok(change.commit()?)
    }

    pub fn targets(&self) -> Result<Vec<Target>> {
        let mut query = self.file.prepare(
            "SELECT symbol, share, done FROM targets
             WHERE day = (SELECT value FROM facts WHERE name = 'decided') ORDER BY symbol",
        )?;
        let targets = query.query_map([], |row| {
            Ok(Target {
                symbol: row.get(0)?,
                share: row.get(1)?,
                done: row.get(2)?,
            })
        })?;
        Ok(targets.collect::<Result<_, _>>()?)
    }

    /// The coin is where the decision wants it. Until the next one it is left alone.
    pub fn note_done(&self, symbol: &str) -> Result<()> {
        let change = "UPDATE targets SET done = 1
             WHERE symbol = ?1 AND day = (SELECT value FROM facts WHERE name = 'decided')";
        self.file.execute(change, [symbol])?;
        Ok(())
    }

    // ── Stopping ──────────────────────────────────────────────────────────────

    pub fn stopped(&self) -> Result<Option<Stop>> {
        let Some(at) = self.fact("stopped_at")? else {
            return Ok(None);
        };
        let by: Option<String> = self.fact("stopped_by")?;
        let by = match by.as_deref() {
            Some("loss") => StopReason::Loss,
            _ => StopReason::Person,
        };
        Ok(Some(Stop { at, by }))
    }

    /// Keeps the first reason.
    pub fn stop(&self, at: i64, by: StopReason) -> Result<()> {
        if self.stopped()?.is_none() {
            let by = match by {
                StopReason::Person => "person",
                StopReason::Loss => "loss",
            };
            self.note("stopped_by", by)?;
            self.note("stopped_at", at)?;
        }
        Ok(())
    }

    /// Starts over from the value of now, or the old loss would stop it again at once.
    pub fn resume(&mut self, value: f64) -> Result<()> {
        let change = self.file.transaction()?;
        change.execute(
            "DELETE FROM facts WHERE name IN ('stopped_at', 'stopped_by', 'decided')",
            [],
        )?;
        change.execute(
            "INSERT OR REPLACE INTO facts VALUES ('highest', ?1)",
            [value.to_string()],
        )?;
        Ok(change.commit()?)
    }

    // ── Transactions ──────────────────────────────────────────────────────────

    /// Written down before it is sent, so a crash cannot make it unknown.
    pub fn note_sent(&self, sent: &Sent) -> Result<()> {
        let trade = sent.trade.as_ref();
        self.file.execute(
            "INSERT INTO sent (at, why, symbol, bought, value, nonce, hash, raw)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                sent.at,
                sent.why,
                trade.map(|trade| &trade.symbol),
                trade.map(|trade| trade.bought),
                trade.map_or(0.0, |trade| trade.value),
                sent.nonce as i64,
                sent.hash,
                sent.raw
            ],
        )?;
        Ok(())
    }

    /// There is never more than one.
    pub fn waiting(&self) -> Result<Option<Sent>> {
        let query = "SELECT id, at, why, symbol, bought, value, nonce, hash, raw FROM sent
                     WHERE state = 'waits' ORDER BY id LIMIT 1";
        let read = |row: &Row| {
            let symbol: Option<String> = row.get(3)?;
            let trade = match symbol {
                Some(symbol) => Some(Trade {
                    symbol,
                    bought: row.get(4)?,
                    value: row.get(5)?,
                }),
                None => None,
            };
            Ok(Sent {
                id: row.get(0)?,
                at: row.get(1)?,
                why: row.get(2)?,
                trade,
                nonce: row.get::<_, i64>(6)? as u64,
                hash: row.get(7)?,
                raw: row.get(8)?,
            })
        };
        Ok(self.file.query_row(query, [], read).optional()?)
    }

    /// `fee` is what the network took, in dollars. `block` is where it happened: what a node says
    /// about blocks before it is out of date. `balances` are those after it, if they are known.
    pub fn settle(
        &mut self,
        sent: &Sent,
        end: End,
        fee: f64,
        block: u64,
        balances: Option<String>,
    ) -> Result<()> {
        let (state, price) = match end {
            End::Worked(price) => ("worked", price),
            End::Failed => ("failed", None),
            End::Lost => ("lost", None),
        };
        let change = self.file.transaction()?;
        change.execute(
            "UPDATE sent SET state = ?2, price = ?3, fee = ?4 WHERE id = ?1",
            params![sent.id, state, price, fee],
        )?;
        let facts = [("block", Some(block.to_string())), ("balances", balances)];
        for (name, value) in facts {
            if let Some(value) = value {
                change.execute(
                    "INSERT OR REPLACE INTO facts VALUES (?1, ?2)",
                    params![name, value],
                )?;
            }
        }
        Ok(change.commit()?)
    }

    /// The number that the next transaction has at least.
    pub fn next_nonce(&self) -> Result<u64> {
        let query =
            "SELECT coalesce(max(nonce) + 1, 0) FROM sent WHERE state IN ('worked', 'failed')";
        let next: i64 = self.file.query_row(query, [], |row| row.get(0))?;
        Ok(next as u64)
    }

    /// How many transactions about a token failed since then.
    pub fn failed_with(&self, token: &str, at: i64) -> Result<u32> {
        let query = "SELECT count(*) FROM sent
                     WHERE state = 'failed' AND at >= ?1 AND instr(why, ?2) > 0";
        Ok(self
            .file
            .query_row(query, params![at, token], |row| row.get(0))?)
    }

    pub fn failed_since(&self, at: i64) -> Result<u32> {
        let query = "SELECT count(*) FROM sent WHERE state = 'failed' AND at >= ?1";
        Ok(self.file.query_row(query, [at], |row| row.get(0))?)
    }

    /// Dollars that went into coins since then.
    pub fn bought_since(&self, at: i64) -> Result<f64> {
        let query = "SELECT total(value) FROM sent
                     WHERE bought AND state IN ('waits', 'worked') AND at >= ?1";
        Ok(self.file.query_row(query, [at], |row| row.get(0))?)
    }

    pub fn fees(&self) -> Result<f64> {
        let query = "SELECT total(fee) FROM sent";
        Ok(self.file.query_row(query, [], |row| row.get(0))?)
    }

    /// The newest first.
    pub fn orders(&self, most: usize) -> Result<Vec<Order>> {
        let mut query = self.file.prepare(
            "SELECT at, symbol, bought, value, price, fee, hash FROM sent
             WHERE symbol IS NOT NULL AND price IS NOT NULL ORDER BY id DESC LIMIT ?1",
        )?;
        let orders = query.query_map([most as i64], |row| {
            Ok(Order {
                at: row.get(0)?,
                symbol: row.get(1)?,
                bought: row.get(2)?,
                value: row.get(3)?,
                price: row.get(4)?,
                fee: row.get(5)?,
                hash: row.get(6)?,
            })
        })?;
        Ok(orders.collect::<Result<_, _>>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book(folder: &tempfile::TempDir) -> Book {
        Book::open(&folder.path().join("wallet.db")).unwrap()
    }

    fn sent(trade: Option<Trade>) -> Sent {
        Sent {
            id: 1,
            at: 1_000,
            why: "a test".into(),
            trade,
            nonce: 226,
            hash: "0xaa".into(),
            raw: "0x02".into(),
        }
    }

    fn buy() -> Option<Trade> {
        Some(Trade {
            symbol: "ETH".into(),
            bought: true,
            value: 7.0,
        })
    }

    #[test]
    fn a_transaction_survives_a_crash_until_its_end_is_known() {
        let folder = tempfile::TempDir::new().unwrap();
        book(&folder).note_sent(&sent(buy())).unwrap();
        let mut book = book(&folder);
        assert_eq!(book.waiting().unwrap(), Some(sent(buy())));
        assert_eq!(book.bought_since(1_000).unwrap(), 7.0);
        assert!(book.orders(10).unwrap().is_empty());

        book.settle(&sent(buy()), End::Worked(Some(1_560.0)), 0.01, 9, None)
            .unwrap();
        assert_eq!(book.waiting().unwrap(), None);
        let orders = book.orders(10).unwrap();
        assert_eq!((orders.len(), orders[0].price), (1, 1_560.0));
        assert_eq!(
            (book.fees().unwrap(), book.bought_since(1_001).unwrap()),
            (0.01, 0.0)
        );
    }

    #[test]
    fn a_decision_ends_when_the_coin_is_there_and_the_next_one_starts_anew() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        let day = "2026-12-27".parse().unwrap();
        let open = |book: &Book| {
            let targets = book.targets().unwrap();
            targets.into_iter().filter(|target| !target.done).count()
        };
        book.decide(day, &[("BTC", 0.1), ("ETH", 0.2)]).unwrap();
        // One swap can be a part of the way.
        for end in [End::Failed, End::Lost, End::Worked(Some(1.0))] {
            book.settle(&sent(buy()), end, 0.0, 9, None).unwrap();
            assert_eq!(open(&book), 2, "{end:?}");
        }
        book.note_done("ETH").unwrap();
        assert_eq!(open(&book), 1);
        book.decide("2026-12-28".parse().unwrap(), &[("BTC", 0.0), ("ETH", 0.0)])
            .unwrap();
        assert_eq!(open(&book), 2);
    }

    #[test]
    fn a_stop_keeps_its_first_reason_and_a_new_start_forgets_the_old_loss() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        book.note("highest", 80.0).unwrap();
        book.decide("2026-12-27".parse().unwrap(), &[("BTC", 0.1)])
            .unwrap();
        book.stop(5, StopReason::Loss).unwrap();
        book.stop(6, StopReason::Person).unwrap();
        let stop = Stop {
            at: 5,
            by: StopReason::Loss,
        };
        assert_eq!(book.stopped().unwrap(), Some(stop));

        book.resume(56.0).unwrap();
        assert_eq!(book.stopped().unwrap(), None);
        assert_eq!(book.fact::<f64>("highest").unwrap(), Some(56.0));
        assert_eq!(
            (book.decided().unwrap(), book.targets().unwrap()),
            (None, vec![])
        );
    }
}
