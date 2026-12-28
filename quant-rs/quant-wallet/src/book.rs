//! What the trader has to remember, in one SQLite file. The money itself is on the chain, and is
//! counted there every time.

use std::{path::Path, str::FromStr};

use anyhow::{Context, Result};
use chrono::NaiveDate;
use quant_strategy::hourly::{self, Breakout};
use rusqlite::{params, Connection, OptionalExtension, Row, Transaction};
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
);
CREATE TABLE IF NOT EXISTS moments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL, hour INTEGER NOT NULL, price REAL NOT NULL, day REAL NOT NULL,
    asked_at INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('asked', 'open', 'closed', 'dropped')), why TEXT,
    units TEXT, paid REAL, entry REAL, stop REAL, best REAL, opened_at INTEGER,
    hit_at INTEGER, result REAL, closed_at INTEGER,
    UNIQUE (symbol, hour)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_moment_per_coin ON moments (symbol)
    WHERE state IN ('asked', 'open');";
/// Files from before there were moments do not have it.
const MOMENT_OF_SENT: &str = "ALTER TABLE sent ADD COLUMN moment INTEGER REFERENCES moments (id)";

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
    /// The number of the moment that it is for, if it is for one.
    pub moment: Option<i64>,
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

/// What a trade really did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fill {
    /// Dollars for one coin, with everything but the network's fee.
    pub price: f64,
    /// Of the coin, in its smallest unit.
    pub units: u128,
}

/// How a transaction ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    /// With what it did, if it was a trade.
    Worked(Option<Fill>),
    /// The chain took the fee and changed nothing else.
    Failed,
    /// It never got into the chain, and can no longer do anything there.
    Lost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    /// The owner said yes, and nothing is bought yet.
    Asked,
    Open,
    Closed,
    /// Nothing was bought.
    Dropped,
}

/// A breakout that the owner wants to have.
#[derive(Clone, Debug, PartialEq)]
pub struct Wish {
    pub symbol: String,
    /// The end of the hour in which the price broke out.
    pub hour: i64,
    /// The price at that time.
    pub price: f64,
    /// How far the price goes on a normal day, as a fraction.
    pub day: f64,
}

/// A wish, and what became of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Moment {
    pub id: i64,
    pub wish: Wish,
    pub asked_at: i64,
    pub state: State,
    /// Why nothing was bought, or why there is no result.
    pub why: Option<String>,
    pub bought: Option<Bought>,
    /// The fees of the network for it so far, in dollars.
    pub fees: f64,
    /// A multiple of what was at risk, after all costs.
    pub result: Option<f64>,
    pub closed_at: Option<i64>,
}

/// The coins of a moment. They are not those of the daily rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bought {
    pub units: u128,
    /// In dollars.
    pub paid: f64,
    pub stop: hourly::Stop,
    /// Since when it has to be sold.
    pub hit_at: Option<i64>,
}

fn breakout(day: f64) -> Breakout {
    // The wallet can bet on nothing else.
    Breakout { long: true, day }
}

impl Wish {
    /// The price went back so far that the breakout is over.
    pub fn is_over(&self, price: f64) -> bool {
        hourly::Stop::new(breakout(self.day), self.price).is_hit(price)
    }
}

impl Moment {
    /// Dollars that it has brought when its coins are worth this much each.
    pub fn gain(&self, price: f64) -> Option<f64> {
        let Bought { paid, stop, .. } = self.bought?;
        Some((price / stop.entry - 1.0) * paid - self.fees)
    }

    /// Dollars that it was meant to lose at its first stop.
    pub fn risk(&self) -> Option<f64> {
        Some(self.bought?.paid * self.wish.day)
    }
}

fn read_moment(row: &Row) -> rusqlite::Result<Moment> {
    let wish = Wish {
        symbol: row.get("symbol")?,
        hour: row.get("hour")?,
        price: row.get("price")?,
        day: row.get("day")?,
    };
    let bought = match row.get::<_, Option<String>>("units")? {
        Some(units) => Some(Bought {
            units: units.parse().map_err(|_| rusqlite::Error::InvalidQuery)?,
            paid: row.get("paid")?,
            stop: hourly::Stop {
                breakout: breakout(wish.day),
                entry: row.get("entry")?,
                price: row.get("stop")?,
                best: row.get("best")?,
            },
            hit_at: row.get("hit_at")?,
        }),
        None => None,
    };
    let state = match row.get::<_, String>("state")?.as_str() {
        "asked" => State::Asked,
        "open" => State::Open,
        "closed" => State::Closed,
        _ => State::Dropped,
    };
    Ok(Moment {
        id: row.get("id")?,
        wish,
        asked_at: row.get("asked_at")?,
        state,
        why: row.get("why")?,
        bought,
        fees: row.get("fees")?,
        result: row.get("result")?,
        closed_at: row.get("closed_at")?,
    })
}

/// `which` is a part of a query and never comes from a person.
fn some_moments(file: &Connection, which: &str) -> Result<Vec<Moment>> {
    let mut query = file.prepare(&format!(
        "SELECT *, (SELECT total(fee) FROM sent WHERE sent.moment = moments.id) AS fees
         FROM moments {which}"
    ))?;
    let moments = query.query_map([], read_moment)?;
    Ok(moments.collect::<Result<_, _>>()?)
}

/// The entry and the stop come from what was really bought.
fn open_moment(change: &Transaction, id: i64, paid: f64, fill: Fill, at: i64) -> Result<()> {
    let query = "SELECT day FROM moments WHERE id = ?1";
    let day = change.query_row(query, [id], |row| row.get(0))?;
    let stop = hourly::Stop::new(breakout(day), fill.price);
    change.execute(
        "UPDATE moments SET state = 'open', why = NULL, units = ?2, paid = ?3, entry = ?4,
             stop = ?5, best = ?6, opened_at = ?7 WHERE id = ?1",
        params![
            id,
            fill.units.to_string(),
            paid,
            stop.entry,
            stop.price,
            stop.best,
            at
        ],
    )?;
    Ok(())
}

/// Its fees have to be written down before.
fn close_moment(change: &Transaction, id: i64, price: f64, at: i64) -> Result<()> {
    let moment = some_moments(change, &format!("WHERE id = {id} AND state = 'open'"))?.pop();
    let moment = moment.context("a sale for a moment that is not open")?;
    let result = (moment.gain(price).zip(moment.risk())).map(|(gain, risk)| gain / risk);
    change.execute(
        "UPDATE moments SET state = 'closed', result = ?2, closed_at = ?3 WHERE id = ?1",
        params![id, result, at],
    )?;
    Ok(())
}

impl Book {
    pub fn open(path: &Path) -> Result<Self> {
        let file = Connection::open(path).with_context(|| format!("{}", path.display()))?;
        // The file is all that knows of a transaction between its signature and its receipt.
        file.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;")?;
        file.execute_batch(TABLES)?;
        let known = "SELECT count(*) FROM pragma_table_info('sent') WHERE name = 'moment'";
        if file.query_row(known, [], |row| row.get::<_, i64>(0))? == 0 {
            file.execute_batch(MOMENT_OF_SENT)?;
        }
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
            "INSERT INTO sent (at, why, symbol, bought, value, nonce, hash, raw, moment)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                sent.at,
                sent.why,
                trade.map(|trade| &trade.symbol),
                trade.map(|trade| trade.bought),
                trade.map_or(0.0, |trade| trade.value),
                sent.nonce as i64,
                sent.hash,
                sent.raw,
                sent.moment
            ],
        )?;
        Ok(())
    }

    /// There is never more than one.
    pub fn waiting(&self) -> Result<Option<Sent>> {
        let query = "SELECT id, at, why, symbol, bought, value, nonce, hash, raw, moment FROM sent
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
                moment: row.get(9)?,
            })
        };
        Ok(self.file.query_row(query, [], read).optional()?)
    }

    /// `fee` is what the network took, in dollars. `block` is where it happened: what a node says
    /// about blocks before it is out of date. `balances` are those after it, if they are known.
    /// A moment opens and closes in the same step, so a crash cannot come between the two.
    pub fn settle(
        &mut self,
        sent: &Sent,
        end: End,
        fee: f64,
        block: u64,
        balances: Option<String>,
    ) -> Result<()> {
        let (state, fill) = match end {
            End::Worked(fill) => ("worked", fill),
            End::Failed => ("failed", None),
            End::Lost => ("lost", None),
        };
        let change = self.file.transaction()?;
        change.execute(
            "UPDATE sent SET state = ?2, price = ?3, fee = ?4 WHERE id = ?1",
            params![sent.id, state, fill.map(|fill| fill.price), fee],
        )?;
        if let (Some(id), Some(trade), Some(fill)) = (sent.moment, &sent.trade, fill) {
            let at = chrono::Utc::now().timestamp_millis();
            if trade.bought {
                open_moment(&change, id, trade.value, fill, at)?;
            } else {
                close_moment(&change, id, fill.price, at)?;
            }
        }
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

    // ── Moments ───────────────────────────────────────────────────────────────

    /// The newest first.
    pub fn moments(&self, most: usize) -> Result<Vec<Moment>> {
        some_moments(
            &self.file,
            &format!("ORDER BY hour DESC, symbol LIMIT {most}"),
        )
    }

    /// All of a coin.
    pub fn moments_in(&self, symbol: &str) -> Result<Vec<Moment>> {
        let mut moments = some_moments(&self.file, "ORDER BY hour DESC")?;
        moments.retain(|moment| moment.wish.symbol == symbol);
        Ok(moments)
    }

    pub fn open_moments(&self) -> Result<Vec<Moment>> {
        some_moments(&self.file, "WHERE state = 'open' ORDER BY id")
    }

    /// Those that are not bought yet.
    pub fn asked_moments(&self) -> Result<Vec<Moment>> {
        some_moments(&self.file, "WHERE state = 'asked' ORDER BY id")
    }

    /// Written down before anything is bought. A moment that was dropped can be asked for again.
    /// Fails when the coin has another one that is not over.
    pub fn ask_moment(&self, wish: &Wish, at: i64) -> Result<()> {
        self.file.execute(
            "INSERT INTO moments (symbol, hour, price, day, asked_at, state)
             VALUES (?1, ?2, ?3, ?4, ?5, 'asked')
             ON CONFLICT (symbol, hour) DO UPDATE SET price = excluded.price, day = excluded.day,
                 asked_at = excluded.asked_at, state = 'asked', why = NULL
             WHERE state = 'dropped'",
            params![wish.symbol, wish.hour, wish.price, wish.day, at],
        )?;
        Ok(())
    }

    pub fn drop_moment(&self, id: i64, why: &str) -> Result<()> {
        let change = "UPDATE moments SET state = 'dropped', why = ?2
             WHERE id = ?1 AND state = 'asked'";
        self.file.execute(change, params![id, why])?;
        Ok(())
    }

    pub fn move_stop(&self, id: i64, stop: &hourly::Stop) -> Result<()> {
        let change = "UPDATE moments SET stop = ?2, best = ?3 WHERE id = ?1";
        self.file
            .execute(change, params![id, stop.price, stop.best])?;
        Ok(())
    }

    /// From now on it has to be sold, whatever the price does.
    pub fn note_hit(&self, id: i64, at: i64) -> Result<()> {
        let change = "UPDATE moments SET hit_at = coalesce(hit_at, ?2) WHERE id = ?1";
        self.file.execute(change, [id, at])?;
        Ok(())
    }

    /// The owner took some of its coins out of the wallet. What was paid for them goes with them.
    pub fn shrink_moment(&self, id: i64, from: u128, to: u128) -> Result<()> {
        let left = to as f64 / from as f64;
        let change = "UPDATE moments SET units = ?2, paid = paid * ?3 WHERE id = ?1";
        self.file
            .execute(change, params![id, to.to_string(), left])?;
        Ok(())
    }

    /// There is nothing left to sell, and so there is no result.
    pub fn lose_moment(&self, id: i64, why: &str, at: i64) -> Result<()> {
        let change = "UPDATE moments SET state = 'closed', why = ?2, closed_at = ?3 WHERE id = ?1";
        self.file.execute(change, params![id, why, at])?;
        Ok(())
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
            moment: None,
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

    fn worked(price: f64) -> End {
        End::Worked(Some(Fill {
            price,
            units: 4_000,
        }))
    }

    #[test]
    fn a_transaction_survives_a_crash_until_its_end_is_known() {
        let folder = tempfile::TempDir::new().unwrap();
        book(&folder).note_sent(&sent(buy())).unwrap();
        let mut book = book(&folder);
        assert_eq!(book.waiting().unwrap(), Some(sent(buy())));
        assert_eq!(book.bought_since(1_000).unwrap(), 7.0);
        assert!(book.orders(10).unwrap().is_empty());

        book.settle(&sent(buy()), worked(1_560.0), 0.01, 9, None)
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
        for end in [End::Failed, End::Lost, worked(1.0)] {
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
    fn wish(symbol: &str, hour: i64) -> Wish {
        Wish {
            symbol: symbol.into(),
            hour,
            price: 1_600.0,
            day: 0.03,
        }
    }

    /// One transaction for a moment, from before it is sent to its end.
    fn trade(book: &mut Book, moment: i64, bought: bool, end: End) {
        let trade = Some(Trade {
            bought,
            ..buy().unwrap()
        });
        let moment = Some(moment);
        book.note_sent(&Sent {
            moment,
            ..sent(trade)
        })
        .unwrap();
        let sent = book.waiting().unwrap().unwrap();
        assert_eq!(sent.moment, moment);
        book.settle(&sent, end, 0.01, 9, None).unwrap();
    }

    #[test]
    fn a_moment_is_opened_and_closed_by_what_its_trades_did() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        book.ask_moment(&wish("ETH", 7), 1_000).unwrap();
        let id = book.asked_moments().unwrap()[0].id;
        // What does not work changes nothing but the fees.
        for end in [End::Failed, End::Lost] {
            trade(&mut book, id, true, end);
            assert_eq!(book.asked_moments().unwrap().len(), 1, "{end:?}");
        }
        trade(&mut book, id, true, worked(2_000.0));
        assert!(book.asked_moments().unwrap().is_empty());
        let open = book.open_moments().unwrap().remove(0);
        let bought = open.bought.unwrap();
        assert_eq!((bought.units, bought.paid), (4_000, 7.0));
        assert_eq!((bought.stop.entry, bought.stop.price), (2_000.0, 1_940.0));
        // $7 that go up by 10%, less three fees.
        assert!((open.gain(2_200.0).unwrap() - 0.67).abs() < 1e-9);

        trade(&mut book, id, false, End::Failed);
        assert_eq!(book.open_moments().unwrap().len(), 1);
        trade(&mut book, id, false, worked(1_940.0));
        assert!(book.open_moments().unwrap().is_empty());
        let closed = book.moments(9).unwrap().remove(0);
        assert_eq!(closed.state, State::Closed);
        // Exactly at the stop it loses once what was at risk, and five fees.
        let result = -(0.21 + 0.05) / 0.21;
        assert!((closed.result.unwrap() - result).abs() < 1e-9, "{closed:?}");
    }

    #[test]
    fn a_moment_is_asked_for_once_and_a_coin_has_one_at_a_time() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        book.ask_moment(&wish("ETH", 7), 1_000).unwrap();
        book.ask_moment(&wish("ETH", 7), 2_000).unwrap();
        assert!(book.ask_moment(&wish("ETH", 8), 2_000).is_err());
        book.ask_moment(&wish("BTC", 8), 2_000).unwrap();
        let asked = book.asked_moments().unwrap();
        assert_eq!((asked.len(), asked[0].asked_at), (2, 1_000));

        trade(&mut book, asked[0].id, true, worked(2_000.0));
        for id in [asked[0].id, asked[1].id] {
            book.drop_moment(id, "a test").unwrap();
        }
        // Only what is not bought can be dropped, and only what was dropped starts again.
        assert_eq!(book.open_moments().unwrap().len(), 1);
        for symbol in ["ETH", "BTC"] {
            let hour = if symbol == "ETH" { 7 } else { 8 };
            book.ask_moment(&wish(symbol, hour), 3_000).unwrap();
        }
        let again = book.asked_moments().unwrap();
        assert_eq!((again.len(), again[0].id), (1, asked[1].id));
        assert_eq!((again[0].asked_at, &again[0].why), (3_000, &None));
    }

    /// The daily rule holds ether in it, a person has stopped it, and a sale is on its way.
    #[test]
    fn a_file_from_before_there_were_moments_can_be_opened() {
        let folder = tempfile::TempDir::new().unwrap();
        let path = folder.path().join("wallet.db");
        let old = Connection::open(&path).unwrap();
        let (tables, _) = TABLES
            .split_once("CREATE TABLE IF NOT EXISTS moments")
            .unwrap();
        old.execute_batch(tables).unwrap();
        old.execute_batch(
            "INSERT INTO facts VALUES ('decided', '2026-12-27'), ('highest', '58'),
                 ('stopped_at', '5'), ('stopped_by', 'person');
             INSERT INTO targets VALUES ('2026-12-27', 'ETH', 0.2, 1);
             INSERT INTO sent (at, why, symbol, bought, value, nonce, hash, raw, state, price, fee)
                 VALUES (1, 'change 7 USDC to ETH', 'ETH', 1, 7, 7, 'a', 'b', 'worked', 1600, 0.01);
             INSERT INTO sent (at, why, symbol, bought, value, nonce, hash, raw)
                 VALUES (2, 'change 0.004 ETH to USDC', 'ETH', 0, 6.4, 8, 'c', 'd');",
        )
        .unwrap();
        drop(old);
        for _ in 0..2 {
            let book = Book::open(&path).unwrap();
            assert_eq!(book.stopped().unwrap().unwrap().by, StopReason::Person);
            assert_eq!(book.targets().unwrap()[0].share, 0.2);
            assert_eq!(book.bought_since(0).unwrap(), 7.0);
            assert!(book.moments(9).unwrap().is_empty());
        }
        let mut book = Book::open(&path).unwrap();
        let sent = book.waiting().unwrap().unwrap();
        assert_eq!((sent.nonce, sent.moment), (8, None));
        book.settle(&sent, worked(1_590.0), 0.01, 9, None).unwrap();
        assert_eq!(book.orders(9).unwrap().len(), 2);

        book.resume(58.0).unwrap();
        book.ask_moment(&wish("ETH", 7), 1_000).unwrap();
        let id = book.asked_moments().unwrap()[0].id;
        trade(&mut book, id, true, worked(1_600.0));
        assert_eq!(book.open_moments().unwrap()[0].bought.unwrap().paid, 7.0);
    }
}
