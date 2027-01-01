//! What the trader has to remember, in one SQLite file. The money itself is on the chain, and is
//! counted there every time.

use std::{path::Path, str::FromStr};

use anyhow::{Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use quant_strategy::hourly::{self, Breakout};
use rusqlite::{params, Connection, OptionalExtension, Row, Transaction};
use serde::{Deserialize, Serialize};

use crate::{
    chain::{from_hex, hex, Word},
    gmx::{self, Change},
    trader::{leverage::Leverage, TAKEN_BACK_WITHIN},
};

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
CREATE UNIQUE INDEX IF NOT EXISTS one_waits ON sent (state) WHERE state = 'waits';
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
    WHERE state IN ('asked', 'open');
CREATE TABLE IF NOT EXISTS changes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    position TEXT NOT NULL, symbol TEXT NOT NULL, long INTEGER NOT NULL,
    kind TEXT NOT NULL, amount REAL, asked_at INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('asked', 'placed', 'done', 'ended', 'failed')), why TEXT,
    gmx_order TEXT, block INTEGER, paid REAL, ended_at INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS one_change_at_a_time ON changes (position)
    WHERE state = 'asked';
CREATE TABLE IF NOT EXISTS bets (
    position TEXT PRIMARY KEY, symbol TEXT NOT NULL, sizes TEXT NOT NULL,
    entered_at INTEGER, deposit TEXT
);";
/// Why an order that no keeper tried is over.
pub const NOT_IN_TIME: &str = "GMX's keepers did not do it within five minutes";
/// What a transaction is for, and who wanted a change. Files from before there were such things do
/// not have these.
const LATER_COLUMNS: [(&str, &str, &str); 8] = [
    // Without it an opening is as large as the dollars behind it.
    (
        "changes",
        "size",
        "ALTER TABLE changes ADD COLUMN size REAL",
    ),
    (
        "bets",
        "deposit",
        "ALTER TABLE bets ADD COLUMN deposit TEXT",
    ),
    // The last block in which it was as the program left it.
    ("bets", "block", "ALTER TABLE bets ADD COLUMN block INTEGER"),
    // The change that opened it. Without it, all that there ever were can be for it.
    ("bets", "since", "ALTER TABLE bets ADD COLUMN since INTEGER"),
    // What was signed to take its number.
    (
        "sent",
        "instead",
        "ALTER TABLE sent ADD COLUMN instead TEXT",
    ),
    (
        "sent",
        "moment",
        "ALTER TABLE sent ADD COLUMN moment INTEGER REFERENCES moments (id)",
    ),
    (
        "sent",
        "change",
        "ALTER TABLE sent ADD COLUMN change INTEGER REFERENCES changes (id)",
    ),
    (
        "changes",
        "by_rule",
        "ALTER TABLE changes ADD COLUMN by_rule INTEGER NOT NULL DEFAULT 0",
    ),
];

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
    /// The same for a change of a position on GMX.
    pub change: Option<i64>,
    pub nonce: u64,
    pub hash: String,
    pub raw: String,
    /// Those that take it back: they have the same number, and do nothing.
    pub instead: Vec<Instead>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Instead {
    pub hash: String,
    pub raw: String,
    pub gas: u64,
    pub max_fee: u128,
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
    /// GMX got the owner's change of a position. With the order that it is about.
    Changed(Word),
    /// The chain took the fee and changed nothing else.
    Failed,
    /// Another one took its number, which does nothing. So this one never comes.
    TakenBack,
    /// Its number is used, and the node cannot say by what, also after a long time.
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

/// The coins of a moment. They are not those of the rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bought {
    pub units: u128,
    /// In dollars.
    pub paid: f64,
    pub stop: hourly::Stop,
    /// Since when it has to be sold.
    pub hit_at: Option<i64>,
}

/// A position on GMX that belongs to the program.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnBet {
    /// GMX's key.
    pub position: String,
    pub symbol: String,
    /// Every size that it can have by the orders of the program: one, until nobody knows what became
    /// of an order.
    pub sizes: Vec<u128>,
    /// When GMX says that it was opened or added to for the last time, in seconds. Missing until it
    /// was seen after that.
    pub entered_at: Option<i64>,
    /// What is behind it, in the smallest unit. Missing until it was seen after an order.
    pub deposit: Option<u128>,
    /// The last block in which it was as the program left it.
    pub block: Option<u64>,
    /// Whether an order for it was ever larger than the dollars that went with it.
    pub borrowed: bool,
}

/// Something that the owner or the rule wants of a position on GMX, and what became of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub id: i64,
    /// GMX's key of the position.
    pub position: String,
    pub symbol: String,
    pub long: bool,
    pub change: Change,
    /// Nobody asked for it: it is for a bet of the rule.
    pub by_rule: bool,
    pub at: i64,
    pub state: Progress,
    /// Why it ended or failed.
    pub why: Option<String>,
    pub order: Option<Word>,
    /// The last block in which GMX was seen to have the order.
    pub block: u64,
    /// Dollars that GMX paid to the wallet.
    pub paid: Option<f64>,
    pub ended_at: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Progress {
    /// No transaction for it has worked yet.
    Asked,
    /// GMX has it: an order that waits, or one that is about to be removed.
    Placed,
    /// It happened.
    Done,
    /// It was not needed any more, or the owner changed it.
    Ended,
    /// It did not happen.
    Failed,
}

impl Progress {
    fn name(self) -> &'static str {
        match self {
            Self::Asked => "asked",
            Self::Placed => "placed",
            Self::Done => "done",
            Self::Ended => "ended",
            Self::Failed => "failed",
        }
    }
}

fn read_wish(kind: &str, amount: Option<f64>, size: Option<f64>) -> Option<Change> {
    match (Change::named(kind, amount)?, size) {
        (Change::Open { dollars, .. }, Some(size)) => Some(Change::Open { dollars, size }),
        (change, _) => Some(change),
    }
}

fn read_change(row: &Row) -> rusqlite::Result<Asked> {
    let broken = || rusqlite::Error::InvalidQuery;
    let amount = row.get::<_, Option<f64>>("amount")?;
    let kind: String = row.get("kind")?;
    let state: String = row.get("state")?;
    let all = [
        Progress::Asked,
        Progress::Placed,
        Progress::Done,
        Progress::Ended,
    ];
    let change = read_wish(&kind, amount, row.get("size")?).ok_or_else(broken)?;
    let order: Option<String> = row.get("gmx_order")?;
    let order = order.map(|key| from_hex(&key).ok().and_then(|key| key.try_into().ok()));
    Ok(Asked {
        id: row.get("id")?,
        position: row.get("position")?,
        symbol: row.get("symbol")?,
        long: row.get("long")?,
        change,
        by_rule: row.get("by_rule")?,
        at: row.get("asked_at")?,
        state: (all.into_iter().find(|known| known.name() == state)).unwrap_or(Progress::Failed),
        why: row.get("why")?,
        order: order.map(|key| key.ok_or_else(broken)).transpose()?,
        block: row.get::<_, Option<i64>>("block")?.unwrap_or(0) as u64,
        paid: row.get("paid")?,
        ended_at: row.get("ended_at")?,
    })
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
    // The sale happened all the same. What it was for can be over by now.
    let Some(moment) = moment else {
        return Ok(());
    };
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
        for (table, name, add) in LATER_COLUMNS {
            let known = "SELECT count(*) FROM pragma_table_info(?1) WHERE name = ?2";
            if file.query_row(known, [table, name], |row| row.get::<_, i64>(0))? == 0 {
                file.execute_batch(add)?;
            }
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

    pub fn forget(&self, name: &str) -> Result<()> {
        self.file
            .execute("DELETE FROM facts WHERE name = ?1", [name])?;
        Ok(())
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

    /// The end of the last hour that it decided with. A file from when it decided once a day has a
    /// day here. That is as good as none, so it decides anew.
    pub fn decided(&self) -> Result<Option<DateTime<Utc>>> {
        let text: Option<String> = self.fact("decided")?;
        Ok(text.and_then(|text| text.parse().ok()))
    }

    pub fn decide(&mut self, hour: DateTime<Utc>, shares: &[(&str, f64)]) -> Result<()> {
        let hour = hour.to_rfc3339_opts(SecondsFormat::Secs, true);
        let change = self.file.transaction()?;
        for (symbol, share) in shares {
            change.execute(
                "INSERT OR REPLACE INTO targets (day, symbol, share) VALUES (?1, ?2, ?3)",
                params![hour, symbol, share],
            )?;
        }
        change.execute(
            "INSERT OR REPLACE INTO facts VALUES ('decided', ?1)",
            [&hour],
        )?;
        let first = "UPDATE facts SET value = ?1 WHERE name = 'adjusts' AND value = 'next'";
        change.execute(first, [&hour])?;
        change.execute(
            "INSERT OR REPLACE INTO facts
             SELECT 'asked_before', CAST(COALESCE(MAX(id), 0) AS TEXT) FROM changes",
            [],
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

    /// GMX did not do this opening. The rule bets no more on this direction of the coin before the
    /// next decision. If it has decided again since it asked for it, that one still counts.
    pub fn note_no_bet(&self, asked: &Asked) -> Result<()> {
        let change = "UPDATE targets SET done = 1
                      WHERE symbol = ?1 AND iif(?2, share > 0, share < 0)
                          AND day = (SELECT value FROM facts WHERE name = 'decided')
                          AND ?3 > COALESCE((SELECT CAST(value AS INTEGER) FROM facts
                                             WHERE name = 'asked_before'), 0)";
        (self.file).execute(change, params![asked.symbol, asked.long, asked.id])?;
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
            "INSERT INTO sent (at, why, symbol, bought, value, nonce, hash, raw, moment, change)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                sent.at,
                sent.why,
                trade.map(|trade| &trade.symbol),
                trade.map(|trade| trade.bought),
                trade.map_or(0.0, |trade| trade.value),
                sent.nonce as i64,
                sent.hash,
                sent.raw,
                sent.moment,
                sent.change
            ],
        )?;
        Ok(())
    }

    /// There is never more than one.
    pub fn waiting(&self) -> Result<Option<Sent>> {
        let query = "SELECT id, at, why, symbol, bought, value, nonce, hash, raw, moment, change,
                         instead
                     FROM sent WHERE state = 'waits' ORDER BY id LIMIT 1";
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
            let sent = Sent {
                id: row.get(0)?,
                at: row.get(1)?,
                why: row.get(2)?,
                trade,
                nonce: row.get::<_, i64>(6)? as u64,
                hash: row.get(7)?,
                raw: row.get(8)?,
                moment: row.get(9)?,
                change: row.get(10)?,
                instead: Vec::new(),
            };
            Ok((sent, row.get::<_, Option<String>>(11)?))
        };
        let Some((mut sent, instead)) = self.file.query_row(query, [], read).optional()? else {
            return Ok(None);
        };
        if let Some(instead) = instead {
            sent.instead = serde_json::from_str(&instead)?;
        }
        Ok(Some(sent))
    }

    /// What was signed to take the number of a transaction. It has to be known before it is sent.
    pub fn note_instead(&self, sent: &Sent, new: Instead) -> Result<()> {
        let mut instead = sent.instead.clone();
        instead.push(new);
        let change = "UPDATE sent SET instead = ?2 WHERE id = ?1 AND state = 'waits'";
        let instead = serde_json::to_string(&instead)?;
        self.file.execute(change, params![sent.id, instead])?;
        Ok(())
    }

    /// `fee` is what the network took, in dollars. `block` is where it happened: what a node says
    /// about blocks before it is out of date. `balances` are those after it, if they are known.
    /// What becomes of a moment or of a change is in the same step, so a crash cannot come between
    /// the two.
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
            End::Changed(_) => ("worked", None),
            End::Failed => ("failed", None),
            End::TakenBack => ("replaced", None),
            End::Lost => ("lost", None),
        };
        let change = self.file.transaction()?;
        change.execute(
            "UPDATE sent SET state = ?2, price = ?3, fee = ?4 WHERE id = ?1",
            params![sent.id, state, fill.map(|fill| fill.price), fee],
        )?;
        let at = chrono::Utc::now().timestamp_millis();
        if let Some(id) = sent.change {
            let (state, order, why) = match end {
                End::Changed(order) => (Progress::Placed, Some(hex(&order)), None),
                End::Lost => (
                    Progress::Failed,
                    None,
                    Some("It did not get into the chain"),
                ),
                End::TakenBack => (
                    Progress::Failed,
                    None,
                    Some("It did not get into the chain, and never will"),
                ),
                End::Failed | End::Worked(_) => {
                    let why = "The network did not accept it, so nothing changed";
                    (Progress::Failed, None, Some(why))
                }
            };
            if let End::Lost = end {
                // It is given up because nobody could say what became of it. If it did get there, its
                // position still has to be known.
                resize_bet(&change, id, false)?;
            }
            // GMX keeps the key of an order when its price is moved.
            change.execute(
                "UPDATE changes SET state = 'ended', why = 'You changed it', ended_at = ?2
                 WHERE gmx_order = ?1 AND state = 'placed'",
                params![order, at],
            )?;
            let over = (state != Progress::Placed).then_some(at);
            change.execute(
                "UPDATE changes SET state = ?2, gmx_order = ?3, why = ?4, block = ?5, ended_at = ?6
                 WHERE id = ?1",
                params![id, state.name(), order, why, block as i64, over],
            )?;
        }
        if let (Some(id), Some(trade), Some(fill)) = (sent.moment, &sent.trade, fill) {
            if trade.bought {
                open_moment(&change, id, trade.value, fill, at)?;
            } else {
                close_moment(&change, id, fill.price, at)?;
            }
        }
        if let (End::Lost, Some(id), Some(trade)) = (end, sent.moment, &sent.trade) {
            // It is most likely done, and never done twice. What is there is the rule's now.
            let why = if trade.bought {
                "No node can say whether it was bought, so its coins belong to the rule"
            } else {
                "No node can say what its sale brought"
            };
            change.execute(
                "UPDATE moments SET state = 'closed', closed_at = ?2, why = ?3 WHERE id = ?1",
                params![id, at, why],
            )?;
        }
        if let End::Lost = end {
            // Something has its number, so nothing else can have it.
            change.execute(
                "INSERT OR REPLACE INTO facts VALUES ('used', ?1)",
                [sent.nonce.to_string()],
            )?;
        }
        // A machine of the node that is behind does not turn it back.
        change.execute(
            "INSERT INTO facts VALUES ('block', ?1) ON CONFLICT (name)
             DO UPDATE SET value = MAX(CAST(value AS INTEGER), CAST(excluded.value AS INTEGER))",
            [block.to_string()],
        )?;
        if let Some(balances) = balances {
            change.execute(
                "INSERT OR REPLACE INTO facts VALUES ('balances', ?1)",
                [balances],
            )?;
        }
        Ok(change.commit()?)
    }

    /// The number that the next transaction has at least.
    pub fn next_nonce(&self) -> Result<u64> {
        let query = "SELECT coalesce(max(nonce) + 1, 0) FROM
                         (SELECT nonce FROM sent WHERE state IN ('worked', 'failed', 'replaced')
                          UNION ALL SELECT CAST(value AS INTEGER) FROM facts WHERE name = 'used')";
        let next: i64 = self.file.query_row(query, [], |row| row.get(0))?;
        Ok(next as u64)
    }

    /// How many transactions about a token failed since then.
    pub fn failed_with(&self, token: &str, at: i64) -> Result<u32> {
        let query = "SELECT count(*) FROM sent WHERE state IN ('failed', 'replaced')
                         AND at >= ?1 AND instr(why, ?2) > 0";
        Ok(self
            .file
            .query_row(query, params![at, token], |row| row.get(0))?)
    }

    /// When the last transaction was sent that says this of itself.
    pub fn last_sent_for(&self, what: &str) -> Result<Option<i64>> {
        let query = "SELECT MAX(at) FROM sent WHERE instr(why, ?1) > 0";
        Ok(self.file.query_row(query, [what], |row| row.get(0))?)
    }

    /// Also those that did not arrive: taking one back costs a fee too. Without those for positions on
    /// GMX: each of them was one press of a button.
    /// On the way out those that bought something, or that were for GMX, hold up no sale.
    pub fn failed_since(&self, at: i64, leaving: bool) -> Result<u32> {
        let query = "SELECT count(*) FROM sent
                     WHERE (state = 'failed' AND at >= ?1 OR state = 'replaced' AND at >= ?2)
                         AND change IS NULL
                         AND NOT (?3 AND (COALESCE(bought, 0) OR instr(why, 'GMX') > 0))";
        let arrived = at.max(chrono::Utc::now().timestamp_millis() - TAKEN_BACK_WITHIN);
        Ok((self.file).query_row(query, params![at, arrived, leaving], |row| row.get(0))?)
    }

    /// Dollars that went into coins and into bets since then, or still can. They count from the wish
    /// on, and until this long after the last that is known of it. If nobody can say what became of
    /// one, it counts too.
    pub fn bought_since(&self, at: i64) -> Result<f64> {
        let query = "SELECT (SELECT total(value) FROM sent
                             WHERE bought AND state IN ('waits', 'worked', 'lost') AND at >= ?1)
                          + (SELECT total(amount) FROM changes LEFT JOIN
                                 (SELECT change, MAX(at) AS sent_at, MAX(state = 'lost') AS is_lost
                                  FROM sent GROUP BY change) ON change = changes.id
                             WHERE kind = 'open' AND (state != 'failed' OR is_lost)
                                 AND (state IN ('asked', 'placed') OR
                                      MAX(asked_at, COALESCE(sent_at, 0), COALESCE(ended_at, 0))
                                          >= ?1))";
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

    // ── Changes of positions on GMX ───────────────────────────────────────────

    /// The newest first.
    pub fn changes(&self, most: usize) -> Result<Vec<Asked>> {
        self.some_changes(&format!("ORDER BY id DESC LIMIT {most}"))
    }

    /// Those that are not sent yet, or whose transaction is on its way.
    pub fn asked_changes(&self) -> Result<Vec<Asked>> {
        self.some_changes("WHERE state = 'asked' ORDER BY id")
    }

    /// The last transaction that was written down.
    pub fn last_sent(&self) -> Result<i64> {
        let last = "SELECT COALESCE(MAX(id), 0) FROM sent";
        Ok(self.file.query_row(last, [], |row| row.get(0))?)
    }

    /// Dollars of the orders for a larger bet on a coin that the rule sent after this transaction: those
    /// that are in the bet, and those of which nobody knows it. One that was given up is such a one.
    pub fn added_after(&self, sent: i64, symbol: &str) -> Result<(f64, f64)> {
        let added = "SELECT
                 COALESCE(SUM(amount) FILTER (WHERE changes.state = 'done'), 0.0),
                 COALESCE(SUM(amount) FILTER (WHERE changes.state NOT IN ('done', 'failed')
                     OR sent.state = 'lost'), 0.0)
             FROM changes JOIN sent ON sent.change = changes.id
             WHERE kind = 'open' AND by_rule AND changes.symbol = ?2 AND sent.id > ?1
                 AND sent.state != 'failed'";
        let read = |row: &Row| Ok((row.get(0)?, row.get(1)?));
        Ok((self.file).query_row(added, params![sent, symbol], read)?)
    }

    /// Whether the last such order up to this transaction is in the bet. Missing while nobody knows.
    pub fn went_in(&self, sent: i64, symbol: &str) -> Result<Option<bool>> {
        let last = "SELECT CASE changes.state WHEN 'done' THEN 1 WHEN 'failed' THEN 0 END
             FROM changes JOIN sent ON sent.change = changes.id
             WHERE kind = 'open' AND by_rule AND changes.symbol = ?2 AND sent.id <= ?1
             ORDER BY sent.id DESC LIMIT 1";
        let state = (self.file).query_row(last, params![sent, symbol], |row| row.get(0));
        Ok(state.optional()?.flatten())
    }

    /// Those whose order waits at GMX.
    pub fn placed_changes(&self) -> Result<Vec<Asked>> {
        self.some_changes("WHERE state = 'placed' ORDER BY id")
    }

    /// `which` is a part of a query and never comes from a person.
    fn some_changes(&self, which: &str) -> Result<Vec<Asked>> {
        let mut query = (self.file).prepare(&format!("SELECT * FROM changes {which}"))?;
        let changes = query.query_map([], read_change)?;
        Ok(changes.collect::<Result<_, _>>()?)
    }

    /// Written down before anything is sent. Fails while the position has another one that is not
    /// sent yet.
    pub fn ask_change(
        &self,
        (position, symbol, long): (&str, &str, bool),
        change: Change,
        at: i64,
    ) -> Result<()> {
        let (kind, amount) = change.name();
        self.file.execute(
            "INSERT INTO changes (position, symbol, long, kind, amount, asked_at, state)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'asked')",
            params![position, symbol, long, kind, amount, at],
        )?;
        Ok(())
    }

    // ── Bets of the rule ──────────────────────────────────────────────────────

    /// Whether the owner lets the rule bet on falling prices.
    pub fn may_bet(&self) -> Result<bool> {
        Ok(self.fact("may_bet")?.unwrap_or(false))
    }

    /// Whether it lets the rule bet in this direction. On rising prices it does so only with more
    /// than the wallet has.
    pub fn may_bet_on(&self, long: bool) -> Result<bool> {
        if long {
            Ok(self.leverage()?.borrows())
        } else {
            self.may_bet()
        }
    }

    pub fn allow_bets(&mut self, yes: bool) -> Result<()> {
        self.decide_anew_with(&[("may_bet", &yes.to_string())])
    }

    /// How many times as large as the wallet the positions of the rule may be together.
    pub fn leverage(&self) -> Result<Leverage> {
        Ok(Leverage::of(self.fact("leverage")?))
    }

    pub fn set_leverage(&mut self, times: f64) -> Result<()> {
        self.decide_anew_with(&[("leverage", &times.to_string()), ("adjusts", "next")])
    }

    /// Whether the last decision is the first one with another leverage.
    pub fn adjusts(&self) -> Result<bool> {
        let hour: Option<String> = self.fact("decided")?;
        Ok(hour.is_some() && hour == self.fact("adjusts")?)
    }

    /// The owner has changed what the rule may do. It follows also in the same hour.
    fn decide_anew_with(&mut self, facts: &[(&str, &str)]) -> Result<()> {
        let change = self.file.transaction()?;
        change.execute("DELETE FROM facts WHERE name = 'decided'", [])?;
        for (name, value) in facts {
            change.execute(
                "INSERT OR REPLACE INTO facts VALUES (?1, ?2)",
                [name, value],
            )?;
        }
        Ok(change.commit()?)
    }

    /// Whether the last bet of the rule on this coin was on a rising price, and whether it was larger
    /// than the dollars behind it, whatever the owner allows now. It has one at a time.
    pub fn last_bet(&self, symbol: &str) -> Result<(bool, bool)> {
        let last = "SELECT long, COALESCE(size > amount, 0) FROM changes
                    WHERE symbol = ?1 AND kind = 'open' AND by_rule ORDER BY id DESC LIMIT 1";
        let last = (self.file).query_row(last, [symbol], |row| Ok((row.get(0)?, row.get(1)?)));
        Ok(last.optional()?.unwrap_or_default())
    }

    /// The positions on GMX that belong to the program.
    pub fn bets(&self) -> Result<Vec<OwnBet>> {
        // Before the first look after its opening, it was as the program left it when GMX got the order.
        let query = "WITH opens AS (SELECT changes.* FROM changes JOIN bets USING (position)
                         WHERE by_rule AND kind = 'open' AND changes.id >= COALESCE(since, 0))
                     SELECT position, symbol, sizes, entered_at, deposit,
                         COALESCE(block, (SELECT MAX(opens.block) FROM opens
                             WHERE opens.position = bets.position AND gmx_order IS NOT NULL)),
                         EXISTS (SELECT 1 FROM opens
                             WHERE opens.position = bets.position AND size > amount
                                 AND (state NOT IN ('asked', 'failed') OR opens.id IN
                                     (SELECT change FROM sent WHERE state = 'lost')))
                     FROM bets";
        let mut query = self.file.prepare(query)?;
        let bets = query.query_map([], |row| {
            let sizes = read_sizes(&row.get::<_, String>(2)?);
            Ok(OwnBet {
                position: row.get(0)?,
                symbol: row.get(1)?,
                sizes: sizes.ok_or(rusqlite::Error::InvalidQuery)?,
                entered_at: row.get(3)?,
                deposit: (row.get::<_, Option<String>>(4)?).and_then(|text| text.parse().ok()),
                block: row.get::<_, Option<i64>>(5)?.map(|block| block as u64),
                borrowed: row.get(6)?,
            })
        })?;
        Ok(bets.collect::<Result<_, _>>()?)
    }

    /// What the chain says of it in this block.
    pub fn count_bet(
        &self,
        position: &str,
        units: u128,
        (entered_at, deposit): (i64, u128),
        block: u64,
    ) -> Result<()> {
        let change = "UPDATE bets SET sizes = ?2, entered_at = ?3, deposit = ?4, block = ?5
                      WHERE position = ?1";
        let (units, deposit) = (units.to_string(), deposit.to_string());
        let values = params![position, units, entered_at, deposit, block as i64];
        self.file.execute(change, values)?;
        Ok(())
    }

    /// The positions that an order of the rule can have opened or made larger since then, though nobody
    /// can say whether it did.
    pub fn unsure_since(&self, at: i64) -> Result<Vec<String>> {
        let mut query = self.file.prepare(
            "SELECT position FROM changes JOIN sent ON sent.change = changes.id
             WHERE by_rule AND kind = 'open' AND sent.state = 'lost'
                 AND MAX(sent.at, COALESCE(ended_at, 0)) >= ?1",
        )?;
        let unsure = query.query_map([at], |row| row.get(0))?;
        Ok(unsure.collect::<Result<_, _>>()?)
    }

    /// There is none any more.
    pub fn forget_bet(&self, position: &str) -> Result<()> {
        let change = self.file.unchecked_transaction()?;
        forget_bet(&change, position)?;
        Ok(change.commit()?)
    }

    /// It is the owner's now. The fact `taken` says so until the wallet is counted without it, or a
    /// count that has to be done again would take it for a loss.
    pub fn give_bet_away(&self, position: &str, symbol: &str) -> Result<()> {
        let change = self.file.unchecked_transaction()?;
        forget_bet(&change, position)?;
        change.execute(
            "INSERT INTO facts VALUES ('taken', ?1)
                 ON CONFLICT (name) DO UPDATE SET value = value || ' ' || ?1",
            [symbol],
        )?;
        Ok(change.commit()?)
    }

    /// Like [`Book::ask_change`], for the rule. What it opens belongs to the program from here on.
    pub fn ask_by_rule(
        &mut self,
        (position, symbol, long): (&str, &str, bool),
        wish: Change,
        at: i64,
    ) -> Result<()> {
        let (kind, amount) = wish.name();
        let size = match wish {
            Change::Open { size, .. } => Some(size),
            _ => None,
        };
        let change = self.file.transaction()?;
        change.execute(
            "INSERT INTO changes
                 (position, symbol, long, kind, amount, asked_at, state, by_rule, size)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'asked', 1, ?7)",
            params![position, symbol, long, kind, amount, at, size],
        )?;
        if size.is_some() {
            change.execute(
                "INSERT OR IGNORE INTO bets (position, symbol, sizes, since)
                 VALUES (?1, ?2, '0', ?3)",
                params![position, symbol, change.last_insert_rowid()],
            )?;
        }
        Ok(change.commit()?)
    }

    /// The orders of the rule for this position that GMX had. Once everything is sold, also those of the
    /// owner: what they leave is still to be closed.
    pub fn orders_for(&self, position: &str) -> Result<Vec<Word>> {
        let is_stopped = self.stopped()?.is_some();
        let asked = self.some_changes(if is_stopped {
            "WHERE gmx_order IS NOT NULL"
        } else {
            "WHERE by_rule AND gmx_order IS NOT NULL"
        })?;
        let of_it = asked.into_iter().filter(|asked| asked.position == position);
        Ok(of_it.filter_map(|asked| asked.order).collect())
    }

    /// Whether it has made a bet on this coin smaller for the last decision already.
    pub fn has_closed_a_part(&self, symbol: &str) -> Result<bool> {
        let query = "SELECT EXISTS (SELECT 1 FROM changes
                     WHERE by_rule AND symbol = ?1 AND kind = 'close' AND amount < 1
                         AND state IN ('asked', 'placed', 'done')
                         AND id > COALESCE((SELECT CAST(value AS INTEGER) FROM facts
                                            WHERE name = 'asked_before'), 0))";
        Ok(self.file.query_row(query, [symbol], |row| row.get(0))?)
    }

    /// How many orders of the rule GMX ever had.
    pub fn orders_of_the_rule(&self) -> Result<usize> {
        let query = "SELECT count(*) FROM changes WHERE by_rule AND gmx_order IS NOT NULL";
        Ok(self.file.query_row(query, [], |row| row.get(0))?)
    }

    /// Whether nobody could say what became of a transaction that came after this one.
    pub fn has_lost_since(&self, sent: i64) -> Result<bool> {
        let query = "SELECT EXISTS (SELECT 1 FROM sent WHERE state = 'lost' AND id > ?1)";
        Ok(self.file.query_row(query, [sent], |row| row.get(0))?)
    }

    /// Whether the owner still lets the rule do this change. What opens nothing it may always do, but a part
    /// of its position is not enough any more when all of it may have to go.
    pub fn may_still(&self, change: i64) -> Result<bool> {
        let asked = self.some_changes(&format!("WHERE id = {change}"))?;
        let asked = asked
            .first()
            .context("a change that was never written down")?;
        let (dollars, size) = match asked.change {
            Change::Open { dollars, size } => (dollars, size),
            Change::Close(part) if part < 1.0 => {
                let is_it = |bet: &OwnBet| bet.position == asked.position;
                let all_of_it = self.stopped()?.is_some()
                    || self.decided()?.is_none()
                    || !self.may_bet_on(asked.long)?;
                return Ok(!all_of_it || !self.bets()?.iter().any(is_it));
            }
            _ => return Ok(true),
        };
        // The owner has changed what it may do, and it has not decided anew yet.
        let is_old = self.decided()?.is_none();
        let borrows_too_much = self.leverage()?.is_too_little(dollars, size);
        Ok(self.may_bet_on(asked.long)? && !borrows_too_much && !is_old)
    }

    /// Whether a transaction that buys or opens something may still be sent. The owner can have changed
    /// what the rule may do, or have asked for cash, after it was made. All else may always be sent.
    pub fn may_send(&self, sent: &Sent) -> Result<bool> {
        let (may_change, buys) = match sent.change {
            Some(id) => (self.may_still(id)?, self.buys(sent)?),
            None => (true, self.buys(sent)?),
        };
        // A moment is the owner's own wish, whatever the rule may do.
        let is_by_the_rule = sent.moment.is_none() && buys;
        let is_old = is_by_the_rule && self.decided()?.is_none();
        Ok(may_change && !is_old && (!buys || self.stopped()?.is_none()))
    }

    /// Whether a transaction buys a coin or opens a position.
    pub fn buys(&self, sent: &Sent) -> Result<bool> {
        let Some(change) = sent.change else {
            return Ok(sent.trade.as_ref().is_some_and(|trade| trade.bought));
        };
        let query = "SELECT kind = 'open' FROM changes WHERE id = ?1";
        Ok(self.file.query_row(query, [change], |row| row.get(0))?)
    }

    /// How many orders of the rule for the same as `wish` failed since then. To close a part is not the
    /// same as to close all of it.
    pub fn failed_by_rule(&self, symbol: &str, wish: Change, at: i64) -> Result<u32> {
        let query = "SELECT count(*) FROM changes
                     WHERE by_rule AND state = 'failed' AND symbol = ?1 AND kind = ?2
                         AND asked_at >= ?3 AND (kind != 'close' OR (amount < 1) = ?4)";
        let (kind, amount) = wish.name();
        let is_part = amount.is_some_and(|amount| amount < 1.0);
        let values = params![symbol, kind, at, is_part];
        Ok(self.file.query_row(query, values, |row| row.get(0))?)
    }

    /// The same for those that GMX refused. Each of them cost a fee. One that no keeper tried did not. Here
    /// too, those for a part hold up no close of all of it.
    pub fn refused_by_gmx(&self, symbol: &str, wish: Change, at: i64) -> Result<u32> {
        let query = "SELECT count(*) FROM changes
                     WHERE by_rule AND state = 'failed' AND gmx_order IS NOT NULL AND symbol = ?1
                         AND kind = ?2 AND asked_at >= ?3 AND instr(COALESCE(why, ''), ?4) = 0
                         AND (kind != 'close' OR (amount < 1) = ?5)";
        let (kind, amount) = wish.name();
        let is_part = amount.is_some_and(|amount| amount < 1.0);
        let values = params![symbol, kind, at, NOT_IN_TIME, is_part];
        Ok(self.file.query_row(query, values, |row| row.get(0))?)
    }

    // ── What becomes of changes ───────────────────────────────────────────────

    /// Forgets a wish for which nothing was ever sent, so it counts as nothing. Says whether it was one.
    pub fn drop_change(&self, id: i64) -> Result<bool> {
        let query = "DELETE FROM changes WHERE id = ?1 AND state = 'asked'
                         AND NOT EXISTS (SELECT 1 FROM sent WHERE change = ?1)";
        Ok(self.file.execute(query, [id])? == 1)
    }

    /// Its order was still there in this block, so what becomes of it is found in a later one.
    pub fn still_waits(&self, id: i64, block: u64) -> Result<()> {
        self.file.execute(
            "UPDATE changes SET block = MAX(block, ?2) WHERE id = ?1 AND state = 'placed'",
            params![id, block],
        )?;
        Ok(())
    }

    /// The end of a change that is not over yet.
    pub fn end_change(
        &self,
        id: i64,
        state: Progress,
        why: Option<&str>,
        paid: Option<f64>,
        at: i64,
    ) -> Result<()> {
        let sure = (state == Progress::Done).then_some(true);
        self.finish(id, (state, why, paid, at), sure)
    }

    /// The same when nobody knows what became of it. If it is one of the rule, its bet can have the old
    /// size or the new one.
    pub fn end_in_doubt(&self, id: i64, state: Progress, why: &str, at: i64) -> Result<()> {
        self.finish(id, (state, Some(why), None, at), Some(false))
    }

    fn finish(
        &self,
        id: i64,
        (state, why, paid, at): (Progress, Option<&str>, Option<f64>, i64),
        resizes: Option<bool>,
    ) -> Result<()> {
        // Together, or a bet that has a new size would look as if somebody else had changed it.
        let change = self.file.unchecked_transaction()?;
        if let Some(sure) = resizes {
            resize_bet(&change, id, sure)?;
        }
        change.execute(
            "UPDATE changes SET state = ?2, why = ?3, paid = ?4, ended_at = ?5
             WHERE id = ?1 AND state IN ('asked', 'placed')",
            params![id, state.name(), why, paid, at],
        )?;
        Ok(change.commit()?)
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

    /// When the first stop was hit of those that are not sold yet.
    pub fn first_hit(&self) -> Result<Option<i64>> {
        let query = "SELECT MIN(hit_at) FROM moments WHERE state = 'open'";
        Ok(self.file.query_row(query, [], |row| row.get(0))?)
    }

    /// There is nothing left to sell, and so there is no result.
    pub fn lose_moment(&self, id: i64, why: &str, at: i64) -> Result<()> {
        let change = "UPDATE moments SET state = 'closed', why = ?2, closed_at = ?3 WHERE id = ?1";
        self.file.execute(change, params![id, why, at])?;
        Ok(())
    }
}

fn read_sizes(text: &str) -> Option<Vec<u128>> {
    text.split(' ').map(|size| size.parse().ok()).collect()
}

fn forget_bet(change: &Transaction, position: &str) -> Result<()> {
    change.execute(
        "DELETE FROM facts WHERE name = 'unclear ' || ?1",
        [position],
    )?;
    // Its stop was reached, or the owner closed it or took it over. The rule opens no other one
    // before the next hour then. Without borrowed money it opens no long at all. So the coin that it
    // wants in place of one does not have to wait.
    change.execute(
        "UPDATE targets SET done = 1
         WHERE iif((SELECT long FROM changes WHERE position = ?1 ORDER BY id DESC LIMIT 1),
                   share > 0, share < 0)
             AND (share < 0 OR (SELECT CAST(value AS REAL) FROM facts WHERE name = 'leverage') > 1)
             AND day = (SELECT value FROM facts WHERE name = 'decided')
             AND symbol = (SELECT symbol FROM bets
                           WHERE position = ?1 AND (sizes != '0' OR entered_at IS NOT NULL))",
        [position],
    )?;
    change.execute("DELETE FROM bets WHERE position = ?1", [position])?;
    Ok(())
}

/// GMX has done this order, or maybe if it is not sure. If it is one of the rule, the bet has another
/// size now.
fn resize_bet(file: &Connection, id: i64, sure: bool) -> Result<()> {
    let query = "SELECT bets.position, kind, amount, sizes, size
                 FROM changes JOIN bets USING (position)
                 WHERE id = ?1 AND by_rule AND state IN ('asked', 'placed')";
    let found = file.query_row(query, [id], |row| {
        let (position, kind): (String, String) = (row.get(0)?, row.get(1)?);
        let wish = read_wish(&kind, row.get(2)?, row.get(4)?);
        Ok((position, wish, row.get::<_, String>(3)?))
    });
    let Some((position, wish, sizes)) = found.optional()? else {
        return Ok(());
    };
    let before = read_sizes(&sizes).context("a bet without a size")?;
    let mut sizes = if sure { Vec::new() } else { before.clone() };
    let opens = matches!(wish, Some(Change::Open { .. }));
    match wish {
        Some(Change::Open { size, .. }) => {
            let more = gmx::units_of_size(size);
            sizes.extend(before.iter().map(|units| units + more));
            // The stop of the old one can have come first. Then this is all.
            sizes.push(more);
        }
        Some(Change::Close(share)) => {
            sizes.extend(before.iter().map(|units| units - gmx::part(*units, share)));
        }
        _ => return Ok(()),
    }
    sizes.sort_unstable();
    sizes.dedup();
    let sizes: Vec<String> = sizes.iter().map(u128::to_string).collect();
    // An opening gives the position a new time, and every order changes what is behind it. The next
    // look finds both out.
    let change =
        "UPDATE bets SET sizes = ?2, entered_at = iif(?3, NULL, entered_at), deposit = NULL
                  WHERE position = ?1";
    file.execute(change, params![position, sizes.join(" "), opens])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Book {
        /// Changes something behind the back of the program.
        pub fn run(&self, change: &str, value: &str) {
            self.file.execute(change, [value]).unwrap();
        }
    }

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
            change: None,
            nonce: 226,
            hash: "0xaa".into(),
            raw: "0x02".into(),
            instead: Vec::new(),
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
        let hour = "2026-12-27T05:00:00Z".parse().unwrap();
        let open = |book: &Book| {
            let targets = book.targets().unwrap();
            targets.into_iter().filter(|target| !target.done).count()
        };
        book.decide(hour, &[("BTC", 0.1), ("ETH", 0.2)]).unwrap();
        assert_eq!(book.decided().unwrap(), Some(hour));
        // One swap can be a part of the way.
        for end in [End::Failed, End::Lost, worked(1.0)] {
            book.settle(&sent(buy()), end, 0.0, 9, None).unwrap();
            assert_eq!(open(&book), 2, "{end:?}");
        }
        book.note_done("ETH").unwrap();
        assert_eq!(open(&book), 1);
        book.decide(
            "2026-12-27T06:00:00Z".parse().unwrap(),
            &[("BTC", 0.0), ("ETH", 0.0)],
        )
        .unwrap();
        assert_eq!(open(&book), 2);
    }

    #[test]
    fn a_stop_keeps_its_first_reason_and_a_new_start_forgets_the_old_loss() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        book.note("highest", 80.0).unwrap();
        book.decide("2026-12-27T05:00:00Z".parse().unwrap(), &[("BTC", 0.1)])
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
        for end in [End::Failed, End::TakenBack] {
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

    /// The rule holds ether in it, a person has stopped it, and a sale is on its way.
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
            assert_eq!(book.decided().unwrap(), None, "a day is no hour");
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

    /// One transaction for a change, from before it is sent to its end.
    fn settle_change(book: &mut Book, change: i64, end: End) {
        let change = Some(change);
        book.note_sent(&Sent {
            change,
            ..sent(None)
        })
        .unwrap();
        let sent = book.waiting().unwrap().unwrap();
        assert_eq!(sent.change, change);
        book.settle(&sent, end, 0.01, 9, None).unwrap();
    }

    const OF: (&str, &str, bool) = ("0xaa", "ETH", true);

    #[test]
    fn a_change_waits_at_gmx_after_its_transaction_and_is_never_asked_twice() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        book.ask_change(OF, Change::Stop(1_500.0), 1_000).unwrap();
        let again = book.ask_change(OF, Change::Close(1.0), 1_001);
        assert!(again.is_err(), "the position has one that is not sent yet");
        let other = ("0xbb", "BTC", false);
        book.ask_change(other, Change::RemoveStop, 1_002).unwrap();
        let ids: Vec<_> = (book.asked_changes().unwrap().iter())
            .map(|asked| asked.id)
            .collect();
        assert_eq!(ids, [1, 2]);

        settle_change(&mut book, 1, End::Changed([5; 32]));
        let placed = book.placed_changes().unwrap();
        assert_eq!((placed.len(), placed[0].order), (1, Some([5; 32])));
        assert_eq!((placed[0].block, placed[0].ended_at), (9, None));
        for (at, last) in [(12, 12), (11, 12)] {
            book.still_waits(1, at).unwrap();
            assert_eq!(book.placed_changes().unwrap()[0].block, last);
        }
        book.end_change(1, Progress::Done, None, Some(7.5), 2_000)
            .unwrap();
        // What is over stays as it was.
        book.end_change(1, Progress::Failed, Some("late"), None, 3_000)
            .unwrap();
        let done = &book.changes(9).unwrap()[1];
        assert_eq!((done.state, done.paid), (Progress::Done, Some(7.5)));
        assert_eq!((done.ended_at, &done.why), (Some(2_000), &None));
    }

    #[test]
    fn a_change_whose_transaction_did_nothing_has_failed_and_is_not_tried_again() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        for (at, end) in [End::Failed, End::Lost, End::Worked(None)]
            .into_iter()
            .enumerate()
        {
            book.ask_change(OF, Change::Close(0.5), 1_000).unwrap();
            settle_change(&mut book, at as i64 + 1, end);
            assert!(book.asked_changes().unwrap().is_empty());
            let last = &book.changes(1).unwrap()[0];
            assert_eq!(last.state, Progress::Failed);
            assert!(last.why.is_some() && last.ended_at.is_some());
        }
        // They hold up none of the wallet's own trades.
        assert_eq!(book.failed_since(0, false).unwrap(), 0);
    }

    #[test]
    fn a_stop_that_is_moved_ends_the_wish_for_the_old_one() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        for (id, price) in [(1, 1_500.0), (2, 1_550.0)] {
            book.ask_change(OF, Change::Stop(price), 1_000).unwrap();
            settle_change(&mut book, id, End::Changed([5; 32]));
        }
        book.ask_change(OF, Change::TakeProfit(1_900.0), 1_000)
            .unwrap();
        settle_change(&mut book, 3, End::Changed([6; 32]));
        let states: Vec<_> = (book.changes(9).unwrap().iter())
            .map(|change| change.state)
            .collect();
        assert_eq!(
            states,
            [Progress::Placed, Progress::Placed, Progress::Ended]
        );
    }

    #[test]
    fn a_file_from_before_there_were_changes_is_carried_on() {
        let folder = tempfile::TempDir::new().unwrap();
        let path = folder.path().join("wallet.db");
        let old = Connection::open(&path).unwrap();
        old.execute_batch(
            "CREATE TABLE sent (
                 id INTEGER PRIMARY KEY AUTOINCREMENT, at INTEGER NOT NULL, why TEXT NOT NULL,
                 symbol TEXT, bought INTEGER, value REAL,
                 nonce INTEGER NOT NULL, hash TEXT NOT NULL, raw TEXT NOT NULL,
                 state TEXT NOT NULL DEFAULT 'waits', price REAL, fee REAL, moment INTEGER
             );
             INSERT INTO sent (at, why, symbol, bought, value, nonce, hash, raw)
             VALUES (1000, 'a test', 'ETH', 1, 7, 226, '0xaa', '0x02');",
        )
        .unwrap();
        drop(old);
        for _ in 0..2 {
            let book = book(&folder);
            assert_eq!(book.waiting().unwrap(), Some(sent(buy())));
            assert!(book.changes(9).unwrap().is_empty());
        }
    }

    #[test]
    fn what_orders_added_is_counted_from_the_transaction_that_was_last() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        assert_eq!(book.last_sent().unwrap(), 0);
        let open = |book: &mut Book, nonce: u64, dollars: f64| {
            let wish = Change::open(dollars);
            book.ask_by_rule(("0xcc", "ETH", false), wish, 5).unwrap();
            let id = book.asked_changes().unwrap()[0].id;
            let mut sent = sent(buy());
            (sent.nonce, sent.trade, sent.change) = (nonce, None, Some(id));
            book.note_sent(&sent).unwrap();
            let sent = book.waiting().unwrap().unwrap();
            (book.settle(&sent, End::Changed([7; 32]), 0.0, 9, None)).unwrap();
            id
        };
        let first = open(&mut book, 1, 20.0);
        // Nobody knows yet what became of it.
        assert_eq!(book.added_after(0, "ETH").unwrap(), (0.0, 20.0));
        assert_eq!(book.went_in(1, "ETH").unwrap(), None);
        assert_eq!(book.added_after(0, "BTC").unwrap(), (0.0, 0.0));
        (book.end_change(first, Progress::Done, None, None, 6)).unwrap();
        assert_eq!(book.added_after(0, "ETH").unwrap(), (20.0, 0.0));
        let counted = book.last_sent().unwrap();
        assert_eq!(book.added_after(counted, "ETH").unwrap(), (0.0, 0.0));
        assert_eq!(book.went_in(counted, "ETH").unwrap(), Some(true));
        // GMX gives the dollars back.
        let second = open(&mut book, 2, 9.0);
        (book.end_change(second, Progress::Failed, None, None, 7)).unwrap();
        assert_eq!(book.added_after(counted, "ETH").unwrap(), (0.0, 0.0));
        let counted = book.last_sent().unwrap();
        assert_eq!(book.went_in(counted, "ETH").unwrap(), Some(false));
        assert_eq!(book.went_in(counted, "BTC").unwrap(), None);
        // One that is given up can still get into the chain.
        (book.ask_by_rule(("0xcc", "ETH", false), Change::open(8.0), 8)).unwrap();
        let mut last = sent(buy());
        let id = book.asked_changes().unwrap()[0].id;
        (last.nonce, last.trade, last.change) = (3, None, Some(id));
        book.note_sent(&last).unwrap();
        let last = book.waiting().unwrap().unwrap();
        book.settle(&last, End::Lost, 0.0, 9, None).unwrap();
        assert_eq!(book.added_after(counted, "ETH").unwrap(), (0.0, 8.0));
    }

    #[test]
    fn a_purchase_counts_until_a_day_after_the_last_that_is_known_of_it() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        let bought = |book: &Book, at: i64| book.bought_since(at).unwrap();
        (book.ask_by_rule(("0xcc", "ETH", false), Change::open(60.0), 100)).unwrap();
        assert_eq!((bought(&book, 100), bought(&book, 101)), (60.0, 60.0));
        let id = book.asked_changes().unwrap()[0].id;
        let mut sent = sent(None);
        (sent.at, sent.change) = (200, Some(id));
        book.note_sent(&sent).unwrap();
        assert_eq!((bought(&book, 200), bought(&book, 201)), (60.0, 60.0));
        // As long as GMX can still do it, it counts, and when nobody knows what became of it too.
        let sent = book.waiting().unwrap().unwrap();
        (book.settle(&sent, End::Changed([7; 32]), 0.0, 9, None)).unwrap();
        assert_eq!(bought(&book, 999), 60.0);
        book.settle(&sent, End::Lost, 0.0, 9, None).unwrap();
        assert_eq!(bought(&book, 200), 60.0);
        book.settle(&sent, End::TakenBack, 0.0, 9, None).unwrap();
        assert_eq!(bought(&book, 0), 0.0);

        (book.ask_by_rule(("0xcc", "ETH", false), Change::open(20.0), 300)).unwrap();
        let id = book.asked_changes().unwrap()[0].id;
        (book.end_change(id, Progress::Done, None, None, 900)).unwrap();
        assert_eq!((bought(&book, 900), bought(&book, 901)), (20.0, 0.0));
        let mut coin = self::sent(buy());
        coin.at = 950;
        book.note_sent(&coin).unwrap();
        let coin = book.waiting().unwrap().unwrap();
        let value = coin.trade.as_ref().unwrap().value;
        book.settle(&coin, End::Lost, 0.0, 9, None).unwrap();
        assert_eq!(bought(&book, 950), value);
    }

    #[test]
    fn a_bet_is_as_it_was_left_from_the_block_of_its_order_on() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        (book.ask_by_rule(("0xcc", "ETH", false), Change::open(9.0), 5)).unwrap();
        assert_eq!(book.bets().unwrap()[0].block, None);
        let mut sent = sent(None);
        sent.change = Some(book.asked_changes().unwrap()[0].id);
        book.note_sent(&sent).unwrap();
        let sent = book.waiting().unwrap().unwrap();
        (book.settle(&sent, End::Changed([7; 32]), 0.0, 9, None)).unwrap();
        assert_eq!(book.bets().unwrap()[0].block, Some(9));
        book.count_bet("0xcc", 1, (1, 1), 20).unwrap();
        assert_eq!(book.bets().unwrap()[0].block, Some(20));
    }

    #[test]
    fn only_what_gmx_did_for_this_bet_is_borrowed_for_it() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        let borrows = Change::Open {
            dollars: 2.0,
            size: 10.0,
        };
        let mut does = |wish: Change, end: Progress| {
            (book.ask_by_rule(("0xcc", "ETH", false), wish, 5)).unwrap();
            let id = book.asked_changes().unwrap()[0].id;
            let asked = book.bets().unwrap()[0].borrowed;
            book.end_change(id, end, None, None, 6).unwrap();
            (asked, book.bets().unwrap()[0].borrowed)
        };
        assert_eq!(does(borrows, Progress::Failed), (false, false));
        assert_eq!(does(Change::open(9.0), Progress::Done), (false, false));
        assert_eq!(does(borrows, Progress::Done), (false, true));
        assert_eq!(does(Change::open(9.0), Progress::Done), (true, true));
        // That of another coin is not that of this one.
        (book.ask_by_rule(("0xbb", "BTC", false), Change::open(9.0), 7)).unwrap();
        let bets = book.bets().unwrap();
        let of = |key: &str| bets.iter().find(|bet| bet.position == key).unwrap();
        assert!(of("0xcc").borrowed && !of("0xbb").borrowed);
        // The next one in the same coin has the same name, and its own history.
        book.forget_bet("0xcc").unwrap();
        (book.ask_by_rule(("0xcc", "ETH", false), Change::open(9.0), 7)).unwrap();
        assert!(!book.bets().unwrap().iter().any(|bet| bet.borrowed));
    }

    #[test]
    fn the_number_of_one_that_nobody_knows_of_is_not_used_again() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        book.note_sent(&sent(buy())).unwrap();
        let waits = book.waiting().unwrap().unwrap();
        // There is never another one that waits.
        assert!(book.note_sent(&sent(buy())).is_err());
        book.settle(&waits, End::Lost, 0.0, 9, None).unwrap();
        assert_eq!(book.next_nonce().unwrap(), waits.nonce + 1);
    }

    #[test]
    fn a_sale_is_written_down_also_if_what_it_was_for_is_over() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        book.ask_moment(&wish("ETH", 7), 1_000).unwrap();
        let id = book.asked_moments().unwrap()[0].id;
        trade(&mut book, id, true, worked(2_000.0));
        book.lose_moment(id, "gone", 1_000).unwrap();
        trade(&mut book, id, false, worked(1_940.0));
        assert!(book.waiting().unwrap().is_none());
    }

    #[test]
    fn a_breakout_is_not_sold_twice_when_nobody_knows_what_its_sale_brought() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        book.ask_moment(&wish("ETH", 7), 1_000).unwrap();
        let id = book.asked_moments().unwrap()[0].id;
        trade(&mut book, id, true, worked(2_000.0));
        assert_eq!(book.first_hit().unwrap(), None);
        book.note_hit(id, 77).unwrap();
        assert_eq!(book.first_hit().unwrap(), Some(77));
        trade(&mut book, id, false, End::Lost);
        assert!(book.open_moments().unwrap().is_empty());
        assert_eq!(book.first_hit().unwrap(), None);
        assert_eq!(book.moments(1).unwrap()[0].state, State::Closed);

        // A purchase that nobody knows of is most likely done, and the same is not bought again.
        book.ask_moment(&wish("ETH", 8), 1_000).unwrap();
        let id = book.asked_moments().unwrap()[0].id;
        trade(&mut book, id, true, End::Lost);
        assert!(book.asked_moments().unwrap().is_empty());
        book.ask_moment(&wish("ETH", 8), 2_000).unwrap();
        assert!(book.asked_moments().unwrap().is_empty());
        let moment = book.moments(1).unwrap().remove(0);
        assert!(moment.why.unwrap().contains("belong to the rule"));
    }

    #[test]
    fn a_part_that_cannot_be_closed_holds_up_no_end() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        for _ in 0..3 {
            (book.ask_by_rule(("0x1", "ETH", false), Change::Close(0.4), 1_000)).unwrap();
            let id = book.asked_changes().unwrap()[0].id;
            (book.end_change(id, Progress::Failed, None, None, 1_000)).unwrap();
        }
        let failed = |wish| book.failed_by_rule("ETH", wish, 0).unwrap();
        assert_eq!(failed(Change::Close(0.2)), 3);
        assert_eq!(failed(Change::Close(1.0)), 0);
        assert_eq!(failed(Change::Stop(2_000.0)), 0);
    }

    #[test]
    fn what_has_to_be_taken_back_counts_as_a_failure() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        let now = chrono::Utc::now().timestamp_millis();
        for end in [End::TakenBack, End::Failed, End::Worked(None)] {
            let mut sent = sent(buy());
            (sent.why, sent.at) = ("swap ETH".into(), now);
            book.note_sent(&sent).unwrap();
            let waits = book.waiting().unwrap().unwrap();
            book.settle(&waits, end, 0.0, 9, None).unwrap();
        }
        assert_eq!(book.failed_since(0, false).unwrap(), 2);
        assert_eq!(book.failed_with("ETH", 0).unwrap(), 2);
        // Neither says anything about a sale.
        assert_eq!(book.failed_since(0, true).unwrap(), 0);
        let mut sale = sent(None);
        (sale.why, sale.at) = ("swap ETH".into(), now);
        book.note_sent(&sale).unwrap();
        let waits = book.waiting().unwrap().unwrap();
        book.settle(&waits, End::TakenBack, 0.0, 9, None).unwrap();
        assert_eq!(book.failed_since(0, true).unwrap(), 1);
        // One that did not arrive is soon forgotten, and one that failed is not.
        let long_ago = (now - TAKEN_BACK_WITHIN - 1).to_string();
        book.run("UPDATE sent SET at = ?1", &long_ago);
        assert_eq!(book.failed_since(0, false).unwrap(), 1);
        assert_eq!(book.failed_since(0, true).unwrap(), 0);
    }

    #[test]
    fn what_was_made_before_the_owner_changed_something_is_not_sent_any_more() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        let hour = DateTime::from_timestamp(1_800_000_000, 0).unwrap();
        let sale = Some(Trade {
            bought: false,
            ..buy().unwrap()
        });
        let (buys, sells) = (sent(buy()), sent(sale));
        let mut moment = sent(buy());
        moment.moment = Some(1);
        let may = |book: &Book| [&buys, &sells, &moment].map(|sent| book.may_send(sent).unwrap());
        book.decide(hour, &[("BTC", 0.4)]).unwrap();
        assert_eq!(may(&book), [true; 3]);
        // The owner lowers the leverage. The moment is their own wish.
        book.set_leverage(1.0).unwrap();
        assert_eq!(may(&book), [false, true, true]);
        book.decide(hour, &[("BTC", 0.4)]).unwrap();
        book.stop(7, StopReason::Person).unwrap();
        assert_eq!(may(&book), [false, true, false]);
    }

    #[test]
    fn a_bet_of_the_first_version_is_still_known() {
        let folder = tempfile::TempDir::new().unwrap();
        let old = Connection::open(folder.path().join("wallet.db")).unwrap();
        let made = "CREATE TABLE bets (position TEXT PRIMARY KEY, symbol TEXT NOT NULL,
                        sizes TEXT NOT NULL, entered_at INTEGER);
                    INSERT INTO bets VALUES ('0xcc', 'ETH', '7', 60);";
        old.execute_batch(made).unwrap();
        // Its short was made larger with borrowed money.
        old.execute_batch(TABLES).unwrap();
        let changed = "ALTER TABLE changes ADD COLUMN by_rule INTEGER NOT NULL DEFAULT 0;
                       ALTER TABLE changes ADD COLUMN size REAL;
                       INSERT INTO changes
                           (position, symbol, long, kind, amount, asked_at, state, by_rule, size)
                       VALUES ('0xcc', 'ETH', 0, 'open', 2, 5, 'done', 1, 10)";
        old.execute_batch(changed).unwrap();
        drop(old);
        for _ in 0..2 {
            let bet = book(&folder).bets().unwrap().remove(0);
            assert!(bet.borrowed && bet.block.is_none());
            assert_eq!(
                (bet.sizes, bet.entered_at, bet.deposit),
                (vec![7], Some(60), None)
            );
        }
    }

    #[test]
    fn every_order_says_which_sizes_a_bet_can_have() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = book(&folder);
        let hour = "2027-01-01T06:00:00Z".parse().unwrap();
        let (seven, five) = (gmx::units_of_size(7.0), gmx::units_of_size(5.0));
        // GMX has this order, and then nobody or everybody knows what it did.
        fn does(book: &mut Book, wish: Change, sure: bool) -> Vec<u128> {
            book.ask_by_rule(("0xcc", "ETH", false), wish, 5).unwrap();
            let id = book.changes(1).unwrap()[0].id;
            let query = "UPDATE changes SET state = 'placed' WHERE id = ?1";
            book.file.execute(query, [id]).unwrap();
            if sure {
                (book.end_change(id, Progress::Done, None, None, 6)).unwrap();
            } else {
                book.end_in_doubt(id, Progress::Ended, "", 6).unwrap();
                // It is over, so nothing changes the size for it again.
                (book.end_change(id, Progress::Done, None, None, 6)).unwrap();
            }
            book.bets().unwrap()[0].sizes.clone()
        }
        assert_eq!(does(&mut book, Change::open(7.0), false), [0, seven]);
        book.count_bet("0xcc", seven, (60, 7), 9).unwrap();
        assert_eq!(does(&mut book, Change::Stop(9.0), true), [seven]);
        assert_eq!(book.bets().unwrap()[0].entered_at, Some(60));
        assert_eq!(book.bets().unwrap()[0].deposit, Some(7));
        // What was there can have ended at its stop just before.
        assert_eq!(
            does(&mut book, Change::open(5.0), true),
            [five, seven + five]
        );
        assert_eq!(book.bets().unwrap()[0].entered_at, None);
        assert_eq!(book.bets().unwrap()[0].deposit, None);
        book.count_bet("0xcc", seven, (70, 7), 9).unwrap();
        assert_eq!(
            does(&mut book, Change::Close(0.5), false),
            [seven - gmx::part(seven, 0.5), seven]
        );
        assert_eq!(does(&mut book, Change::Close(1.0), true), [0]);

        // When it is over, this hour opens no other one. What is wanted of the coin itself stays.
        book.decide(hour, &[("BTC", 0.4), ("ETH", -0.5)]).unwrap();
        book.forget_bet("0xcc").unwrap();
        let refused = |book: &mut Book, key: &str, symbol: &str, long: bool| {
            (book.ask_by_rule((key, symbol, long), Change::open(7.0), 5)).unwrap();
            book.changes(1).unwrap().remove(0)
        };
        let other_way = refused(&mut book, "0xaa", "BTC", false);
        book.note_no_bet(&other_way).unwrap();
        // One that it asked for before it decided again says nothing about that.
        let old = refused(&mut book, "0xab", "BTC", true);
        let done = |book: &Book| {
            let targets = book.targets().unwrap().into_iter();
            targets.map(|target| target.done).collect::<Vec<_>>()
        };
        assert_eq!(done(&book), [false, true]);
        book.decide(hour, &[("BTC", 0.4), ("ETH", -0.5)]).unwrap();
        book.note_no_bet(&old).unwrap();
        assert_eq!(done(&book), [false, false]);
        let new = refused(&mut book, "0xac", "BTC", true);
        book.note_no_bet(&new).unwrap();
        assert_eq!(done(&book), [true, false]);
        // A bet is made smaller once for a decision, and then again for the next one.
        for (part, is_one) in [(1.0, false), (0.4, true)] {
            book.decide(hour, &[("BTC", 0.4), ("ETH", -0.5)]).unwrap();
            assert!(!book.has_closed_a_part("ETH").unwrap());
            (book.ask_by_rule(("0xcc", "ETH", false), Change::Close(part), 5)).unwrap();
            assert_eq!(book.has_closed_a_part("ETH").unwrap(), is_one);
            assert!(!book.has_closed_a_part("BTC").unwrap());
            let id = book.changes(1).unwrap()[0].id;
            (book.end_change(id, Progress::Done, None, None, 6)).unwrap();
            assert_eq!(book.has_closed_a_part("ETH").unwrap(), is_one);
        }
        // A long closes the hour too, but not when no other one can come.
        for (key, times, closes) in [("0xdd", 2.0, true), ("0xee", 1.0, false)] {
            book.set_leverage(times).unwrap();
            book.decide(hour, &[("BTC", 0.4), ("ETH", -0.5)]).unwrap();
            let opens = Change::Open {
                dollars: 2.0,
                size: 10.0,
            };
            (book.ask_by_rule((key, "BTC", true), opens, 5)).unwrap();
            book.count_bet(key, gmx::units_of_size(10.0), (60, 2), 9)
                .unwrap();
            book.forget_bet(key).unwrap();
            assert_eq!(done(&book), [closes, false], "{times}");
            // It borrowed, whatever the owner allows by now.
            assert_eq!(book.last_bet("BTC").unwrap(), (true, true));
        }
        assert_eq!(book.last_bet("ETH").unwrap(), (false, false));
        // One that never came to be closes no hour.
        book.decide(hour, &[("BTC", 0.4), ("ETH", -0.5)]).unwrap();
        (book.ask_by_rule(("0xcc", "ETH", false), Change::open(7.0), 5)).unwrap();
        book.forget_bet("0xcc").unwrap();
        assert_eq!(done(&book), [false, false]);
    }
}
