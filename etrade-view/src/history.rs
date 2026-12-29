//! What the accounts were worth, written down about every five minutes while somebody is logged in,
//! and everything that happened in them in the last two years, from E*TRADE.
//!
//! What nobody wrote down is lost: E*TRADE does not say what an account was worth in the past. Money
//! that the owner moves in or out is known from E*TRADE's list, because it is no gain and no loss.

use std::{
    path::Path,
    sync::{Mutex, MutexGuard, PoisonError},
};

use anyhow::{Context, Result};
use chrono::NaiveDate;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

use crate::etrade::{Account, Kind};

// In milliseconds, like all times here.
const FIVE_MINUTES: i64 = 300_000;
const HOUR: i64 = 3_600_000;
const DAY: i64 = 24 * HOUR;
/// How long there is a line for every five minutes. Afterwards there is one for every hour.
const KEPT: i64 = 60 * DAY;
/// More points than this do not fit on a screen.
const SHOWN: i64 = 400;
/// Nights and weekends are no gap: there is no login then, and no market either.
const LONGEST_PAUSE: i64 = 4 * DAY;
/// An option is about so many shares.
const SHARES: f64 = 100.0;
/// All accounts together.
pub const ALL: &str = "all";

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS lines (
    account TEXT NOT NULL, at INTEGER NOT NULL, value REAL NOT NULL,
    long REAL NOT NULL, short REAL NOT NULL, at_stops REAL NOT NULL, without_stop REAL NOT NULL,
    PRIMARY KEY (account, at)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS events (
    account TEXT NOT NULL, id TEXT NOT NULL, at INTEGER NOT NULL, kind TEXT NOT NULL,
    symbol TEXT, quantity REAL NOT NULL, price REAL NOT NULL, amount REAL NOT NULL,
    PRIMARY KEY (account, id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS asked (account TEXT PRIMARY KEY, day TEXT NOT NULL);";

/// What an account has in the market, and what of it can be lost. All in dollars.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Exposure {
    pub long: f64,
    pub short: f64,
    /// How much less it is worth if the price goes to every stop.
    pub at_stops: f64,
    pub without_stop: f64,
}

impl Exposure {
    pub fn of(account: &Account) -> Self {
        let mut all = Self::default();
        for held in &account.positions {
            let dollars = held.value.unwrap_or(0.0).abs();
            if held.quantity > 0.0 {
                all.long += dollars;
            } else {
                all.short += dollars;
            }
            match held.stop.zip(held.price) {
                Some((stop, price)) => {
                    let each = if held.kind == Kind::Option {
                        SHARES
                    } else {
                        1.0
                    };
                    let lost = (price - stop) * held.quantity * each;
                    all.at_stops += lost.max(0.0);
                }
                None => all.without_stop += dollars,
            }
        }
        all
    }

    fn and(self, other: Self) -> Self {
        Self {
            long: self.long + other.long,
            short: self.short + other.short,
            at_stops: self.at_stops + other.at_stops,
            without_stop: self.without_stop + other.without_stop,
        }
    }
}

/// Something in E*TRADE's list of what happened.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Event {
    pub id: String,
    pub at: i64,
    /// E*TRADE's word, such as `Bought`.
    pub kind: String,
    /// Empty when it is only about money.
    pub symbol: Option<String>,
    pub quantity: f64,
    pub price: f64,
    /// Money that came in. Negative: went out.
    pub amount: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Range {
    Day,
    Week,
    Month,
    All,
}

impl Range {
    fn from(self, now: i64) -> i64 {
        match self {
            Self::Day => now - DAY,
            Self::Week => now - 7 * DAY,
            Self::Month => now - 30 * DAY,
            Self::All => 0,
        }
    }
}

/// In the form that the chart of the crypto accounts has too.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Balances {
    /// When the first line was written down.
    pub since: Option<i64>,
    /// About how far the points are apart.
    pub step: i64,
    /// Oldest first.
    pub points: Vec<Point>,
    pub highest: Option<Level>,
    pub lowest: Option<Level>,
    /// Between the first point and the last one.
    pub moves: Vec<Move>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Point {
    pub at: i64,
    pub value: f64,
    pub exposure: Exposure,
    pub worked_out: bool,
    /// Nothing is known between the point before and this one.
    pub gap: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Level {
    pub at: i64,
    pub value: f64,
}

/// Money that the owner put in. Negative: took out.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Move {
    pub at: i64,
    pub amount: f64,
}

pub struct History(Mutex<Connection>);

impl History {
    pub fn open(path: &Path) -> Result<Self> {
        let file = Connection::open(path)
            .with_context(|| format!("cannot open the history {}", path.display()))?;
        file.execute_batch(TABLES)?;
        Ok(Self(Mutex::new(file)))
    }

    #[cfg(test)]
    pub fn in_memory() -> Self {
        let file = Connection::open_in_memory().unwrap();
        file.execute_batch(TABLES).unwrap();
        Self(Mutex::new(file))
    }

    fn file(&self) -> MutexGuard<'_, Connection> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Writes down what the accounts are worth now, if five minutes have gone by.
    pub fn note(&self, at: i64, accounts: &[Account]) -> Result<()> {
        let known = accounts.iter().filter(|a| a.problem.is_none());
        let mut lines: Vec<_> = known
            .filter_map(|a| Some((a.id.as_str(), a.value?, Exposure::of(a))))
            .collect();
        // Without one of them the sum would be too small.
        if !lines.is_empty() && lines.len() == accounts.len() {
            let sum = lines.iter().map(|(_, value, _)| value).sum();
            let risk = lines
                .iter()
                .fold(Exposure::default(), |all, (_, _, one)| all.and(*one));
            lines.push((ALL, sum, risk));
        }
        let mut file = self.file();
        let change = file.transaction()?;
        for (account, value, risk) in lines {
            let last: Option<i64> = change.query_row(
                "SELECT max(at) FROM lines WHERE account = ?1",
                [account],
                |r| r.get(0),
            )?;
            if last.is_some_and(|last| at / FIVE_MINUTES <= last / FIVE_MINUTES) {
                continue;
            }
            change.execute(
                "INSERT INTO lines VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    account,
                    at,
                    value,
                    risk.long,
                    risk.short,
                    risk.at_stops,
                    risk.without_stop
                ],
            )?;
        }
        change.execute(
            "DELETE FROM lines WHERE at < ?1 AND EXISTS (
                 SELECT 1 FROM lines AS earlier
                 WHERE earlier.account = lines.account AND earlier.at < lines.at
                     AND earlier.at >= lines.at / ?2 * ?2
             )",
            [at - KEPT, HOUR],
        )?;
        Ok(change.commit()?)
    }

    /// The last day for which E*TRADE was asked what happened.
    pub fn asked(&self, account: &str) -> Result<Option<NaiveDate>> {
        let file = self.file();
        let mut query = file.prepare("SELECT day FROM asked WHERE account = ?1")?;
        let day = query
            .query_map([account], |row| row.get::<_, String>(0))?
            .next()
            .transpose()?;
        Ok(day.map(|day| day.parse()).transpose()?)
    }

    /// Everything that happened up to a day. What is known already stays as it is.
    pub fn note_events(&self, account: &str, until: NaiveDate, events: &[Event]) -> Result<()> {
        let mut file = self.file();
        let change = file.transaction()?;
        for e in events {
            change.execute(
                "INSERT OR REPLACE INTO events VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![account, e.id, e.at, e.kind, e.symbol, e.quantity, e.price, e.amount],
            )?;
        }
        change.execute(
            "INSERT OR REPLACE INTO asked VALUES (?1, ?2)",
            params![account, until.to_string()],
        )?;
        Ok(change.commit()?)
    }

    /// The newest first.
    pub fn events(&self, account: &str, most: u32) -> Result<Vec<Event>> {
        let file = self.file();
        let mut query = file.prepare(
            "SELECT id, at, kind, symbol, quantity, price, amount FROM events
             WHERE account = ?1 OR ?1 = 'all' ORDER BY at DESC, id DESC LIMIT ?2",
        )?;
        let events = query.query_map(params![account, most], |row| {
            Ok(Event {
                id: row.get(0)?,
                at: row.get(1)?,
                kind: row.get(2)?,
                symbol: row.get(3)?,
                quantity: row.get(4)?,
                price: row.get(5)?,
                amount: row.get(6)?,
            })
        })?;
        Ok(events.collect::<Result<_, _>>()?)
    }

    pub fn balances(&self, account: &str, range: Range, now: i64) -> Result<Balances> {
        let points = {
            let file = self.file();
            let mut query = file.prepare(
                "SELECT at, value, long, short, at_stops, without_stop FROM lines
                 WHERE account = ?1 AND at >= ?2 ORDER BY at",
            )?;
            let points = query.query_map(params![account, range.from(now)], |row| {
                Ok(Point {
                    at: row.get(0)?,
                    value: row.get(1)?,
                    exposure: Exposure {
                        long: row.get(2)?,
                        short: row.get(3)?,
                        at_stops: row.get(4)?,
                        without_stop: row.get(5)?,
                    },
                    worked_out: false,
                    gap: false,
                })
            })?;
            points.collect::<Result<Vec<_>, _>>()?
        };
        let since = self.file().query_row(
            "SELECT min(at) FROM lines WHERE account = ?1",
            [account],
            |row| row.get(0),
        )?;
        let (Some(first), Some(last)) = (points.first().map(|p| p.at), points.last().map(|p| p.at))
        else {
            return Ok(Balances {
                since,
                step: FIVE_MINUTES,
                ..Default::default()
            });
        };
        let level = |p: &Point| Level {
            at: p.at,
            value: p.value,
        };
        let by_value = |a: &&Point, b: &&Point| a.value.total_cmp(&b.value);
        let (highest, lowest) = (
            points.iter().max_by(by_value),
            points.iter().min_by(by_value),
        );
        let (highest, lowest) = (highest.map(level), lowest.map(level));
        let step = ((last - first) / SHOWN / FIVE_MINUTES + 1) * FIVE_MINUTES;
        let mut shown: Vec<Point> = Vec::new();
        let mut before: Option<i64> = None;
        for mut point in points {
            point.gap = before.is_some_and(|before| point.at - before > LONGEST_PAUSE);
            before = Some(point.at);
            match shown.last_mut() {
                // The last one of each step stays, and with it the gap before it.
                Some(last) if last.at / step == point.at / step => {
                    point.gap |= last.gap;
                    *last = point;
                }
                _ => shown.push(point),
            }
        }
        let moves = self.moves(account, first, last)?;
        Ok(Balances {
            since,
            step,
            points: shown,
            highest,
            lowest,
            moves,
        })
    }

    /// Money between two of the owner's accounts cancels out for all of them together.
    fn moves(&self, account: &str, from: i64, to: i64) -> Result<Vec<Move>> {
        let mut moves: Vec<Move> = Vec::new();
        let mut events = self.events(account, u32::MAX)?;
        events.reverse();
        for event in events.iter().filter(|e| e.is_move()) {
            // E*TRADE only knows the day. The money is there somewhere in the middle of it.
            let at = event.at + DAY / 2;
            if at <= from || at > to {
                continue;
            }
            match moves.last_mut() {
                Some(last) if last.at == at => last.amount += event.amount,
                _ => moves.push(Move {
                    at,
                    amount: event.amount,
                }),
            }
        }
        moves.retain(|m| m.amount.abs() >= 0.01);
        Ok(moves)
    }
}

impl Event {
    /// Whether the owner moved money, and did not earn or spend it.
    fn is_move(&self) -> bool {
        const WORDS: [&str; 7] = [
            "transfer",
            "deposit",
            "withdraw",
            "wire",
            "contribution",
            "distribution",
            "ach",
        ];
        let kind = self.kind.to_lowercase();
        self.symbol.is_none() && WORDS.iter().any(|word| kind.contains(word))
    }
}

#[cfg(test)]
mod tests;
