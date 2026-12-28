//! The file with the lines, `history.db`.
//!
//! An account is a text, so more wallets need no change of the file.

use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result};
use rusqlite::{params, Connection};

use super::{moved::Seen, Line, Move, FIVE_MINUTES, HOUR, KEPT};

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS lines (
    account TEXT NOT NULL, at INTEGER NOT NULL, value REAL NOT NULL,
    long REAL, short REAL, at_stops REAL, without_stop REAL, worked_out INTEGER NOT NULL,
    PRIMARY KEY (account, at)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS moves (
    account TEXT NOT NULL, at INTEGER NOT NULL, amount REAL NOT NULL, PRIMARY KEY (account, at)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stops (
    account TEXT NOT NULL, position TEXT NOT NULL, at INTEGER NOT NULL, price REAL NOT NULL,
    PRIMARY KEY (account, position, at)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS seen (account TEXT PRIMARY KEY, what TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ended (account TEXT PRIMARY KEY);";

/// The price of a stop from a time on.
pub(super) type Steps = HashMap<String, HashMap<String, Vec<(i64, f64)>>>;

pub(super) struct File {
    file: Connection,
    /// When each account got its last line.
    last: HashMap<String, i64>,
    /// The last step of each stop, by account and position.
    stops: HashMap<(String, String), (i64, f64)>,
}

impl File {
    pub fn open(path: &Path) -> Result<Self> {
        let file = Connection::open(path)
            .with_context(|| format!("cannot open the history {}", path.display()))?;
        file.execute_batch(TABLES)?;
        let last = file
            .prepare("SELECT account, max(at) FROM lines GROUP BY account")?
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<_, _>>()?;
        // With max(), SQLite takes the other columns from the same row.
        let stops = file
            .prepare("SELECT account, position, max(at), price FROM stops GROUP BY 1, 2")?
            .query_map([], |row| {
                Ok(((row.get(0)?, row.get(1)?), (row.get(2)?, row.get(3)?)))
            })?
            .collect::<Result<_, _>>()?;
        Ok(Self { file, last, stops })
    }

    /// When the account got its last line, if it has one.
    pub fn last(&self, account: &str) -> Option<i64> {
        self.last.get(account).copied()
    }

    pub fn newest(&self) -> Option<i64> {
        self.last.values().copied().max()
    }

    /// All of it is kept, or nothing.
    pub fn add(&mut self, account: &str, lines: &[Line]) -> Result<()> {
        let change = self.file.transaction()?;
        // A wallet that was removed can come back.
        change.execute("DELETE FROM ended WHERE account = ?1", [account])?;
        for line in lines {
            let risk = line.exposure;
            change.execute(
                "INSERT OR IGNORE INTO lines VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    account,
                    line.at,
                    line.value,
                    risk.map(|risk| risk.long),
                    risk.map(|risk| risk.short),
                    risk.map(|risk| risk.at_stops),
                    risk.map(|risk| risk.without_stop),
                    line.worked_out
                ],
            )?;
        }
        change.commit()?;
        if let Some(at) = lines.iter().map(|line| line.at).max() {
            let last = self.last.entry(account.into()).or_insert(at);
            *last = (*last).max(at);
        }
        Ok(())
    }

    /// Nothing more comes for this account. Its history is kept, or forgotten as if it had never
    /// been here.
    pub fn end(&mut self, account: &str, keep: bool) -> Result<()> {
        if keep {
            let ended = "INSERT OR IGNORE INTO ended VALUES (?1)";
            self.file.execute(ended, [account])?;
            return Ok(());
        }
        let change = self.file.transaction()?;
        for table in ["lines", "moves", "stops", "seen", "ended"] {
            change.execute(
                &format!("DELETE FROM {table} WHERE account = ?1"),
                [account],
            )?;
        }
        change.commit()?;
        self.last.remove(account);
        self.stops.retain(|(one, _), _| one != account);
        Ok(())
    }

    pub fn seen(&self, account: &str) -> Result<Option<Seen>> {
        let mut query = self
            .file
            .prepare("SELECT what FROM seen WHERE account = ?1")?;
        let mut rows = query.query([account])?;
        let Some(row) = rows.next()? else {
            return Ok(None);
        };
        Ok(Some(serde_json::from_str(&row.get::<_, String>(0)?)?))
    }

    /// Remembers what a wallet has, together with what the owner moved since the last time.
    pub fn note_seen(&mut self, account: &str, seen: &Seen, moved: Option<Move>) -> Result<()> {
        let change = self.file.transaction()?;
        if let Some(Move { at, amount }) = moved {
            change.execute(
                "INSERT OR IGNORE INTO moves VALUES (?1, ?2, ?3)",
                params![account, at, amount],
            )?;
        }
        change.execute(
            "INSERT OR REPLACE INTO seen VALUES (?1, ?2)",
            params![account, serde_json::to_string(seen)?],
        )?;
        Ok(change.commit()?)
    }

    /// Writes down where a stop is, if it has moved. One that follows a price moves with every new
    /// high, and a step every five minutes is enough to draw it.
    pub fn note_stop(&mut self, account: &str, position: &str, at: i64, price: f64) -> Result<()> {
        let key = (account.to_owned(), position.to_owned());
        if let Some((since, last)) = self.stops.get(&key) {
            if *last == price || at - since < FIVE_MINUTES {
                return Ok(());
            }
        }
        self.file.execute(
            "INSERT OR REPLACE INTO stops VALUES (?1, ?2, ?3, ?4)",
            params![account, position, at, price],
        )?;
        self.stops.insert(key, (at, price));
        Ok(())
    }

    /// Of the lines that are older than 60 days, only the first one of every hour stays.
    pub fn thin_out(&self, now: i64) -> Result<usize> {
        Ok(self.file.execute(
            "DELETE FROM lines WHERE at < ?1 AND EXISTS (
                 SELECT 1 FROM lines AS earlier
                 WHERE earlier.account = lines.account AND earlier.at < lines.at
                     AND earlier.at >= lines.at / ?2 * ?2
             )",
            [now - KEPT, HOUR],
        )?)
    }

    /// Every account that has lines, with the times of its first and of its last one, and of the
    /// first that was not worked out later.
    pub fn accounts(&self) -> Result<Vec<Known>> {
        let mut query = self.file.prepare(
            "SELECT account, min(at), max(at), min(CASE WHEN worked_out THEN NULL ELSE at END),
                 account IN (SELECT account FROM ended)
             FROM lines GROUP BY account",
        )?;
        let accounts = query.query_map([], |row| {
            Ok(Known {
                account: row.get(0)?,
                first: row.get(1)?,
                last: row.get(2)?,
                recorded: row.get(3)?,
                ended: row.get(4)?,
            })
        })?;
        Ok(accounts.collect::<Result<_, _>>()?)
    }

    /// Oldest first.
    pub fn lines(&self, account: &str, from: i64) -> Result<Vec<Line>> {
        let mut query = self
            .file
            .prepare("SELECT * FROM lines WHERE account = ?1 AND at >= ?2 ORDER BY at")?;
        let lines = query.query_map(params![account, from], |row| {
            let risk: [Option<f64>; 4] = [row.get(3)?, row.get(4)?, row.get(5)?, row.get(6)?];
            Ok(Line {
                at: row.get(1)?,
                value: row.get(2)?,
                exposure: super::Exposure::read(risk),
                worked_out: row.get(7)?,
            })
        })?;
        Ok(lines.collect::<Result<_, _>>()?)
    }

    pub fn moves(&self, account: &str, from: i64) -> Result<Vec<Move>> {
        let mut query = self
            .file
            .prepare("SELECT at, amount FROM moves WHERE account = ?1 AND at >= ?2 ORDER BY at")?;
        let moves = query.query_map(params![account, from], |row| {
            Ok(Move {
                at: row.get(0)?,
                amount: row.get(1)?,
            })
        })?;
        Ok(moves.collect::<Result<_, _>>()?)
    }

    /// The steps of every stop that was looked at since then.
    pub fn stops(&self, from: i64) -> Result<Steps> {
        let mut query = self.file.prepare(
            "SELECT account, position, at, price FROM stops WHERE position IN
                 (SELECT position FROM stops WHERE at >= ?1) ORDER BY at",
        )?;
        let mut rows = query.query([from])?;
        let mut steps = Steps::new();
        while let Some(row) = rows.next()? {
            let account = steps.entry(row.get(0)?).or_default();
            let position: &mut Vec<_> = account.entry(row.get(1)?).or_default();
            position.push((row.get(2)?, row.get(3)?));
        }
        Ok(steps)
    }
}

pub(super) struct Known {
    pub account: String,
    pub first: i64,
    pub last: i64,
    pub recorded: Option<i64>,
    /// Whether somebody removed it.
    pub ended: bool,
}
