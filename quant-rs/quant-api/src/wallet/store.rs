//! The file with the wallets that a person connected, `wallets.db`: their public addresses, their
//! names and their order. It is on the volume of the accounts and nowhere else.

use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};

use crate::node::Wallet;

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS wallets (
    id TEXT PRIMARY KEY, address TEXT UNIQUE, name TEXT NOT NULL, place INTEGER NOT NULL,
    removed_at INTEGER
);";

pub struct Store(Connection);

/// A wallet as it is written down. The one of the trading program has no address here, because that
/// is a setting of the server.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub id: String,
    pub address: Option<Wallet>,
    pub name: String,
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        let file = Connection::open(path)
            .with_context(|| format!("cannot open the list of wallets {}", path.display()))?;
        file.execute_batch(TABLES)?;
        Ok(Self(file))
    }

    /// In the order that the person chose.
    pub fn all(&self) -> Result<Vec<Entry>> {
        let mut query = self.0.prepare(
            "SELECT id, address, name FROM wallets WHERE removed_at IS NULL ORDER BY place, rowid",
        )?;
        let rows = query.query_map([], |row| {
            Ok((row.get(0)?, row.get::<_, Option<String>>(1)?, row.get(2)?))
        })?;
        rows.map(|row| {
            let (id, address, name) = row?;
            let address = address.map(|address| address.parse()).transpose()?;
            Ok(Entry { id, address, name })
        })
        .collect()
    }

    /// The name of an address that was here before, if its history was kept.
    pub fn earlier(&self, address: &Wallet) -> Result<Option<String>> {
        let id = "SELECT id FROM wallets WHERE address = ?1 AND removed_at IS NOT NULL";
        let id = (self.0).query_row(id, [address.to_string()], |row| row.get(0));
        Ok(id.optional()?)
    }

    /// Adds a wallet as the last one, or brings back one that was removed.
    pub fn add(&self, entry: &Entry) -> Result<()> {
        self.0.execute(
            "INSERT OR REPLACE INTO wallets
             VALUES (?1, ?2, ?3, (SELECT coalesce(max(place), 0) + 1 FROM wallets), NULL)",
            params![
                entry.id,
                entry.address.as_ref().map(Wallet::to_string),
                entry.name
            ],
        )?;
        Ok(())
    }

    pub fn rename(&self, id: &str, name: &str) -> Result<()> {
        let change = "UPDATE wallets SET name = ?2 WHERE id = ?1";
        self.0.execute(change, [id, name])?;
        Ok(())
    }

    pub fn arrange(&mut self, ids: &[String]) -> Result<()> {
        let change = self.0.transaction()?;
        for (place, id) in ids.iter().enumerate() {
            change.execute(
                "UPDATE wallets SET place = ?2 WHERE id = ?1",
                params![id, place as i64],
            )?;
        }
        Ok(change.commit()?)
    }

    /// Takes a wallet off the list. Its address stays only if its history does.
    pub fn remove(&self, id: &str, kept_at: Option<i64>) -> Result<()> {
        match kept_at {
            Some(at) => self.0.execute(
                "UPDATE wallets SET removed_at = ?2 WHERE id = ?1",
                params![id, at],
            ),
            None => (self.0).execute("DELETE FROM wallets WHERE id = ?1", [id]),
        }?;
        Ok(())
    }
}
