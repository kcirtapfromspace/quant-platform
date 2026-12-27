use std::path::Path;

use chrono::NaiveDate;
use duckdb::{params, AccessMode, Config, Connection};

use crate::error::DataError;
use crate::models::{LatestBar, OhlcvRecord};

// New stores use ISO text. Historical research snapshots use native DATE.
// Compare as dates and return ISO text so both schemas use the same decoder.
const DDL: &str = "
CREATE TABLE IF NOT EXISTS ohlcv (
    symbol    VARCHAR NOT NULL,
    date      VARCHAR NOT NULL,
    open      DOUBLE  NOT NULL,
    high      DOUBLE  NOT NULL,
    low       DOUBLE  NOT NULL,
    close     DOUBLE  NOT NULL,
    volume    DOUBLE  NOT NULL,
    adj_close DOUBLE  NOT NULL,
    PRIMARY KEY (symbol, date)
);
CREATE INDEX IF NOT EXISTS idx_ohlcv_date ON ohlcv (date);
";

/// Persistent DuckDB store for OHLCV time-series data.
pub struct MarketDataStore {
    conn: Connection,
}

impl MarketDataStore {
    /// Open (or create) a DuckDB database at `db_path`.
    /// Pass `":memory:"` for an in-memory store (useful in tests).
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self, DataError> {
        let path = db_path.as_ref();
        let conn = if path == Path::new(":memory:") {
            Connection::open_in_memory()?
        } else {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| DataError::Parse(e.to_string()))?;
            }
            Connection::open(path)?
        };
        conn.execute_batch(DDL)?;
        Ok(Self { conn })
    }

    /// Open an existing DuckDB database in read-only mode.
    /// Readers reopen at each cycle or request. Refresh writes a separate
    /// file and atomically replaces the snapshot after validating it.
    pub fn open_read_only(db_path: impl AsRef<Path>) -> Result<Self, DataError> {
        let config = Config::default()
            .access_mode(AccessMode::ReadOnly)
            .map_err(DataError::DuckDb)?;
        let conn = Connection::open_with_flags(db_path, config)?;
        Ok(Self { conn })
    }

    /// Insert or replace OHLCV records.  Returns the number of rows written.
    pub fn upsert(&self, records: &[OhlcvRecord]) -> Result<usize, DataError> {
        if records.is_empty() {
            return Ok(0);
        }
        let mut stmt = self.conn.prepare(
            "INSERT OR REPLACE INTO ohlcv
             (symbol, date, open, high, low, close, volume, adj_close)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        )?;
        let mut count = 0usize;
        for r in records {
            stmt.execute(params![
                r.symbol,
                r.date.format("%Y-%m-%d").to_string(),
                r.open,
                r.high,
                r.low,
                r.close,
                r.volume,
                r.adj_close,
            ])?;
            count += 1;
        }
        Ok(count)
    }

    /// Add bars to a store that has none of them yet. Much faster than `upsert`.
    pub fn append<'a>(
        &self,
        records: impl Iterator<Item = &'a OhlcvRecord>,
    ) -> Result<(), DataError> {
        let mut appender = self.conn.appender("ohlcv")?;
        for r in records {
            appender.append_row(params![
                r.symbol,
                r.date.format("%Y-%m-%d").to_string(),
                r.open,
                r.high,
                r.low,
                r.close,
                r.volume,
                r.adj_close,
            ])?;
        }
        Ok(appender.flush()?)
    }

    /// Every bar in the store, by symbol and then by date.
    pub fn all_bars(&self) -> Result<Vec<OhlcvRecord>, DataError> {
        let mut stmt = self.conn.prepare(
            "SELECT symbol, CAST(CAST(date AS DATE) AS VARCHAR), open, high, low, close, volume, adj_close
             FROM ohlcv
             ORDER BY symbol, CAST(date AS DATE)",
        )?;
        let rows = stmt.query_map([], row_to_record)?;
        rows.map(|r| r.map_err(DataError::DuckDb)).collect()
    }

    /// Return OHLCV bars for `symbol` in the inclusive date range [start, end].
    pub fn query(
        &self,
        symbol: &str,
        start: NaiveDate,
        end: NaiveDate,
    ) -> Result<Vec<OhlcvRecord>, DataError> {
        let mut stmt = self.conn.prepare(
            "SELECT symbol, CAST(CAST(date AS DATE) AS VARCHAR), open, high, low, close, volume, adj_close
             FROM ohlcv
             WHERE symbol = ? AND CAST(date AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
             ORDER BY CAST(date AS DATE)",
        )?;
        let rows = stmt.query_map(
            params![
                symbol.to_uppercase(),
                start.format("%Y-%m-%d").to_string(),
                end.format("%Y-%m-%d").to_string(),
            ],
            row_to_record,
        )?;

        rows.map(|r| r.map_err(DataError::DuckDb)).collect()
    }

    /// Return the most recent date stored for `symbol`, or `None`.
    pub fn latest_date(&self, symbol: &str) -> Result<Option<NaiveDate>, DataError> {
        let date: Option<String> = self.conn.query_row(
            "SELECT CAST(MAX(CAST(date AS DATE)) AS VARCHAR) FROM ohlcv WHERE symbol = ?",
            params![symbol.to_uppercase()],
            |row| row.get(0),
        )?;
        date.map(|value| {
            NaiveDate::parse_from_str(&value, "%Y-%m-%d")
                .map_err(|e| DataError::Parse(e.to_string()))
        })
        .transpose()
    }

    /// The newest bar of every symbol with the close before it, in one query.
    pub fn latest_bars(&self) -> Result<Vec<LatestBar>, DataError> {
        let mut stmt = self.conn.prepare(
            "SELECT symbol, CAST(CAST(date AS DATE) AS VARCHAR), open, high, low, close, volume, adj_close, previous_close
             FROM (
                 SELECT *,
                        LAG(adj_close) OVER (PARTITION BY symbol ORDER BY CAST(date AS DATE)) AS previous_close,
                        ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY CAST(date AS DATE) DESC) AS age
                 FROM ohlcv
             )
             WHERE age = 1
             ORDER BY symbol",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(LatestBar {
                bar: row_to_record(row)?,
                previous_close: row.get(8)?,
            })
        })?;
        rows.map(|r| r.map_err(DataError::DuckDb)).collect()
    }

    /// Bars of every symbol in the last `days` calendar days before the newest bar in the
    /// store, by symbol and then by date. It counts from the data and not from today, so it
    /// also answers when nothing has been imported for a while.
    pub fn recent_bars(&self, days: i64) -> Result<Vec<OhlcvRecord>, DataError> {
        let newest: Option<String> = self.conn.query_row(
            "SELECT CAST(MAX(CAST(date AS DATE)) AS VARCHAR) FROM ohlcv",
            [],
            |row| row.get(0),
        )?;
        let Some(newest) = newest else {
            return Ok(Vec::new());
        };
        let newest = NaiveDate::parse_from_str(&newest, "%Y-%m-%d")
            .map_err(|e| DataError::Parse(e.to_string()))?;
        let start = chrono::Duration::try_days(days)
            .filter(|d| *d >= chrono::Duration::zero())
            .and_then(|d| newest.checked_sub_signed(d))
            .ok_or_else(|| DataError::Parse("invalid history range".into()))?;
        let mut stmt = self.conn.prepare(
            "SELECT symbol, CAST(CAST(date AS DATE) AS VARCHAR), open, high, low, close, volume, adj_close
             FROM ohlcv
             WHERE CAST(date AS DATE) >= CAST(? AS DATE)
             ORDER BY symbol, CAST(date AS DATE)",
        )?;
        let rows = stmt.query_map(params![start.format("%Y-%m-%d").to_string()], row_to_record)?;
        rows.map(|r| r.map_err(DataError::DuckDb)).collect()
    }

    /// Return all distinct symbols present in the store.
    pub fn symbols(&self) -> Result<Vec<String>, DataError> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT symbol FROM ohlcv ORDER BY symbol")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        rows.map(|r| r.map_err(DataError::DuckDb)).collect()
    }

    /// Return row count, optionally filtered by symbol.
    pub fn count(&self, symbol: Option<&str>) -> Result<i64, DataError> {
        match symbol {
            Some(sym) => {
                let mut stmt = self
                    .conn
                    .prepare("SELECT COUNT(*) FROM ohlcv WHERE symbol = ?")?;
                Ok(stmt.query_row(params![sym.to_uppercase()], |row| row.get(0))?)
            }
            None => {
                let mut stmt = self.conn.prepare("SELECT COUNT(*) FROM ohlcv")?;
                Ok(stmt.query_row([], |row| row.get(0))?)
            }
        }
    }

    /// Return Mon–Fri dates in `expected_dates` that are absent from storage.
    pub fn coverage_gaps(
        &self,
        symbol: &str,
        start: NaiveDate,
        end: NaiveDate,
        expected_dates: &[NaiveDate],
    ) -> Result<Vec<NaiveDate>, DataError> {
        let stored = self.query(symbol, start, end)?;
        let stored_set: std::collections::HashSet<NaiveDate> =
            stored.iter().map(|r| r.date).collect();
        Ok(expected_dates
            .iter()
            .filter(|d| !stored_set.contains(d))
            .copied()
            .collect())
    }
}

fn row_to_record(row: &duckdb::Row<'_>) -> Result<OhlcvRecord, duckdb::Error> {
    let symbol: String = row.get(0)?;
    let date_str: String = row.get(1)?;
    let open: f64 = row.get(2)?;
    let high: f64 = row.get(3)?;
    let low: f64 = row.get(4)?;
    let close: f64 = row.get(5)?;
    let volume: f64 = row.get(6)?;
    let adj_close: f64 = row.get(7)?;

    let date = NaiveDate::parse_from_str(&date_str, "%Y-%m-%d").map_err(|e| {
        duckdb::Error::FromSqlConversionFailure(1, duckdb::types::Type::Text, Box::new(e))
    })?;

    Ok(OhlcvRecord {
        symbol,
        date,
        open,
        high,
        low,
        close,
        volume,
        adj_close,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;

    fn nd(y: i32, m: u32, d: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(y, m, d).unwrap()
    }

    fn sample_record(symbol: &str, date: NaiveDate) -> OhlcvRecord {
        OhlcvRecord {
            symbol: symbol.to_string(),
            date,
            open: 100.0,
            high: 105.0,
            low: 99.0,
            close: 103.0,
            volume: 1_000_000.0,
            adj_close: 103.0,
        }
    }

    #[test]
    fn roundtrip_upsert_and_query() {
        let store = MarketDataStore::open(":memory:").unwrap();
        let records = vec![
            sample_record("AAPL", nd(2024, 1, 2)),
            sample_record("AAPL", nd(2024, 1, 3)),
            sample_record("MSFT", nd(2024, 1, 2)),
        ];
        let written = store.upsert(&records).unwrap();
        assert_eq!(written, 3);

        let aapl = store
            .query("AAPL", nd(2024, 1, 1), nd(2024, 1, 31))
            .unwrap();
        assert_eq!(aapl.len(), 2);
        assert_eq!(aapl[0].close, 103.0);
    }

    #[test]
    fn native_date_snapshot_and_text_store_give_identical_bounded_queries() {
        let store = MarketDataStore::open(":memory:").unwrap();
        let dates = [nd(2020, 2, 28), nd(2020, 2, 29), nd(2020, 3, 2)];
        store
            .upsert(&dates.map(|date| sample_record("AAA", date)))
            .unwrap();
        let check = || {
            let rows = store.query("aaa", dates[1], dates[2]).unwrap();
            assert_eq!(rows.iter().map(|r| r.date).collect::<Vec<_>>(), &dates[1..]);
            assert_eq!(store.latest_date("aaa").unwrap(), Some(dates[2]));
            assert_eq!(store.latest_date("missing").unwrap(), None);
            let all = store.all_bars().unwrap();
            assert_eq!(all.iter().map(|r| r.date).collect::<Vec<_>>(), dates);
            let latest = store.latest_bars().unwrap();
            assert_eq!(latest[0].bar.date, dates[2]);
            assert_eq!(latest[0].previous_close, Some(103.));
            let recent = store.recent_bars(2).unwrap();
            assert_eq!(
                recent.iter().map(|r| r.date).collect::<Vec<_>>(),
                &dates[1..]
            );
            assert!(store.recent_bars(i64::MAX).is_err());
            assert!(store.recent_bars(-1).is_err());
        };
        check();
        store.conn.execute_batch(
            "CREATE TABLE historical AS SELECT * REPLACE(CAST(date AS DATE) AS date) FROM ohlcv;
             DROP TABLE ohlcv; ALTER TABLE historical RENAME TO ohlcv;"
        ).unwrap();
        check();
    }

    #[test]
    fn malformed_date_is_an_error_not_a_fabricated_bar_or_empty_history() {
        let store = MarketDataStore::open(":memory:").unwrap();
        store
            .conn
            .execute_batch("INSERT INTO ohlcv VALUES ('AAA', '2024-02-31', 1, 1, 1, 1, 1, 1);")
            .unwrap();
        assert!(store
            .query("AAA", nd(2024, 1, 1), nd(2024, 12, 31))
            .is_err());
        assert!(store.latest_date("AAA").is_err());
    }

    #[test]
    fn upsert_is_idempotent() {
        let store = MarketDataStore::open(":memory:").unwrap();
        let rec = sample_record("AAPL", nd(2024, 1, 2));
        store.upsert(std::slice::from_ref(&rec)).unwrap();
        store.upsert(&[rec]).unwrap();
        assert_eq!(store.count(Some("AAPL")).unwrap(), 1);
    }

    #[test]
    fn latest_date_none_when_empty() {
        let store = MarketDataStore::open(":memory:").unwrap();
        assert!(store.latest_date("AAPL").unwrap().is_none());
    }

    #[test]
    fn latest_bars_carry_the_close_before() {
        let store = MarketDataStore::open(":memory:").unwrap();
        assert!(store.latest_bars().unwrap().is_empty());
        let bar = |symbol: &str, day, adj_close| OhlcvRecord {
            adj_close,
            ..sample_record(symbol, nd(2024, 1, day))
        };
        store
            .upsert(&[
                bar("MSFT", 5, 30.0),
                bar("AAPL", 2, 10.0),
                bar("AAPL", 5, 12.0),
            ])
            .unwrap();
        let latest = store.latest_bars().unwrap();
        let seen: Vec<_> = latest
            .iter()
            .map(|l| {
                (
                    l.bar.symbol.as_str(),
                    l.bar.date,
                    l.bar.adj_close,
                    l.previous_close,
                )
            })
            .collect();
        assert_eq!(
            seen,
            [
                ("AAPL", nd(2024, 1, 5), 12.0, Some(10.0)),
                ("MSFT", nd(2024, 1, 5), 30.0, None),
            ]
        );
    }

    #[test]
    fn recent_bars_count_from_the_newest_bar() {
        let store = MarketDataStore::open(":memory:").unwrap();
        assert!(store.recent_bars(10).unwrap().is_empty());
        store
            .upsert(&[
                sample_record("MSFT", nd(2020, 1, 20)),
                sample_record("AAPL", nd(2020, 1, 5)),
                sample_record("AAPL", nd(2020, 1, 15)),
            ])
            .unwrap();
        let recent = store.recent_bars(10).unwrap();
        let seen: Vec<_> = recent.iter().map(|r| (r.symbol.as_str(), r.date)).collect();
        assert_eq!(seen, [("AAPL", nd(2020, 1, 15)), ("MSFT", nd(2020, 1, 20))]);
    }

    #[test]
    fn latest_date_returns_max() {
        let store = MarketDataStore::open(":memory:").unwrap();
        store
            .upsert(&[
                sample_record("AAPL", nd(2024, 1, 2)),
                sample_record("AAPL", nd(2024, 1, 5)),
            ])
            .unwrap();
        assert_eq!(store.latest_date("AAPL").unwrap(), Some(nd(2024, 1, 5)));
    }

    #[test]
    fn symbols_returns_distinct() {
        let store = MarketDataStore::open(":memory:").unwrap();
        store
            .upsert(&[
                sample_record("AAPL", nd(2024, 1, 2)),
                sample_record("MSFT", nd(2024, 1, 2)),
            ])
            .unwrap();
        let syms = store.symbols().unwrap();
        assert_eq!(syms, vec!["AAPL", "MSFT"]);
    }

    #[test]
    fn coverage_gaps_detects_missing() {
        let store = MarketDataStore::open(":memory:").unwrap();
        store
            .upsert(&[sample_record("AAPL", nd(2024, 1, 2))])
            .unwrap();
        let expected = vec![nd(2024, 1, 2), nd(2024, 1, 3)];
        let gaps = store
            .coverage_gaps("AAPL", nd(2024, 1, 1), nd(2024, 1, 31), &expected)
            .unwrap();
        assert_eq!(gaps, vec![nd(2024, 1, 3)]);
    }
}
