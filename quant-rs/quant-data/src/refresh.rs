//! Daily refresh of the price store.
//!
//! A split or a dividend changes every earlier adjusted price, and a split the unadjusted ones
//! too. Adding only the new days would leave a false jump at each of them. So a refresh fetches
//! the whole history again, which costs the same number of requests: one per symbol.
//!
//! It writes a new file next to the store, checks it and then puts it in place in one step.
//! Readers open the store per request, so they see the old prices or the new ones, never a mix,
//! and a failed refresh leaves the store as it was. DuckDB would also refuse to write to a file
//! that a reader has open.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use chrono::NaiveDate;

use crate::error::DataError;
use crate::ingest::DataSource;
use crate::models::OhlcvRecord;
use crate::store::MarketDataStore;

/// Trading days at the end of the history that every symbol must have.
const RECENT_SESSIONS: usize = 5;
/// Trading days that a new history may lack compared with the stored one.
const MAX_LOST_DAYS: usize = 5;

/// What a refresh stored, and which symbols need a look.
#[derive(Debug, PartialEq)]
pub struct RefreshReport {
    pub symbols: usize,
    pub bars: usize,
    pub first: NaiveDate,
    pub newest: NaiveDate,
    /// Trading days newer than what was stored before.
    pub new_days: usize,
    /// Symbol and reason. Their stored prices were kept, or their newest days are incomplete.
    pub problems: Vec<(String, String)>,
}

/// Replace the store at `db` with a fresh copy of the history of its symbols and `extra`.
///
/// `start` defaults to the first stored day. The replaced file stays as `<db>.previous`.
pub fn refresh(
    db: &Path,
    source: &dyn DataSource,
    extra: &[String],
    start: Option<NaiveDate>,
    today: NaiveDate,
) -> Result<RefreshReport, DataError> {
    if beside(db, "wal").exists() {
        return Err(DataError::Refused(format!(
            "{} exists: another program is writing to the store, or stopped while it did",
            beside(db, "wal").display()
        )));
    }
    let stored = by_symbol(if db.exists() {
        MarketDataStore::open_read_only(db)?.all_bars()?
    } else {
        Vec::new()
    });
    let symbols: BTreeSet<String> = stored
        .keys()
        .cloned()
        .chain(extra.iter().map(|s| s.to_uppercase()))
        .collect();
    let first_stored = stored.values().filter_map(|b| b.first()).map(|b| b.date);
    let start = start
        .or(first_stored.min())
        .unwrap_or_else(|| NaiveDate::from_ymd_opt(2020, 1, 1).expect("a valid date"));

    let names: Vec<String> = symbols.iter().cloned().collect();
    let mut fetched = by_symbol(source.fetch(&names, start, today)?);

    let mut problems = Vec::new();
    let mut kept = 0;
    let mut bars: BTreeMap<String, Vec<OhlcvRecord>> = BTreeMap::new();
    for symbol in &symbols {
        let old = stored.get(symbol).map(Vec::as_slice).unwrap_or_default();
        let new = fetched.remove(symbol).unwrap_or_default();
        if let Some(reason) = unusable(old, &new) {
            problems.push((symbol.clone(), format!("{reason}; kept the stored prices")));
            kept += 1;
            if !old.is_empty() {
                bars.insert(symbol.clone(), old.to_vec());
            }
        } else {
            bars.insert(symbol.clone(), new);
        }
    }
    // One bad symbol is that symbol's problem. Many are the source's.
    if kept * 10 > symbols.len() {
        return Err(DataError::Refused(format!(
            "{kept} of {} symbols have no usable prices, for example {}: {}",
            symbols.len(),
            problems[0].0,
            problems[0].1
        )));
    }

    let sessions = sessions(&bars);
    let (Some(&first), Some(&newest)) = (sessions.first(), sessions.last()) else {
        return Err(DataError::NoData(names));
    };
    let newest_stored = stored
        .values()
        .filter_map(|b| b.last())
        .map(|b| b.date)
        .max();
    if newest_stored.is_some_and(|d| newest < d) {
        return Err(DataError::Refused(format!(
            "the newest prices are from {newest}, older than the stored ones"
        )));
    }
    for (symbol, bars) in &bars {
        let have: BTreeSet<NaiveDate> = bars.iter().map(|b| b.date).collect();
        let missing: Vec<String> = sessions
            .iter()
            .rev()
            .take(RECENT_SESSIONS)
            .filter(|d| !have.contains(d) && have.first().is_some_and(|f| f < d))
            .map(NaiveDate::to_string)
            .collect();
        if !missing.is_empty() && !problems.iter().any(|(s, _)| s == symbol) {
            problems.push((
                symbol.clone(),
                format!("no prices for {}", missing.join(", ")),
            ));
        }
    }

    let count = bars.values().map(Vec::len).sum();
    replace(db, bars.values().flatten(), count)?;
    Ok(RefreshReport {
        symbols: bars.len(),
        bars: count,
        first,
        newest,
        new_days: sessions
            .iter()
            .filter(|d| newest_stored.is_none_or(|n| **d > n))
            .count(),
        problems,
    })
}

/// Why `new` cannot take the place of `old`, if it cannot.
fn unusable(old: &[OhlcvRecord], new: &[OhlcvRecord]) -> Option<String> {
    if new.is_empty() {
        return Some("no prices came back".into());
    }
    if let Some(bad) = new.iter().find(|b| !plausible(b)) {
        return Some(format!("impossible prices on {}", bad.date));
    }
    let last = old.last()?.date;
    let covered = new.iter().filter(|b| b.date <= last).count();
    if covered + MAX_LOST_DAYS < old.len() {
        return Some(format!(
            "only {covered} of {} stored days came back",
            old.len()
        ));
    }
    None
}

fn plausible(b: &OhlcvRecord) -> bool {
    // Sources round each price on its own, so the high may be a hair below the close.
    let slack = b.high * 1e-3;
    [b.open, b.high, b.low, b.close, b.adj_close]
        .iter()
        .all(|p| p.is_finite() && *p > 0.0)
        && b.volume.is_finite()
        && b.volume >= 0.0
        && b.high + slack >= b.open.max(b.close)
        && b.low - slack <= b.open.min(b.close)
}

/// The days on which at least half of the symbols listed by then have a price.
fn sessions(bars: &BTreeMap<String, Vec<OhlcvRecord>>) -> Vec<NaiveDate> {
    let mut seen: BTreeMap<NaiveDate, usize> = BTreeMap::new();
    for bar in bars.values().flatten() {
        *seen.entry(bar.date).or_default() += 1;
    }
    let mut starts: Vec<NaiveDate> = bars
        .values()
        .filter_map(|b| b.first())
        .map(|b| b.date)
        .collect();
    starts.sort();
    seen.into_iter()
        .filter(|(day, n)| n * 2 >= starts.partition_point(|s| s <= day))
        .map(|(day, _)| day)
        .collect()
}

fn by_symbol(bars: Vec<OhlcvRecord>) -> BTreeMap<String, Vec<OhlcvRecord>> {
    let mut map: BTreeMap<String, Vec<OhlcvRecord>> = BTreeMap::new();
    for bar in bars {
        map.entry(bar.symbol.clone()).or_default().push(bar);
    }
    for bars in map.values_mut() {
        bars.sort_by_key(|b| b.date);
        bars.dedup_by_key(|b| b.date);
    }
    map
}

/// `quant.duckdb` and "wal" give `quant.duckdb.wal`.
fn beside(db: &Path, suffix: &str) -> PathBuf {
    let mut name = db.as_os_str().to_owned();
    name.push(".");
    name.push(suffix);
    name.into()
}

fn replace<'a>(
    db: &Path,
    bars: impl Iterator<Item = &'a OhlcvRecord>,
    count: usize,
) -> Result<(), DataError> {
    let next = beside(db, "next");
    for leftover in [next.clone(), beside(&next, "wal")] {
        remove(&leftover)?;
    }
    MarketDataStore::open(&next)?.append(bars)?;
    let written = MarketDataStore::open_read_only(&next)?.count(None)?;
    if written != count as i64 || beside(&next, "wal").exists() {
        return Err(DataError::Refused(format!(
            "the new file holds {written} of {count} bars"
        )));
    }
    fs::File::open(&next)?.sync_all()?;
    if db.exists() {
        let previous = beside(db, "previous");
        remove(&previous)?;
        fs::hard_link(db, &previous)?;
    }
    fs::rename(&next, db)?;
    Ok(())
}

fn remove(path: &Path) -> Result<(), DataError> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    struct Fake(Vec<OhlcvRecord>);

    impl DataSource for Fake {
        fn name(&self) -> &str {
            "fake"
        }
        fn fetch(
            &self,
            symbols: &[String],
            start: NaiveDate,
            end: NaiveDate,
        ) -> Result<Vec<OhlcvRecord>, DataError> {
            let wanted =
                |b: &&OhlcvRecord| symbols.contains(&b.symbol) && (start..=end).contains(&b.date);
            Ok(self.0.iter().filter(wanted).cloned().collect())
        }
    }

    fn day(n: i64) -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 1, 5).unwrap() + Duration::days(n)
    }

    fn bar(symbol: &str, n: i64, close: f64) -> OhlcvRecord {
        OhlcvRecord {
            symbol: symbol.into(),
            date: day(n),
            open: close,
            high: close * 1.01,
            low: close * 0.99,
            close,
            volume: 1000.0,
            adj_close: close * 0.98,
        }
    }

    fn history(symbol: &str, days: std::ops::Range<i64>, close: f64) -> Vec<OhlcvRecord> {
        days.map(|n| bar(symbol, n, close)).collect()
    }

    fn store(dir: &tempfile::TempDir, bars: &[OhlcvRecord]) -> PathBuf {
        let db = dir.path().join("quant.duckdb");
        MarketDataStore::open(&db)
            .unwrap()
            .append(bars.iter())
            .unwrap();
        db
    }

    fn read(db: &Path) -> Vec<OhlcvRecord> {
        MarketDataStore::open_read_only(db)
            .unwrap()
            .all_bars()
            .unwrap()
    }

    #[test]
    fn a_split_rewrites_the_whole_history() {
        let dir = tempfile::tempdir().unwrap();
        let old = [history("AAA", 0..10, 100.0), history("BBB", 0..10, 50.0)].concat();
        let db = store(&dir, &old);
        let new = [history("AAA", 0..12, 200.0), history("BBB", 0..12, 50.0)].concat();

        let report = refresh(&db, &Fake(new.clone()), &[], None, day(20)).unwrap();

        assert_eq!(read(&db), new);
        assert_eq!(read(&beside(&db, "previous")), old);
        assert_eq!(
            report,
            RefreshReport {
                symbols: 2,
                bars: 24,
                first: day(0),
                newest: day(11),
                new_days: 2,
                problems: vec![],
            }
        );
        // Again, over the file kept from the first time.
        let again = refresh(&db, &Fake(new.clone()), &[], None, day(20)).unwrap();
        assert_eq!((again.new_days, read(&db)), (0, new));
    }

    #[test]
    fn a_reader_with_the_store_open_neither_blocks_nor_changes() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, &history("AAA", 0..10, 100.0));
        let reader = MarketDataStore::open_read_only(&db).unwrap();
        refresh(&db, &Fake(history("AAA", 0..11, 100.0)), &[], None, day(20)).unwrap();
        assert_eq!(reader.count(None).unwrap(), 10);
        assert_eq!(read(&db).len(), 11);
    }

    #[test]
    fn one_bad_symbol_keeps_its_prices_and_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let names: Vec<String> = (0..12).map(|i| format!("S{i:02}")).collect();
        let all = |days: i64| -> Vec<OhlcvRecord> {
            names
                .iter()
                .flat_map(|s| history(s, 0..days, 10.0))
                .collect()
        };
        let db = store(&dir, &all(10));
        let mut new = all(11);
        new.retain(|b| b.symbol != "S03"); // nothing came back
        let report = refresh(&db, &Fake(new), &[], None, day(20)).unwrap();
        assert_eq!(report.problems.len(), 1);
        assert_eq!(report.problems[0].0, "S03");
        assert_eq!(report.bars, 11 * 11 + 10);

        let mut new = all(11);
        new.retain(|b| b.symbol != "S05" || b.date != day(10)); // the newest day is missing
        let report = refresh(&db, &Fake(new), &[], None, day(20)).unwrap();
        assert_eq!(
            report.problems,
            [("S05".into(), format!("no prices for {}", day(10)))]
        );
    }

    #[test]
    fn a_bad_answer_leaves_the_store_alone() {
        let dir = tempfile::tempdir().unwrap();
        let old = [history("AAA", 0..10, 100.0), history("BBB", 0..10, 50.0)].concat();
        let db = store(&dir, &old);
        let shorter = [history("AAA", 0..12, 100.0), history("BBB", 9..12, 50.0)].concat();
        let mut zero = [history("AAA", 0..12, 100.0), history("BBB", 0..12, 50.0)].concat();
        zero[4].low = 0.0;
        for bad in [Vec::new(), shorter, zero] {
            assert!(refresh(&db, &Fake(bad), &[], None, day(20)).is_err());
            assert_eq!(read(&db), old);
            assert!(!beside(&db, "previous").exists());
        }
    }

    #[test]
    fn a_store_that_is_being_written_to_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, &history("AAA", 0..10, 100.0));
        fs::write(beside(&db, "wal"), b"x").unwrap();
        let new = Fake(history("AAA", 0..11, 100.0));
        assert!(refresh(&db, &new, &[], None, day(20)).is_err());
    }

    #[test]
    fn an_empty_store_starts_with_the_given_symbols() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("quant.duckdb");
        let new = history("AAA", 0..3, 100.0);
        let report = refresh(&db, &Fake(new.clone()), &["aaa".into()], None, day(20)).unwrap();
        assert_eq!((report.new_days, read(&db)), (3, new));
    }
}
