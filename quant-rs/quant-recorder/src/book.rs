//! The order book of one market, put together from dYdX's messages.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde::Deserialize;

/// New sizes of price levels. dYdX writes a level as an object in the first message about a book,
/// and as a list after that.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct Changes {
    bids: Vec<Change>,
    asks: Vec<Change>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Change {
    First { price: String, size: String },
    Later(String, String),
}

/// Price and size as dYdX wrote them.
pub type Level = (String, String);

/// Levels by price, in hundred-millionths of a dollar.
#[derive(Debug, Default)]
pub struct Book {
    bids: BTreeMap<i64, Level>,
    asks: BTreeMap<i64, Level>,
}

impl Book {
    pub fn change(&mut self, changes: Changes) -> Result<()> {
        for (side, changes) in [
            (&mut self.bids, changes.bids),
            (&mut self.asks, changes.asks),
        ] {
            for change in changes {
                let (Change::First { price, size } | Change::Later(price, size)) = change;
                let key = units(&price)?;
                if units(&size)? == 0 {
                    side.remove(&key);
                } else {
                    side.insert(key, (price, size));
                }
            }
        }
        Ok(())
    }

    /// All bids and asks, the best one first.
    pub fn levels(&self) -> (Vec<&Level>, Vec<&Level>) {
        (
            self.bids.values().rev().collect(),
            self.asks.values().collect(),
        )
    }

    /// Whether somebody bids as much as another asks. Every node of dYdX has a book of its own, so
    /// this happens for moments.
    pub fn is_crossed(&self) -> bool {
        match (self.bids.last_key_value(), self.asks.first_key_value()) {
            (Some((bid, _)), Some((ask, _))) => bid >= ask,
            _ => false,
        }
    }
}

/// A decimal number in hundred-millionths, exactly. More digits than that are an error, because
/// two levels could otherwise become one.
fn units(text: &str) -> Result<i64> {
    let parse = || {
        let (whole, part) = text.split_once('.').unwrap_or((text, ""));
        let digits = |text: &str| text.bytes().all(|byte| byte.is_ascii_digit());
        if whole.is_empty() || part.len() > 8 || !digits(whole) || !digits(part) {
            return None;
        }
        let part = format!("{part:0<8}").parse::<i64>().ok()?;
        whole
            .parse::<i64>()
            .ok()?
            .checked_mul(100_000_000)?
            .checked_add(part)
    };
    parse().with_context(|| format!("{text:?} is not a price or a size"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_read_exactly() {
        assert_eq!(units("49415").unwrap(), 4_941_500_000_000);
        assert_eq!(units("0.00020274").unwrap(), 20_274);
        assert_eq!(units("1598.5").unwrap(), units("1598.50").unwrap());
        assert_eq!(units("0").unwrap(), 0);
        for wrong in [
            "",
            ".5",
            "-1",
            "1e3",
            "1.234567891",
            "NaN",
            "99999999999999999999",
        ] {
            assert!(units(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn both_ways_to_write_a_level_make_one_book() {
        let mut book = Book::default();
        let mut change = |text: &str| book.change(serde_json::from_str(text).unwrap()).unwrap();
        change(
            r#"{"bids":[{"price":"9.5","size":"1"},{"price":"10","size":"2"}],
                "asks":[{"price":"11","size":"3"},{"price":"10.5","size":"4"}]}"#,
        );
        change(r#"{"asks":[["10.50","0"]]}"#);
        change(r#"{"bids":[["9.5","7"]]}"#);
        let text = |levels: Vec<&Level>| format!("{levels:?}");
        let (bids, asks) = book.levels();
        assert_eq!(text(bids), r#"[("10", "2"), ("9.5", "7")]"#);
        assert_eq!(text(asks), r#"[("11", "3")]"#);
        assert!(!book.is_crossed());

        let crossing = serde_json::from_str(r#"{"bids":[["11","1"]]}"#).unwrap();
        book.change(crossing).unwrap();
        assert!(book.is_crossed());
    }
}
