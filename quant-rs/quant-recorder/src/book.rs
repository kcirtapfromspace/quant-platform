//! The order book of one product, put together from Coinbase's messages.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde::Deserialize;

/// A change of one price level.
#[derive(Debug, Deserialize)]
pub struct Update {
    side: Side,
    price_level: String,
    new_quantity: String,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Side {
    Bid,
    #[serde(alias = "ask")]
    Offer,
}

/// Price and size as Coinbase wrote them.
pub type Level = (String, String);

/// Levels by price, in hundred-millionths of a dollar.
#[derive(Debug, Default)]
pub struct Book {
    bids: BTreeMap<i64, Level>,
    asks: BTreeMap<i64, Level>,
}

impl Book {
    pub fn change(&mut self, updates: Vec<Update>) -> Result<()> {
        for update in updates {
            let side = match update.side {
                Side::Bid => &mut self.bids,
                Side::Offer => &mut self.asks,
            };
            let price = units(&update.price_level)?;
            if units(&update.new_quantity)? == 0 {
                side.remove(&price);
            } else {
                side.insert(price, (update.price_level, update.new_quantity));
            }
        }
        Ok(())
    }

    /// The best bids and asks, at most `depth` of each, the best one first.
    pub fn best(&self, depth: usize) -> (Vec<&Level>, Vec<&Level>) {
        (
            self.bids.values().rev().take(depth).collect(),
            self.asks.values().take(depth).collect(),
        )
    }

    /// Whether somebody bids as much as another asks. In a sound book, they would have traded.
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

    fn book(updates: &str) -> Book {
        let mut book = Book::default();
        book.change(serde_json::from_str(updates).unwrap()).unwrap();
        book
    }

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
    fn the_best_prices_come_first_and_an_empty_level_goes() {
        let mut book = book(
            r#"[{"side":"bid","price_level":"9.5","new_quantity":"1"},
                {"side":"bid","price_level":"10","new_quantity":"2"},
                {"side":"offer","price_level":"11","new_quantity":"3"},
                {"side":"offer","price_level":"10.5","new_quantity":"4"}]"#,
        );
        let price = |level: &&Level| level.0.clone();
        let (bids, asks) = book.best(10);
        assert_eq!(bids.iter().map(price).collect::<Vec<_>>(), ["10", "9.5"]);
        assert_eq!(asks.iter().map(price).collect::<Vec<_>>(), ["10.5", "11"]);
        assert_eq!(book.best(1).0.len(), 1);
        assert!(!book.is_crossed());

        let gone = r#"[{"side":"offer","price_level":"10.50","new_quantity":"0"},
                       {"side":"bid","price_level":"11","new_quantity":"1"}]"#;
        book.change(serde_json::from_str(gone).unwrap()).unwrap();
        assert_eq!(
            book.best(10).1.iter().map(price).collect::<Vec<_>>(),
            ["11"]
        );
        assert!(book.is_crossed());
    }
}
