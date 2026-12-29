//! What an account was worth when nobody was logged in, and before the first login.
//!
//! E*TRADE does not say this. But it says what is in an account now and what happened in the last two
//! years, so the way back is to undo that, one thing after the other, and to look up what the shares
//! cost then. After the last login the account stays as it was, at the prices of today.
//!
//! Where something is not certain the line ends. It never guesses.

use std::collections::BTreeMap;

use chrono::NaiveDate;

use super::{Account, Kind};
use crate::{
    history::{Event, Exposure, Point},
    prices::{day_of, Known},
};

/// Smaller parts of a share come from rounding. An account can have a thousandth of one.
const NOTHING: f64 = 1e-6;
/// The number of shares after a split is rounded to about this part.
const ROUNDED: f64 = 0.001;
/// E*TRADE's list has a purchase within so many days of the date that the lot has.
const SAME_PURCHASE: i64 = 5;

/// What E*TRADE has said about an account.
pub struct Book<'a> {
    pub account: &'a Account,
    /// When the account was like this.
    pub at: i64,
    /// Everything since `since`, the newest first.
    pub events: &'a [Event],
    pub since: NaiveDate,
}

/// The state of an account at one time, on the way back.
struct State<'a> {
    /// Everything that is not a share, such as cash.
    rest: f64,
    /// In shares of today.
    shares: BTreeMap<&'a str, f64>,
}

/// The values at the times for which there are prices, as far back as they are certain.
pub fn worked_out(book: &Book, prices: &Known) -> BTreeMap<i64, Point> {
    let mut points = BTreeMap::new();
    let account = book.account;
    let Some(value) = account.value else {
        return points;
    };
    let today = day_of(book.at);
    let mut state = State {
        rest: value,
        shares: BTreeMap::new(),
    };
    // Nobody here knows what an option or a bond was worth.
    let mut others = false;
    for held in &account.positions {
        if !held.is_share() {
            others |= held.value != Some(0.0);
            continue;
        }
        let Some(value) = held.value else {
            return points;
        };
        state.rest -= value;
        let shares = held.quantity * prices.shares(&held.symbol, today);
        *state.shares.entry(&held.symbol).or_default() += shares;
    }
    let first = first_day(book);
    let mut events = book.events.iter().peekable();
    for at in prices.times().into_iter().rev() {
        let day = day_of(at);
        if at < book.at && (others || day < first) {
            break;
        }
        while let Some(event) = events.next_if(|e| day_of(e.at) > day) {
            if state.undo(event, prices).is_none() {
                return points;
            }
        }
        let Some(point) = state.point(at, account, prices) else {
            break;
        };
        points.insert(at, point);
    }
    // Before the first money came in there was no account.
    while let Some(first) = points.first_entry() {
        let point = first.get();
        if point.value.abs() >= 1.0 || point.exposure.long + point.exposure.short > 0.0 {
            break;
        }
        first.remove();
    }
    points
}

/// The first day for which E*TRADE's list is complete.
fn first_day(book: &Book) -> NaiveDate {
    let mut first = book.since;
    for held in book.account.positions.iter().filter(|p| p.is_share()) {
        for lot in &held.lots {
            let bought = |e: &Event| {
                e.symbol.as_deref() == Some(&held.symbol)
                    && moved(e).is_none_or(|shares| shares != 0.0)
                    && (day_of(e.at) - lot.bought).num_days().abs() <= SAME_PURCHASE
            };
            // Shares that came in without an entry: before that day nobody knows.
            if lot.bought > first && !book.events.iter().any(bought) {
                first = lot.bought;
            }
        }
    }
    first
}

/// How many shares came in. `None` when that is not clear.
pub fn moved(event: &Event) -> Option<f64> {
    if event.symbol.is_none() || event.quantity == 0.0 {
        return Some(0.0);
    }
    let kind = event.kind.to_lowercase();
    let says = |words: &[&str]| words.iter().any(|word| kind.contains(word));
    let shares = if says(&["bought", "buy", "reinvest"]) {
        event.quantity.abs()
    } else if says(&["sold", "sell"]) {
        -event.quantity.abs()
    } else if says(&[
        "split",
        "dividend",
        "interest",
        "distribution",
        "fee",
        "tax",
    ]) {
        // The number of shares for which it was paid. A split is in the prices.
        return Some(0.0);
    } else {
        return None;
    };
    // An option or a bond: nobody knows what it was worth.
    event.is_share.then_some(shares)
}

impl<'a> State<'a> {
    fn undo(&mut self, event: &'a Event, prices: &Known) -> Option<()> {
        let shares = moved(event)?;
        self.rest -= event.amount;
        if let Some(symbol) = event.symbol.as_deref().filter(|_| shares != 0.0) {
            let shares = shares * prices.shares(symbol, day_of(event.at));
            let held = self.shares.entry(symbol).or_default();
            let before = *held - shares;
            // More was sold than was there: something is missing in the list.
            let rounded = NOTHING.max(shares.abs() * ROUNDED);
            if before < -rounded && *held >= 0.0 {
                return None;
            }
            *held = if before.abs() <= rounded { 0.0 } else { before };
        }
        Some(())
    }

    fn point(&self, at: i64, account: &Account, prices: &Known) -> Option<Point> {
        let mut value = self.rest;
        let mut exposure = Exposure::default();
        for (symbol, &shares) in &self.shares {
            if shares.abs() < NOTHING {
                continue;
            }
            let price = prices.at(symbol, at)?.close;
            value += shares * price;
            exposure.add(shares, price, account.stop_at(symbol, at));
        }
        Some(Point {
            at,
            value,
            exposure,
            worked_out: true,
            gap: false,
        })
    }
}

impl Account {
    /// The stop that waited then, as far as it waits now. Others are forgotten.
    fn stop_at(&self, symbol: &str, at: i64) -> Option<f64> {
        let held = |p: &&super::Position| p.is_share() && p.symbol == symbol;
        let held = self.positions.iter().find(held)?;
        let mut orders = self.orders.iter().flatten();
        let placed = orders
            .find(|o| o.stop.is_some() && o.stop == held.stop && o.leaves(held))?
            .placed_at?;
        held.stop.filter(|_| placed <= at)
    }

    /// The same account at newer prices, and the time of the newest one. `None` without any.
    pub(super) fn at_prices_of(&mut self, prices: &Known, seen: i64, now: i64) -> Option<i64> {
        let mut newest = None;
        for held in self.positions.iter_mut().filter(|p| p.is_share()) {
            let Some(price) = prices.at(&held.symbol, now).filter(|c| c.at > seen) else {
                continue;
            };
            let (Some(before), Some(old)) = (held.value, held.price) else {
                continue;
            };
            let split = prices.shares(&held.symbol, day_of(seen));
            held.quantity *= split;
            let value = held.quantity * price.close;
            for lot in &mut held.lots {
                lot.quantity *= split;
                let more = lot.quantity * (price.close - old / split);
                lot.gain = lot.gain.map(|gain| gain + more);
            }
            held.price = Some(price.close);
            held.value = Some(value);
            held.gain = held.gain.map(|gain| gain + value - before);
            let last = prices.before(&held.symbol, day_of(price.at));
            held.day_gain = last.map(|last| held.quantity * (price.close - last));
            self.value = self.value.map(|all| all + value - before);
            newest = newest.max(Some(price.at));
        }
        newest
    }
}

impl super::Position {
    /// Something with a price that the dashboard knows as well.
    pub(super) fn is_share(&self) -> bool {
        matches!(self.kind, Kind::Stock | Kind::Fund)
    }
}

/// The accounts together, for the times at which all of them are known.
pub fn together(all: &[BTreeMap<i64, Point>]) -> BTreeMap<i64, Point> {
    let Some((first, others)) = all.split_first() else {
        return BTreeMap::new();
    };
    let sum = |(at, point): (&i64, &Point)| {
        others.iter().try_fold(*point, |sum, other| {
            let other = other.get(at)?;
            Some(Point {
                value: sum.value + other.value,
                exposure: sum.exposure.and(other.exposure),
                ..sum
            })
        })
    };
    let points = first.iter().filter_map(sum);
    points.map(|point| (point.at, point)).collect()
}

#[cfg(test)]
mod tests;
