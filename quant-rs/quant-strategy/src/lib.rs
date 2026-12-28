//! Strategies: rules that turn past prices into the share of the account that each stock gets.
//!
//! To add one, add it to [`catalogue`]. The replay, the dashboard and the comparison with the
//! others need nothing else. A rule only ever gets the prices that were known when it decides.
//!
//! What a strategy would have earned before it was written says little: it was chosen by someone
//! who knew those years. So each one carries the day from which its results count, and a rule never
//! changes after that. A better rule is a new strategy, with its own day.

pub mod allocation;
mod catalogue;
pub mod coins;
pub mod hourly;
mod replay;

pub use catalogue::{catalogue, PROGRAM_STOCKS};
pub use replay::{replay, Book, Change, Holding, Panel, Period, COST, START};

use chrono::NaiveDate;

/// What a rule can see: everything up to a close, and nothing after it.
pub struct View<'a> {
    pub symbols: &'a [String],
    /// Adjusted closes of each stock, oldest first.
    pub closes: &'a [&'a [f64]],
    /// Daily returns, a row for each day with a column for each stock.
    pub returns: &'a [f64],
}

type Rule = Box<dyn Fn(&View<'_>) -> anyhow::Result<Vec<f64>> + Send + Sync>;

pub struct Strategy {
    /// Part of its address on the dashboard.
    pub key: &'static str,
    pub name: &'static str,
    /// What it does, for a person.
    pub rule: &'static str,
    /// Results after this day are a test. Those before it are hindsight.
    pub since: NaiveDate,
    /// Trading days from one decision to the next.
    pub every: usize,
    /// The stocks it may hold. All stored ones when missing.
    pub stocks: Option<&'static [&'static str]>,
    /// The share of the account for each stock. What is left stays in cash.
    decide: Rule,
}
