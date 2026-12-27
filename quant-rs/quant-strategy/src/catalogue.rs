//! The list of strategies.

use anyhow::Context;
use chrono::NaiveDate;
use quant_portfolio::{estimate_covariance, OptimizationMethod};
use quant_signals::pipeline::{compute_symbol_alpha, SignalFilter, DEFAULT_SIGNALS};

use crate::{
    allocation::{Forecast, Policy},
    replay::COST,
    Rule, Strategy, View,
};

/// What the trading program holds when it is not told otherwise.
pub const PROGRAM_STOCKS: [&str; 8] =
    ["AAPL", "GOOG", "MSFT", "AMZN", "META", "NVDA", "JPM", "XOM"];

/// Days of prices that the trading program looks at.
const LOOKBACK: usize = 252;
/// The most that goes into one stock. The trading program has the same limit.
const MOST: f64 = 0.10;

const DAY: usize = 1;
const WEEK: usize = 5;
const MONTH: usize = 21;

/// All strategies. The first one is what the others are compared with.
pub fn catalogue() -> Vec<Strategy> {
    let first = NaiveDate::from_ymd_opt(2026, 12, 27).expect("a valid day");
    let all = |key, name, rule, every, decide| Strategy {
        key,
        name,
        rule,
        since: first,
        every,
        stocks: None,
        decide,
    };
    vec![
        all(
            "equal",
            "Equal shares",
            "Holds the same amount of every stock, and evens that out once a month. \
             A strategy that does not beat this is not worth its trades.",
            MONTH,
            Box::new(|view| Ok(vec![1.0 / view.symbols.len() as f64; view.symbols.len()])),
        ),
        Strategy {
            key: "program",
            name: "Trading program",
            rule: "Puts 10% into each of eight large stocks, keeps the rest in cash, and evens that out \
                   when it is off. It does not look at the signals. This is what the trading \
                   program does by default: it aims for the same risk from each stock, but with \
                   eight stocks its limit of 10% decides.",
            since: first,
            every: DAY,
            stocks: Some(&PROGRAM_STOCKS),
            decide: Box::new(equal_risk),
        },
        all(
            "signals",
            "Combined signals",
            "Once a week, buys the stocks with a positive combined signal, more of those with a \
             higher one. The signals are those of the Signals page.",
            WEEK,
            positive(DEFAULT_SIGNALS),
        ),
        all(
            "momentum",
            "Momentum",
            "Once a week, buys the stocks that lately rose more than they fell (an RSI over 50), \
             more of those with large daily moves.",
            WEEK,
            positive("momentum"),
        ),
        all(
            "trend",
            "Trend",
            "Once a week, buys the stocks whose trend is gaining: the 12-day average pulls away \
             upward from the 26-day average. More of those where it is above it already.",
            WEEK,
            positive("trend"),
        ),
        all(
            "reversion",
            "Mean reversion",
            "Once a week, buys the stocks that closed below their 20-day average, more of those far \
             below it, and counts on them to come back.",
            WEEK,
            positive("bollinger"),
        ),
    ]
}

/// Shares the account by the size of the score among the stocks with a positive one.
fn positive(signals: &'static str) -> Rule {
    let filter = SignalFilter::parse(signals).expect("a known signal");
    Box::new(move |view| {
        let scores = (view.closes.iter())
            .map(|closes| {
                let recent = &closes[closes.len().saturating_sub(LOOKBACK + 1)..];
                let score = compute_symbol_alpha(recent, &filter).context("too few prices")?;
                Ok(score.combined_alpha.max(0.0))
            })
            .collect::<anyhow::Result<Vec<f64>>>()?;
        let total: f64 = scores.iter().sum();
        if total < 1e-12 {
            return Ok(vec![0.0; scores.len()]);
        }
        Ok(scores
            .iter()
            .map(|score| (score / total).min(MOST))
            .collect())
    })
}

/// The shares that the trading program aims for, from the same code. When it trades is simpler here:
/// the program also sells what is above its limit for one stock on the same day.
fn equal_risk(view: &View<'_>) -> anyhow::Result<Vec<f64>> {
    let n = view.symbols.len();
    let policy = Policy {
        method: OptimizationMethod::RiskParity,
        forecast: Forecast::default(),
        cost: COST,
    };
    let recent = &view.returns[view.returns.len().saturating_sub(LOOKBACK * n)..];
    let covariance = estimate_covariance(recent, n, None)?;
    // Neither the scores nor the holdings matter to this method.
    let unused = vec![0.0; n];
    let result = policy.allocate(view.symbols, &unused, &covariance, &unused, 1.0)?;
    Ok(result.weights)
}
