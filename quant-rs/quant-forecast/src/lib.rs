//! Chances that a position in a coin meets its liquidation, stop or target within 1, 3 and 7 days.
//!
//! The method takes every past stretch of prices, stretches it to today's volatility, and counts
//! how often it reaches each level. Three simpler methods answer the same questions, because the
//! chances are only worth something if they beat those.
//!
//! It was chosen and tested on 2020 to 2026-11, and did not pass everything it had to. So its
//! forecasts are written down before the outcome is known, and nothing trades on them. The method
//! never changes: a better one is a new method, with a name and a log of its own.

mod textbook;
mod volatility;
mod windows;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

pub use windows::{EVENTS, LEVELS};

/// The name of the method in the log.
pub const METHOD: &str = "card-1";
/// Seconds in a bar.
pub const BAR: i64 = 900;
/// How far a forecast looks ahead, in days.
pub const HORIZONS: [usize; 3] = [1, 3, 7];
/// Bars in a day.
const DAY: usize = 96;
/// Bars between two of the moments that the method learns from.
const STEP: usize = 24;
/// The moments that it learns from in a day.
const A_DAY: usize = DAY / STEP;
/// It needs a year of volatility forecasts, and those need some months of prices themselves.
const FEWEST_DAYS: usize = 500;

/// The prices of a quarter of an hour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bar {
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

/// For each horizon the chance of each of the [`EVENTS`].
pub type Chances = [[f64; EVENTS]; HORIZONS.len()];

/// The loss that a long exceeds on 5% and on 1% of days, and then the same for a short.
pub type Losses = [f64; 4];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Forecast {
    /// The last price.
    pub price: f64,
    pub card: Chances,
    /// How often each event happened in the past, whatever the volatility.
    pub b1: Chances,
    /// A random walk with fat tails, from a formula.
    pub b2a: Chances,
    /// A random walk of past days whose volatility changes on the way.
    pub b2b: Chances,
    pub var: Losses,
    /// The mean loss on the days beyond `var`.
    pub es: Losses,
    /// The same two from the random walk of `b2a`.
    pub bvar: Losses,
    pub bes: Losses,
    /// The volatility that the card expects over each horizon.
    pub swing: [f64; HORIZONS.len()],
}

/// The forecast for the moment at which the last bar ends. The first bar begins at `first`, in
/// seconds. A bar is missing where the exchange was closed.
pub fn forecast(first: i64, bars: &[Option<Bar>]) -> Result<Forecast> {
    ensure!(first % BAR == 0, "the first bar begins at an odd time");
    ensure!(bars.len() >= FEWEST_DAYS * DAY, "there are too few prices");
    let end = first + bars.len() as i64 * BAR;
    ensure!(
        end % (STEP as i64 * BAR) == 0,
        "forecasts are made every six hours"
    );
    let last = bars[bars.len() - 1].context("the last bar is missing")?;
    let path = windows::Path::new(bars)?;
    // The last bar before the first midnight, and then every six hours.
    let day = DAY as i64 * BAR;
    let begin = ((day - first.rem_euclid(day)) / BAR) as usize - 1;
    let origins: Vec<usize> = (begin..bars.len()).step_by(STEP).collect();
    let months: Vec<i64> = (origins.iter())
        .map(|i| volatility::month(first + (*i as i64 + 1) * BAR))
        .collect();
    let squares = volatility::Squares::new(&path.close);
    let slow = squares.smooth(0.94, &origins);
    let slower = squares.smooth(0.97, &origins);
    let now = origins.len() - 1;
    let days = windows::Days::new(&path, &squares, &origins, &slower);

    let mut all = Forecast {
        price: last.close,
        card: [[0.0; EVENTS]; 3],
        b1: [[0.0; EVENTS]; 3],
        b2a: [[0.0; EVENTS]; 3],
        b2b: [[0.0; EVENTS]; 3],
        var: [0.0; 4],
        es: [0.0; 4],
        bvar: [0.0; 4],
        bes: [0.0; 4],
        swing: [0.0; 3],
    };
    for (h, length) in HORIZONS.into_iter().enumerate() {
        let whole = length as f64;
        let fitted: Vec<f64> = (squares.fit(&origins, &months, length * DAY).iter())
            .map(|variance| (variance * whole).sqrt())
            .collect();
        let swings: Vec<f64> = (fitted.iter().zip(&slow))
            .map(|(fitted, slow)| (fitted * (slow * whole).sqrt()).sqrt())
            .collect();
        ensure!(swings[now].is_finite(), "there is no volatility forecast");
        // The stretches that are over by now.
        let past = path.stretches(&origins[..=now - length * A_DAY], length * DAY);
        let card = windows::scaled(&path, &past, &swings, swings[now]);
        all.swing[h] = swings[now];
        all.card[h] = card.chances;
        all.b1[h] = windows::unscaled(&path, &past);
        let swing = (slower[now] * whole).sqrt();
        all.b2a[h] = textbook::chances(swing);
        all.b2b[h] = days.walk(slower[now].sqrt(), length);
        if length == 1 {
            // The test chose the fitted volatility alone for the loss of a bad day.
            let ends = windows::scaled(&path, &past, &fitted, fitted[now]).ends;
            (all.var, all.es) = windows::losses(&ends);
            (all.bvar, all.bes) = textbook::losses(swing);
        }
    }
    all.check()?;
    Ok(all)
}

impl Forecast {
    fn check(&self) -> Result<()> {
        let chances = [&self.card, &self.b1, &self.b2a, &self.b2b];
        ensure!(
            (chances.into_iter().flatten().flatten()).all(|chance| (0.0..=1.0).contains(chance)),
            "a chance is impossible"
        );
        let losses = [self.var, self.es, self.bvar, self.bes];
        ensure!(
            losses.iter().flatten().all(|loss| loss.is_finite()),
            "a loss is impossible"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
