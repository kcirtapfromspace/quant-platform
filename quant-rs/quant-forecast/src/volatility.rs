//! How much a coin is likely to move: from the last days, and from a fit to all of the past.

use crate::{BAR, DAY, STEP};

/// The spans whose movement tells about the future: 6 hours, 1, 7 and 30 days.
const SPANS: [usize; 4] = [STEP, DAY, 7 * DAY, 30 * DAY];
const WEIGHTS: usize = SPANS.len() + 1;
/// A fit needs this many examples.
const FEWEST: usize = 300;
/// Below this the variance of a day means nothing.
const FLOOR: f64 = 1e-7;

/// The squared changes of the log price from bar to bar.
pub(crate) struct Squares {
    each: Vec<f64>,
    /// The sum of all before a bar.
    sums: Vec<f64>,
}

impl Squares {
    pub fn new(close: &[f64]) -> Self {
        let mut each = vec![0.0];
        each.extend(close.windows(2).map(|pair| (pair[1] - pair[0]).powi(2)));
        let mut sums = vec![0.0];
        for square in &each {
            sums.push(sums[sums.len() - 1] + square);
        }
        Self { each, sums }
    }

    /// The sum over the bars from `from` to before `to`.
    pub fn between(&self, from: usize, to: usize) -> f64 {
        self.sums[to] - self.sums[from]
    }

    pub fn len(&self) -> usize {
        self.each.len()
    }

    /// The variance of a day at each origin, where the past counts less by `decay` every day. NaN
    /// in the first 20 days.
    pub fn smooth(&self, decay: f64, origins: &[usize]) -> Vec<f64> {
        let decay = decay.powf(1.0 / DAY as f64);
        let (mut sum, mut weight) = (0.0, 0.0);
        let all: Vec<f64> = (self.each.iter().enumerate())
            .map(|(i, square)| {
                sum = decay * sum + square;
                weight = decay * weight + 1.0;
                if i < 20 * DAY {
                    f64::NAN
                } else {
                    sum / weight * DAY as f64
                }
            })
            .collect();
        origins.iter().map(|i| all[*i]).collect()
    }

    /// The variance of a day over the next `ahead` bars, as expected at each origin. It is fitted
    /// anew every month, to what was over by then. NaN before the first fit.
    pub fn fit(&self, origins: &[usize], months: &[i64], ahead: usize) -> Vec<f64> {
        let known: Vec<Option<[f64; WEIGHTS]>> = origins.iter().map(|i| self.known(*i)).collect();
        // The logarithm of what came after.
        let came = |i: usize| {
            let sum = self.between(i + 1, i + ahead + 1);
            (sum * DAY as f64 / ahead as f64).max(FLOOR).ln()
        };
        let mut expected = vec![f64::NAN; origins.len()];
        let (mut squares, mut products) = ([[0.0; WEIGHTS]; WEIGHTS], [0.0; WEIGHTS]);
        for (i, row) in squares.iter_mut().enumerate() {
            row[i] = 1e-6;
        }
        let mut examples: Vec<([f64; WEIGHTS], f64)> = Vec::new();
        let (mut next, mut start) = (0, 0);
        while start < origins.len() {
            let end = start
                + (months[start..].iter())
                    .take_while(|month| **month == months[start])
                    .count();
            while origins[next] + ahead <= origins[start] {
                if let Some(known) = known[next] {
                    let came = came(origins[next]);
                    for (i, a) in known.iter().enumerate() {
                        products[i] += a * came;
                        for (j, b) in known.iter().enumerate() {
                            squares[i][j] += a * b;
                        }
                    }
                    examples.push((known, came));
                }
                next += 1;
            }
            if examples.len() >= FEWEST {
                let weights = solve(squares, products);
                let guess = |known: &[f64; WEIGHTS]| -> f64 {
                    known.iter().zip(&weights).map(|(a, b)| a * b).sum()
                };
                // The mean of an exponential is more than the exponential of the mean.
                let errors = examples.iter().map(|(x, came)| (came - guess(x)).exp());
                let smear = errors.sum::<f64>() / examples.len() as f64;
                for i in start..end {
                    if let Some(known) = &known[i] {
                        expected[i] = guess(known).exp() * smear;
                    }
                }
            }
            start = end;
        }
        expected
    }

    fn known(&self, i: usize) -> Option<[f64; WEIGHTS]> {
        let mut all = [1.0; WEIGHTS];
        for (value, span) in all[1..].iter_mut().zip(SPANS) {
            let sum = self.between((i + 1).checked_sub(span)?, i + 1);
            *value = (sum * DAY as f64 / span as f64).max(FLOOR).ln();
        }
        Some(all)
    }
}

/// Solves a system of equations by elimination, with the largest pivot first.
fn solve(mut left: [[f64; WEIGHTS]; WEIGHTS], mut right: [f64; WEIGHTS]) -> [f64; WEIGHTS] {
    for i in 0..WEIGHTS {
        let pivot = (i..WEIGHTS)
            .max_by(|a, b| left[*a][i].abs().total_cmp(&left[*b][i].abs()))
            .unwrap_or(i);
        left.swap(i, pivot);
        right.swap(i, pivot);
        for row in i + 1..WEIGHTS {
            let share = left[row][i] / left[i][i];
            let above = left[i];
            for (value, above) in left[row].iter_mut().zip(above).skip(i) {
                *value -= share * above;
            }
            right[row] -= share * right[i];
        }
    }
    for i in (0..WEIGHTS).rev() {
        let rest: f64 = (i + 1..WEIGHTS).map(|j| left[i][j] * right[j]).sum();
        right[i] = (right[i] - rest) / left[i][i];
    }
    right
}

/// The number of the month of a time in seconds, counted from any fixed month.
pub(crate) fn month(time: i64) -> i64 {
    // The civil calendar, with years that begin in March.
    let days = time.div_euclid(DAY as i64 * BAR) + 719_468;
    let era = days.div_euclid(146_097);
    let day = days.rem_euclid(146_097);
    let year = (day - day / 1_460 + day / 36_524 - day / 146_096) / 365;
    let in_year = day - (365 * year + year / 4 - year / 100);
    (era * 400 + year) * 12 + (5 * in_year + 2) / 153
}
