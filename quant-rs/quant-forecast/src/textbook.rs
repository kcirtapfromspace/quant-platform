//! The same questions for a random walk whose size is drawn from a few equally likely ones, which
//! gives it fat tails (Student's t with four degrees of freedom).

use std::f64::consts::{PI, SQRT_2};

use crate::windows::{EVENTS, LEVELS, LIQUIDATIONS, PAIRS};

const SIZES: usize = 40;
/// How many points stand for the walk's end when it comes to losses.
const POINTS: usize = 400;

/// The variances, with a mean of one.
fn sizes() -> [f64; SIZES] {
    let mut all = std::array::from_fn(|i| {
        let share = (i as f64 + 0.5) / SIZES as f64;
        // The chi-squared distribution with four degrees of freedom.
        4.0 / root(0.0, 100.0, |x| {
            1.0 - (-x / 2.0).exp() * (1.0 + x / 2.0) - share
        })
    });
    let mean = all.iter().sum::<f64>() / SIZES as f64;
    for size in &mut all {
        *size /= mean;
    }
    all
}

/// Where a rising function is zero.
fn root(mut low: f64, mut high: f64, value: impl Fn(f64) -> f64) -> f64 {
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if value(middle) < 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// The share of a normal distribution below a value.
fn below(value: f64) -> f64 {
    0.5 * libm::erfc(-value / SQRT_2)
}

/// The chances when the log price has this deviation at the end.
pub(crate) fn chances(swing: f64) -> [f64; EVENTS] {
    let up = |level: usize| (1.0 + LEVELS[level]).ln();
    let down = |level: usize| (1.0 - LEVELS[level]).ln();
    let mut all = [0.0; EVENTS];
    for size in sizes() {
        let swing = swing * size.sqrt();
        for (event, level) in LIQUIDATIONS.into_iter().enumerate() {
            all[event] += touches(down(level), swing);
            all[5 + event] += touches(up(level), swing);
        }
        for (pair, (stop, target)) in PAIRS.into_iter().enumerate() {
            let event = 10 + 4 * pair;
            let (low, high) = first(down(stop), up(target), swing);
            all[event] += low;
            all[event + 1] += high;
            let (low, high) = first(down(target), up(stop), swing);
            all[event + 2] += high;
            all[event + 3] += low;
        }
    }
    all.map(|sum| (sum / SIZES as f64).min(1.0))
}

/// The chance that the walk touches a level, given as a logarithm.
fn touches(level: f64, swing: f64) -> f64 {
    let (far, variance) = (level.abs(), swing * swing);
    // The mean price stays, so the mean log price falls.
    let towards = if level > 0.0 {
        -variance / 2.0
    } else {
        variance / 2.0
    };
    let mirrored = (2.0 * towards * far / variance).exp() * below((-far - towards) / swing);
    (below((towards - far) / swing) + mirrored).min(1.0)
}

/// The chances that the lower level is reached before the upper one, and the other way round.
fn first(down: f64, up: f64, swing: f64) -> (f64, f64) {
    if up.min(-down) > 12.0 * swing {
        return (0.0, 0.0);
    }
    let (wide, variance) = (up - down, swing * swing);
    (
        leaves_below(-down, wide, -variance / 2.0, variance),
        leaves_below(up, wide, variance / 2.0, variance),
    )
}

/// The chance that a walk that starts at `from` leaves the range from 0 to `wide` at 0, by time 1.
fn leaves_below(from: f64, wide: f64, drift: f64, variance: f64) -> f64 {
    let decay = |distance: f64| (-2.0 * drift * distance / variance).exp();
    let ever = (decay(from) - decay(wide)) / (1.0 - decay(wide));
    let mut later = 0.0;
    for k in 1..2_000 {
        let k = f64::from(k);
        let speed = 0.5 * (drift * drift / variance + (k * PI / wide).powi(2) * variance);
        if speed > 40.0 {
            break;
        }
        later += k * (k * PI * from / wide).sin() / speed * (-speed).exp();
    }
    let later = (-drift * from / variance).exp() * PI * variance / (wide * wide) * later;
    (ever - later).max(0.0)
}

/// The loss that is exceeded on 5% and 1% of days and the mean loss beyond it, for a long and then
/// for a short.
pub(crate) fn losses(swing: f64) -> ([f64; 4], [f64; 4]) {
    let points: Vec<f64> = (0..POINTS)
        .map(|i| {
            let share = (i as f64 + 0.5) / POINTS as f64;
            root(-10.0, 10.0, |value| below(value) - share)
        })
        .collect();
    let mut gains: Vec<f64> = (sizes().iter())
        .flat_map(|size| {
            let points = points.iter();
            points.map(move |point| {
                (swing * size.sqrt() * point - 0.5 * swing * swing * size).exp_m1()
            })
        })
        .collect();
    let (mut var, mut es) = ([0.0; 4], [0.0; 4]);
    for side in 0..2 {
        gains.sort_unstable_by(f64::total_cmp);
        for (n, one_in) in [20, 100].into_iter().enumerate() {
            let last = gains.len() / one_in;
            var[2 * side + n] = -gains[last];
            es[2 * side + n] = -gains[..=last].iter().sum::<f64>() / (last + 1) as f64;
        }
        for gain in &mut gains {
            *gain = -*gain;
        }
    }
    (var, es)
}

/// The value below which this share of the sorted ones lies, between two of them if need be.
pub(crate) fn sorted_quantile(sorted: &[f64], share: f64) -> f64 {
    let place = share * (sorted.len() - 1) as f64;
    let low = place.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    sorted[low] + (sorted[high] - sorted[low]) * (place - low as f64)
}
