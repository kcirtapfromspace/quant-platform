//! What past stretches of prices would do to a position of today.

use anyhow::{ensure, Context, Result};

use crate::{textbook::sorted_quantile, volatility::Squares, Bar, A_DAY, DAY};

/// Every level that the events use, as a move in price.
pub const LEVELS: [f64; 11] = [
    0.03,
    0.0444,
    0.05,
    0.06,
    0.08,
    0.0944,
    0.10,
    0.1944,
    0.24,
    1.0 / 3.0 - 0.0056,
    0.4944,
];
/// First the liquidation of a long at 2x, 3x, 5x, 10x and 20x, then of a short. Then for each pair
/// of a stop and a target: the long meets its stop first, its target first, and the same for a short.
pub const EVENTS: usize = 22;
/// Where the liquidations at 2x to 20x are in [`LEVELS`].
pub(crate) const LIQUIDATIONS: [usize; 5] = [10, 9, 7, 5, 1];
/// Stops of 3%, 5% and 8% with targets of twice as much, or three times for the last.
pub(crate) const PAIRS: [(usize, usize); 3] = [(0, 3), (2, 6), (4, 8)];

/// Before a stretch there are 30 days without a missing bar, because its volatility needs them.
const WHOLE_BEFORE: usize = 30 * DAY;
/// A stretch is stretched or pressed by no more than this.
const MOST: f64 = 3.0;
const LEAST: f64 = 0.33;
/// How many walks there are for the step-by-step method.
const WALKS: usize = 4_000;
const DECAY: f64 = 0.97;

/// The logarithms of the prices.
pub(crate) struct Path {
    pub close: Vec<f64>,
    high: Vec<f64>,
    low: Vec<f64>,
    /// How many bars are missing before each one.
    missing: Vec<usize>,
}

impl Path {
    pub fn new(bars: &[Option<Bar>]) -> Result<Self> {
        let mut path = Self {
            close: Vec::with_capacity(bars.len()),
            high: Vec::with_capacity(bars.len()),
            low: Vec::with_capacity(bars.len()),
            missing: vec![0],
        };
        let mut last = None;
        for (i, bar) in bars.iter().enumerate() {
            let known = bar.or(last.map(|close| Bar {
                high: close,
                low: close,
                close,
            }));
            let Bar { high, low, close } = known.context("the first bar is missing")?;
            ensure!(
                low > 0.0 && low <= high && close > 0.0 && high.is_finite() && close.is_finite(),
                "a price is impossible"
            );
            path.close.push(close.ln());
            path.high.push(high.max(close).ln());
            path.low.push(low.min(close).ln());
            path.missing
                .push(path.missing[i] + usize::from(bar.is_none()));
            last = Some(close);
        }
        Ok(path)
    }

    /// The stretches of `length` bars after these origins, but for those near a missing bar. Each
    /// has its place among the origins.
    pub fn stretches(&self, origins: &[usize], length: usize) -> Vec<Stretch> {
        (origins.iter().enumerate())
            .filter(|(_, at)| {
                let before = self.missing[at.saturating_sub(WHOLE_BEFORE)];
                self.missing[*at + length + 1] == before
            })
            .map(|(origin, at)| Stretch {
                origin,
                at: *at,
                length,
            })
            .collect()
    }

    // The research kept these differences in single precision, and so does this.
    fn highest(&self, at: usize, bar: usize) -> f64 {
        f64::from((self.high[at + 1 + bar] - self.close[at]) as f32)
    }

    fn lowest(&self, at: usize, bar: usize) -> f64 {
        f64::from((self.low[at + 1 + bar] - self.close[at]) as f32)
    }

    fn end(&self, at: usize, length: usize) -> f64 {
        f64::from((self.close[at + length] - self.close[at]) as f32)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Stretch {
    origin: usize,
    at: usize,
    length: usize,
}

/// When each level was reached for the first time, in bars. `usize::MAX` means never.
struct Reached {
    up: [usize; LEVELS.len()],
    down: [usize; LEVELS.len()],
    ups: usize,
    downs: usize,
}

struct Marks {
    up: [f64; LEVELS.len()],
    down: [f64; LEVELS.len()],
}

impl Marks {
    fn new() -> Self {
        Self {
            up: LEVELS.map(|level| (1.0 + level).ln()),
            down: LEVELS.map(|level| (1.0 - level).ln()),
        }
    }
}

impl Reached {
    fn new() -> Self {
        Self {
            up: [usize::MAX; LEVELS.len()],
            down: [usize::MAX; LEVELS.len()],
            ups: 0,
            downs: 0,
        }
    }

    fn see(&mut self, marks: &Marks, bar: usize, high: f64, low: f64) {
        while self.ups < LEVELS.len() && high >= marks.up[self.ups] {
            self.up[self.ups] = bar;
            self.ups += 1;
        }
        while self.downs < LEVELS.len() && low <= marks.down[self.downs] {
            self.down[self.downs] = bar;
            self.downs += 1;
        }
    }

    /// Adds one to every event that happened. If a stop and a target are in the same bar, the stop
    /// counts.
    fn count(&self, counts: &mut [u32; EVENTS]) {
        let mut add = |event: usize, happened: bool| counts[event] += u32::from(happened);
        for (event, level) in LIQUIDATIONS.into_iter().enumerate() {
            add(event, self.down[level] != usize::MAX);
            add(5 + event, self.up[level] != usize::MAX);
        }
        for (pair, (stop, target)) in PAIRS.into_iter().enumerate() {
            let sides = [
                (self.down[stop], self.up[target]),
                (self.up[stop], self.down[target]),
            ];
            for (side, (stop, target)) in sides.into_iter().enumerate() {
                let event = 10 + 4 * pair + 2 * side;
                add(event, stop != usize::MAX && stop <= target);
                add(event + 1, target < stop);
            }
        }
    }
}

fn shares(counts: [u32; EVENTS], of: usize) -> [f64; EVENTS] {
    counts.map(|count| f64::from(count) / of as f64)
}

/// How often each event happened in the past.
pub(crate) fn unscaled(path: &Path, past: &[Stretch]) -> [f64; EVENTS] {
    let same = past
        .iter()
        .map(|stretch| (*stretch, 1.0))
        .collect::<Vec<_>>();
    shares(counted(path, &same, 0.0), past.len())
}

fn counted(path: &Path, stretches: &[(Stretch, f64)], drift: f64) -> [u32; EVENTS] {
    let (marks, mut counts) = (Marks::new(), [0; EVENTS]);
    for (Stretch { at, length, .. }, scale) in stretches {
        let mut reached = Reached::new();
        for bar in 0..*length {
            let moved = drift * (bar + 1) as f64 / *length as f64;
            let high = scale * path.highest(*at, bar) + moved;
            let low = scale * path.lowest(*at, bar) + moved;
            reached.see(&marks, bar, high, low);
        }
        reached.count(&mut counts);
    }
    counts
}

pub(crate) struct Scaled {
    pub chances: [f64; EVENTS],
    /// Where the log price was at the end of each stretch.
    pub ends: Vec<f64>,
}

/// The past stretches, each brought from the volatility of its time to that of now. `swings` has
/// one volatility for each origin.
pub(crate) fn scaled(path: &Path, past: &[Stretch], swings: &[f64], now: f64) -> Scaled {
    let stretches: Vec<(Stretch, f64)> = (past.iter())
        .filter(|stretch| swings[stretch.origin].is_finite())
        .map(|stretch| (*stretch, (now / swings[stretch.origin]).clamp(LEAST, MOST)))
        .collect();
    let mut ends: Vec<f64> = (stretches.iter())
        .map(|(stretch, scale)| scale * path.end(stretch.at, stretch.length))
        .collect();
    // On average the price stays where it is: nobody knows where it goes.
    let mean = ends.iter().map(|end| end.exp()).sum::<f64>() / ends.len() as f64;
    let drift = -mean.ln();
    for end in &mut ends {
        *end += drift;
    }
    Scaled {
        chances: shares(counted(path, &stretches, drift), stretches.len()),
        ends,
    }
}

/// The loss that is exceeded on 5% and 1% of days and the mean loss beyond it, for a long and then
/// for a short.
pub(crate) fn losses(ends: &[f64]) -> ([f64; 4], [f64; 4]) {
    let (mut var, mut es) = ([0.0; 4], [0.0; 4]);
    for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
        let mut gains: Vec<f64> = ends.iter().map(|end| sign * end.exp_m1()).collect();
        gains.sort_unstable_by(f64::total_cmp);
        for (n, share) in [0.05, 0.01].into_iter().enumerate() {
            let limit = sorted_quantile(&gains, share);
            let beyond = gains.partition_point(|gain| *gain <= limit);
            var[2 * side + n] = -limit;
            es[2 * side + n] = -gains[..beyond].iter().sum::<f64>() / beyond as f64;
        }
    }
    (var, es)
}

/// The past days for the step-by-step method.
pub(crate) struct Days<'a> {
    path: &'a Path,
    all: Vec<PastDay>,
    mean: f64,
    variance: f64,
}

struct PastDay {
    at: usize,
    end: f64,
    /// The volatility that was expected, and the variance that came.
    swing: f64,
    came: f64,
}

impl<'a> Days<'a> {
    pub fn new(path: &'a Path, squares: &Squares, origins: &[usize], variances: &[f64]) -> Self {
        let over = origins.len() - A_DAY;
        let all: Vec<PastDay> = (origins[..over].iter().zip(variances))
            .filter(|(at, variance)| variance.is_finite() && *at + DAY < squares.len())
            .map(|(at, variance)| PastDay {
                at: *at,
                end: path.end(*at, DAY),
                swing: variance.sqrt(),
                came: squares.between(at + 1, at + DAY + 1),
            })
            .collect();
        let count = all.len() as f64;
        let each = || all.iter().map(|day| day.end / day.swing);
        let mean = each().sum::<f64>() / count;
        let variance = each().map(|value| value * value).sum::<f64>() / count - mean * mean;
        Self {
            path,
            all,
            mean,
            variance,
        }
    }

    /// Random past days one after the other. Each is brought to a volatility that follows from the
    /// days before it.
    pub fn walk(&self, swing: f64, length: usize) -> [f64; EVENTS] {
        let (marks, mut counts, mut random) = (Marks::new(), [0; EVENTS], Random::new());
        for _ in 0..WALKS {
            let (mut variance, mut price) = (swing * swing, 0.0);
            let mut reached = Reached::new();
            for number in 0..length {
                let day = &self.all[(random.next() * self.all.len() as f64) as usize];
                let swing = variance.sqrt();
                let scale = swing / day.swing;
                let drift = -swing * self.mean - 0.5 * variance * self.variance;
                for bar in 0..DAY {
                    let begin = price + drift * (bar + 1) as f64 / DAY as f64;
                    let high = begin + scale * self.path.highest(day.at, bar);
                    let low = begin + scale * self.path.lowest(day.at, bar);
                    reached.see(&marks, number * DAY + bar, high, low);
                }
                price += scale * day.end + drift;
                variance = DECAY * variance + (1.0 - DECAY) * scale * scale * day.came;
            }
            reached.count(&mut counts);
        }
        shares(counts, WALKS)
    }
}

/// The random numbers of the research (PCG64 with the seed 7), the same for every forecast.
pub(crate) struct Random(u128);

impl Random {
    const FACTOR: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;
    const STEP: u128 = 261_136_684_632_268_670_825_940_853_076_396_136_793;

    pub fn new() -> Self {
        Self(208_745_520_555_909_116_978_795_849_195_383_758_904)
    }

    /// Between 0 and 1.
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(Self::FACTOR).wrapping_add(Self::STEP);
        let mixed = ((self.0 >> 64) as u64) ^ (self.0 as u64);
        (mixed.rotate_right((self.0 >> 122) as u32) >> 11) as f64 / (1u64 << 53) as f64
    }
}
