//! Rules for crypto, and what they would have done.
//!
//! A rule looks at one coin at a time and says how much of its budget should be in it: 1 is all of
//! it, 0 is cash, and below 0 is a bet on a falling price. [`targets`] then turns that into a share
//! of the account, smaller when the coin swings more.
//!
//! The rules are published ones with their published settings. They were written down together with
//! what they had to pass before any result was seen, and none was changed afterwards. As with the
//! strategies for stocks, only the days after [`CoinRule::since`] are a test.

use anyhow::ensure;
use chrono::{Datelike, NaiveDate};
use serde::Serialize;

use crate::replay::{period, Period};

/// The coins of the strategies. Each gets the same part of the budget.
pub const COINS: [&str; 2] = ["BTC", "ETH"];
/// The first day on which both coins have a price.
pub const FIRST_DAY: NaiveDate = NaiveDate::from_ymd_opt(2016, 5, 18).expect("a valid day");

/// When all of these rules were written.
const RULES_SINCE: NaiveDate = NaiveDate::from_ymd_opt(2026, 12, 27).expect("a valid day");

/// Fee, spread and effect on the market of a trade, as a fraction of its value.
pub const COIN_COST: f64 = 0.001;
/// What a position on a rising price costs in a year: about what GMX took in 2026. Bets on falling
/// prices earned a little in that year. The replay leaves that out.
pub const LONG_COST: f64 = 0.07;
/// The part of new gains that is moved out of reach of the strategy once a month.
pub const SAVED: f64 = 0.25;

/// Days that a rule can look back on before the replay starts.
const WARMUP: usize = 371;
/// The swings that each coin is sized to, as a yearly volatility.
const SWINGS: f64 = 0.25;
const SWING_DAYS: usize = 90;
/// A calm coin gets at most this many times its part of the budget.
const MOST: f64 = 2.0;
/// A position is changed when it is off by more than this share of what it should be.
const BAND: f64 = 0.2;
const YEAR: f64 = 365.0;

const CHANNELS: [usize; 9] = [5, 10, 20, 30, 60, 90, 150, 250, 360];
const WEEKS: [usize; 3] = [7, 14, 28];
const MONTHS: [usize; 4] = [30, 90, 180, 365];

pub struct CoinRule {
    /// Part of its address and of the name of its file.
    pub key: &'static str,
    pub name: &'static str,
    /// What it does, for a person.
    pub rule: &'static str,
    pub since: NaiveDate,
    /// For each close, what the rule says with the closes up to it.
    says: fn(&[f64]) -> Vec<f64>,
}

pub fn coin_rules() -> Vec<CoinRule> {
    let since = RULES_SINCE;
    vec![
        CoinRule {
            key: "breakout",
            name: "Breakout",
            rule: "Buys a coin when it closes at a new high, and sells when it falls to the middle \
                   of its range. Nine versions of this, from 5 to 360 days, each have a ninth of the \
                   money.",
            since,
            says: breakout,
        },
        CoinRule {
            key: "momentum",
            name: "Weekly momentum",
            rule: "Holds a coin while it is higher than 1, 2 and 4 weeks ago. Each of the three \
                   counts for a third.",
            since,
            says: |closes| higher_than(closes, &WEEKS),
        },
        CoinRule {
            key: "slow",
            name: "Slow trend",
            rule: "Holds a coin while it is higher than 1, 3, 6 and 12 months ago. Each of the four \
                   counts for a quarter.",
            since,
            says: |closes| higher_than(closes, &MONTHS),
        },
        CoinRule {
            key: "slow-short",
            name: "Slow trend, both ways",
            rule: "Like the slow trend, but it also bets on falling prices when a coin is lower than \
                   1, 3, 6 and 12 months ago.",
            since,
            says: |closes| {
                let up = higher_than(closes, &MONTHS);
                up.into_iter().map(|share| 2.0 * share - 1.0).collect()
            },
        },
    ]
}

fn higher_than(closes: &[f64], days_ago: &[usize]) -> Vec<f64> {
    (0..closes.len())
        .map(|day| {
            let higher = |ago: &&usize| day >= **ago && closes[day] > closes[day - **ago];
            days_ago.iter().filter(higher).count() as f64 / days_ago.len() as f64
        })
        .collect()
}

fn breakout(closes: &[f64]) -> Vec<f64> {
    let mut votes = vec![0.0; closes.len()];
    for length in CHANNELS {
        // Where it sells, while it holds the coin. This never moves down.
        let mut stop: Option<f64> = None;
        for (window, vote) in (closes.windows(length)).zip(votes.iter_mut().skip(length - 1)) {
            let high = window.iter().copied().fold(f64::MIN, f64::max);
            let low = window.iter().copied().fold(f64::MAX, f64::min);
            let (close, middle) = (window[length - 1], (high + low) / 2.0);
            stop = match stop {
                Some(stop) if close < stop.max(middle) => None,
                Some(stop) => Some(stop.max(middle)),
                None => (close >= high).then_some(middle),
            };
            if stop.is_some() {
                *vote += 1.0;
            }
        }
    }
    votes
        .iter()
        .map(|vote| vote / CHANNELS.len() as f64)
        .collect()
}

/// How much of the budget each coin gets for a full yes, by how much it swings.
fn sizes(closes: &[f64]) -> Vec<f64> {
    (0..closes.len())
        .map(|day| {
            if day < SWING_DAYS {
                return 0.0;
            }
            let returns: Vec<f64> = (closes[day - SWING_DAYS..=day].windows(2))
                .map(|pair| pair[1] / pair[0] - 1.0)
                .collect();
            let mean = returns.iter().sum::<f64>() / returns.len() as f64;
            let squares: f64 = returns.iter().map(|r| (r - mean).powi(2)).sum();
            let swings = (squares / (returns.len() - 1) as f64 * YEAR).sqrt();
            // A price that never moves is a broken feed, not a safe coin.
            if swings > 0.0 {
                (SWINGS / swings).min(MOST)
            } else {
                0.0
            }
        })
        .collect()
}

/// The share of the account for each coin, at each close. Negative for a bet on a falling price.
///
/// `closes` has a list for each of [`COINS`], for the same days.
pub fn targets(rule: &CoinRule, closes: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let part = 1.0 / closes.len() as f64;
    (closes.iter())
        .map(|closes| {
            let says = (rule.says)(closes);
            (says.iter().zip(sizes(closes)))
                .map(|(says, size)| says * size * part)
                .collect()
        })
        .collect()
}

/// Whether a coin is far enough from its target to pay for a trade. Both are shares of the account.
pub fn worth_a_trade(target: f64, held: f64) -> bool {
    let off = (target - held).abs();
    off > BAND * target.abs() && off > 1e-9
}

// ── The real wallet ───────────────────────────────────────────────────────────

/// How large the wallet's positions are, next to those of the rules. More than this did not earn
/// more in the years since 2021, and fell further.
const WALLET_SIZE: f64 = 2.0;
/// The wallet buys plain coins: a fee of 0.05%, the distance to the market's price, and the network
/// fee of a small trade. Holding coins costs nothing.
pub const WALLET_COST: f64 = 0.0015;

/// The share of the wallet for each coin, at each close: the mean of the rules that never bet on a
/// falling price, at twice their size. Never more than all of the money, so never with a loan.
pub fn wallet_targets(closes: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rules: Vec<_> = (coin_rules().iter())
        .filter(|rule| rule.key != "slow-short")
        .map(|rule| targets(rule, closes))
        .collect();
    let mut mix: Vec<Vec<f64>> = (0..closes.len())
        .map(|coin| {
            let mean =
                |day| rules.iter().map(|rule| rule[coin][day]).sum::<f64>() / rules.len() as f64;
            (0..closes[coin].len())
                .map(|day| WALLET_SIZE * mean(day))
                .collect()
        })
        .collect();
    for day in 0..closes.first().map_or(0, Vec::len) {
        let all: f64 = mix.iter().map(|coin| coin[day]).sum();
        for coin in &mut mix {
            coin[day] /= all.max(1.0);
        }
    }
    mix
}

/// Follows the wallet's mix through all days.
pub fn replay_wallet(history: &Closes) -> anyhow::Result<CoinBook> {
    let targets = wallet_targets(&history.closes);
    let costs = Costs {
        trade: WALLET_COST,
        long: 0.0,
    };
    follow(RULES_SINCE, history, costs, 0.0, |day, held| {
        towards(&targets, day, held)
    })
}

/// What a rule would have done with one dollar.
#[derive(Debug, Serialize)]
pub struct CoinBook {
    /// At the close of each day, with what was saved.
    pub values: Vec<f64>,
    pub all: Period,
    pub year: Option<Period>,
    /// Missing until there is a day after the one on which the rule was written.
    pub since: Option<Period>,
    /// Value of all trades in a year, as a multiple of the account.
    pub traded_per_year: f64,
    pub trades_per_year: f64,
    /// Share of the account that was in coins, on average, up or down.
    pub invested: f64,
    /// Share of the account that is saved now.
    pub saved: f64,
}

/// Daily closes of all coins.
pub struct Closes {
    /// Every day from [`FIRST_DAY`] on.
    pub days: Vec<NaiveDate>,
    /// A list for each of [`COINS`].
    pub closes: Vec<Vec<f64>>,
}

impl Closes {
    /// The days that a [`CoinBook`] has a value for.
    pub fn replayed(&self) -> &[NaiveDate] {
        &self.days[WARMUP.min(self.days.len())..]
    }
}

/// Follows a rule through all days. It trades at the close that it decides with.
pub fn replay_coins(rule: &CoinRule, history: &Closes) -> anyhow::Result<CoinBook> {
    let targets = targets(rule, &history.closes);
    let costs = Costs {
        trade: COIN_COST,
        long: LONG_COST,
    };
    follow(rule.since, history, costs, SAVED, |day, held| {
        towards(&targets, day, held)
    })
}

/// The targets of a day, except where the way there is too short to pay for a trade.
fn towards(targets: &[Vec<f64>], day: usize, held: &[f64]) -> Vec<f64> {
    let wanted = targets.iter().map(|targets| targets[day]);
    (wanted.zip(held))
        .map(|(target, held)| {
            if worth_a_trade(target, *held) {
                target
            } else {
                *held
            }
        })
        .collect()
}

/// Half of the money in each coin, evened out on the first of each month, without leverage and with
/// nothing saved. What the rules are compared with.
pub fn hold_coins(since: NaiveDate, history: &Closes) -> anyhow::Result<CoinBook> {
    let part = 1.0 / history.closes.len() as f64;
    let costs = Costs {
        trade: COIN_COST,
        long: 0.0,
    };
    follow(since, history, costs, 0.0, |day, held| {
        if day == WARMUP || history.days[day].day() == 1 {
            vec![part; held.len()]
        } else {
            held.to_vec()
        }
    })
}

struct Costs {
    /// Of a trade, as a fraction of its value.
    trade: f64,
    /// Of a position on a rising price in a year.
    long: f64,
}

fn follow(
    since: NaiveDate,
    history: &Closes,
    costs: Costs,
    save: f64,
    decide: impl Fn(usize, &[f64]) -> Vec<f64>,
) -> anyhow::Result<CoinBook> {
    let Closes { days, closes } = history;
    ensure!(
        days.len() > WARMUP + 1,
        "there are too few prices of the coins"
    );
    let mut held = vec![0.0; closes.len()];
    // What the strategy works with, what is out of its reach, and the value up to which it has saved.
    let (mut works, mut saved, mut mark) = (1.0f64, 0.0f64, 1.0f64);
    let (mut traded, mut trades, mut invested) = (0.0, 0.0, 0.0);
    let mut values = Vec::with_capacity(days.len() - WARMUP);
    for day in WARMUP..days.len() {
        let rises: Vec<f64> = (closes.iter())
            .map(|closes| closes[day] / closes[day - 1] - 1.0)
            .collect();
        let gain: f64 = (held.iter().zip(&rises))
            .map(|(share, rise)| share * rise - share.max(0.0) * costs.long / YEAR)
            .sum();
        works *= 1.0 + gain;
        ensure!(works > 0.0, "the strategy lost everything");
        for (share, rise) in held.iter_mut().zip(&rises) {
            *share *= (1.0 + rise) / (1.0 + gain);
        }
        if days[day].day() == 1 && works > mark {
            let moved = (works - mark) * save;
            for share in &mut held {
                *share *= works / (works - moved);
            }
            works -= moved;
            saved += moved;
            mark = works;
        }
        let next = decide(day, &held);
        let moved: f64 = next
            .iter()
            .zip(&held)
            .map(|(to, from)| (to - from).abs())
            .sum();
        trades += (next.iter().zip(&held))
            .filter(|(to, from)| to != from)
            .count() as f64;
        traded += moved;
        works *= 1.0 - moved * costs.trade;
        invested += next.iter().map(|share| share.abs()).sum::<f64>();
        held = next;
        values.push(works + saved);
    }
    let count = values.len() as f64;
    let days = history.replayed();
    let written = days.partition_point(|day| *day <= since);
    let year = YEAR as usize;
    Ok(CoinBook {
        all: period(&values, YEAR),
        year: (values.len() > year).then(|| period(&values[values.len() - 1 - year..], YEAR)),
        since: (written > 0 && written < values.len())
            .then(|| period(&values[written - 1..], YEAR)),
        traded_per_year: traded / count * YEAR,
        trades_per_year: trades / count * YEAR,
        invested: invested / count,
        saved: saved / (works + saved),
        values,
    })
}

#[cfg(test)]
mod tests;
