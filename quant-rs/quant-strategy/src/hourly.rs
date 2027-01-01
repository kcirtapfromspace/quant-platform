//! Two rules for crypto that look at every hour, and what a trade of the second one brings.
//!
//! They were found and tested outside of this repository, with prices of 2020 to 2026, and are
//! written down here without a change: the tests compare them with the numbers of that research.
//! As with the other rules, only the time after [`HourlyRule::since`] is a test.

use chrono::NaiveDate;

/// The coins that both rules trade. Those of the daily rules are [`crate::coins::COINS`].
pub const HOURLY_COINS: [&str; 3] = ["BTC", "ETH", "SOL"];
/// How much of the past the rules need. What is older than this no longer changes a decision.
pub const HOURS_NEEDED: usize = 125 * DAY;

const DAY: usize = 24;
const YEAR: f64 = 365.0 * DAY as f64;
/// A rule says nothing about swings before it has seen this many hours.
const SWINGS_FROM: usize = 20 * DAY;

pub struct HourlyRule {
    /// Part of its address and of the name of its file.
    pub key: &'static str,
    pub name: &'static str,
    /// What it does, for a person.
    pub rule: &'static str,
    /// What the research found, for a person.
    pub tested: &'static str,
    pub since: NaiveDate,
}

const SINCE: NaiveDate = NaiveDate::from_ymd_opt(2026, 12, 27).expect("a valid day");

pub const WAVE: HourlyRule = HourlyRule {
    key: "wave",
    name: "Wave",
    rule: "Rides rising and falling prices of BTC, ETH and SOL. Every hour it asks how far each \
           coin has moved in 2, 4, 7, 14, 30 and 60 days, next to its usual swings. The clearer \
           the direction, the more it holds, and less of a coin that swings a lot. Bets on falling \
           prices are half as large.",
    tested:
        "In past prices it grew by 19% a year from 2024 to 2026, with a largest fall of 18%. It \
             also worked for 18 of 20 other coins that it was not made with.",
    since: SINCE,
};

pub const BREAKOUTS: HourlyRule = HourlyRule {
    key: "moments",
    name: "Your moments",
    rule:
        "Waits until BTC, ETH or SOL leaves the range of the last 7 days, in the direction of its \
           trend, while more than three times as much as usual is traded. Then it asks you. If you \
           take the moment, it opens one position that loses 1% of this account at its stop. The \
           stop is one normal day’s move away and follows the price. It never adds to a position.",
    tested: "This is not proven. In past prices of these three coins a trade gained 0.3 times its \
             risk on average, but fewer than one in four won, and on 20 other coins the same rule \
             gained nothing.",
    since: SINCE,
};

/// The rule of the real wallet, with play money at GMX. The two differ only in bets on falling
/// prices, so what they bring apart from each other is what those bets bring.
pub const WALLET_LONGS: HourlyRule = HourlyRule {
    key: "wallet-longs",
    name: "Wallet rule without shorts",
    rule: "What your wallet does, with play money at GMX. Every hour it asks the wave about BTC and \
           ETH, holds what rises, and is in cash otherwise. It trades only what is off by more than \
           a fifth of the account.",
    tested: "In past prices it grew by 19% a year from 2024 to 2026, with a largest fall of 17%.",
    since: WALLET_SINCE,
};

pub const WALLET_BOTH: HourlyRule = HourlyRule {
    key: "wallet-both",
    name: "Wallet rule with shorts",
    rule:
        "The same as the wallet rule for rising prices, and it also bets on falling ones, half as \
           large. Next to the other one it shows what those bets bring.",
    tested: "In past prices it grew by 24% a year from 2024 to 2026, with a largest fall of 13%. \
             From 2020 to 2023 the bets on falling prices lost a little. This is not proven.",
    since: WALLET_SINCE,
};

/// The same rule with borrowed money, to see whether that brings what past prices say.
pub const WALLET_MORE: HourlyRule = HourlyRule {
    key: "wallet-more",
    name: "Wallet rule, one and a half times as large",
    rule:
        "The same as the wallet rule with shorts, but every position is one and a half times as \
           large, up to one and a half times the account. What is more than the account is borrowed.",
    tested: "In past prices it grew by 32% to 37% a year from 2024 to 2026, with a largest fall of \
             19%. Twice as large failed: a fall of half the account within a year was too likely. \
             This is not proven.",
    since: WALLET_SINCE,
};
/// How many times as large its positions are. Chosen with prices of 2020 to 2023.
pub const MORE: f64 = 1.5;

const WALLET_SINCE: NaiveDate = NaiveDate::from_ymd_opt(2027, 1, 1).expect("a valid day");

/// One hour of prices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hour {
    pub high: f64,
    pub low: f64,
    pub close: f64,
    /// Dollars that were traded.
    pub volume: f64,
}

// ── Swings ────────────────────────────────────────────────────────────────────

/// A mean in which a value counts half as much after `half` hours. It starts with the first value,
/// and says nothing before it has seen [`SWINGS_FROM`] of them.
struct Fading {
    keep: f64,
    sum: f64,
    weight: f64,
    seen: usize,
}

impl Fading {
    fn new(half: usize) -> Self {
        Self {
            keep: 0.5f64.powf(1.0 / half as f64),
            sum: 0.0,
            weight: 0.0,
            seen: 0,
        }
    }

    fn add(&mut self, value: f64) -> Option<f64> {
        self.sum = self.sum * self.keep + value;
        self.weight = self.weight * self.keep + 1.0;
        self.seen += 1;
        (self.seen >= SWINGS_FROM).then(|| self.sum / self.weight)
    }
}

fn squares(logs: &[f64]) -> Vec<f64> {
    (logs.windows(2))
        .map(|pair| (pair[1] - pair[0]).powi(2))
        .collect()
}

/// The yearly swings at each hour, from what the price did on each of the days up to it.
fn yearly_swings(logs: &[f64], half_days: usize) -> Vec<Option<f64>> {
    let mut swings = vec![None; logs.len()];
    let mut fading = Fading::new(half_days * DAY);
    for (i, day) in squares(logs).windows(DAY).enumerate() {
        let mean = fading.add(day.iter().sum());
        swings[i + DAY] = mean.map(|mean| (mean * 365.0).sqrt());
    }
    swings
}

/// How far the price goes on a normal day, at each hour, as a fraction.
fn normal_days(logs: &[f64]) -> Vec<Option<f64>> {
    let mut fading = Fading::new(5 * DAY);
    let moves = squares(logs).into_iter().map(|square| {
        let mean = fading.add(square)?;
        Some((mean * DAY as f64).sqrt())
    });
    std::iter::once(None)
        .chain(moves)
        .take(logs.len())
        .collect()
}

/// How far the price goes on a normal day now, as a fraction. Missing without enough hours.
pub fn normal_day(hours: &[Hour]) -> Option<f64> {
    normal_days(&logs(hours.iter().map(|hour| hour.close)))
        .pop()
        .flatten()
}

fn logs(closes: impl Iterator<Item = f64>) -> Vec<f64> {
    closes.map(f64::ln).collect()
}

// ── The wave ──────────────────────────────────────────────────────────────────

/// Hours over which a move counts, each as much as the others.
const MOVES: [usize; 6] = [48, 96, 168, 336, 720, 1440];
/// The swings that a full yes is sized to, as a yearly volatility.
const SWINGS: f64 = 0.5;
/// A calm coin gets at most this many times its part of the account.
const MOST: f64 = 2.0;
/// The size of a bet on a falling price, next to one on a rising price.
const SHORT: f64 = 0.5;
/// A position is changed when it is off by more than this share of what it should be, and by more
/// than this share of the account.
const BAND: f64 = 0.2;
const LEAST: f64 = 0.03;

/// The share of the account for one of the coins, at each hour. Negative for a bet on a falling
/// price. It is 0 until there are 60 days to look at, and while a price does not move at all: that
/// is a broken feed and not a safe coin.
pub fn wave(closes: &[f64]) -> Vec<f64> {
    let logs = logs(closes.iter().copied());
    let (slow, fast) = (yearly_swings(&logs, 10), yearly_swings(&logs, 5));
    (0..logs.len())
        .map(|i| {
            let (Some(slow), Some(fast)) = (slow[i], fast[i]) else {
                return 0.0;
            };
            if i < MOVES[MOVES.len() - 1] || slow <= 0.0 || fast <= 0.0 {
                return 0.0;
            }
            let says = |hours: &usize| {
                let usual = slow * (*hours as f64 / YEAR).sqrt();
                ((logs[i] - logs[i - hours]) / usual).clamp(-1.0, 1.0)
            };
            let mean = MOVES.iter().map(says).sum::<f64>() / MOVES.len() as f64;
            let mean = if mean > 0.0 { mean } else { mean * SHORT };
            mean * (SWINGS / fast).min(MOST) / HOURLY_COINS.len() as f64
        })
        .collect()
}

/// Whether a coin is far enough from what the wave wants to pay for a trade. Both are shares of the
/// account.
pub fn wave_is_off(share: f64, held: f64) -> bool {
    (share - held).abs() > (BAND * share.abs()).max(LEAST)
}

// ── The real wallet ───────────────────────────────────────────────────────────

/// The wallet changes a coin only when it is off by more than this share of all it has. Every swap
/// costs a network fee and a part of the price: with [`LEAST`] instead, these ate the gains.
const WALLET_LEAST: f64 = 0.2;

/// The share of the wallet for each coin, by the wave of the last hour, and never more than all of
/// its money. Negative for a bet on a falling price, which it makes only with `shorts`.
///
/// `closes` has the hours of each coin that the wallet trades. They share the risk of the wave.
pub fn wallet_shares(closes: &[Vec<f64>], shorts: bool) -> Vec<f64> {
    let more = HOURLY_COINS.len() as f64 / closes.len() as f64;
    let least = if shorts { f64::NEG_INFINITY } else { 0.0 };
    let mut shares: Vec<f64> = (closes.iter())
        .map(|closes| {
            wave(closes)
                .last()
                .map_or(0.0, |share| share.max(least) * more)
        })
        .collect();
    let all = shares.iter().map(|share| share.abs()).sum::<f64>().max(1.0);
    for share in &mut shares {
        *share /= all;
    }
    shares
}

/// Whether a coin of the wallet is far enough from its share to pay for a trade. What it should not
/// have at all, or the other way round, it gives up in any case.
pub fn wallet_is_off(share: f64, held: f64) -> bool {
    wallet_is_far(share, held) || (held != 0.0 && share * held <= 0.0)
}

/// The same for a part of what it has of a coin. Of that it can also want nothing for a while.
pub fn wallet_is_far(share: f64, held: f64) -> bool {
    (share - held).abs() > (BAND * share.abs()).max(WALLET_LEAST)
}

// ── Breakouts ─────────────────────────────────────────────────────────────────

/// The hours whose range a price has to leave, and whose volume is the usual one.
const RANGE: usize = 7 * DAY;
const TRENDS: [usize; 3] = [7 * DAY, 14 * DAY, 30 * DAY];
/// How much more than usual has to be traded.
const BUSY: f64 = 3.0;

/// A price left its range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Breakout {
    pub long: bool,
    /// How far the price goes on a normal day, as a fraction.
    pub day: f64,
}

/// The breakouts of one coin, at each hour.
pub fn breakouts(hours: &[Hour]) -> Vec<Option<Breakout>> {
    let logs = logs(hours.iter().map(|hour| hour.close));
    let days = normal_days(&logs);
    (0..hours.len())
        .map(|i| {
            if i < TRENDS[TRENDS.len() - 1] {
                return None;
            }
            let (now, before) = (hours[i], &hours[i - RANGE..i]);
            let high = before.iter().map(|h| h.high).fold(f64::MIN, f64::max);
            let low = before.iter().map(|h| h.low).fold(f64::MAX, f64::min);
            let long = now.close > high;
            if !long && now.close >= low {
                return None;
            }
            let votes: i32 = (TRENDS.iter())
                .map(|ago| match logs[i] - logs[i - ago] {
                    change if change > 0.0 => 1,
                    change if change < 0.0 => -1,
                    _ => 0,
                })
                .sum();
            let with_trend = if long { votes > 0 } else { votes < 0 };
            let busy = now.volume > BUSY * middle(before);
            let day = days[i].filter(|day| *day > 0.0)?;
            (with_trend && busy).then_some(Breakout { long, day })
        })
        .collect()
}

/// The volume of the hour in the middle, when they are sorted by it.
fn middle(hours: &[Hour]) -> f64 {
    let mut volumes: Vec<f64> = hours.iter().map(|hour| hour.volume).collect();
    volumes.sort_by(f64::total_cmp);
    let half = volumes.len() / 2;
    if volumes.len() % 2 == 1 {
        volumes[half]
    } else {
        (volumes[half - 1] + volumes[half]) / 2.0
    }
}

/// How far behind the best price the stop follows, in normal days. At first it is one away.
const FOLLOWS: f64 = 4.0;

/// The stop of a trade. It follows the price and never goes back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    pub breakout: Breakout,
    pub entry: f64,
    pub price: f64,
    /// The best price since the entry.
    pub best: f64,
}

impl Stop {
    pub fn new(breakout: Breakout, entry: f64) -> Self {
        let mut stop = Self {
            breakout,
            entry,
            price: entry,
            best: entry,
        };
        stop.price -= stop.sign() * stop.risk();
        stop
    }

    fn sign(&self) -> f64 {
        if self.breakout.long {
            1.0
        } else {
            -1.0
        }
    }

    /// Dollars that one coin loses from the entry to the first stop.
    pub fn risk(&self) -> f64 {
        self.breakout.day * self.entry
    }

    pub fn is_hit(&self, price: f64) -> bool {
        (price - self.price) * self.sign() <= 0.0
    }

    pub fn follow(&mut self, price: f64) {
        let sign = self.sign();
        self.best = (self.best * sign).max(price * sign) * sign;
        let behind = self.best - sign * FOLLOWS * self.risk();
        self.price = (self.price * sign).max(behind * sign) * sign;
    }
}

/// Both ways of a trade, with the distance to the market's price.
const ROUND_TRIP: f64 = 0.0014;
/// A stop is filled this much worse than its price.
const STOP_COST: f64 = 0.001;
/// The stop stays at least this far behind the last price.
const APART: f64 = 1e-4;

/// The trade that the research makes of a breakout, whatever a person answers. So those that were
/// taken can be compared with those that were not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shadow {
    pub stop: Stop,
    /// The last close.
    pub last: f64,
    /// Dollars that holding one coin has cost so far.
    pub costs: f64,
}

impl Shadow {
    /// Starts at the close of the hour after the breakout.
    pub fn new(breakout: Breakout, close: f64) -> Self {
        Self {
            stop: Stop::new(breakout, close),
            last: close,
            costs: 0.0,
        }
    }

    /// What the next hour does to it: the result once the stop is hit, as a multiple of what it
    /// risked. `yearly` is what holding costs in a year, as a fraction.
    pub fn next(&mut self, hour: &Hour, yearly: f64) -> Option<f64> {
        let (sign, entry) = (self.stop.sign(), self.stop.entry);
        let [worst, best] = if sign > 0.0 {
            [hour.low, hour.high]
        } else {
            [hour.high, hour.low]
        };
        self.costs += yearly / YEAR * self.last;
        if self.stop.is_hit(worst) {
            // The price can be behind the stop already when the hour begins.
            let price = if self.stop.is_hit(self.last) {
                self.last
            } else {
                self.stop.price
            };
            let price = price * (1.0 - sign * STOP_COST);
            let gain = sign * (price - entry) - ROUND_TRIP * entry - self.costs;
            return Some(gain / self.stop.risk());
        }
        self.stop.follow(best);
        let nearest = hour.close * (1.0 - sign * APART);
        self.stop.price = (self.stop.price * sign).min(nearest * sign) * sign;
        self.last = hour.close;
        None
    }
}

#[cfg(test)]
mod tests;
