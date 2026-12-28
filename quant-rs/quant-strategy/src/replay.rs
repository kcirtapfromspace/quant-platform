//! One replay for every strategy, so that their results can be compared.
//!
//! A strategy decides with the prices of one close and trades at the next one, a day later. Every
//! trade costs [`COST`] of its value. Cash earns nothing, and nothing is borrowed or sold short.

use std::collections::BTreeSet;

use anyhow::ensure;
use chrono::NaiveDate;
use quant_backtest::{
    max_drawdown_metric, replay_allocation, sharpe_ratio, PortfolioBacktestConfig,
    TRADING_DAYS_PER_YEAR,
};
use quant_data::OhlcvRecord;
use serde::Serialize;

use crate::{Strategy, View};

/// Every strategy starts with cash at the first close from here on. Moving this day moves the days
/// on which the strategies trade, and with them every result.
pub const START: NaiveDate = NaiveDate::from_ymd_opt(2021, 1, 4).expect("a valid day");
/// Fee and spread of a trade, as a fraction of its value. The trading program reckons the same.
pub const COST: f64 = 0.001;

/// Days that a rule can look back on at the start.
const WARMUP: usize = 252;
/// Changes that move less than this share of the account are not worth a trade.
const SMALLEST: f64 = 0.01;
/// A stock without prices for longer than this is not traded any more.
const STALE_DAYS: i64 = 7;
/// Fewer daily returns say nothing about the swings of a year.
const FEWEST_RETURNS: usize = 30;

/// Prices of the stocks on the same days.
pub struct Panel {
    days: Vec<NaiveDate>,
    symbols: Vec<String>,
    /// Adjusted closes, a list for each stock.
    closes: Vec<Vec<f64>>,
    /// Stocks whose prices start too late, or stopped.
    pub left_out: Vec<String>,
    /// Position of the first day on which the strategies trade.
    start: usize,
}

impl Panel {
    /// Takes bars by stock and then by day, as the price store returns them.
    pub fn new(bars: &[OhlcvRecord]) -> anyhow::Result<Self> {
        let all: BTreeSet<NaiveDate> = bars.iter().map(|bar| bar.date).collect();
        let before = all.range(..START).count();
        ensure!(
            before > WARMUP && before < all.len(),
            "the prices have to start a year before {START}"
        );
        let start = WARMUP + 1;
        let days: Vec<NaiveDate> = all.into_iter().skip(before - start).collect();
        let last = days[days.len() - 1];
        let mut panel = Self {
            days,
            symbols: Vec::new(),
            closes: Vec::new(),
            left_out: Vec::new(),
            start,
        };
        for bars in bars.chunk_by(|a, b| a.symbol == b.symbol) {
            let symbol = bars[0].symbol.clone();
            let gone = (last - bars[bars.len() - 1].date).num_days() > STALE_DAYS;
            if bars[0].date > panel.days[0] || gone {
                panel.left_out.push(symbol);
                continue;
            }
            let mut next = 0;
            let mut close = f64::NAN;
            // On a day without a price the stock keeps the last one.
            let closes: Vec<f64> = (panel.days.iter())
                .map(|day| {
                    while next < bars.len() && bars[next].date <= *day {
                        close = bars[next].adj_close;
                        next += 1;
                    }
                    close
                })
                .collect();
            ensure!(
                closes.iter().all(|close| close.is_finite() && *close > 0.0),
                "{symbol} has an impossible price"
            );
            panel.symbols.push(symbol);
            panel.closes.push(closes);
        }
        Ok(panel)
    }

    /// The days that a [`Book`] has a value for.
    pub fn days(&self) -> &[NaiveDate] {
        &self.days[self.start..]
    }
}

/// A play-money account that has followed one strategy from [`START`].
#[derive(Debug, Serialize)]
pub struct Book {
    /// What one dollar became, at the close of each of the panel's days.
    pub values: Vec<f64>,
    pub all: Period,
    /// The last 252 trading days.
    pub year: Option<Period>,
    /// From the day on which the strategy was written. Missing until there is a day after it.
    pub since: Option<Period>,
    /// Value of all trades in a year, as a multiple of the account.
    pub traded_per_year: f64,
    /// What all trades cost together, as a fraction of the account.
    pub costs: f64,
    /// Share of the account that was in stocks, on average.
    pub invested: f64,
    /// Now, largest first.
    pub holdings: Vec<Holding>,
    /// Trading days until it decides again. 1 is the next one.
    pub next_in: usize,
    /// What it is going to trade at the next close. Missing unless `next_in` is 1.
    pub changes: Option<Vec<Change>>,
}

/// Ratios are fractions: 0.08 is 8%.
#[derive(Debug, PartialEq, Serialize)]
pub struct Period {
    pub gain: f64,
    /// Missing for less than a year.
    pub yearly: Option<f64>,
    pub worst_fall: f64,
    /// Of a year. Missing for a short period, like the Sharpe ratio.
    pub volatility: Option<f64>,
    pub sharpe: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Holding {
    pub symbol: String,
    pub share: f64,
}

#[derive(Debug, Serialize)]
pub struct Change {
    pub symbol: String,
    pub from: f64,
    pub to: f64,
}

/// Follows a strategy through all days of the panel.
pub fn replay(strategy: &Strategy, panel: &Panel) -> anyhow::Result<Book> {
    let chosen: Vec<usize> = (0..panel.symbols.len())
        .filter(|&i| {
            let symbol = panel.symbols[i].as_str();
            strategy
                .stocks
                .is_none_or(|stocks| stocks.contains(&symbol))
        })
        .collect();
    let wanted = strategy.stocks.map_or(1, <[_]>::len);
    ensure!(chosen.len() >= wanted, "a stock of the strategy is missing");
    let symbols: Vec<String> = chosen.iter().map(|&i| panel.symbols[i].clone()).collect();
    let closes: Vec<&[f64]> = chosen.iter().map(|&i| panel.closes[i].as_slice()).collect();
    let (n, days, start) = (symbols.len(), panel.days.len(), panel.start);

    // Row d leads from the close of day d to that of the next day. The last row leads nowhere: it
    // is there for the trades at the last close.
    let mut returns: Vec<f64> = (1..days)
        .flat_map(|day| closes.iter().map(move |c| c[day] / c[day - 1] - 1.0))
        .collect();
    returns.extend(vec![0.0; n]);

    // The trades at the close of a day follow a decision made with the closes before that day.
    let decide = |day: usize, held: &[f64]| -> anyhow::Result<Vec<f64>> {
        let known: Vec<&[f64]> = closes.iter().map(|closes| &closes[..day]).collect();
        let target = (strategy.decide)(&View {
            symbols: &symbols,
            closes: &known,
            returns: &returns[..(day - 1) * n],
        })?;
        ensure!(target.len() == n, "a share for every stock is needed");
        let moved: f64 = target
            .iter()
            .zip(held)
            .map(|(to, from)| (to - from).abs())
            .sum();
        Ok(if moved < SMALLEST {
            held.to_vec()
        } else {
            target
        })
    };

    let config = PortfolioBacktestConfig {
        initial_capital: 1.0,
        commission_pct: COST,
        rebalance_every: strategy.every,
    };
    let result = replay_allocation(&symbols, &returns, start..days, &config, &|input| {
        decide(input.bar, input.weights).map_err(|problem| format!("{problem:#}"))
    })
    .map_err(anyhow::Error::msg)?;

    let mut values = vec![1.0];
    values.extend(&result.equity_curve[..days - start - 1]);
    let held: Vec<f64> = (result.asset_attribution.iter())
        .map(|asset| asset.weight_series[days - start - 1])
        .collect();
    let next_in = strategy.every - (days - start - 1) % strategy.every;
    let changes = if next_in == 1 {
        let target = decide(days, &held)?;
        let mut changes: Vec<Change> = (symbols.iter().zip(held.iter().zip(&target)))
            .filter(|(_, (from, to))| (*to - *from).abs() > 1e-9)
            .map(|(symbol, (from, to))| Change {
                symbol: symbol.clone(),
                from: *from,
                to: *to,
            })
            .collect();
        changes.sort_by(|a, b| (b.to - b.from).abs().total_cmp(&(a.to - a.from).abs()));
        Some(changes)
    } else {
        None
    };
    let mut holdings: Vec<Holding> = (symbols.iter().zip(&held))
        .filter(|(_, share)| **share > 0.0)
        .map(|(symbol, share)| Holding {
            symbol: symbol.clone(),
            share: *share,
        })
        .collect();
    holdings.sort_by(|a, b| b.share.total_cmp(&a.share));

    let years = (days - start) as f64 / TRADING_DAYS_PER_YEAR;
    let invested: f64 = (result.asset_attribution.iter())
        .map(|asset| asset.weight_series.iter().sum::<f64>())
        .sum();
    let written = panel.days().partition_point(|day| *day <= strategy.since);
    let year = TRADING_DAYS_PER_YEAR as usize;
    Ok(Book {
        all: period(&values, TRADING_DAYS_PER_YEAR),
        year: (values.len() > year)
            .then(|| period(&values[values.len() - 1 - year..], TRADING_DAYS_PER_YEAR)),
        since: (written > 0 && written < values.len())
            .then(|| period(&values[written - 1..], TRADING_DAYS_PER_YEAR)),
        // The replay counts half of what is bought and sold.
        traded_per_year: 2.0 * result.turnover.iter().sum::<f64>() / years,
        costs: result.commission.iter().sum(),
        invested: invested / (days - start) as f64,
        values,
        holdings,
        next_in,
        changes,
    })
}

/// The first value is that of the close before the period. `days` is how many closes a year has.
pub(crate) fn period(values: &[f64], days: f64) -> Period {
    let returns: Vec<f64> = values
        .windows(2)
        .map(|pair| pair[1] / pair[0] - 1.0)
        .collect();
    let (first, last) = (values[0], values[values.len() - 1]);
    let enough = returns.len() >= FEWEST_RETURNS;
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    let squares: f64 = returns.iter().map(|r| (r - mean).powi(2)).sum();
    Period {
        gain: last / first - 1.0,
        yearly: (returns.len() as f64 >= days)
            .then(|| (last / first).powf(days / returns.len() as f64) - 1.0),
        worst_fall: max_drawdown_metric(values),
        volatility: enough.then(|| (squares / (returns.len() - 1) as f64 * days).sqrt()),
        sharpe: enough.then(|| sharpe_ratio(&returns) * (days / TRADING_DAYS_PER_YEAR).sqrt()),
    }
}

#[cfg(test)]
mod tests;
