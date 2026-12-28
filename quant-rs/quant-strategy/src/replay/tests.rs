use chrono::Days;

use super::*;
use crate::catalogue;

/// One bar for each day of the year before [`START`] and of the `after` days from it.
fn stock(symbol: &str, after: usize, close: impl Fn(i64) -> f64) -> Vec<OhlcvRecord> {
    let first = START - Days::new(WARMUP as u64 + 1);
    (first.iter_days().take(WARMUP + 1 + after))
        .map(|date| {
            let close = close((date - START).num_days());
            OhlcvRecord {
                symbol: symbol.into(),
                date,
                open: close,
                high: close,
                low: close,
                // Splits and dividends are only taken out of the adjusted close.
                close: close * 2.0,
                volume: 1.0,
                adj_close: close,
            }
        })
        .collect()
}

fn strategy(
    every: usize,
    decide: impl Fn(&View<'_>) -> Vec<f64> + Send + Sync + 'static,
) -> Strategy {
    Strategy {
        key: "test",
        name: "Test",
        rule: "",
        since: START + Days::new(3),
        every,
        stocks: None,
        decide: Box::new(move |view| Ok(decide(view))),
    }
}

fn wave(stock: usize, day: i64) -> f64 {
    let (stock, day) = (stock as f64, day as f64);
    100.0 + 20.0 * (day / (9.0 + stock)).sin() + 5.0 * (day * (1.3 + stock / 7.0)).cos()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn buys_at_the_close_after_the_decision_and_pays_for_it() {
    // It doubles on the first day, and again on the one after it.
    let bars = stock("A", 4, |day| match day {
        ..=-1 => 50.0,
        0 => 100.0,
        _ => 200.0,
    });
    let panel = Panel::new(&bars).unwrap();
    let all_in = strategy(1, |view| vec![1.0; view.symbols.len()]);
    let book = replay(&all_in, &panel).unwrap();
    // The first doubling was over before the purchase.
    assert_eq!(panel.days()[0], START);
    let expected = [1.0, 2.0 - COST, 2.0 - COST, 2.0 - COST];
    assert!(book.values.iter().zip(expected).all(|(a, b)| near(*a, b)));
    assert!(near(book.costs, COST));
    assert_eq!(book.holdings.len(), 1);
    assert_eq!((book.next_in, book.changes.unwrap().len()), (1, 0));
}

#[test]
fn a_rule_gets_the_closes_before_the_day_of_the_trade_and_nothing_else() {
    let bars = stock("A", 5, |day| 1000.0 + day as f64);
    let panel = Panel::new(&bars).unwrap();
    let spy = strategy(2, |view| {
        let closes = view.closes[0];
        let last = closes[closes.len() - 1];
        assert_eq!(view.returns.len(), closes.len() - 1);
        assert!(near(
            *view.returns.last().unwrap(),
            last / (last - 1.0) - 1.0
        ));
        // Decisions fall on the days before the first, the third and the fifth.
        assert!([999.0, 1001.0, 1003.0].contains(&last), "{last}");
        vec![0.5]
    });
    let book = replay(&spy, &panel).unwrap();
    // The trades of the fifth and last day are made at its close.
    assert_eq!(book.next_in, 2);
    assert!(book.changes.is_none());
    // The rule wants a half again, but so small a change is not worth a trade.
    let share = book.holdings[0].share;
    assert!(share > 0.5 && share < 0.5 + SMALLEST);
}

#[test]
fn later_prices_change_no_earlier_result_of_any_strategy() {
    let names = [
        "AAPL", "AMZN", "GOOG", "JPM", "META", "MSFT", "NVDA", "XOM", "Z",
    ];
    let bars = |changed_from: i64| -> Vec<OhlcvRecord> {
        (names.iter().enumerate())
            .flat_map(|(i, name)| {
                stock(name, 90, move |day| {
                    let crash = if day < changed_from {
                        1.0
                    } else {
                        0.3 + i as f64 / 5.0
                    };
                    wave(i, day) * crash
                })
            })
            .collect()
    };
    let calm = Panel::new(&bars(i64::MAX)).unwrap();
    for day in [40, 41, 42, 43, 44, 63] {
        let other = Panel::new(&bars(day)).unwrap();
        for strategy in catalogue() {
            let (a, b) = (
                replay(&strategy, &calm).unwrap(),
                replay(&strategy, &other).unwrap(),
            );
            let day = day as usize;
            assert_eq!(a.values[..day], b.values[..day], "{}", strategy.key);
            assert_ne!(a.values[day..], b.values[day..], "{}", strategy.key);
        }
    }
}

#[test]
fn announced_changes_are_the_ones_that_follow() {
    let bars = |days| -> Vec<OhlcvRecord> {
        let names = [
            "AAPL", "AMZN", "GOOG", "JPM", "META", "MSFT", "NVDA", "XOM", "Z",
        ];
        (names.iter().enumerate())
            .flat_map(|(i, name)| stock(name, days, move |day| wave(i, day)))
            .collect()
    };
    for strategy in catalogue() {
        let trade = strategy.every * 5;
        let before = replay(&strategy, &Panel::new(&bars(trade)).unwrap()).unwrap();
        let after = replay(&strategy, &Panel::new(&bars(trade + 1)).unwrap()).unwrap();
        assert_eq!(before.next_in, 1, "{}", strategy.key);
        for change in before.changes.unwrap() {
            let held = after.holdings.iter().find(|h| h.symbol == change.symbol);
            assert!(
                near(held.map_or(0.0, |h| h.share), change.to),
                "{}",
                strategy.key
            );
        }
    }
}

#[test]
fn no_strategy_borrows_and_only_equal_shares_puts_much_into_one_stock() {
    let bars: Vec<_> = (0..30)
        .map(|i| match crate::PROGRAM_STOCKS.get(i) {
            Some(name) => (name.to_string(), i),
            None => (format!("Z{i}"), i),
        })
        .flat_map(|(name, i)| stock(&name, 60, move |day| wave(i, day)))
        .collect();
    let panel = Panel::new(&bars).unwrap();
    for strategy in catalogue() {
        let book = replay(&strategy, &panel).unwrap();
        let total: f64 = book.holdings.iter().map(|h| h.share).sum();
        assert!(total <= 1.0 + 1e-9, "{} {total}", strategy.key);
        // The limit holds at a trade. After that a share moves with the prices.
        assert!(
            book.holdings.iter().all(|h| h.share < 0.13),
            "{}",
            strategy.key
        );
        assert!(
            book.invested > 0.0 && book.traded_per_year > 0.0,
            "{}",
            strategy.key
        );
    }
}

#[test]
fn stocks_without_the_whole_history_are_left_out() {
    let mut bars = stock("A", 40, |_| 10.0);
    let mut late = stock("LATE", 40, |_| 10.0);
    bars.append(&mut late.split_off(1));
    let mut gone = stock("GONE", 40, |_| 10.0);
    gone.truncate(WARMUP + 20);
    bars.append(&mut gone);
    // One stock with a longer history does not push out the others.
    let mut long = stock("LONG", 40, |day| 1000.0 + day as f64);
    let mut first = long[0].clone();
    first.date = START - Days::new(900);
    // A missing day keeps the last price.
    let missing = WARMUP + 1 + 5;
    assert_eq!(long.remove(missing).date, START + Days::new(5));
    long.insert(0, first);
    bars.append(&mut long);
    let panel = Panel::new(&bars).unwrap();
    assert_eq!(panel.symbols, ["A", "LONG"]);
    assert_eq!(panel.left_out, ["LATE", "GONE"]);
    assert_eq!(
        panel.closes[1][panel.start + 4..][..3],
        [1004.0, 1004.0, 1006.0]
    );
}

#[test]
fn impossible_or_too_few_prices_are_errors() {
    assert!(Panel::new(&[]).is_err());
    let bars = stock("A", 10, |_| 10.0);
    assert!(Panel::new(&bars[1..]).is_err());
    assert!(Panel::new(&bars[..WARMUP + 1]).is_err());
    assert!(Panel::new(&stock("A", 10, |day| if day == 3 { 0.0 } else { 1.0 })).is_err());
    let panel = Panel::new(&bars).unwrap();
    let program = catalogue()
        .into_iter()
        .find(|s| s.key == "program")
        .unwrap();
    assert!(replay(&program, &panel).is_err());
    for wrong in [vec![], vec![1.1], vec![-0.1], vec![f64::NAN]] {
        assert!(replay(&strategy(1, move |_| wrong.clone()), &panel).is_err());
    }
}

#[test]
fn results_count_from_the_day_the_strategy_was_written() {
    let bars = |days| {
        stock(
            "A",
            days,
            |day| if day < 3 { 10.0 } else { 10.0 + day as f64 },
        )
    };
    let all_in = || strategy(1, |_| vec![1.0]);
    let since = |days| {
        replay(&all_in(), &Panel::new(&bars(days)).unwrap())
            .unwrap()
            .since
    };
    // Written on the fourth day, whose close is 13.
    assert_eq!(since(4), None);
    let first = since(5).unwrap();
    assert!(near(first.gain, 14.0 / 13.0 - 1.0));
    assert_eq!(
        (first.yearly, first.volatility, first.sharpe),
        (None, None, None)
    );
    assert!(since(3 + 1 + FEWEST_RETURNS).unwrap().sharpe.is_some());
    assert!(since(3 + FEWEST_RETURNS).unwrap().sharpe.is_none());
}

#[test]
fn a_period_starts_at_the_close_before_it() {
    let values = [2.0, 3.0, 1.5, 2.4];
    let short = period(&values, TRADING_DAYS_PER_YEAR);
    assert!(near(short.gain, 0.2) && near(short.worst_fall, 0.5));
    assert_eq!(short.yearly, None);
    let steady: Vec<f64> = (0..=504)
        .map(|day| 1.1_f64.powf(f64::from(day) / 252.0))
        .collect();
    let long = period(&steady, TRADING_DAYS_PER_YEAR);
    assert!((long.yearly.unwrap() - 0.1).abs() < 1e-9 && long.worst_fall == 0.0);
}

#[test]
fn the_catalogue_is_usable() {
    let strategies = catalogue();
    let mut keys: Vec<_> = strategies.iter().map(|s| s.key).collect();
    assert_eq!(keys[0], "equal");
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(keys.len(), strategies.len());
    for s in &strategies {
        let address = |c: char| c.is_ascii_lowercase() || c == '-';
        assert!(s.key.chars().all(address) && !s.rule.is_empty() && s.every > 0 && s.since > START);
        assert!(!s.rule.contains("  "), "{}", s.key);
    }
}
