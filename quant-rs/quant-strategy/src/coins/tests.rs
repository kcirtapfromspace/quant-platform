use super::*;

fn from(
    first: NaiveDate,
    coins: usize,
    count: usize,
    price: impl Fn(usize, usize) -> f64,
) -> Closes {
    Closes {
        days: first.iter_days().take(count).collect(),
        closes: (0..coins)
            .map(|coin| (0..count).map(|day| price(coin, day)).collect())
            .collect(),
    }
}

/// Goes up and down in waves, with a small swing every day.
fn wave(coin: usize, day: usize) -> f64 {
    let (coin, day) = (coin as f64, day as f64);
    100.0 + 40.0 * (day / (31.0 + coin)).sin() + 3.0 * (day * (1.3 + coin / 7.0)).cos()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

fn costs(long: f64) -> Costs {
    Costs {
        trade: COIN_COST,
        long,
    }
}

#[test]
fn the_wallet_never_looks_ahead_borrows_or_bets_on_a_fall() {
    let known = from(FIRST_DAY, 2, 700, wave);
    let other = from(FIRST_DAY, 2, 700, |coin, day| {
        wave(coin, day) * if day > 600 { 0.1 } else { 1.0 }
    });
    let (a, b) = (wallet_targets(&known.closes), wallet_targets(&other.closes));
    for coin in 0..2 {
        assert_eq!(a[coin][..=600], b[coin][..=600]);
        assert!(a[coin].iter().all(|share| *share >= 0.0));
    }
    assert!((0..700).all(|day| a[0][day] + a[1][day] <= 1.0 + 1e-12));

    // Calm coins that only rise: every rule wants more than there is.
    let calm = from(FIRST_DAY, 2, 700, |_, day| {
        100.0 * 1.001f64.powi(day as i32) * if day.is_multiple_of(2) { 1.0 } else { 1.0001 }
    });
    let shares = wallet_targets(&calm.closes);
    assert!(near(shares[0][699], 0.5) && near(shares[1][699], 0.5));
}

#[test]
fn the_wallet_is_twice_the_mean_of_the_rules_that_only_buy() {
    let history = from(FIRST_DAY, 2, 700, wave);
    let of = |key: &str| {
        let rules = coin_rules();
        let rule = rules.iter().find(|rule| rule.key == key).unwrap();
        targets(rule, &history.closes)
    };
    let (a, b, c) = (of("breakout"), of("momentum"), of("slow"));
    let wallet = wallet_targets(&history.closes);
    let sum = |day: usize| {
        (0..2)
            .map(|coin| 2.0 * (a[coin][day] + b[coin][day] + c[coin][day]) / 3.0)
            .collect::<Vec<_>>()
    };
    for (day, (btc, eth)) in wallet[0].iter().zip(&wallet[1]).enumerate() {
        let wanted = sum(day);
        let all = wanted.iter().sum::<f64>().max(1.0);
        assert!(near(*btc, wanted[0] / all) && near(*eth, wanted[1] / all));
    }
    assert!(replay_wallet(&history).unwrap().invested > 0.0);
}

#[test]
fn no_rule_looks_ahead() {
    let known = from(FIRST_DAY, 2, 700, wave);
    // The same prices up to day 600, and a crash after it.
    let other = from(FIRST_DAY, 2, 700, |coin, day| {
        wave(coin, day) * if day > 600 { 0.1 } else { 1.0 }
    });
    for rule in coin_rules() {
        let (a, b) = (targets(&rule, &known.closes), targets(&rule, &other.closes));
        for coin in 0..2 {
            assert_eq!(a[coin][..=600], b[coin][..=600], "{}", rule.key);
            assert_ne!(a[coin][601..], b[coin][601..], "{}", rule.key);
        }
    }
}

#[test]
fn a_rise_is_bought_and_a_fall_is_sold_or_sold_short() {
    let grows = |rate: f64| {
        move |_: usize, day: usize| {
            let swing = if day.is_multiple_of(2) { 1.0 } else { 1.03 };
            100.0 * f64::powf(rate, day as f64) * swing
        }
    };
    for rule in coin_rules() {
        let last = |history: Closes| *targets(&rule, &history.closes)[0].last().unwrap();
        // The last day closes high in the rise and low in the fall.
        let up = last(from(FIRST_DAY, 2, 500, grows(1.01)));
        let down = last(from(FIRST_DAY, 2, 501, grows(0.99)));
        assert!(up > 0.1, "{} {up}", rule.key);
        if rule.key == "slow-short" {
            assert!(near(
                down,
                -sizes(&from(FIRST_DAY, 1, 501, grows(0.99)).closes[0])[500] / 2.0
            ));
        } else {
            assert_eq!(down, 0.0, "{}", rule.key);
        }
    }
}

#[test]
fn a_breakout_sells_at_a_stop_that_never_falls() {
    // Up from 10 to 20, then down.
    let mut closes: Vec<f64> = (10..=20).map(f64::from).collect();
    closes.extend([19.0, 18.5, 18.0, 16.0, 17.0]);
    let holding: Vec<f64> = breakout(&closes)
        .iter()
        .map(|vote| (vote * 9.0).round())
        .collect();
    // The version with 5 days can begin on the fifth, the one with 10 days on the tenth.
    assert_eq!(holding[..11], [0., 0., 0., 0., 1., 1., 1., 1., 1., 2., 2.]);
    // With 5 days the stop is 18.5 at the close of 19, and 19 at the close of 18.5, which sells.
    // With 10 days it is 17 at the close of 18, and 17.5 at the close of 16. Then both wait for a
    // new high.
    assert_eq!(holding[11..], [2., 1., 1., 0., 0.]);
    // Too few days for any version.
    assert_eq!(breakout(&closes[..3]), [0.0; 3]);
}

#[test]
fn a_wild_coin_gets_less_and_a_calm_one_at_most_twice_its_part() {
    let swinging = |swing: f64| {
        from(FIRST_DAY, 1, 200, move |_, day| {
            100.0
                * if day.is_multiple_of(2) {
                    1.0
                } else {
                    1.0 + swing
                }
        })
    };
    let size = |swing: f64| sizes(&swinging(swing).closes[0])[199];
    assert!(near(size(0.001), 2.0));
    let (wild, wilder) = (size(0.04), size(0.08));
    assert!((1.9..2.1).contains(&(wild / wilder)), "{wild} {wilder}");
    // Up and down by about 4% a day is 4% x the root of 365 in a year.
    assert!(
        (wild - 0.25 / (0.04 * 365f64.sqrt())).abs() < 0.01,
        "{wild}"
    );
    assert_eq!(sizes(&swinging(0.0).closes[0])[199], 0.0);
}

#[test]
fn small_changes_are_left_alone() {
    for (target, held, worth) in [
        (0.50, 0.41, false),
        (0.50, 0.39, true),
        (0.50, 0.61, true),
        (-0.50, -0.41, false),
        (-0.50, 0.50, true),
        (0.0, 0.01, true),
        (0.0, 0.0, false),
        (0.01, 0.0, true),
    ] {
        assert_eq!(worth_a_trade(target, held), worth, "{target} {held}");
    }
}

#[test]
fn a_replay_pays_for_trades_and_for_holding() {
    let first = FIRST_DAY;
    let flat = from(first, 2, WARMUP + 40, |_, _| 100.0);
    let always = |share: f64| {
        move |_: usize, held: &[f64]| {
            if held[0] == 0.0 {
                vec![share, 0.0]
            } else {
                held.to_vec()
            }
        }
    };
    let long = follow(first, &flat, costs(0.365), 0.0, always(0.5)).unwrap();
    // Half of the account traded once, and then 0.1% of that half for each of 39 days.
    let bought = 1.0 - 0.5 * COIN_COST;
    assert!(near(long.values[0], bought));
    let (mut value, mut share) = (bought, 0.5);
    for _ in 1..40 {
        let day = 1.0 - share * 0.001;
        value *= day;
        share /= day;
    }
    assert!(near(*long.values.last().unwrap(), value));
    // A bet on a falling price costs nothing to hold, and gains what the price loses.
    let falls = from(first, 2, WARMUP + 40, |_, day| {
        if day == WARMUP + 1 {
            90.0
        } else {
            100.0
        }
    });
    let short = follow(first, &falls, costs(0.365), 0.0, always(-0.5)).unwrap();
    assert!(near(short.values[1], bought * 1.05));
}

#[test]
fn a_part_of_new_gains_is_saved_once_a_month_and_stays_saved() {
    // The replay starts on 24 May. The price doubles before June, and is lost completely but for a
    // tenth after it.
    let price = |_: usize, day: usize| match day {
        ..=WARMUP => 100.0,
        d if d < WARMUP + 20 => 200.0,
        _ => 20.0,
    };
    let history = from(FIRST_DAY, 1, WARMUP + 80, price);
    assert_eq!(history.replayed()[0].to_string(), "2017-05-24");
    let book = follow(FIRST_DAY, &history, costs(0.0), 0.25, |_, held| {
        vec![if held[0] == 0.0 {
            1.0
        } else {
            held[0].min(1.0)
        }]
    })
    .unwrap();
    let paid = 1.0 - COIN_COST;
    assert!(near(book.values[1], 2.0 * paid));
    // A quarter of the gain was safe when the price fell.
    let saved = (2.0 * paid - 1.0) * 0.25;
    let last = *book.values.last().unwrap();
    assert!(
        last > saved && near(book.saved * last, saved),
        "{last} {saved}"
    );
}

#[test]
fn a_test_begins_with_the_day_after_the_rule_was_written() {
    let history = from(FIRST_DAY, 2, WARMUP + 100, wave);
    let last = *history.days.last().unwrap();
    let book = |since| hold_coins(since, &history).unwrap();
    assert!(book(last).since.is_none());
    let one = book(last.pred_opt().unwrap());
    let values = &one.values[one.values.len() - 2..];
    assert!(near(one.since.unwrap().gain, values[1] / values[0] - 1.0));
}

#[test]
fn needs_more_than_a_year_of_prices() {
    let history = from(FIRST_DAY, 2, WARMUP + 1, wave);
    assert!(hold_coins(FIRST_DAY, &history).is_err());
    assert!(from(FIRST_DAY, 2, 3, wave).replayed().is_empty());
}
