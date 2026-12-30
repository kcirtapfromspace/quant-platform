use super::*;
use crate::{
    etrade::{orders::OpenOrder, Lot, Position},
    prices::Close,
};
use std::sync::Arc;

const DAY: i64 = 86_400_000;
/// 16:00 in New York on Tuesday, 29 December 2026. There is no change of the clock before it here.
const TODAY: i64 = 1_798_578_000_000;

/// So many days ago, at the end of the day.
fn ago(days: i64) -> i64 {
    TODAY - days * DAY
}

fn held(symbol: &str, quantity: f64, price: f64, bought: i64) -> Position {
    Position {
        id: 1,
        name: symbol.into(),
        symbol: symbol.into(),
        kind: Kind::Stock,
        option: None,
        quantity,
        price: Some(price),
        value: Some(quantity * price),
        day_gain: Some(0.0),
        gain: Some(7.0),
        cost: Some(quantity * price - 7.0),
        lots: vec![Lot {
            bought: day_of(ago(bought)),
            quantity,
            gain: Some(7.0),
        }],
        stop: None,
        stops: vec![],
    }
}

fn account(cash: f64, positions: Vec<Position>) -> Account {
    let shares: f64 = positions.iter().filter_map(|p| p.value).sum();
    Account {
        id: "a".into(),
        name: "Individual".into(),
        number: "4290".into(),
        taxable: true,
        value: Some(cash + shares),
        cash: Some(cash),
        positions,
        orders: Some(vec![]),
        problem: None,
    }
}

fn event(days: i64, kind: &str, symbol: &str, quantity: f64, amount: f64) -> Event {
    Event {
        id: format!("{days} {kind} {symbol}"),
        // In the morning.
        at: ago(days) - DAY / 4,
        kind: kind.into(),
        symbol: Some(symbol.to_owned()).filter(|s| !s.is_empty()),
        quantity,
        price: 0.0,
        amount,
        is_share: true,
    }
}

/// The prices of the last days, the newest one last, with the shares that one has become.
fn prices(all: &[(&str, &[(f64, f64)])]) -> Known {
    let closes = |(symbol, closes): &(&str, &[(f64, f64)])| {
        let last = closes.len() as i64 - 1;
        let closes = closes.iter().enumerate().map(|(i, (close, shares))| Close {
            at: ago(last - i as i64),
            close: *close,
            shares: Some(*shares),
        });
        ((*symbol).to_owned(), closes.collect())
    };
    Known {
        days: Arc::new(all.iter().map(closes).collect()),
        hours: Arc::default(),
    }
}

fn values(account: &Account, events: &[Event], since: i64, prices: &Known) -> Vec<f64> {
    let book = Book {
        account,
        at: TODAY,
        events,
        since: day_of(ago(since)),
    };
    let points = worked_out(&book, prices);
    assert!(points.values().all(|p| p.worked_out));
    points.values().map(|p| p.value).collect()
}

#[test]
fn goes_back_to_the_first_money() {
    let now = account(500.0, vec![held("AAA", 10.0, 100.0, 5)]);
    let events = [
        event(1, "Dividend", "AAA", 10.0, 5.0),
        event(3, "Sold", "AAA", -10.0, 900.0),
        event(5, "Bought", "AAA", 20.0, -1_600.0),
        event(6, "Transfer", "", 0.0, 1_195.0),
    ];
    let flat = |price| (price, 1.0);
    let prices = prices(&[(
        "AAA",
        &[70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 99.0, 100.0].map(flat),
    )]);
    assert_eq!(
        values(&now, &events, 700, &prices),
        [
            1_195.0,
            -405.0 + 20.0 * 80.0,
            -405.0 + 20.0 * 85.0,
            495.0 + 10.0 * 90.0,
            495.0 + 10.0 * 95.0,
            500.0 + 10.0 * 99.0,
            1_500.0
        ]
    );
}

#[test]
fn a_split_changes_no_value() {
    // Two shares were bought for 200 each. One became ten the day after.
    let now = account(0.0, vec![held("AAA", 20.0, 22.0, 2)]);
    let events = [
        event(1, "Stock Split", "AAA", 18.0, 0.0),
        event(2, "Bought", "AAA", 2.0, -400.0),
    ];
    let prices = prices(&[(
        "AAA",
        &[(19.0, 10.0), (20.0, 10.0), (21.0, 1.0), (22.0, 1.0)],
    )]);
    assert_eq!(
        values(&now, &events, 700, &prices),
        [400.0, 400.0, 420.0, 440.0]
    );
}

#[test]
fn ends_where_something_is_not_certain() {
    let flat: &[(f64, f64)] = &[(10.0, 1.0); 5];
    let known = prices(&[("AAA", flat)]);
    let days =
        |account: &Account, events: &[Event], since| values(account, events, since, &known).len();
    let old = account(5.0, vec![held("AAA", 1.0, 10.0, 900)]);
    assert_eq!(days(&old, &[], 700), 5);
    assert_eq!(days(&old, &[], 2), 3, "the list begins here");
    let unclear = [
        event(2, "Transfer", "AAA", 1.0, 0.0),
        event(2, "Bought", "AAA", 3.0, -30.0),
        event(2, "Sold", "BBB", 1.0, 10.0),
        Event {
            is_share: false,
            ..event(2, "Sold", "AAA", 1.0, 10.0)
        },
    ];
    for event in unclear {
        assert_eq!(
            days(&old, std::slice::from_ref(&event), 700),
            3,
            "{event:?}"
        );
    }
    // A thousandth of a share is one, and rounding after a split is none.
    let small = account(0.0, vec![held("AAA", 0.001, 10.0, 900)]);
    assert_eq!(values(&small, &[], 700, &known), [0.01; 5]);
    let sold = [
        event(1, "Sold", "AAA", 3.0, 30.0),
        event(3, "Bought", "AAA", 2.999, -30.0),
    ];
    assert_eq!(days(&account(5.0, vec![]), &sold, 700), 5);
    // Shares that came in without an entry.
    let new = account(5.0, vec![held("AAA", 1.0, 10.0, 3)]);
    assert_eq!(days(&new, &[], 700), 4);
    let bought = event(3, "Bought", "AAA", 1.0, -10.0);
    assert_eq!(days(&new, &[bought], 700), 5);
    // Only the present is certain for an option.
    let mut option = held("AAA", 1.0, 3.0, 900);
    option.kind = Kind::Option;
    let mixed = account(5.0, vec![held("AAA", 1.0, 10.0, 900), option]);
    assert_eq!(days(&mixed, &[], 700), 1);
}

#[test]
fn goes_on_after_the_login_with_the_stops_that_wait() {
    let mut account = account(50.0, vec![held("AAA", 10.0, 100.0, 900)]);
    account.orders = Some(vec![OpenOrder {
        id: 1,
        status: "OPEN".into(),
        placed_at: Some(ago(3)),
        symbol: "AAA".into(),
        is_option: false,
        option: None,
        action: "SELL".into(),
        quantity: 8.0,
        filled: 0.0,
        limit: None,
        stop: Some(90.0),
        until_cancelled: true,
    }]);
    account.note_stops();
    let days: &[f64] = &[98.0, 99.0, 100.0, 104.0, 105.0];
    let days: Vec<_> = days.iter().map(|price| (*price, 1.0)).collect();
    let prices = prices(&[("AAA", &days)]);
    // The login was two days ago.
    let book = Book {
        account: &account,
        at: ago(2),
        events: &[],
        since: day_of(ago(700)),
    };
    let points = worked_out(&book, &prices);
    let told: Vec<_> = points
        .values()
        .map(|p| (p.value, p.exposure.at_stops, p.exposure.without_stop))
        .collect();
    assert_eq!(
        told,
        [
            (1_030.0, 0.0, 980.0),
            (1_040.0, 72.0, 198.0),
            (1_050.0, 80.0, 200.0),
            (1_090.0, 112.0, 208.0),
            (1_100.0, 120.0, 210.0)
        ]
    );
    let mut now = account.clone();
    assert_eq!(now.at_prices_of(&prices, ago(2), TODAY), Some(TODAY));
    let held = &now.positions[0];
    assert_eq!(
        (now.value, held.value, held.day_gain, held.gain),
        (Some(1_100.0), Some(1_050.0), Some(10.0), Some(57.0))
    );
    assert_eq!(held.lots[0].gain, Some(57.0));
    // What E*TRADE said later than the last price stays.
    let mut same = account.clone();
    assert_eq!(same.at_prices_of(&prices, TODAY, TODAY), None);
    assert_eq!(same, account);
}

#[test]
fn accounts_together_need_all_of_them() {
    let of = |values: &[(i64, f64)]| {
        let point = |(at, value): &(i64, f64)| {
            let point = Point {
                at: *at,
                value: *value,
                exposure: Exposure::default(),
                worked_out: true,
                gap: false,
            };
            (*at, point)
        };
        values.iter().map(point).collect::<BTreeMap<_, _>>()
    };
    let all = together(&[of(&[(1, 1.0), (2, 2.0)]), of(&[(2, 10.0), (3, 20.0)])]);
    assert_eq!(all, of(&[(2, 12.0)]));
    assert!(together(&[]).is_empty());
}
