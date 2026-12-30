use super::super::{Lot, Terms};
use super::*;

fn day(text: &str) -> NaiveDate {
    text.parse().unwrap()
}

fn held(id: i64, symbol: &str, quantity: f64, price: f64, gain: f64) -> Position {
    let value = quantity * price;
    Position {
        id,
        name: symbol.into(),
        symbol: symbol.into(),
        kind: Kind::Stock,
        option: None,
        quantity,
        price: Some(price),
        value: Some(value),
        day_gain: None,
        gain: Some(gain),
        cost: Some(value - gain),
        lots: vec![],
        stop: None,
        stops: vec![],
    }
}

fn account(id: &str, taxable: bool, value: f64, positions: Vec<Position>) -> Account {
    Account {
        id: id.into(),
        name: "Individual".into(),
        number: "4290".into(),
        taxable,
        value: Some(value),
        cash: Some(value - positions.iter().filter_map(|p| p.value).sum::<f64>()),
        positions,
        orders: Some(vec![]),
        problem: None,
    }
}

fn found(accounts: &[Account]) -> Vec<(Why, Option<i64>, Option<f64>)> {
    let all = advice(accounts, day("2026-12-29"));
    all.iter().map(|a| (a.why, a.position, a.sell)).collect()
}

#[test]
fn says_nothing_about_quiet_accounts() {
    assert_eq!(advice(&[], day("2026-12-29")), []);
    let mut fund = held(1, "VTI", 80.0, 100.0, 500.0);
    // A fund is many companies, so it may be most of an account.
    fund.kind = Kind::Fund;
    assert_eq!(
        found(&[account(
            "a",
            true,
            10_000.0,
            vec![fund, held(2, "AAA", 10.0, 100.0, -50.0)]
        )]),
        []
    );
}

#[test]
fn one_company_counts_in_all_accounts_together() {
    let first = account(
        "a",
        true,
        10_000.0,
        vec![held(1, "AAA", 30.0, 100.0, 900.0)],
    );
    let second = account("b", false, 10_000.0, vec![held(2, "AAA", 20.0, 100.0, 0.0)]);
    // 5,000 of 20,000, and 4,000 is the limit: each gives up a fifth.
    let expected = [
        (Why::TooLarge, Some(1), Some(6.0)),
        (Why::TooLarge, Some(2), Some(4.0)),
    ];
    assert_eq!(found(&[first.clone(), second.clone()]), expected);
    let all = advice(&[first, second], day("2026-12-29"));
    assert!(all[0].text.contains("AAA is 25%"), "{}", all[0].text);
    assert!(all[0].careful.is_some(), "a gain is taxed in the first");
    assert!(all[1].careful.is_none(), "and not in the second");
}

#[test]
fn a_loss_is_worth_something_only_where_it_is_taxed() {
    let losing = || vec![held(1, "AAA", 10.0, 100.0, -300.0)];
    assert_eq!(
        found(&[account("a", true, 10_000.0, losing())]),
        [(Why::Losing, Some(1), Some(10.0))]
    );
    let all = advice(
        &[account("b", false, 10_000.0, losing())],
        day("2026-12-29"),
    );
    assert_eq!(all[0].why, Why::Losing);
    assert!(!all[0].text.contains("taxes") && all[0].careful.is_none());
    // Not deep, but enough for the taxes.
    let shallow = vec![held(1, "AAA", 20.0, 100.0, -210.0)];
    assert_eq!(
        found(&[account("a", true, 20_000.0, shallow.clone())]),
        [(Why::TaxLoss, Some(1), Some(20.0))]
    );
    assert_eq!(found(&[account("a", false, 20_000.0, shallow)]), []);
}

#[test]
fn warns_about_a_purchase_shortly_before_in_any_account() {
    let losing = account(
        "a",
        true,
        10_000.0,
        vec![held(1, "AAA", 10.0, 100.0, -300.0)],
    );
    let mut other = held(2, "AAA", 1.0, 100.0, 0.0);
    for (bought, told) in [
        ("2026-11-29", "You bought AAA on 2026-11-29"),
        ("2026-11-28", "Do not buy AAA again"),
    ] {
        other.lots = vec![Lot {
            bought: day(bought),
            quantity: 1.0,
            gain: None,
        }];
        let accounts = [
            losing.clone(),
            account("b", false, 10_000.0, vec![other.clone()]),
        ];
        let careful = advice(&accounts, day("2026-12-29"))[0]
            .careful
            .clone()
            .unwrap();
        assert!(careful.starts_with(told), "{careful}");
    }
}

#[test]
fn an_option_and_a_loan_come_first() {
    let mut option = held(3, "BBB", 1.0, 2.0, 0.0);
    (option.kind, option.value) = (Kind::Option, Some(200.0));
    let mut accounts = [account(
        "a",
        true,
        10_000.0,
        vec![held(1, "AAA", 10.0, 100.0, -300.0), option],
    )];
    accounts[0].cash = Some(-500.0);
    for (expires, seen) in [
        ("2026-12-28", false),
        ("2026-12-29", true),
        ("2027-01-08", true),
        ("2027-01-09", false),
    ] {
        let terms = Terms {
            call: true,
            strike: 5.0,
            expires: day(expires),
        };
        accounts[0].positions[1].option = Some(terms);
        let why: Vec<_> = found(&accounts).iter().map(|f| f.0).collect();
        let expected = [Why::Borrowed, Why::Expires, Why::Losing];
        assert_eq!(
            why,
            if seen {
                expected.to_vec()
            } else {
                vec![expected[0], expected[2]]
            },
            "{expires}"
        );
    }
}

#[test]
fn waits_for_the_lower_tax_when_it_is_near() {
    let mut winner = held(1, "AAA", 10.0, 100.0, 500.0);
    for (bought, seen) in [
        ("2025-12-28", false),
        ("2025-12-29", true),
        ("2026-01-27", true),
        ("2026-01-28", false),
    ] {
        winner.lots = vec![Lot {
            bought: day(bought),
            quantity: 10.0,
            gain: Some(500.0),
        }];
        let why = found(&[account("a", true, 10_000.0, vec![winner.clone()])]);
        assert_eq!(!why.is_empty(), seen, "{bought}: {why:?}");
        assert!(found(&[account("a", false, 10_000.0, vec![winner.clone()])]).is_empty());
    }
}

#[test]
fn unknown_numbers_make_no_advice() {
    let mut unknown = held(1, "AAA", 10.0, 100.0, -900.0);
    (unknown.gain, unknown.cost, unknown.value) = (None, None, None);
    let mut accounts = [account("a", true, 10_000.0, vec![unknown])];
    (accounts[0].value, accounts[0].cash) = (None, None);
    assert_eq!(found(&accounts), []);
}

#[test]
fn writes_dollars_as_people_do() {
    for (amount, text) in [
        (0.4, "$0"),
        (999.6, "$1,000"),
        (-12.0, "$12"),
        (1_234_567.0, "$1,234,567"),
    ] {
        assert_eq!(dollars(amount), text);
    }
}
