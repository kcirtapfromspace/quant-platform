use super::*;
use crate::etrade::Position;

const NOW: i64 = 1_798_560_000_000;

fn account(id: &str, value: Option<f64>) -> Account {
    Account {
        id: id.into(),
        name: "Individual".into(),
        number: "4290".into(),
        taxable: true,
        value,
        cash: value,
        positions: vec![],
        orders: None,
        problem: None,
    }
}

fn event(id: &str, at: i64, kind: &str, symbol: Option<&str>, amount: f64) -> Event {
    let (quantity, price) = (0.0, 0.0);
    Event {
        id: id.into(),
        at,
        kind: kind.into(),
        symbol: symbol.map(Into::into),
        quantity,
        price,
        amount,
    }
}

#[test]
fn writes_a_line_every_five_minutes_and_one_for_all() {
    let history = History::in_memory();
    let two = |a, b| [account("a", Some(a)), account("b", b)];
    history.note(NOW, &two(100.0, Some(50.0))).unwrap();
    history
        .note(NOW + 60_000, &two(999.0, Some(999.0)))
        .unwrap();
    history.note(NOW + FIVE_MINUTES, &two(110.0, None)).unwrap();
    history
        .note(NOW + 2 * FIVE_MINUTES, &two(120.0, Some(60.0)))
        .unwrap();
    let values = |account| {
        let all = history.balances(account, Range::Day, NOW + HOUR).unwrap();
        all.points.iter().map(|p| p.value).collect::<Vec<_>>()
    };
    assert_eq!(values("a"), [100.0, 110.0, 120.0]);
    assert_eq!(values("b"), [50.0, 60.0]);
    // Without one of them the sum would be too small.
    assert_eq!(values(ALL), [150.0, 180.0]);
    assert!(values("nobody").is_empty());
}

#[test]
fn many_lines_fit_on_a_screen_and_keep_their_ends() {
    let history = History::in_memory();
    for i in 0..5_000 {
        let value = if i == 777 { 5.0 } else { 100.0 + f64::from(i) };
        history
            .note(
                NOW + i64::from(i) * FIVE_MINUTES,
                &[account("a", Some(value))],
            )
            .unwrap();
    }
    let end = NOW + 5_000 * FIVE_MINUTES;
    let all = history.balances("a", Range::All, end).unwrap();
    assert!(
        all.points.len() <= SHOWN as usize + 1,
        "{}",
        all.points.len()
    );
    assert_eq!(all.points.last().unwrap().value, 5_099.0);
    assert_eq!(
        (all.lowest.unwrap().value, all.highest.unwrap().value),
        (5.0, 5_099.0)
    );
    assert_eq!(all.since, Some(NOW));
    assert!(all.points.iter().all(|p| !p.gap));
    let day = history.balances("a", Range::Day, end).unwrap();
    assert_eq!(day.points.len(), 288);
}

#[test]
fn a_weekend_is_no_gap_and_a_week_is_one() {
    let history = History::in_memory();
    for at in [0, 3 * DAY, 10 * DAY] {
        history.note(NOW + at, &[account("a", Some(1.0))]).unwrap();
    }
    let all = history.balances("a", Range::All, NOW + 11 * DAY).unwrap();
    assert_eq!(
        all.points.iter().map(|p| p.gap).collect::<Vec<_>>(),
        [false, false, true]
    );
}

#[test]
fn old_lines_thin_out_to_one_an_hour() {
    let history = History::in_memory();
    for i in 0..24 {
        history
            .note(NOW + i * FIVE_MINUTES, &[account("a", Some(i as f64))])
            .unwrap();
    }
    history
        .note(NOW + KEPT + DAY, &[account("a", Some(99.0))])
        .unwrap();
    // Straight from the file: on a screen these two hours are one point.
    let file = history.file();
    let mut lines = file
        .prepare("SELECT value FROM lines WHERE account = 'a' ORDER BY at")
        .unwrap();
    let values = lines.query_map([], |row| row.get::<_, f64>(0)).unwrap();
    assert_eq!(
        values.map(Result::unwrap).collect::<Vec<_>>(),
        [0.0, 12.0, 99.0]
    );
}

#[test]
fn money_from_outside_is_a_move_and_everything_else_is_not() {
    let history = History::in_memory();
    for day in 0..4 {
        history
            .note(
                NOW + day * DAY,
                &[account("a", Some(1.0)), account("b", Some(1.0))],
            )
            .unwrap();
    }
    let today = "2026-12-29".parse().unwrap();
    let a = [
        event("0", NOW - 3 * DAY, "Transfer", None, 9_999.0),
        event("1", NOW, "Transfer", None, 500.0),
        event("2", NOW, "Dividend", Some("AAA"), 3.0),
        event("3", NOW, "Interest", None, 1.0),
        event("4", NOW + DAY, "Bought", Some("AAA"), -200.0),
        event("5", NOW + 2 * DAY, "Online Transfer", None, -40.0),
    ];
    assert_eq!(history.asked("a").unwrap(), None);
    history.note_events("a", today, &a).unwrap();
    // The same again changes nothing.
    history.note_events("a", today, &a).unwrap();
    history
        .note_events(
            "b",
            today,
            &[event("6", NOW + 2 * DAY, "Online Transfer", None, 40.0)],
        )
        .unwrap();
    assert_eq!(history.asked("a").unwrap(), Some(today));
    let moves = |account| {
        let all = history
            .balances(account, Range::All, NOW + 4 * DAY)
            .unwrap();
        all.moves
            .iter()
            .map(|m| (m.at - NOW, m.amount))
            .collect::<Vec<_>>()
    };
    assert_eq!(moves("a"), [(DAY / 2, 500.0), (5 * DAY / 2, -40.0)]);
    // From one account of the owner to the other.
    assert_eq!(moves(ALL), [(DAY / 2, 500.0)]);
    assert_eq!(history.events("a", 100).unwrap().len(), 6);
    assert_eq!(history.events(ALL, 3).unwrap()[0].at, NOW + 2 * DAY);
}

#[test]
fn knows_what_the_stops_can_lose() {
    let held = |quantity: f64, price: f64, kind, stop| Position {
        id: 1,
        name: "AAA".into(),
        symbol: "AAA".into(),
        kind,
        option: None,
        quantity,
        price: Some(price),
        value: Some(quantity * price * if kind == Kind::Option { 100.0 } else { 1.0 }),
        day_gain: None,
        gain: None,
        cost: None,
        lots: vec![],
        stop,
    };
    let mut one = account("a", Some(1.0));
    one.positions = vec![
        held(10.0, 50.0, Kind::Stock, Some(45.0)),
        held(-10.0, 20.0, Kind::Stock, Some(23.0)),
        held(2.0, 3.0, Kind::Option, Some(2.0)),
        held(1.0, 70.0, Kind::Fund, None),
    ];
    let expected = Exposure {
        long: 1_170.0,
        short: 200.0,
        at_stops: 50.0 + 30.0 + 200.0,
        without_stop: 70.0,
    };
    assert_eq!(Exposure::of(&one), expected);
}
