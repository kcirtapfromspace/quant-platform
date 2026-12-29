use super::*;

/// The made-up prices that the research code was given too.
fn made(count: usize) -> Vec<Option<Bar>> {
    let (mut state, mut close) = (7u64, 100.0f64);
    let mut random = || {
        state = (state * 1_103_515_245 + 12_345) % 2_147_483_648;
        state as f64 / 2_147_483_648.0
    };
    (0..count)
        .map(|i| {
            let (open, wild) = (close, if i / 4_000 % 3 == 0 { 2.5 } else { 1.0 });
            close *= 1.0 + (random() - 0.5) * 0.009 * wild;
            let (up, down) = (random(), random());
            let bar = Bar {
                high: open.max(close) * (1.0 + up * 0.0015 * wild),
                low: open.min(close) * (1.0 - down * 0.0015 * wild),
                close,
            };
            (!(20_000..20_003).contains(&i)).then_some(bar)
        })
        .collect()
}

const FIRST: i64 = 1_577_836_800; // 2020-01-01
const DAYS: usize = 640;

fn near(what: &str, ours: &[f64], theirs: &[f64]) {
    assert_eq!(ours.len(), theirs.len());
    for (i, (ours, theirs)) in ours.iter().zip(theirs).enumerate() {
        // The research wrote down six digits.
        assert!(
            (ours - theirs).abs() < 1e-6,
            "{what} {i}: {ours} is not {theirs}"
        );
    }
}

#[test]
fn it_says_what_the_research_said() {
    let all: std::collections::HashMap<String, Forecast> =
        serde_json::from_str(include_str!("reference.json")).unwrap();
    for (name, bars) in [("whole", DAYS * 96), ("later_in_the_day", DAYS * 96 - 48)] {
        let (ours, theirs) = (forecast(FIRST, &made(bars)).unwrap(), &all[name]);
        near("price", &[ours.price], &[theirs.price]);
        near("swing", &ours.swing, &theirs.swing);
        let pairs = [
            ("b1", &ours.b1, &theirs.b1),
            ("b2a", &ours.b2a, &theirs.b2a),
            ("b2b", &ours.b2b, &theirs.b2b),
            ("card", &ours.card, &theirs.card),
        ];
        for (what, ours, theirs) in pairs {
            near(what, ours.as_flattened(), theirs.as_flattened());
        }
        near("var", &ours.var, &theirs.var);
        near("es", &ours.es, &theirs.es);
        near("bvar", &ours.bvar, &theirs.bvar);
        near("bes", &ours.bes, &theirs.bes);
    }
}

#[test]
fn the_random_numbers_are_those_of_the_research() {
    let mut random = windows::Random::new();
    near(
        "random",
        &[random.next(), random.next(), random.next()],
        &[0.625_095_47, 0.897_213_8, 0.775_685_69],
    );
}

#[test]
fn months_change_with_the_calendar() {
    let day = |n: i64| volatility::month(n * 86_400);
    // 1 January 1970, 31 January, 1 February, 28 February, 1 March, and a year later.
    assert_eq!(day(30), day(0));
    assert_eq!(day(31), day(0) + 1);
    assert_eq!(day(58), day(31));
    assert_eq!(day(59), day(0) + 2);
    assert_eq!(day(365), day(0) + 12);
    // 29 February and 1 March 2024.
    assert_eq!(day(19_782) + 1, day(19_783));
}

#[test]
fn it_refuses_what_it_cannot_answer() {
    let bars = made(DAYS * 96);
    assert!(forecast(FIRST, &bars[..400 * 96]).is_err());
    assert!(forecast(FIRST, &bars[..DAYS * 96 - 1]).is_err());
    assert!(forecast(FIRST + 1, &bars).is_err());
    let mut broken = bars.clone();
    broken[DAYS * 96 - 1] = None;
    assert!(forecast(FIRST, &broken).is_err());
    broken = bars;
    broken[500] = Some(Bar {
        high: 1.0,
        low: 0.0,
        close: 1.0,
    });
    assert!(forecast(FIRST, &broken).is_err());
}
