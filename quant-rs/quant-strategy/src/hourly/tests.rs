use super::*;

/// The made-up prices that the research code was given too.
fn made(count: usize) -> Vec<Hour> {
    let mut state = 7u64;
    let mut random = || {
        state = (state * 1_103_515_245 + 12_345) % 2_147_483_648;
        state as f64 / 2_147_483_648.0
    };
    let mut close = 100.0f64;
    (0..count)
        .map(|i| {
            let (open, drift) = (close, if (i / 700) % 2 == 0 { 0.0004 } else { -0.0004 });
            close *= 1.0 + (random() - 0.5) * 0.012 + drift;
            let (up, down, volume, spike) = (random(), random(), random(), random());
            Hour {
                high: open.max(close) * (1.0 + up * 0.002),
                low: open.min(close) * (1.0 - down * 0.002),
                close,
                volume: 1e6 * (0.5 + volume) * if spike > 0.96 { 5.0 } else { 1.0 },
            }
        })
        .collect()
}

fn near(ours: f64, theirs: f64) {
    assert!((ours - theirs).abs() < 1e-8, "{ours} is not {theirs}");
}

/// Every trade as the research makes them: from the hour after a breakout, one at a time.
fn trades(hours: &[Hour]) -> Vec<(usize, usize, bool, f64)> {
    let (all, mut done, mut free) = (breakouts(hours), Vec::new(), 0);
    for (i, breakout) in all.iter().enumerate() {
        let Some(breakout) = breakout.filter(|_| i >= free && i + 2 < hours.len()) else {
            continue;
        };
        let mut shadow = Shadow::new(breakout, hours[i + 1].close);
        let end = (i + 2..hours.len()).find_map(|t| Some((t, shadow.next(&hours[t], 0.0)?)));
        let Some((end, result)) = end else { break };
        done.push((i + 1, end, breakout.long, result));
        free = end + 1;
    }
    done
}

#[test]
fn the_wave_says_what_it_said_in_the_research() {
    let closes: Vec<f64> = made(6_000).iter().map(|hour| hour.close).collect();
    near(closes[5_999], 96.284_564_028_670_99);
    let ours = wave(&closes);
    for (hour, share) in [
        (1439, 0.0),
        (1440, -0.196225611576),
        (2000, 0.368014676955),
        (2600, -0.187621517429),
        (3300, 0.501620590689),
        (4100, -0.210212992419),
        (5200, -0.082581442503),
        (5999, 0.15878753118),
    ] {
        near(ours[hour], share);
    }
}

#[test]
fn breakouts_and_their_trades_are_those_of_the_research() {
    let hours = made(6_000);
    let found: Vec<_> = (breakouts(&hours).into_iter().enumerate())
        .filter_map(|(i, breakout)| Some((i, breakout?)))
        .collect();
    assert_eq!(found.len(), 14);
    for (n, hour, day) in [
        (0, 1387, 0.017859288466637837),
        (2, 2472, 0.017209600031626415),
        (13, 5449, 0.016832169906703828),
    ] {
        assert_eq!((found[n].0, found[n].1.long), (hour, false));
        near(found[n].1.day, day);
    }
    let theirs = [
        (1388, 1540, false, -1.135383853),
        (1928, 2246, true, 2.876896976),
        (2473, 3064, false, 2.743828174),
        (3301, 3557, true, -1.141213328),
        (4529, 5030, true, 11.133616722),
        (5284, 5295, false, -1.146827747),
        (5321, 5843, false, 7.792125867),
    ];
    let ours = trades(&hours);
    assert_eq!(ours.len(), theirs.len());
    for (ours, theirs) in ours.iter().zip(theirs) {
        assert_eq!((ours.0, ours.1, ours.2), (theirs.0, theirs.1, theirs.2));
        near(ours.3, theirs.3);
    }
}

#[test]
fn the_hours_that_are_kept_are_enough() {
    let all = made(6_000);
    let kept = &all[all.len() - HOURS_NEEDED..];
    let closes = |hours: &[Hour]| hours.iter().map(|hour| hour.close).collect::<Vec<_>>();
    let [long, short] = [&all[..], kept].map(|hours| *wave(&closes(hours)).last().unwrap());
    assert!((long - short).abs() < 2e-4, "{long} {short}");
    // The last breakout of the 14 is within the kept hours.
    let last = |hours: &[Hour]| breakouts(hours).into_iter().flatten().last().unwrap();
    let (long, short) = (last(&all), last(kept));
    assert_eq!(long.long, short.long);
    assert!((long.day / short.day - 1.0).abs() < 1e-3);
}

#[test]
fn no_rule_looks_ahead() {
    let all = made(4_000);
    let mut other = all.clone();
    for hour in &mut other[3_000..] {
        for value in [&mut hour.high, &mut hour.low, &mut hour.close] {
            *value *= 3.0;
        }
        hour.volume *= 9.0;
    }
    let closes = |hours: &[Hour]| hours.iter().map(|hour| hour.close).collect::<Vec<_>>();
    assert_eq!(wave(&closes(&all))[..3_000], wave(&closes(&other))[..3_000]);
    assert_eq!(breakouts(&all)[..3_000], breakouts(&other)[..3_000]);
    assert_ne!(breakouts(&all)[3_000..], breakouts(&other)[3_000..]);
}

#[test]
fn a_price_that_never_moves_gets_nothing() {
    let still = Hour {
        high: 5.0,
        low: 5.0,
        close: 5.0,
        volume: 0.0,
    };
    assert!(wave(&[5.0; 2_000]).iter().all(|share| *share == 0.0));
    assert!(breakouts(&vec![still; 2_000]).iter().all(Option::is_none));
    assert!(wave(&[]).is_empty() && breakouts(&[]).is_empty());
}

#[test]
fn small_changes_of_the_wave_are_not_traded() {
    // 3% of the account at least, and a fifth of a large position.
    assert!(!wave_is_off(0.03, 0.0) && wave_is_off(0.031, 0.0));
    assert!(!wave_is_off(0.5, 0.41) && wave_is_off(0.5, 0.39));
    assert!(wave_is_off(0.0, -0.04) && !wave_is_off(0.0, 0.02));
}

#[test]
fn the_wallet_shares_the_wave_without_a_loan_and_bets_on_a_fall_only_if_it_may() {
    let closes = |hours: &[Hour]| hours.iter().map(|hour| hour.close).collect::<Vec<_>>();
    let all = closes(&made(6_000));
    let mut seen = (0, 0);
    for end in (1_500..6_000).step_by(250) {
        let (one, other) = (all[..end].to_vec(), all[700..end].to_vec());
        let wave = [&one, &other].map(|closes| *super::wave(closes).last().unwrap());
        let closes = [one, other];
        for shorts in [false, true] {
            let shares = wallet_shares(&closes, shorts);
            let wanted = wave.map(|wave| if shorts { wave } else { wave.max(0.0) } * 1.5);
            let most = (wanted[0].abs() + wanted[1].abs()).max(1.0);
            near(shares[0], wanted[0] / most);
            near(shares[1], wanted[1] / most);
        }
        seen.0 += usize::from(wave[0] > 0.0);
        seen.1 += usize::from(wave[0] < 0.0);
    }
    assert!(seen.0 > 3 && seen.1 > 3, "{seen:?}");

    // Calm coins that only rise: the wave wants more than there is.
    let calm: Vec<f64> = (0..3_000)
        .map(|hour| 100.0 * 1.0005f64.powi(hour) * if hour % 2 == 0 { 1.0 } else { 1.001 })
        .collect();
    let shares = wallet_shares(&[calm.clone(), calm], false);
    near(shares[0], 0.5);
    near(shares[1], 0.5);
    assert_eq!(wallet_shares(&[vec![5.0; 3_000], vec![]], true), [0.0, 0.0]);
}

#[test]
fn the_wallet_swaps_only_what_is_far_off_or_should_be_gone() {
    for (share, held, swaps) in [
        (0.3, 0.0, true),
        (0.19, 0.0, false),
        (0.1, 0.29, false),
        (0.1, 0.31, true),
        (0.0, 0.05, true),
        (0.0, 0.0, false),
        (-0.3, 0.0, true),
        (-0.19, 0.0, false),
        (-0.1, -0.29, false),
        (0.0, -0.05, true),
        // The other way round, however little it is.
        (-0.05, 0.05, true),
        (0.05, -0.05, true),
    ] {
        assert_eq!(wallet_is_off(share, held), swaps, "{share} {held}");
    }
}

#[test]
fn a_stop_follows_the_price_and_never_goes_back() {
    for long in [true, false] {
        let sign = if long { 1.0 } else { -1.0 };
        let mut stop = Stop::new(Breakout { long, day: 0.02 }, 100.0);
        near(stop.price, 100.0 - 2.0 * sign);
        assert!(stop.is_hit(100.0 - 2.0 * sign) && !stop.is_hit(100.0 - 1.9 * sign));
        stop.follow(100.0 + 5.0 * sign);
        near(stop.price, 100.0 - 2.0 * sign);
        stop.follow(100.0 + 20.0 * sign);
        near(stop.price, 100.0 + 12.0 * sign);
        stop.follow(100.0 + 13.0 * sign);
        near(stop.price, 100.0 + 12.0 * sign);
        near(stop.best, 100.0 + 20.0 * sign);
    }
}

#[test]
fn a_shadow_that_starts_an_hour_behind_its_stop_gets_the_worse_price() {
    let breakout = Breakout {
        long: true,
        day: 0.02,
    };
    let mut shadow = Shadow::new(breakout, 100.0);
    let hour = |low: f64, close: f64| Hour {
        high: 100.0,
        low,
        close,
        volume: 1.0,
    };
    assert_eq!(shadow.next(&hour(99.0, 99.5), 0.0), None);
    // Within the hour, the stop is where it sells. 0.1% and 0.14% are the costs.
    let result = shadow.next(&hour(90.0, 91.0), 0.0).unwrap();
    near(result, (98.0 * 0.999 - 100.0 - 0.14) / 2.0);
    // Holding it for a year costs 10% of its value.
    let mut shadow = Shadow::new(breakout, 100.0);
    for _ in 0..8_760 {
        assert_eq!(shadow.next(&hour(99.0, 100.0), 0.1), None);
    }
    near(shadow.costs, 10.0);
}
