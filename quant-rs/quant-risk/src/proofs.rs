//! Model check the production guards. Include NaNs, infinities, signed zero
//! and subnormal values by requesting every bit pattern explicitly.
use super::*;

fn amount() -> f64 {
    f64::from_bits(kani::any())
}

#[kani::proof]
fn invalid_peak_cannot_approve_trading() {
    let cb = DrawdownCircuitBreaker {
        max_drawdown_fraction: amount(),
    };
    let peak = amount();
    let current = amount();
    kani::assume(!peak.is_finite() || peak <= 0. || !current.is_finite() || current < 0.);
    assert!(cb.is_tripped(peak, current));
    assert!(cb.checked_drawdown(peak, current).is_none());
    kani::cover!(peak == f64::INFINITY && current == 100.);
    kani::cover!(peak > 0. && current.is_nan());
}

/// A power-of-two peak makes the integer oracle exactly representable.
/// Every u16 mark and every possible f64 threshold are included.
#[kani::proof]
fn dyadic_drawdown_matches_integer_loss() {
    let mark: u16 = kani::any();
    let limit = amount();
    let cb = DrawdownCircuitBreaker {
        max_drawdown_fraction: limit,
    };
    let current = f64::from(mark);
    let loss = f64::from(1024_u16.saturating_sub(mark)) * (1. / 1024.);
    assert_eq!(cb.checked_drawdown(1024., current), Some(loss));
    let halted = cb.is_tripped(1024., current);
    assert_eq!(halted, !(0. < limit && limit < 1. && loss < limit));
    kani::cover!(loss == 0.125 && limit == loss && halted);
    kani::cover!(mark == 897 && limit == 0.125 && !halted);
    kani::cover!(mark > 1024 && !halted);
    kani::cover!(mark == 0 && halted && limit > 0. && limit < 1.);
}

#[kani::proof]
fn high_water_mark_cannot_fall() {
    let old = amount();
    let nav = amount();
    let start = amount();
    let result = updated_peak(old, nav, start);
    assert_eq!(
        result.is_some(),
        old.is_finite()
            && old > 0.
            && nav.is_finite()
            && nav >= 0.
            && start.is_finite()
            && start > 0.
    );
    if let Some(peak) = result {
        assert!(peak.is_finite() && peak >= nav && peak >= old && peak >= start);
        assert!(peak == nav || peak == old || peak == start);
        kani::cover!(nav < start && start < old);
        kani::cover!(peak > old && nav > start);
    }
}

#[kani::proof]
fn hard_stop_dominates_and_only_daily_stop_can_expire() {
    use TradingHalt::*;
    let prior = if kani::any() {
        Drawdown
    } else if kani::any() {
        Daily
    } else {
        Clear
    };
    let same = kani::any();
    let dd = amount();
    let daily = amount();
    let dd_limit = amount();
    let day_limit = amount();
    let result = prior.next(same, dd, daily, dd_limit, day_limit);
    assert_eq!(
        result.is_some(),
        dd >= 0.
            && dd <= 1.
            && daily >= -1.
            && daily <= f64::MAX
            && dd_limit > 0.
            && dd_limit < 1.
            && day_limit > -1.
            && day_limit < 0.
    );
    if let Some(next) = result {
        assert_eq!(next == Drawdown, prior == Drawdown || dd >= dd_limit);
        assert_eq!(
            next == Clear,
            prior != Drawdown && (prior != Daily || !same) && dd < dd_limit && daily > day_limit
        );
        if daily <= day_limit || (prior == Daily && same) {
            assert!(next != Clear);
        }
        kani::cover!(prior == Daily && next == Clear);
        kani::cover!(prior == Daily && next == Daily);
        kani::cover!(prior == Clear && dd == dd_limit && next == Drawdown);
        kani::cover!(prior == Clear && daily == day_limit && next == Daily);
    }
}

#[kani::proof]
fn buys_respect_all_three_independent_limits() {
    let cash = amount();
    let buying_power = amount();
    let headroom = amount();
    let result = buy_budget(cash, buying_power, headroom);
    assert_eq!(
        result.is_some(),
        cash.is_finite()
            && cash >= 0.
            && buying_power.is_finite()
            && buying_power >= 0.
            && headroom.is_finite()
    );
    if let Some(available) = result {
        assert!(available.is_finite() && available >= 0.);
        assert!(available <= cash && available <= buying_power);
        if headroom <= 0. {
            assert!(available == 0.);
        } else {
            assert!(available <= headroom);
            assert!(available == cash || available == buying_power || available == headroom);
        }
        kani::cover!(available > 0. && available < cash && available < buying_power);
        kani::cover!(available == 0. && cash > 0. && buying_power > 0.);
    }
}

#[kani::proof]
fn sells_never_exceed_inventory_or_instruction() {
    let requested = amount();
    let held = amount();
    let result = sell_quantity(requested, held);
    assert_eq!(
        result.is_some(),
        requested > 0. && requested.is_finite() && held > 0. && held.is_finite()
    );
    if let Some(q) = result {
        assert!(q > 0. && q <= requested && q <= held);
        assert!(q == requested || q == held);
        kani::cover!(q < requested);
        kani::cover!(q < held);
    }
}

#[kani::proof]
fn reserved_debit_strictly_decreases_spendable_cash() {
    let cash = amount();
    let debit = amount();
    let result = reserve_debit(cash, debit);
    if let Some(rest) = result {
        assert!(cash.is_finite() && debit.is_finite() && debit > 0. && debit <= cash);
        assert!(rest.is_finite() && rest >= 0. && rest < cash);
        assert_eq!(rest == 0., cash == debit);
        kani::cover!(rest > 0. && debit > 0.);
        kani::cover!(rest == 0. && cash > 0.);
    } else {
        assert!(
            !cash.is_finite()
                || !debit.is_finite()
                || debit <= 0.
                || debit > cash
                || cash - debit == cash
        );
        kani::cover!(cash > 0. && debit > cash && debit.is_finite());
        kani::cover!(cash == 1. && debit > 0. && debit < f64::EPSILON);
    }
}
