//! Boundary between the runner's binary64 inputs and checked integer postings.
//! Monetary units are chosen per operation. No input is rounded to cents or
//! to share ticks. Binary arithmetic must agree with the native operation.
//! Callbacks can also accumulate exact nanoshare amounts on the broker grid.

use crate::{settlement, OrderSide};

const FRACTION: u32 = 52;
const HIDDEN: u64 = 1 << FRACTION;
/// Per monetary addition or subtraction. This is also the runner's existing
/// absolute tolerance for marked exposure comparisons.
pub const USD_EPSILON: f64 = 1e-7;
pub const SHARE_TICK: f64 = 1e-9;
const SHARE_EPSILON: f64 = (SHARE_TICK / 2.).next_down();

/// Write each nonnegative binary64 as an integer times the same power of two.
/// The smallest nonzero input contributes the unit of its last bit. At most
/// 53 + 74 bits per operand leaves one spare bit for adding a pair.
fn units<const N: usize>(values: [f64; N]) -> Option<([u128; N], f64)> {
    if values.iter().any(|x| !x.is_finite() || *x < 0.) {
        return None;
    }
    let parts = values.map(|x| {
        let bits = x.to_bits();
        let exponent = ((bits >> FRACTION) & 0x7ff) as u32;
        let fraction = bits & (HIDDEN - 1);
        let significand = if exponent == 0 {
            fraction
        } else {
            HIDDEN | fraction
        };
        (significand, exponent.max(1))
    });
    let base = parts
        .iter()
        .filter(|p| p.0 != 0)
        .map(|p| p.1)
        .min()
        .unwrap_or(1);
    if parts.iter().any(|p| p.1.saturating_sub(base) > 74) {
        return None;
    }
    let coefficients = parts.map(|(n, exponent)| u128::from(n) << exponent.saturating_sub(base));
    // A subnormal unit has no implicit leading one.
    let scale = if base <= FRACTION {
        f64::from_bits(1 << (base - 1))
    } else {
        f64::from_bits(u64::from(base - FRACTION) << FRACTION)
    };
    Some((coefficients, scale))
}

// Matching the native operation alone cannot detect a large rounding loss.
// Compare coefficients before scaling, so the error is not itself subtracted
// from a large float. The alignment bound leaves room for a carry.
fn rounded_value(before: u128, exact: u128, scale: f64, native: f64, budget: f64) -> Option<f64> {
    let rounded = exact as f64;
    // The unit is a power of two. Casting the positive quotient floors it
    // (and saturates if the budget exceeds every possible discrepancy).
    let allowance = (budget / scale) as u128;
    if rounded >= u128::MAX as f64
        || !settlement::accepts_rounding(before, exact, rounded as u128, allowance)
    {
        return None;
    }
    (native.is_finite() && rounded * scale == native).then_some(native)
}

/// Check a single cash change, including an already costed buy reservation.
pub fn post(cash: f64, net: f64, side: OrderSide) -> Option<f64> {
    let ([before, amount], scale) = units([cash, net])?;
    let buy = side == OrderSide::Buy;
    let after = settlement::post_amount(before, amount, buy)?;
    rounded_value(
        before,
        after,
        scale,
        if buy { cash - net } else { cash + net },
        USD_EPSILON,
    )
}

/// Gross and commission have already been priced. Preserve the simulator's
/// two rounding boundaries, first computing the net, then posting that net.
pub fn cash_after_fill(cash: f64, gross: f64, fee: f64, side: OrderSide) -> Option<f64> {
    if gross <= 0. {
        return None;
    }
    let ([value, cost], scale) = units([gross, fee])?;
    let buy = side == OrderSide::Buy;
    let net = settlement::net_amount(value, cost, buy)?;
    let net = rounded_value(
        value,
        net,
        scale,
        if buy { gross + fee } else { gross - fee },
        USD_EPSILON,
    )?;
    post(cash, net, side)
}

/// Use only the unapplied part of an identified broker report. A zero result
/// still allows the caller to persist a cancellation or expiry.
pub fn fill_delta(prior: f64, reported: f64, requested: f64) -> Option<f64> {
    let ([old, new, limit], scale) = units([prior, reported, requested])?;
    let delta = settlement::fill_delta(old, new, limit)?;
    rounded_value(new, delta, scale, reported - prior, SHARE_EPSILON)
}

const TICKS: f64 = 1e9;
// Below this bound adjacent nanoshare ticks have distinct binary64 values.
const MAX_TICKS: u128 = 1 << 52;

/// Use the broker grid only when decoding gives the exact input back.
/// A value between ticks must never be rounded onto a valid order.
fn ticks(shares: f64) -> Option<u128> {
    if !(0.0..=MAX_TICKS as f64 / TICKS).contains(&shares) {
        return None;
    }
    let near = (shares * TICKS).round() as u128;
    [near, near.saturating_sub(1), near + 1]
        .into_iter()
        .find(|&t| t <= MAX_TICKS && t as f64 / TICKS == shares)
}

/// Direct callbacks often split decimal orders (e.g. 0.1 + 0.2). Sum
/// exact ticks when they exist, otherwise enforce the exact binary bound.
pub(crate) fn accumulate(prior: f64, added: f64, requested: f64) -> Option<f64> {
    if let [Some(a), Some(b), Some(limit)] = [prior, added, requested].map(ticks) {
        return Some(settlement::add_fill(a, b, limit)? as f64 / TICKS);
    }
    let ([a, b, limit], scale) = units([prior, added, requested])?;
    let total = settlement::add_fill(a, b, limit)?;
    rounded_value(a, total, scale, prior + added, SHARE_EPSILON)
        .filter(|&x| (total == limit) == (x == requested))
}

/// The callback API also supports short positions. Never let a tiny fill
/// disappear at the current position's binary64 precision.
pub fn position_after(before: f64, qty: f64, side: OrderSide) -> Option<f64> {
    if !before.is_finite() || !qty.is_finite() || qty <= 0. {
        return None;
    }
    let buy = side == OrderSide::Buy;
    if let [Some(old), Some(change)] = [before.abs(), qty].map(ticks) {
        let signed = if before < 0. {
            -(old as i128)
        } else {
            old as i128
        };
        let sum = if buy {
            signed + change as i128
        } else {
            signed - change as i128
        };
        if sum.unsigned_abs() <= MAX_TICKS {
            return Some(sum as f64 / TICKS);
        }
    }
    let ([old, change], scale) = units([before.abs(), qty])?;
    let exact = if buy == (before >= 0.) {
        old.checked_add(change)?
    } else {
        old.abs_diff(change)
    };
    let after = if buy { before + qty } else { before - qty };
    rounded_value(old, exact, scale, after.abs(), SHARE_EPSILON)?;
    (after != before).then_some(after)
}

#[cfg(test)]
mod tests {
    use super::*;
    use OrderSide::{Buy, Sell};

    #[test]
    fn charges_fees_on_both_sides_and_only_posts_funded_amounts() {
        assert_eq!(cash_after_fill(101., 100., 1., Buy), Some(0.));
        assert_eq!(cash_after_fill(0., 100., 1., Sell), Some(99.));
        assert_eq!(cash_after_fill(100., 100., 1., Buy), None);
        assert_eq!(cash_after_fill(100., 10., 11., Sell), None);
        assert_eq!(cash_after_fill(f64::MAX, f64::MAX, 0., Sell), None);
        assert_eq!(cash_after_fill(0., f64::MAX, f64::MAX, Buy), None);
        assert_eq!(post(0.3, 0.1, Buy), Some(0.3 - 0.1));
        for bad in [f64::NAN, f64::INFINITY, -1., f64::NEG_INFINITY] {
            assert_eq!(post(bad, 1., Sell), None);
            assert_eq!(cash_after_fill(1., bad, 0., Buy), None);
            assert_eq!(cash_after_fill(1., 0., bad, Sell), None);
            assert_eq!(fill_delta(0., bad, 1.), None);
        }
    }

    #[test]
    fn matching_float_rounding_cannot_hide_a_material_cash_error() {
        let large = 2_f64.powi(52);
        assert_eq!(large + 1.5, large + 2.);
        assert_eq!(post(large, 1.5, Sell), None);
        assert_eq!(post(large, 2., Sell), Some(large + 2.));
        assert_eq!(cash_after_fill(0., large, 0.25, Sell), None);
        assert_eq!(position_after(large, 1.5, Buy), None);
        assert_eq!(position_after(-large, 1.5, Sell), None);
        assert_eq!(position_after(large, 2., Buy), Some(large + 2.));
        assert_eq!(fill_delta(0.25, large, large), None);
    }

    #[test]
    fn replay_advances_status_without_reapplying_a_partial_fill() {
        assert_eq!(fill_delta(1., 1., 2.), Some(0.));
        assert_eq!(fill_delta(1., 1.000000001, 2.), Some(1.000000001 - 1.));
        assert_eq!(fill_delta(1., 0.999999999, 2.), None);
        assert_eq!(fill_delta(1., 2.000000001, 2.), None);
        assert_eq!(fill_delta(-0., 0., 1.), Some(0.));
    }

    #[test]
    fn lossless_alignment_includes_subnormals_and_rejects_oversize_spreads() {
        let tiny = f64::from_bits(1);
        assert_eq!(post(tiny, tiny, Sell), Some(2. * tiny));
        assert_eq!(post(1., tiny, Buy), None);
        assert!(units([1., 2_f64.powi(74)]).is_some());
        assert!(units([1., 2_f64.powi(75)]).is_none());
        for side in [Buy, Sell] {
            assert_eq!(post(1_000_000., 1e-13, side), None);
            assert_eq!(cash_after_fill(1_000., 100., 1e-17, side), None);
        }
        for exp in 0..=2046_u64 {
            for fraction in [0, 1, HIDDEN / 2, HIDDEN - 1] {
                let x = f64::from_bits((exp << FRACTION) | fraction);
                let ([a, b], unit) = units([x, 0.]).unwrap();
                assert_eq!(a as f64 * unit, x);
                assert_eq!(b, 0);
                assert_eq!(post(x, x, Buy), Some(0.));
            }
        }
    }

    #[test]
    fn checked_machine_boundaries() {
        let max = u128::MAX;
        assert_eq!(settlement::net_amount(max, 1, true), None);
        assert_eq!(settlement::post_amount(max, 1, false), None);
        assert_eq!(settlement::post_amount(max, max, true), Some(0));
        assert_eq!(settlement::fill_delta(max - 1, max, max), Some(1));
        assert_eq!(settlement::add_fill(max, 1, max), None);
        assert!(settlement::accepts_rounding(0, max, max - 1, 1));
        assert!(!settlement::accepts_rounding(max, max - 1, max, 1));
        assert!(!settlement::accepts_rounding(0, max, max - 2, 1));
    }

    #[test]
    fn callback_sums_only_exact_decimals_as_ticks() {
        assert_eq!(accumulate(0.1, 0.2, 0.3), Some(0.3));
        assert_eq!(accumulate(0.1, 0.2_f64.next_up(), 0.3), None);
        assert_eq!(accumulate(1., 1e-9, 1.), None);
        assert_eq!(accumulate(0., 0., 1.), None);
        assert_eq!(position_after(0.3, 0.2, Sell), Some(0.1));
        assert_eq!(position_after(-0.1, 0.2, Sell), Some(-0.3));
        assert_eq!(position_after(-0.3, 0.3, Buy), Some(0.));
        assert_eq!(position_after(1e20, 1., Sell), None);
        for n in [1, 21, MAX_TICKS - 1, MAX_TICKS] {
            assert_eq!(ticks(n as f64 / TICKS), Some(n));
        }
        let mut total = 0.;
        for _ in 0..10 {
            total = accumulate(total, 0.1, 1.).unwrap();
        }
        assert_eq!(total, 1.);
    }
}
