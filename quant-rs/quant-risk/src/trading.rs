//! Pure checks shared by the paper runner and the verification harnesses.

/// Latched reasons for prohibiting new orders. A hard stop needs manual reset.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TradingHalt {
    Clear,
    Daily,
    Drawdown,
}

impl TradingHalt {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Clear => "none",
            Self::Daily => "daily",
            Self::Drawdown => "drawdown",
        }
    }

    pub fn from_record(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::Clear),
            "daily" => Some(Self::Daily),
            "drawdown" => Some(Self::Drawdown),
            _ => None,
        }
    }

    /// Resolve the prior latch and the latest measured risk. None is an
    /// invalid decision, never approval. Check the hard stop first.
    pub fn next(
        self,
        same_session: bool,
        drawdown: f64,
        daily_return: f64,
        max_drawdown: f64,
        daily_halt: f64,
    ) -> Option<Self> {
        if !((0.0..=1.0).contains(&drawdown)
            && daily_return.is_finite()
            && daily_return >= -1.
            && max_drawdown > 0.
            && max_drawdown < 1.
            && daily_halt > -1.
            && daily_halt < 0.)
        {
            return None;
        }
        Some(if self == Self::Drawdown || drawdown >= max_drawdown {
            Self::Drawdown
        } else if (self == Self::Daily && same_session) || daily_return <= daily_halt {
            Self::Daily
        } else {
            Self::Clear
        })
    }
}

/// Never let a restart or a lower mark reduce the high-water mark.
pub fn updated_peak(previous: f64, nav: f64, day_start: f64) -> Option<f64> {
    if !previous.is_finite()
        || !nav.is_finite()
        || !day_start.is_finite()
        || previous <= 0.
        || nav < 0.
        || day_start <= 0.
    {
        return None;
    }
    Some(previous.max(nav).max(day_start))
}

/// Spend only settled funds and currently unoccupied exposure capacity.
/// No proceeds from unfilled sell orders enter the calculation.
pub fn buy_budget(cash: f64, buying_power: f64, headroom: f64) -> Option<f64> {
    if !cash.is_finite()
        || !buying_power.is_finite()
        || !headroom.is_finite()
        || cash < 0.
        || buying_power < 0.
    {
        return None;
    }
    Some(cash.min(buying_power).min(headroom.max(0.)))
}

/// Reserve a precomputed purchase debit (including estimated costs). If
/// floating-point precision would hide the entire debit, do not authorize it.
pub fn reserve_debit(available: f64, debit: f64) -> Option<f64> {
    if !available.is_finite() || !debit.is_finite() || debit <= 0. || debit > available {
        return None;
    }
    let remaining = available - debit;
    (remaining < available).then_some(remaining)
}

/// Long-only execution cannot borrow stock. Both arguments are shares.
pub fn sell_quantity(requested: f64, held: f64) -> Option<f64> {
    if !requested.is_finite() || !held.is_finite() || requested <= 0. || held <= 0. {
        return None;
    }
    Some(requested.min(held))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stop_precedence_and_record_recovery() {
        use TradingHalt::*;
        for state in [Clear, Daily, Drawdown] {
            assert_eq!(TradingHalt::from_record(state.as_str()), Some(state));
            assert_eq!(state.next(true, 0.2, -0.05, 0.2, -0.05), Some(Drawdown));
            assert_eq!(state.next(true, f64::NAN, 0., 0.2, -0.05), None);
        }
        assert_eq!(TradingHalt::from_record(""), None);
        assert_eq!(Daily.next(false, 0., 0., 0.2, -0.05), Some(Clear));
        assert_eq!(Daily.next(true, 0., 0., 0.2, -0.05), Some(Daily));
        assert_eq!(Clear.next(false, 0., -0.05, 0.2, -0.05), Some(Daily));
    }

    #[test]
    fn settled_funds_and_owned_shares_only() {
        assert_eq!(buy_budget(100., 25., 75.), Some(25.));
        assert_eq!(buy_budget(50., 45., -5.), Some(0.));
        assert_eq!(buy_budget(f64::NAN, 45., 5.), None);
        assert_eq!(sell_quantity(1.25, 0.2), Some(0.2));
        assert_eq!(sell_quantity(1., 0.), None);
        assert_eq!(updated_peak(100., 90., 110.), Some(110.));
    }
}
