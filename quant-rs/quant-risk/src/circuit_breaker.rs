//! Drawdown-based circuit breaker.

/// Halts at or above the drawdown threshold. Invalid risk inputs also halt trading.
#[derive(Debug, Clone)]
pub struct DrawdownCircuitBreaker {
    pub max_drawdown_fraction: f64,
}

impl DrawdownCircuitBreaker {
    pub fn new(max_drawdown_fraction: f64) -> Self {
        assert!(
            max_drawdown_fraction > 0.0 && max_drawdown_fraction < 1.0,
            "max_drawdown_fraction must be in (0, 1)"
        );
        Self {
            max_drawdown_fraction,
        }
    }

    /// Returns `true` if trading should be halted.
    ///
    /// `peak`: all-time high portfolio value.
    /// `current`: current portfolio value.
    pub fn is_tripped(&self, peak: f64, current: f64) -> bool {
        if !(self.max_drawdown_fraction > 0.0 && self.max_drawdown_fraction < 1.0) {
            return true;
        }
        self.checked_drawdown(peak, current)
            .is_none_or(|dd| dd >= self.max_drawdown_fraction)
    }

    /// Fraction off the high-water mark for a non-leveraged account.
    /// Invalid marks are unavailable. Zero equity is a complete loss.
    pub fn checked_drawdown(&self, peak: f64, current: f64) -> Option<f64> {
        if !peak.is_finite() || peak <= 0. || !current.is_finite() || current < 0. {
            None
        } else if current >= peak {
            Some(0.)
        } else {
            Some((peak - current) / peak)
        }
    }

    /// Compatibility accessor. Returns NaN for an unavailable measurement.
    /// Use `checked_drawdown` for decisions or reporting.
    pub fn drawdown(&self, peak: f64, current: f64) -> f64 {
        self.checked_drawdown(peak, current).unwrap_or(f64::NAN)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_not_tripped_within_limit() {
        let cb = DrawdownCircuitBreaker::new(0.10);
        assert!(!cb.is_tripped(1_000_000.0, 950_000.0)); // 5% drawdown < 10%
    }

    #[test]
    fn test_tripped_at_limit() {
        let cb = DrawdownCircuitBreaker::new(0.10);
        assert!(cb.is_tripped(1_000_000.0, 900_000.0)); // 10% drawdown = limit
    }

    #[test]
    fn test_tripped_beyond_limit() {
        let cb = DrawdownCircuitBreaker::new(0.10);
        assert!(cb.is_tripped(1_000_000.0, 800_000.0)); // 20% > 10%
    }

    #[test]
    fn test_drawdown_calculation() {
        let cb = DrawdownCircuitBreaker::new(0.20);
        let dd = cb.drawdown(1_000_000.0, 900_000.0);
        assert!((dd - 0.10).abs() < 1e-9);
    }

    #[test]
    fn invalid_measurement_halts() {
        let cb = DrawdownCircuitBreaker::new(0.10);
        // Kani produced +inf as a counterexample against the original implementation.
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0., -1.] {
            assert!(cb.is_tripped(bad, 100.));
            assert!(cb.is_tripped(100., bad));
        }
        assert_eq!(cb.checked_drawdown(100., 0.), Some(1.));
    }

    #[test]
    fn unavailable_drawdown_is_not_a_measured_zero() {
        let cb = DrawdownCircuitBreaker::new(0.10);
        assert_eq!(cb.checked_drawdown(0.0, 500_000.0), None);
        assert!(cb.drawdown(0.0, 500_000.0).is_nan());
    }

    #[test]
    fn test_drawdown_current_above_peak_clamps_to_zero() {
        let cb = DrawdownCircuitBreaker::new(0.10);
        // current > peak — no drawdown, should clamp to 0
        assert_eq!(cb.drawdown(900_000.0, 1_000_000.0), 0.0);
    }
}
