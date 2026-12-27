//! The shared signal definition for paper decisions, causal replays and API diagnostics.
use super::{
    bollinger_reversion_signal, mean_reversion_signal, momentum_signal, trend_following_signal,
};
use quant_features as qf;
use quant_portfolio::alpha::{AlphaCombiner, CombinationMethod, SignalInput};

pub const WARMUP: usize = 50;
pub const DEFAULT_SIGNALS: &str = "momentum,mean_reversion,trend";

#[derive(Debug, Default, Clone)]
pub struct SignalFilter {
    pub momentum: bool,
    pub mean_reversion: bool,
    pub bollinger: bool,
    pub trend_following: bool,
}

impl SignalFilter {
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut flags = Self::default();
        for signal in s.split(',').map(str::trim) {
            let flag = match signal.to_ascii_lowercase().as_str() {
                "momentum" => &mut flags.momentum,
                "mean_reversion" => &mut flags.mean_reversion,
                "bollinger" => &mut flags.bollinger,
                "trend" | "trend_following" => &mut flags.trend_following,
                _ => return Err(format!("unknown signal '{signal}', expected momentum, mean_reversion, bollinger or trend")),
            };
            if *flag {
                return Err(format!("duplicate signal '{signal}'"));
            }
            *flag = true;
        }
        if flags.bollinger && flags.mean_reversion {
            return Err("choose either bollinger (close) or mean_reversion (legacy proxy)".into());
        }
        Ok(flags)
    }
}

#[derive(Debug, Clone)]
pub struct SignalDecomposition {
    pub momentum: (f64, f64),
    /// One selected mean-reversion model, if enabled.
    pub mean_reversion: (f64, f64),
    pub trend_following: (f64, f64),
    pub combined_alpha: f64,
}

/// All kernels use only current and earlier prices. Reusing these vectors
/// for every prefix avoids quadratic work on expanding histories.
pub struct Indicators<'a> {
    prices: &'a [f64],
    returns: Vec<f64>,
    rsi: Vec<f64>,
    mid: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
    hist: Vec<f64>,
    fast: Vec<f64>,
    slow: Vec<f64>,
}

impl<'a> Indicators<'a> {
    pub fn new(prices: &'a [f64]) -> Self {
        Self {
            prices,
            returns: qf::returns(prices),
            rsi: qf::rsi(prices, 14),
            mid: qf::bb_mid(prices, 20),
            upper: qf::bb_upper(prices, 20, 2.0),
            lower: qf::bb_lower(prices, 20, 2.0),
            hist: qf::macd_histogram(prices, 12, 26, 9),
            fast: qf::ema(prices, 12),
            slow: qf::ema(prices, 26),
        }
    }

    pub fn latest_rsi(&self) -> Option<f64> {
        self.rsi.last().copied().filter(|v| v.is_finite())
    }

    pub fn at(&self, t: usize, filter: &SignalFilter) -> Option<SignalDecomposition> {
        if t >= self.prices.len() || t < WARMUP - 1 {
            return None;
        }
        let end = t + 1;
        let recent = end - 20..end;
        let mut inputs = Vec::with_capacity(3);
        let mut add = |key: &str, (score, confidence, target_position)| {
            inputs.push(SignalInput {
                signal_name: key.into(),
                score,
                confidence,
                target_position,
            });
            (score, confidence)
        };
        let momentum = if filter.momentum {
            add(
                "momentum",
                momentum_signal(&self.rsi[..end], &self.returns[recent.clone()], 20, 0.02),
            )
        } else {
            (0., 0.)
        };
        let mean_reversion = if filter.bollinger {
            add(
                "bollinger",
                bollinger_reversion_signal(
                    self.prices[t],
                    self.mid[t],
                    self.upper[t],
                    self.lower[t],
                ),
            )
        } else if filter.mean_reversion {
            add(
                "mean_reversion",
                mean_reversion_signal(
                    &self.mid[..end],
                    &self.upper[..end],
                    &self.lower[..end],
                    &self.returns[..end],
                    2.,
                ),
            )
        } else {
            (0., 0.)
        };
        let trend_following = if filter.trend_following {
            add(
                "trend_following",
                trend_following_signal(&self.hist[recent], &self.fast[..end], &self.slow[..end]),
            )
        } else {
            (0., 0.)
        };
        let combined_alpha = AlphaCombiner::new(CombinationMethod::ConvictionWeighted, None)
            .combine("_", &inputs)
            .target_position;
        Some(SignalDecomposition {
            momentum,
            mean_reversion,
            trend_following,
            combined_alpha,
        })
    }
}

pub fn compute_symbol_alpha(prices: &[f64], filter: &SignalFilter) -> Option<SignalDecomposition> {
    if prices.len() < WARMUP {
        return None;
    }
    Indicators::new(prices).at(prices.len() - 1, filter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_above_top_band_is_negative_even_after_a_down_day() {
        let mut prices = vec![100.; 48];
        prices.extend([110., 109.]);
        let value = |name| {
            compute_symbol_alpha(&prices, &SignalFilter::parse(name).unwrap())
                .unwrap()
                .combined_alpha
        };
        assert!(value("mean_reversion") > 0.);
        assert_eq!(value("bollinger"), -1.);
        assert!(SignalFilter::parse("mean_reversion,bollinger").is_err());
    }

    #[test]
    fn prefix_decisions_cannot_use_future_prices() {
        let mut prices: Vec<_> = (1..130)
            .map(|i| 100. + (i as f64 * 0.33).sin() * 6.)
            .collect();
        prices.extend([1000., 2.]);
        let indicators = Indicators::new(&prices);
        for name in [DEFAULT_SIGNALS, "bollinger", "momentum,bollinger,trend"] {
            let filter = SignalFilter::parse(name).unwrap();
            assert!(indicators.at(48, &filter).is_none());
            for t in 49..prices.len() {
                let prefix = compute_symbol_alpha(&prices[..=t], &filter).unwrap();
                assert!(
                    (prefix.combined_alpha - indicators.at(t, &filter).unwrap().combined_alpha)
                        .abs()
                        < 1e-12
                );
            }
        }
    }
}
