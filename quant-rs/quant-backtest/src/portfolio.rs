//! Stateful bar replay shared by the portfolio and walk-forward entry points.

use crate::{
    cagr_metric, sharpe_ratio, AssetAttribution, PortfolioBacktestConfig, PortfolioBacktestResult,
};
use std::ops::Range;

/// Inputs at a rebalance. The allocator never sees the return it is about to earn.
pub struct AllocationInput<'a> {
    /// Index in the full dataset of the first return held after this decision.
    pub bar: usize,
    /// True only on a walk-forward test path. Calendar indices can overlap
    /// expanding training windows, so the phase cannot be inferred from bar.
    pub out_of_sample: bool,
    /// Row-major returns from the start of the training window up to (excluding) bar.
    pub history: &'a [f64],
    /// Scores known at the preceding bar's close.
    pub signals: &'a [f64],
    /// Actual drifted asset weights before trading. Uninvested weight is cash.
    pub weights: &'a [f64],
}

impl<'a> AllocationInput<'a> {
    /// Construct the exact slices seen by a policy. The return for `bar`
    /// and the score computed at the close of `bar` are both unavailable.
    fn at_bar(
        bar: usize,
        out_of_sample: bool,
        history_start: usize,
        returns: &'a [f64],
        signals: &'a [f64],
        weights: &'a [f64],
    ) -> Option<Self> {
        if history_start >= bar {
            return None;
        }
        let n = weights.len();
        let row = bar * n;
        Some(Self {
            bar,
            out_of_sample,
            history: &returns[history_start * n..row],
            signals: &signals[row - n..row],
            weights,
        })
    }
}

/// Original long-only allocation. No positive conviction means no trade.
pub(crate) fn positive_scores(input: AllocationInput<'_>) -> Result<Vec<f64>, String> {
    let total: f64 = input.signals.iter().map(|s| s.max(0.0)).sum();
    if !total.is_finite() {
        return Err("overflow normalizing signal scores".into());
    }
    if total <= 1e-12 {
        return Ok(input.weights.to_vec());
    }
    Ok(input.signals.iter().map(|s| s.max(0.0) / total).collect())
}

/// Training and standalone runs begin in cash. A test path uses the prior
/// close for its opening decision. A one-bar training run ends before
/// the first scheduled trade.
fn first_trade_bar(
    bars: &Range<usize>,
    panel_len: usize,
    out_of_sample: bool,
) -> Result<usize, &'static str> {
    if bars.is_empty() || bars.end > panel_len {
        return Err("replay range must be nonempty and within the return panel");
    }
    if out_of_sample && bars.start == 0 {
        return Err("a test path requires a prior signal before its first bar");
    }
    Ok(bars.start + usize::from(!out_of_sample))
}

pub(crate) struct Replay<'a> {
    symbols: &'a [String],
    returns: &'a [f64],
    signals: &'a [f64],
    config: &'a PortfolioBacktestConfig,
}

impl<'a> Replay<'a> {
    pub fn new(
        symbols: &'a [String],
        returns: &'a [f64],
        signals: &'a [f64],
        config: &'a PortfolioBacktestConfig,
    ) -> Result<Self, String> {
        if symbols.is_empty()
            || returns.is_empty()
            || !returns.len().is_multiple_of(symbols.len())
            || signals.len() != returns.len()
        {
            return Err(
                "expected non-empty returns and signals of identical bars × assets shape".into(),
            );
        }
        if config.rebalance_every == 0
            || !config.initial_capital.is_finite()
            || config.initial_capital <= 0.0
            || !(0.0..1.0).contains(&config.commission_pct)
        {
            return Err(
                "expected positive rebalance interval and capital, and commission in [0, 1)".into(),
            );
        }
        for (i, (&ret, &score)) in returns.iter().zip(signals).enumerate() {
            if !ret.is_finite() || ret < -1.0 || !score.is_finite() {
                return Err(format!(
                    "invalid return or score for {} at bar {}",
                    symbols[i % symbols.len()],
                    i / symbols.len()
                ));
            }
        }
        Ok(Self {
            symbols,
            returns,
            signals,
            config,
        })
    }

    pub fn n_bars(&self) -> usize {
        self.returns.len() / self.symbols.len()
    }

    /// Replay one uninterrupted portfolio. A reporting boundary changes the
    /// allocator's history window, never the existing holdings or trading clock.
    pub fn run(
        &self,
        bars: Range<usize>,
        out_of_sample: bool,
        history_start: impl Fn(usize) -> usize,
        allocate: &impl Fn(AllocationInput<'_>) -> Result<Vec<f64>, String>,
    ) -> Result<PortfolioBacktestResult, String> {
        let first_trade = first_trade_bar(&bars, self.n_bars(), out_of_sample)?;
        let cfg = self.config;
        let n = self.symbols.len();
        let len = bars.len();
        let mut weights = vec![0.0; n];
        let mut assets: Vec<_> = self
            .symbols
            .iter()
            .map(|symbol| AssetAttribution {
                symbol: symbol.clone(),
                weight_series: Vec::with_capacity(len),
                return_contribution: Vec::with_capacity(len),
                total_contribution: 0.0,
            })
            .collect();
        let mut net_returns = Vec::with_capacity(len);
        let mut equity_curve = Vec::with_capacity(len);
        let mut drawdown_curve = Vec::with_capacity(len);
        let mut turnover = vec![0.0; len];
        let mut commission = vec![0.0; len];
        let mut n_rebalances = 0;
        let mut equity = cfg.initial_capital;
        let mut peak = equity;
        let mut max_drawdown = 0.0_f64;

        for (i, bar) in bars.enumerate() {
            let row = bar * n;
            if equity > 0.0
                && bar >= first_trade
                && (bar - first_trade).is_multiple_of(cfg.rebalance_every)
            {
                let input = AllocationInput::at_bar(
                    bar,
                    out_of_sample,
                    history_start(bar),
                    self.returns,
                    self.signals,
                    &weights,
                )
                .ok_or_else(|| format!("missing prior observations at bar {bar}"))?;
                let target =
                    allocate(input).map_err(|e| format!("allocation at bar {bar}: {e}"))?;
                if target.len() != n
                    || target.iter().any(|w| !w.is_finite() || *w < 0.0)
                    || target.iter().sum::<f64>() > 1.0 + 1e-10
                {
                    return Err(format!("invalid long-only target weights at bar {bar}"));
                }
                let traded = target
                    .iter()
                    .zip(&weights)
                    .map(|(w, held)| (w - held).abs())
                    .sum::<f64>();
                if traded > 1e-12 {
                    turnover[i] = traded / 2.0;
                    commission[i] = traded * cfg.commission_pct;
                    n_rebalances += 1;
                    weights = target;
                }
            }

            let returns = &self.returns[row..row + n];
            let mut gross = 0.0;
            for ((&weight, &ret), asset) in weights.iter().zip(returns).zip(&mut assets) {
                let contribution = weight * ret;
                gross += contribution;
                asset.weight_series.push(weight);
                asset.return_contribution.push(contribution);
                asset.total_contribution += contribution;
            }
            // Convention: proportional costs deducted pro rata at bar end,
            // leaving relative weights unchanged. Zero NAV is absorbing.
            let net = (gross - commission[i]).max(-1.0);
            equity *= 1.0 + net;
            if !equity.is_finite() {
                return Err(format!("equity overflow at bar {bar}"));
            }
            peak = peak.max(equity);
            let drawdown = (equity - peak) / peak;
            max_drawdown = max_drawdown.max(-drawdown);
            equity_curve.push(equity);
            net_returns.push(net);
            drawdown_curve.push(drawdown);
            if equity > 0.0 {
                for (w, &ret) in weights.iter_mut().zip(returns) {
                    *w *= (1.0 + ret) / (1.0 + gross);
                }
            } else {
                weights.fill(0.0);
            }
        }

        Ok(PortfolioBacktestResult {
            sharpe_ratio: sharpe_ratio(&net_returns),
            max_drawdown,
            cagr: cagr_metric(cfg.initial_capital, equity, len),
            total_return: equity / cfg.initial_capital - 1.0,
            avg_turnover: turnover.iter().sum::<f64>() / n_rebalances.max(1) as f64,
            n_rebalances,
            equity_curve,
            drawdown_curve,
            net_returns,
            turnover,
            commission,
            asset_attribution: assets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_replay_rejects_invalid_bars_and_missing_prior_observations() {
        let config = PortfolioBacktestConfig {
            rebalance_every: 1,
            commission_pct: 0.,
            ..PortfolioBacktestConfig::default()
        };
        let names = ["A".to_string()];
        let replay = Replay::new(&names, &[0.1; 3], &[1.; 3], &config).unwrap();
        let run = |bars, test, history: fn(usize) -> usize| {
            replay.run(bars, test, history, &positive_scores)
        };
        for bars in [0..0, 3..3, 0..4, usize::MAX..usize::MAX] {
            assert!(run(bars, false, |_| panic!("invalid range reached history")).is_err());
        }
        assert!(run(0..3, true, |_| 0).is_err());
        assert!(run(1..3, true, |bar| bar).is_err());
        assert!(run(1..3, true, |bar| bar + 1).is_err());
        // Check again on later trades, even after a valid opening decision.
        assert!(run(1..3, true, |bar| if bar == 1 { 0 } else { 3 }).is_err());

        let train = run(0..1, false, |_| panic!("no signal yet")).unwrap();
        assert_eq!(train.net_returns, [0.]);
        let test = run(1..2, true, |_| 0).unwrap();
        assert_eq!(test.net_returns, [0.1]);
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Check raw usize bounds before any history callback or vector allocation.
    #[kani::proof]
    fn valid_replay_range_bounds_the_first_trade() {
        let start: usize = kani::any();
        let end: usize = kani::any();
        let panel_len: usize = kani::any();
        let test: bool = kani::any();
        let first = first_trade_bar(&(start..end), panel_len, test);
        let in_panel = start < end && end <= panel_len;
        assert!(first.is_ok() == (in_panel && (!test || start > 0)));
        kani::cover!(start < end && end > panel_len, "outside panel");
        kani::cover!(in_panel && test && start == 0, "no previous test signal");
        if let Ok(bar) = first {
            assert!(bar > 0 && bar <= end && end <= panel_len);
            assert!(if test { bar == start } else { bar - 1 == start });
            kani::cover!(test && start == 90 && bar < end, "opening test trade");
            kani::cover!(
                !test && bar == end && end == usize::MAX,
                "one-bar training at upper bound"
            );
        }
    }

    /// Arbitrary bit patterns in six bars × one to three assets, including
    /// arbitrary changes to current and future bars. Compare individual
    /// elements by bits so even special floating-point values are covered.
    #[kani::proof]
    fn policy_sees_only_prior_returns_and_last_closed_signal() {
        let n = usize::from(kani::any::<u8>());
        let bar = usize::from(kani::any::<u8>());
        let start = usize::from(kani::any::<u8>());
        kani::assume(n > 0 && n <= 3 && bar < 6);
        let returns: [f64; 18] = kani::any();
        let scores: [f64; 18] = kani::any();
        let weights = [0.; 3];
        let phase = kani::any();
        let input = AllocationInput::at_bar(
            bar,
            phase,
            start,
            &returns[..6 * n],
            &scores[..6 * n],
            &weights[..n],
        );
        assert!(input.is_some() == (start < bar));
        let Some(input) = input else { return };
        assert!(input.bar == bar && input.out_of_sample == phase);
        assert!(input.history.len() == (bar - start) * n);
        assert!(input.signals.len() == n);
        let k = usize::from(kani::any::<u8>());
        let j = usize::from(kani::any::<u8>());
        kani::assume(k < input.history.len() && j < n);
        assert!(input.history[k].to_bits() == returns[start * n + k].to_bits());
        assert!(input.signals[j].to_bits() == scores[(bar - 1) * n + j].to_bits());
        kani::cover!(bar == 1 && n == 1, "first possible trade");
        kani::cover!(
            bar == 5 && start > 0 && n == 3 && j == 2,
            "rolling final trade"
        );
    }
}
