//! Expanding walk-forward back-test engine for CRO gate validation.
//!
//! Signal-agnostic: callers pre-compute a flat row-major signal matrix
//! (same shape as the returns matrix). One OOS book carries holdings,
//! trading cadence, fees and the high-water mark through every fold.
//! Per-fold windows are diagnostics only.
//!
//! # Configuration defaults (QUA-85 / QUA-92 gate spec)
//! | param | value | meaning |
//! |-------|-------|---------|
//! | `is_days`   | 90  | initial in-sample bars |
//! | `oos_days`  | 30  | out-of-sample bars per fold |
//! | `step_days` | 30  | IS grows by this per fold (expanding) |
//! | `n_folds`   | 64  | maximum folds |
//! | `expanding` | true | anchored IS start (vs rolling) |

use crate::{
    portfolio::{positive_scores, Replay},
    profit_factor, sharpe_ratio, AllocationInput, PortfolioBacktestConfig, PortfolioBacktestResult,
};

// ── Configuration ─────────────────────────────────────────────────────────────

/// Walk-forward engine configuration.
#[derive(Debug, Clone)]
pub struct WalkForwardConfig {
    /// Initial in-sample window length in bars.
    pub is_days: usize,
    /// Out-of-sample window per fold in bars.
    pub oos_days: usize,
    /// Bars added to the IS window on each fold step.
    pub step_days: usize,
    /// If `true`, IS start is anchored at bar 0 (expanding).
    /// If `false`, IS window is a fixed-length rolling window.
    pub expanding: bool,
    /// Maximum number of folds to evaluate.
    pub n_folds: usize,
}

impl Default for WalkForwardConfig {
    fn default() -> Self {
        Self {
            is_days: 90,
            oos_days: 30,
            step_days: 30,
            expanding: true,
            n_folds: 64,
        }
    }
}

// ── Fold index ────────────────────────────────────────────────────────────────

/// Bar-index ranges for a single walk-forward fold.
#[derive(Debug, Clone)]
pub struct WalkForwardFold {
    /// Zero-based fold index.
    pub fold_idx: usize,
    /// IS window: `[is_start, is_end)`.
    pub is_start: usize,
    /// IS window end (exclusive).
    pub is_end: usize,
    /// OOS window: `[oos_start, oos_end)`.
    pub oos_start: usize,
    /// OOS window end (exclusive).
    pub oos_end: usize,
}

// ── Per-fold results ──────────────────────────────────────────────────────────

/// Metrics for one fold.
#[derive(Debug, Clone)]
pub struct WalkForwardFoldResult {
    /// Zero-based fold index.
    pub fold_idx: usize,
    /// Annualised Sharpe on the IS window.
    pub is_sharpe: f64,
    /// Annualised Sharpe on the OOS window.
    pub oos_sharpe: f64,
    /// Profit factor (gross win / gross loss) on OOS bar returns.
    /// Infinite when there are winners but no losses.
    pub oos_profit_factor: f64,
    /// Maximum local decline, starting from the NAV immediately before this fold.
    pub oos_max_drawdown: f64,
    /// Walk Forward Efficiency ratio = `oos_sharpe / is_sharpe`.
    /// `NaN` when `is_sharpe ≤ 0` (undefined).
    pub wfe_ratio: f64,
}

// ── Aggregate results ─────────────────────────────────────────────────────────

/// Fold diagnostics and the investable sequence of OOS bar returns.
#[derive(Debug)]
pub struct WalkForwardResult {
    pub folds: Vec<WalkForwardFoldResult>,
    /// Number of full folds available, bounded by `config.n_folds`.
    pub n_folds_completed: usize,
    /// First OOS return index in the original timeline.
    pub oos_start: usize,
    /// One entry per OOS bar in chronological order.
    pub oos_path: PortfolioBacktestResult,
    /// Annualised Sharpe on the full OOS net return stream.
    pub oos_sharpe: f64,
    /// Sum of positive OOS net returns divided by absolute sum of losses.
    pub oos_profit_factor: f64,
    /// Continuous peak-to-trough loss, including declines that span folds.
    pub oos_max_drawdown: f64,
    /// Worst drawdown after resetting only the peak at each fold, for comparison.
    pub worst_fold_drawdown: f64,
    /// Mean OOS/IS Sharpe ratio over folds with positive IS Sharpe. NaN if unavailable.
    pub wfe: f64,
    pub wfe_valid_folds: usize,
}

impl WalkForwardConfig {
    /// The engine needs disjoint, adjacent test windows to measure one path.
    pub fn validate(&self) -> Result<(), String> {
        if self.is_days == 0 || self.oos_days == 0 || self.step_days == 0 || self.n_folds == 0 {
            return Err("IS, OOS, step and number of folds must all be positive".into());
        }
        if self.step_days != self.oos_days {
            return Err("step_days must equal oos_days for continuous OOS replay. \
                 Overlapping or gapped windows are unsupported"
                .into());
        }
        self.is_days
            .checked_add(self.oos_days)
            .ok_or("IS + OOS window length overflow")?;
        Ok(())
    }

    fn fold_count(&self, total_bars: usize) -> usize {
        if self.validate().is_err() {
            return 0;
        }
        let available = total_bars.saturating_sub(self.is_days) / self.oos_days;
        available.min(self.n_folds)
    }

    /// Called only for indices below fold_count(total_bars).
    fn window(&self, fold_idx: usize) -> WalkForwardFold {
        let offset = fold_idx * self.step_days;
        let is_end = self.is_days + offset;
        WalkForwardFold {
            fold_idx,
            is_start: if self.expanding { 0 } else { offset },
            is_end,
            oos_start: is_end,
            oos_end: is_end + self.oos_days,
        }
    }

    fn fold_for_oos_bar(&self, bar: usize) -> usize {
        (bar - self.is_days) / self.oos_days
    }
}

/// Return full, adjacent folds, bounded by available data. Invalid configuration
/// yields no folds. Call `config.validate()` for a diagnostic.
pub fn generate_folds(total_bars: usize, config: &WalkForwardConfig) -> Vec<WalkForwardFold> {
    (0..config.fold_count(total_bars))
        .map(|fold_idx| config.window(fold_idx))
        .collect()
}

/// Run a walk-forward backtest, normalising positive scores at rebalance.
/// Use `try_run_walk_forward` to handle invalid inputs without panicking.
///
/// # Panics
/// Panics if inputs are invalid or a complete fold cannot be formed.
pub fn run_walk_forward(
    symbols: &[String],
    returns: &[f64],
    signals: &[f64],
    config: &WalkForwardConfig,
    bt_config: &PortfolioBacktestConfig,
) -> WalkForwardResult {
    try_run_walk_forward(symbols, returns, signals, config, bt_config)
        .expect("invalid walk-forward replay")
}

/// Checked version of `run_walk_forward`.
pub fn try_run_walk_forward(
    symbols: &[String],
    returns: &[f64],
    signals: &[f64],
    config: &WalkForwardConfig,
    bt_config: &PortfolioBacktestConfig,
) -> Result<WalkForwardResult, String> {
    try_run_walk_forward_with_allocator(
        symbols,
        returns,
        signals,
        config,
        bt_config,
        positive_scores,
    )
}

/// Run a deterministic policy on row-major return and signal matrices. Scores
/// must have been computed causally by the caller. Allocation sees only prior
/// bars and must be a pure function of its inputs. Return the current weights
/// during warmup. Long-only targets may reserve cash by summing to less than 1.
///
/// The first OOS trade uses the last training bar's signal. Thereafter the
/// rebalance clock is anchored to the first OOS bar, independently of folds.
/// In-sample runs for WFE diagnostics are isolated from the test portfolio.
pub fn try_run_walk_forward_with_allocator(
    symbols: &[String],
    returns: &[f64],
    signals: &[f64],
    config: &WalkForwardConfig,
    bt_config: &PortfolioBacktestConfig,
    allocate: impl Fn(AllocationInput<'_>) -> Result<Vec<f64>, String>,
) -> Result<WalkForwardResult, String> {
    config.validate()?;
    let replay = Replay::new(symbols, returns, signals, bt_config)?;
    let windows = generate_folds(replay.n_bars(), config);
    let last = windows.last().ok_or_else(|| {
        format!(
            "insufficient data for one complete fold: got {} bars, need {}",
            replay.n_bars(),
            config.is_days + config.oos_days
        )
    })?;
    let oos_start = config.is_days;
    let oos_path = replay.run(
        oos_start..last.oos_end,
        true,
        |bar| windows[config.fold_for_oos_bar(bar)].is_start,
        &allocate,
    )?;

    // Every expanding IS window is a prefix of the final IS window. Replay it
    // once, avoiding repeated model fits on identical inputs.
    let expanding_returns = if config.expanding {
        Some(
            replay
                .run(0..last.is_end, false, |_| 0, &allocate)?
                .net_returns,
        )
    } else {
        None
    };
    let mut folds = Vec::with_capacity(windows.len());
    let mut worst_fold_drawdown = 0.0_f64;
    let mut wfe_sum = 0.0;
    let mut wfe_valid_folds = 0;
    let mut prior_equity = bt_config.initial_capital;
    for fold in windows {
        let is_sharpe = match &expanding_returns {
            Some(rets) => sharpe_ratio(&rets[..fold.is_end]),
            None => {
                replay
                    .run(
                        fold.is_start..fold.is_end,
                        false,
                        |_| fold.is_start,
                        &allocate,
                    )?
                    .sharpe_ratio
            }
        };
        let range = (fold.oos_start - oos_start)..(fold.oos_end - oos_start);
        let rets = &oos_path.net_returns[range.clone()];
        let oos_sharpe = sharpe_ratio(rets);
        let wfe_ratio = if is_sharpe > 0.0 {
            oos_sharpe / is_sharpe
        } else {
            f64::NAN
        };
        if wfe_ratio.is_finite() {
            wfe_sum += wfe_ratio;
            wfe_valid_folds += 1;
        }
        // The opening NAV is part of local peak detection. In particular, a
        // loss on the first day of a fold must not disappear from diagnostics.
        let mut peak = prior_equity;
        let mut local_dd = 0.0_f64;
        for &equity in &oos_path.equity_curve[range] {
            peak = peak.max(equity);
            if peak > 0.0 {
                local_dd = local_dd.max((peak - equity) / peak);
            }
            prior_equity = equity;
        }
        worst_fold_drawdown = worst_fold_drawdown.max(local_dd);
        folds.push(WalkForwardFoldResult {
            fold_idx: fold.fold_idx,
            is_sharpe,
            oos_sharpe,
            oos_profit_factor: profit_factor(rets),
            oos_max_drawdown: local_dd,
            wfe_ratio,
        });
    }
    Ok(WalkForwardResult {
        n_folds_completed: folds.len(),
        folds,
        oos_start,
        oos_sharpe: oos_path.sharpe_ratio,
        oos_profit_factor: profit_factor(&oos_path.net_returns),
        oos_max_drawdown: oos_path.max_drawdown,
        oos_path,
        worst_fold_drawdown,
        wfe: if wfe_valid_folds == 0 {
            f64::NAN
        } else {
            wfe_sum / wfe_valid_folds as f64
        },
        wfe_valid_folds,
    })
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_prices(n: usize, drift: f64) -> Vec<f64> {
        let mut p = vec![100.0_f64];
        for i in 1..n {
            p.push(p[i - 1] * (1.0 + drift + (i as f64 * 0.001).sin() * 0.01));
        }
        p
    }

    fn prices_to_returns(prices: &[f64]) -> Vec<f64> {
        prices.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect()
    }

    #[test]
    fn generate_folds_count() {
        // 90 IS + 30 OOS = 120; step=30; 64 folds requested.
        // total = 90 + 64*30 = 2010 bars → all 64 fit.
        // Use total = 500; folds until oos_end > 500.
        // fold 0: IS=[0,90), OOS=[90,120)  oos_end=120 ≤ 500 ✓
        // fold k: oos_end = 90 + 30k + 30 = 120+30k
        //         fits while 120+30k ≤ 500 → k ≤ 12.67 → 13 folds (k=0..12)
        let config = WalkForwardConfig {
            is_days: 90,
            oos_days: 30,
            step_days: 30,
            expanding: true,
            n_folds: 64,
        };
        let folds = generate_folds(500, &config);
        assert_eq!(folds.len(), 13);
    }

    #[test]
    fn folds_no_overlap_expanding() {
        let config = WalkForwardConfig::default();
        let folds = generate_folds(500, &config);
        for f in &folds {
            assert!(f.is_start < f.is_end);
            assert_eq!(f.oos_start, f.is_end);
            assert!(f.oos_start < f.oos_end);
        }
        // Consecutive OOS windows are contiguous.
        for w in folds.windows(2) {
            assert_eq!(w[1].oos_start, w[0].oos_end);
        }
    }

    #[test]
    fn run_walk_forward_basic() {
        // Single asset, trending up → expect positive OOS Sharpe.
        let prices = flat_prices(600, 0.001);
        let rets = prices_to_returns(&prices);
        let n = rets.len(); // 599 bars
        let symbols = vec!["ASSET".to_string()];
        // Signal = always 1.0 (long).
        let signals = vec![1.0_f64; n];
        let config = WalkForwardConfig {
            is_days: 90,
            oos_days: 30,
            step_days: 30,
            expanding: true,
            n_folds: 10,
        };
        let bt = PortfolioBacktestConfig::default();
        let result = run_walk_forward(&symbols, &rets, &signals, &config, &bt);
        assert!(result.n_folds_completed > 0);
        assert!(result.oos_sharpe > 0.0, "uptrend → positive OOS Sharpe");
        assert!(result.oos_max_drawdown >= 0.0);
        assert!(result.oos_profit_factor > 0.0);
    }

    #[test]
    fn run_walk_forward_zero_signal() {
        // Signal = 0 everywhere → no positions → returns ≈ 0 → Sharpe = 0.
        let prices = flat_prices(600, 0.001);
        let rets = prices_to_returns(&prices);
        let n = rets.len();
        let symbols = vec!["A".to_string()];
        let signals = vec![0.0_f64; n];
        let config = WalkForwardConfig::default();
        let bt = PortfolioBacktestConfig::default();
        let result = run_walk_forward(&symbols, &rets, &signals, &config, &bt);
        // Zero signal → portfolio stays in cash → all OOS returns ≈ -commission or 0.
        // Sharpe should be ≤ 0.
        assert!(result.oos_sharpe <= 0.01);
    }

    #[test]
    fn wfe_defined_when_is_sharpe_positive() {
        let prices = flat_prices(600, 0.001);
        let rets = prices_to_returns(&prices);
        let n = rets.len();
        let symbols = vec!["A".to_string()];
        let signals = vec![1.0_f64; n];
        let config = WalkForwardConfig::default();
        let bt = PortfolioBacktestConfig::default();
        let result = run_walk_forward(&symbols, &rets, &signals, &config, &bt);
        // WFE should be defined (finite) given positive IS Sharpe.
        let defined_folds = result
            .folds
            .iter()
            .filter(|f| f.wfe_ratio.is_finite())
            .count();
        assert!(defined_folds > 0);
    }
}

#[cfg(kani)]
mod proofs;
