//! Run two policies on exactly the same aligned panel. The reference allocator
//! remains available when the caller omits --optimizer.
use super::WfArgs;
use anyhow::{ensure, Result};
use quant_backtest::{
    paired::paired_block_interval, try_run_walk_forward_with_allocator, PortfolioBacktestConfig,
    WalkForwardConfig, WalkForwardResult,
};
use quant_portfolio::{estimate_covariance, OptimizationMethod};
use quant_signals::pipeline::{compute_symbol_alpha, SignalFilter, WARMUP};
use quant_strategy::allocation::Policy;
use serde_json::{json, Value};

pub(super) struct Panel<'a> {
    pub symbols: &'a [String],
    pub prices: &'a [f64],
    pub returns: &'a [f64],
    pub windows: &'a WalkForwardConfig,
    pub replay: &'a PortfolioBacktestConfig,
}

impl Panel<'_> {
    pub(super) fn simulate(
        &self,
        args: &WfArgs,
        method: OptimizationMethod,
        filter: &SignalFilter,
        match_exposure: Option<&WalkForwardResult>,
    ) -> Result<WalkForwardResult> {
        let policy = Policy {
            method,
            forecast: args.forecast,
            cost: args.commission,
        };
        policy.validate()?;
        let lookback = args.lookback_days;
        ensure!(
            (2..usize::MAX).contains(&lookback),
            "expected at least two prior returns"
        );
        ensure!(
            self.replay.rebalance_every > 0,
            "positive rebalance interval required"
        );
        let n = self.symbols.len();
        let mut scores = vec![0.; self.prices.len()];
        if method == OptimizationMethod::MeanVariance {
            // Only compute decision rows. The expanding training replay and
            // the OOS replay have separate clocks. No current-bar price is used.
            for bar in WARMUP..self.prices.len() / n {
                let scheduled = |first| {
                    bar >= first && (bar - first).is_multiple_of(self.replay.rebalance_every)
                };
                if self.windows.expanding && !scheduled(1) && !scheduled(self.windows.is_days) {
                    continue;
                }
                let start = bar.saturating_sub((lookback + 1).max(WARMUP));
                for j in 0..n {
                    let series: Vec<_> = (start..bar).map(|t| self.prices[t * n + j]).collect();
                    let d = compute_symbol_alpha(&series, filter)
                        .ok_or_else(|| anyhow::anyhow!("insufficient signal history"))?;
                    scores[(bar - 1) * n + j] = d.combined_alpha;
                }
            }
        }
        let result = try_run_walk_forward_with_allocator(
            self.symbols,
            self.returns,
            &scores,
            self.windows,
            self.replay,
            |input| {
                // The first row of the panel is a price anchor, with no return.
                let rows = input.history.len() / n;
                if rows < WARMUP {
                    return Ok(input.weights.to_vec());
                }
                let from = rows.saturating_sub(lookback).max(1);
                let history = &input.history[from * n..];
                let cov = estimate_covariance(history, n, None).map_err(|e| e.to_string())?;
                let mut target = policy
                    .allocate(self.symbols, input.signals, &cov, input.weights, 1.)
                    .map_err(|e| e.to_string())?
                    .weights;
                // Reuse only the candidate's pre-return allocation, never its
                // equity or return. Each control pays for its own rebalancing.
                if let Some(reference) = match_exposure.filter(|_| input.out_of_sample) {
                    let i = input
                        .bar
                        .checked_sub(reference.oos_start)
                        .ok_or("reference starts too late")?;
                    if i >= reference.oos_path.net_returns.len()
                        || !i.is_multiple_of(self.replay.rebalance_every)
                    {
                        return Err("reference and control rebalance schedules differ".into());
                    }
                    let invested = reference
                        .oos_path
                        .asset_attribution
                        .iter()
                        .map(|a| a.weight_series[i])
                        .sum::<f64>();
                    let maximum = target.iter().sum::<f64>();
                    if maximum <= 0. || invested > maximum + 1e-10 {
                        return Err("reference exposure outside control capacity".into());
                    }
                    let scale = (invested / maximum).min(1.);
                    for w in &mut target {
                        *w *= scale;
                    }
                }
                Ok(target)
            },
        )
        .map_err(anyhow::Error::msg)?;
        Ok(result)
    }
}

pub(super) fn mean_invested(wf: &WalkForwardResult) -> f64 {
    let path = &wf.oos_path;
    path.asset_attribution
        .iter()
        .map(|a| a.weight_series.iter().sum::<f64>())
        .sum::<f64>()
        / path.net_returns.len() as f64
}

/// Paired percentile interval for one fixed comparison. Multiple comparisons
/// are descriptive and do not grant authority to trade.
pub(super) fn compare(
    candidate: &WalkForwardResult,
    control: &WalkForwardResult,
    name: OptimizationMethod,
    signals: &str,
    block: usize,
) -> Result<Value> {
    const REPS: usize = 5000;
    const SEED: u64 = 20261227;
    ensure!(
        candidate.oos_start == control.oos_start
            && candidate.n_folds_completed == control.n_folds_completed,
        "policies must use the same OOS dates"
    );
    let paired = paired_block_interval(
        &candidate.oos_path.net_returns,
        &control.oos_path.net_returns,
        block,
        REPS,
        SEED,
    )
    .map_err(anyhow::Error::msg)?;
    Ok(json!({
        "control_optimizer": name,
        "control_signals": signals,
        "control": {
            "oos_sharpe":control.oos_sharpe, "oos_max_drawdown":control.oos_max_drawdown,
            "oos_profit_factor":control.oos_profit_factor, "total_return":control.oos_path.total_return,
            "avg_turnover":control.oos_path.avg_turnover,
            "mean_invested":mean_invested(control),
            "traded_notional_nav_units":2. * control.oos_path.turnover.iter().sum::<f64>(),
            "oos_invested_in_date_order": (0..paired.sample_count).map(|i|control.oos_path.asset_attribution.iter().map(|a|a.weight_series[i]).sum::<f64>()).collect::<Vec<_>>(),
            "oos_net_returns_in_date_order":control.oos_path.net_returns,
        },
        "sample_count":paired.sample_count, "block_bars":paired.block_len,
        "repetitions":REPS, "seed":SEED,
        "mean_daily_delta":paired.mean_delta,
        "percentile_95":[paired.lower,paired.upper],
        "interpretation":"candidate minus control, net arithmetic daily returns, paired moving blocks, exploratory and unadjusted for trials"
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposure_matching_never_reads_a_drifted_test_book_while_training() {
        let symbols = vec!["AAA".into(), "BBB".into()];
        let prices: Vec<_> = (0..120)
            .flat_map(|i| {
                let price = if i < 61 { 100. } else { 130. };
                [price, price]
            })
            .collect();
        let returns = super::super::build_returns(&prices, 2, 120);
        let windows = WalkForwardConfig {
            is_days: 60,
            oos_days: 30,
            step_days: 30,
            n_folds: 2,
            expanding: true,
        };
        let replay = PortfolioBacktestConfig {
            initial_capital: 100.,
            commission_pct: 0.001,
            rebalance_every: 5,
        };
        let panel = Panel {
            symbols: &symbols,
            prices: &prices,
            returns: &returns,
            windows: &windows,
            replay: &replay,
        };
        let args = super::super::tests::args();
        let filter = SignalFilter::parse("momentum").unwrap();
        let method = OptimizationMethod::EqualWeight;
        let mut candidate = panel.simulate(&args, method, &filter, None).unwrap();
        // Bar 61 is an IS rebalance, but an OOS hold. Even a deliberately
        // corrupted off-schedule value must never reach the training pass.
        candidate.oos_path.asset_attribution[0].weight_series[1] = 0.8;
        let control = panel
            .simulate(&args, method, &filter, Some(&candidate))
            .unwrap();
        assert_eq!(candidate.oos_path.net_returns, control.oos_path.net_returns);
    }

    #[test]
    fn decision_uses_only_prior_bars_and_matches_runner_for_rolling_history() {
        let symbols = vec!["AAA".to_string(), "BBB".to_string()];
        let mut prices: Vec<f64> = (0..90)
            .flat_map(|i| [100. + (i as f64 * 0.2).sin(), 200. + i as f64 * 0.1])
            .collect();
        // A visible, tradable dip before the first OOS return.
        prices[59 * 2] = 90.;
        let mut args = super::super::tests::args();
        args.lookback_days = 55;
        let windows = WalkForwardConfig {
            is_days: 60,
            oos_days: 30,
            step_days: 30,
            n_folds: 1,
            expanding: true,
        };
        let replay = PortfolioBacktestConfig {
            initial_capital: 100.,
            commission_pct: args.commission,
            rebalance_every: 21,
        };
        let filter = SignalFilter::parse("bollinger").unwrap();
        let method = OptimizationMethod::MeanVariance;
        let decide = |px: &[f64]| {
            let returns = super::super::build_returns(px, 2, 90);
            Panel {
                symbols: &symbols,
                prices: px,
                returns: &returns,
                windows: &windows,
                replay: &replay,
            }
            .simulate(&args, method, &filter, None)
            .unwrap()
        };
        let baseline = decide(&prices);
        let returns = super::super::build_returns(&prices, 2, 90);
        let daily_cov = estimate_covariance(&returns[10..120], 2, None).unwrap();
        let scores: Vec<_> = (0..2)
            .map(|j| {
                let series: Vec<_> = (4..60).map(|i| prices[2 * i + j]).collect();
                compute_symbol_alpha(&series, &filter)
                    .unwrap()
                    .combined_alpha
            })
            .collect();
        let runner = Policy {
            method,
            forecast: args.forecast,
            cost: args.commission,
        }
        .allocate(&symbols, &scores, &daily_cov, &[0., 0.], 1.)
        .unwrap();
        let control = Panel {
            symbols: &symbols,
            prices: &prices,
            returns: &returns,
            windows: &windows,
            replay: &replay,
        }
        .simulate(
            &args,
            OptimizationMethod::RiskParity,
            &filter,
            Some(&baseline),
        )
        .unwrap();
        for i in [0, 21] {
            let invested = |r: &WalkForwardResult| {
                r.oos_path
                    .asset_attribution
                    .iter()
                    .map(|a| a.weight_series[i])
                    .sum::<f64>()
            };
            assert!((invested(&baseline) - invested(&control)).abs() < 1e-12);
        }
        prices[120] *= 3.;
        let changed = decide(&prices);
        for (j, w) in runner.weights.iter().enumerate() {
            assert_eq!(*w, baseline.oos_path.asset_attribution[j].weight_series[0]);
            assert_eq!(*w, changed.oos_path.asset_attribution[j].weight_series[0]);
        }
        assert!(runner.weights[0] > 0.);
        assert_ne!(
            baseline.oos_path.net_returns[0],
            changed.oos_path.net_returns[0]
        );
        let same = compare(&baseline, &baseline, method, "bollinger", 5).unwrap();
        assert_eq!(same["mean_daily_delta"], 0.);
        assert_eq!(same["percentile_95"], json!([0., 0.]));
    }
}
