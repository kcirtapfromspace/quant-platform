//! Target weights shared by the runner and the optional walk-forward policies.
//! Covariance is per bar. Costs are per dollar traded, paid once per direction.

use anyhow::{ensure, Result};
use clap::{Args, ValueEnum};
use quant_portfolio::{
    optimize_mean_variance, optimizer::optimize, MeanVarianceConfig, OptimizationMethod,
    OptimizationResult, PortfolioConstraints, RiskModel,
};
use quant_risk::ExposureLimits;
use serde::Serialize;

#[derive(ValueEnum, Debug, Clone, Copy, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Penalty {
    #[default]
    Total,
    Active,
}

#[derive(Args, Debug, Clone, Copy, Serialize)]
pub(crate) struct Forecast {
    /// Illustrative basis points per unit alpha over --forecast-horizon bars (mean_variance).
    #[arg(long, default_value_t = 40.0)]
    pub forecast_bps: f64,

    /// Bars in the forecast. Covariance scales linearly over this horizon.
    #[arg(long, default_value_t = 21)]
    pub forecast_horizon: u32,

    /// Positive quadratic variance penalty (mean_variance).
    #[arg(long, default_value_t = 20.0)]
    pub risk_aversion: f64,

    /// Penalize total portfolio variance or variance relative to current holdings.
    #[arg(long, value_enum, default_value_t = Penalty::Total)]
    pub risk_model: Penalty,
}

impl Default for Forecast {
    fn default() -> Self {
        Self {
            forecast_bps: 40.,
            forecast_horizon: 21,
            risk_aversion: 20.,
            risk_model: Penalty::Total,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Policy {
    pub method: OptimizationMethod,
    pub forecast: Forecast,
    pub cost: f64,
}

impl Policy {
    pub fn validate(self) -> Result<()> {
        ensure!(
            (0.0..1.).contains(&self.cost),
            "one-way cost must be a fraction in [0,1)"
        );
        let f = self.forecast;
        ensure!(
            f.forecast_bps.is_finite() && f.forecast_bps >= 0. && f.forecast_horizon > 0,
            "expected a finite nonnegative forecast scale and a positive horizon"
        );
        ensure!(
            f.risk_aversion.is_finite() && f.risk_aversion > 0.,
            "invalid risk aversion"
        );
        Ok(())
    }

    /// Inputs and output are fractions of total NAV. An idle capital reserve
    /// cannot be used to escape the absolute dollar budget on an appreciated book.
    pub fn allocate(
        self,
        symbols: &[String],
        scores: &[f64],
        daily_cov: &[f64],
        held: &[f64],
        budget_fraction: f64,
    ) -> Result<OptimizationResult> {
        self.validate()?;
        let limits = ExposureLimits::default();
        let n = symbols.len();
        ensure!(
            n > 0 && scores.len() == n && held.len() == n,
            "unaligned forecasts or holdings"
        );
        ensure!(
            budget_fraction > 0. && budget_fraction <= 1.,
            "invalid deployable fraction"
        );
        let cap = limits.max_position_fraction * budget_fraction;
        let budget = budget_fraction
            * limits
                .max_net_fraction
                .min(limits.max_gross_fraction)
                .min(1.);
        let constraints = PortfolioConstraints {
            long_only: true,
            max_weight: cap,
            min_weight: 0.,
            max_sector_weight: 1.,
        };
        let result = if self.method == OptimizationMethod::MeanVariance {
            let f = self.forecast;
            let horizon = f64::from(f.forecast_horizon);
            let covariance: Vec<_> = daily_cov.iter().map(|v| v * horizon).collect();
            let config = MeanVarianceConfig {
                forecast_scale: f.forecast_bps * 1e-4,
                risk_aversion: f.risk_aversion,
                risk_model: match f.risk_model {
                    Penalty::Total => RiskModel::Total,
                    Penalty::Active => RiskModel::Active,
                },
                allow_cash: true,
                cash_floor: 1. - budget,
            };
            let mut result = optimize_mean_variance(
                symbols,
                scores,
                &covariance,
                &constraints,
                held,
                &vec![self.cost; n],
                &config,
            )?;
            result.risk /= horizon.sqrt();
            result
        } else {
            // Unit-budget controls use a deployable subportfolio. Eight names
            // at 10% have capacity for 80% of the budget, with 20% left idle.
            let invested = budget.min(cap * n as f64);
            ensure!(invested > 0., "zero investment capacity");
            let normalized = PortfolioConstraints {
                max_weight: (cap / invested).min(1.),
                ..constraints
            };
            let mut result = optimize(self.method, symbols, scores, daily_cov, &normalized)?;
            result.weights.iter_mut().for_each(|w| *w *= invested);
            result.risk *= invested;
            result
        };
        ensure!(
            result.symbols == symbols
                && result.weights.len() == n
                && result.risk.is_finite()
                && result.weights.iter().all(|w| *w >= 0. && *w <= cap + 1e-12)
                && result.weights.iter().sum::<f64>() <= budget + 1e-10,
            "invalid optimizer output"
        );
        Ok(result)
    }
}

pub(crate) fn parse_optimizer(s: &str) -> Result<OptimizationMethod, String> {
    match s {
        "equal_weight" => Ok(OptimizationMethod::EqualWeight),
        "risk_parity" => Ok(OptimizationMethod::RiskParity),
        "min_variance" | "minimum_variance" => Ok(OptimizationMethod::MinVariance),
        "mean_variance" => Ok(OptimizationMethod::MeanVariance),
        other => Err(format!("unknown optimizer '{other}' (expected equal_weight, risk_parity, min_variance or mean_variance)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(n: usize) -> (Vec<String>, Vec<f64>) {
        let symbols = (0..n).map(|i| format!("S{i:02}")).collect();
        let mut cov = vec![0.; n * n];
        for i in 0..n {
            cov[i * n + i] = 0.0001;
        }
        (symbols, cov)
    }

    fn mean_variance() -> Policy {
        Policy {
            method: OptimizationMethod::MeanVariance,
            forecast: Forecast::default(),
            cost: 0.001,
        }
    }

    #[test]
    fn reversed_scores_change_positions_and_costs_can_keep_cash() {
        let (symbols, cov) = synthetic(8);
        let scores = [1., 0.9, 0.8, 0.5, -0.3, -0.4, -0.5, -0.8];
        let policy = mean_variance();
        let run =
            |p: Policy, s: &[f64]| p.allocate(&symbols, s, &cov, &[0.; 8], 1.).unwrap().weights;
        let a = run(policy, &scores);
        let b = run(policy, &scores.map(|x| -x));
        assert!(a[0] > 0. && b[0] == 0. && a[7] == 0. && b[7] > 0.);
        assert_eq!(
            run(
                Policy {
                    cost: 0.005,
                    ..policy
                },
                &scores
            ),
            [0.; 8]
        );
        assert!(a.iter().sum::<f64>() < 0.8);
    }

    #[test]
    fn cash_floor_survives_drift_and_all_controls_respect_the_cap() {
        for n in [8, 12] {
            let (symbols, cov) = synthetic(n);
            let mut held = vec![0.; n];
            held[0] = 0.9;
            for method in [
                OptimizationMethod::EqualWeight,
                OptimizationMethod::RiskParity,
                OptimizationMethod::MinVariance,
                OptimizationMethod::MeanVariance,
            ] {
                let policy = Policy {
                    method,
                    ..mean_variance()
                };
                let out = policy
                    .allocate(&symbols, &vec![1.; n], &cov, &held, 0.5)
                    .unwrap();
                assert!(out.weights.iter().all(|w| *w <= 0.05 + 1e-12));
                let total = out.weights.iter().sum::<f64>();
                assert!((total - (n as f64 * 0.05).min(0.5)).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn fee_penalty_uses_reconciled_holdings_and_active_risk() {
        let (symbols, cov) = synthetic(2);
        let mut p = mean_variance();
        p.forecast.risk_model = Penalty::Active;
        let held = [0.04, 0.07];
        let result = p.allocate(&symbols, &[0.1, -0.1], &cov, &held, 1.).unwrap();
        assert_eq!(result.weights, held);
        assert!((result.risk - (0.0001_f64 * (0.04 * 0.04 + 0.07 * 0.07)).sqrt()).abs() < 1e-14);
        p.forecast.forecast_horizon = 0;
        assert!(p.validate().is_err());
        assert!(Policy {
            cost: f64::NAN,
            ..mean_variance()
        }
        .validate()
        .is_err());
    }
}
