//! Numerical checks for the public portfolio API. Synthetic inputs only.

use approx::assert_abs_diff_eq;
use quant_portfolio::{
    optimize_mean_variance, optimizer::optimize, MeanVarianceConfig, OptimizationMethod,
    PortfolioConstraints, RiskModel,
};

const PAIR: [f64; 4] = [0.04, 0.01, 0.01, 0.09];

fn symbols(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("S{i}")).collect()
}

fn model(risk_model: RiskModel) -> MeanVarianceConfig {
    MeanVarianceConfig {
        forecast_scale: 0.02,
        risk_aversion: 2.0,
        risk_model,
        allow_cash: false,
        cash_floor: 0.,
    }
}

#[test]
fn total_risk_matches_two_asset_closed_form() {
    let solve = |aversion| {
        optimize_mean_variance(
            &symbols(2),
            &[1.0, -1.0],
            &PAIR,
            &PortfolioConstraints::default(),
            &[0.0; 2],
            &[0.0; 2],
            &MeanVarianceConfig {
                risk_aversion: aversion,
                ..model(RiskModel::Total)
            },
        )
        .unwrap()
    };
    for lambda in [2.0, 4.0, 8.0] {
        let result = solve(lambda);
        let x = (0.04 / lambda + 0.09 - 0.01) / (0.04 + 0.09 - 2.0 * 0.01);
        let y = 1.0 - x;
        assert_abs_diff_eq!(result.weights[0], x, epsilon = 1e-12);
        assert_abs_diff_eq!(result.weights[1], y, epsilon = 1e-12);
        assert_abs_diff_eq!(
            result.risk.powi(2),
            0.04 * x * x + 0.02 * x * y + 0.09 * y * y,
            epsilon = 1e-12
        );
    }
}

#[test]
fn active_risk_accounts_for_both_legs_and_both_signs() {
    let held = [0.3, 0.7];
    let solve = |scores: [f64; 2], costs: [f64; 2]| {
        optimize_mean_variance(
            &symbols(2),
            &scores,
            &PAIR,
            &PortfolioConstraints::default(),
            &held,
            &costs,
            &model(RiskModel::Active),
        )
        .unwrap()
        .weights
    };
    // Gain per transfer = 4% return spread less 20 bp to buy and 30 bp to sell.
    let delta = (0.04 - 0.002 - 0.003) / (2.0 * (0.04 + 0.09 - 2.0 * 0.01));
    for sign in [-1.0, 1.0] {
        let weights = solve([sign, -sign], [0.002, 0.003]);
        assert_abs_diff_eq!(weights[0], held[0] + sign * delta, epsilon = 1e-12);
        assert_abs_diff_eq!(weights[1], held[1] - sign * delta, epsilon = 1e-12);
    }
    assert_eq!(solve([0.0, 0.0], [0.0; 2]), held);
    assert_eq!(solve([1.0, -1.0], [0.01, 0.03]), held);
    assert_eq!(solve([-1.0, 1.0], [0.10, 0.0]), held);
}

#[test]
fn active_public_api_matches_integer_search_with_and_without_cash() {
    // Weights in eighths, returns and costs in 1/1024, variance 1/256.
    // Scaling the utility by 32768 makes the reference search integer-only.
    // Each free leg moves by an even number of eighths before clipping.
    // If the budget binds, splitting an even excess still gives whole eighths.
    fn utility(weight: i32, held: i32, (forecast, cost): (i32, i32)) -> i32 {
        let trade = weight - held;
        4 * (forecast * weight - cost * trade.abs()) - trade * trade
    }
    let terms = || (-4..4).flat_map(|a| (0..4).map(move |c| (a, c)));
    let names = symbols(2);
    let limits = PortfolioConstraints {
        max_weight: 0.75,
        ..Default::default()
    };
    let cov = [1.0 / 256.0, 0.0, 0.0, 1.0 / 256.0];
    for allow_cash in [false, true] {
        let config = MeanVarianceConfig {
            forecast_scale: 1.0 / 256.0,
            risk_aversion: 1.0,
            risk_model: RiskModel::Active,
            allow_cash,
            cash_floor: 0.,
        };
        let feasible: Vec<_> = (0..=6)
            .flat_map(|x| (0..=6).map(move |y| [x, y]))
            .filter(|[x, y]| x + y == 8 || (allow_cash && x + y < 8))
            .collect();
        for held in [[0, 0], [2, 4], [4, 4], [8, 0]] {
            for a in terms() {
                for b in terms() {
                    let expected = feasible
                        .iter()
                        .max_by_key(|&&[x, y]| utility(x, held[0], a) + utility(y, held[1], b))
                        .unwrap();
                    let result = optimize_mean_variance(
                        &names,
                        &[a, b].map(|(s, _)| f64::from(s) / 4.0),
                        &cov,
                        &limits,
                        &held.map(|h| f64::from(h) / 8.0),
                        &[a, b].map(|(_, c)| f64::from(c) / 1024.0),
                        &config,
                    )
                    .unwrap();
                    for i in 0..2 {
                        assert_abs_diff_eq!(
                            result.weights[i],
                            f64::from(expected[i]) / 8.0,
                            epsilon = 1e-10
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cash_handles_underfunded_caps_and_no_trade_from_flat() {
    let config = MeanVarianceConfig {
        allow_cash: true,
        ..model(RiskModel::Active)
    };
    let constraints = PortfolioConstraints {
        max_weight: 0.10,
        ..Default::default()
    };
    let mut cov = [0.0; 64];
    for i in 0..8 {
        cov[8 * i + i] = 0.04;
    }
    let solve = |scores: &[f64], held: &[f64], cost| {
        optimize_mean_variance(
            &symbols(8),
            scores,
            &cov,
            &constraints,
            held,
            &[cost; 8],
            &config,
        )
        .unwrap()
        .weights
    };
    let scores = [1.0, 0.2, 0.0, -0.7, -0.2, 0.8, 0.6, -1.0];
    let target = solve(&scores, &[0.0; 8], 0.0);
    let expected = [0.1, 0.05, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0];
    for (&actual, expected) in target.iter().zip(expected) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1e-12);
    }
    assert_eq!(solve(&[0.0; 8], &[0.0; 8], 0.0), [0.0; 8]);
    assert_eq!(solve(&scores, &[0.0; 8], 0.03), [0.0; 8]);
    assert_eq!(solve(&[0.0; 8], &target, 0.0), target);
    assert_eq!(solve(&[-1.0; 8], &target, 0.0), [0.0; 8]);
    assert_eq!(solve(&[1.0; 8], &[0.0; 8], 0.0), [0.1; 8]);
}

#[test]
fn singular_covariance_and_binding_caps_keep_the_whole_budget() {
    let limits = PortfolioConstraints {
        min_weight: 0.1,
        max_weight: 0.35,
        ..Default::default()
    };
    for cov in [[0.01; 16], [0.0; 16]] {
        let result = optimize_mean_variance(
            &symbols(4),
            &[1.0, 0.5, 0.0, -0.5],
            &cov,
            &limits,
            &[0.0, 0.0, 0.0, 1.0],
            &[0.001; 4],
            &model(RiskModel::Total),
        )
        .unwrap();
        for (&weight, target) in result.weights.iter().zip([0.35, 0.35, 0.2, 0.1]) {
            assert_abs_diff_eq!(weight, target, epsilon = 1e-12);
        }
    }
}

#[test]
fn correlated_rank_two_book_buys_sells_and_holds_with_residual_cash() {
    // C has the combined shocks of A and B. Exposures x = A + C and
    // y = B + C give variance (x² + y²)/64. Use |ΔA| ≥ ΔA and |ΔB| ≥ −ΔB,
    // with equality for a buy in A and a sale in B. Completing the squares,
    // 128 × utility ≤ constant − (x − 1/2)² − (y − 3/8)² − 3/4 |C − 1/8|.
    // Holding C removes the covariance null direction. The unique maximizer
    // attains this bound with a net purchase funded from cash.
    let cov = [1., 0., 1., 0., 1., 1., 1., 1., 2.].map(|v| v / 64.);
    let result = optimize_mean_variance(
        &symbols(3),
        &[0.625, 0.125, 0.875],
        &cov,
        &PortfolioConstraints::default(),
        &[0.125, 0.375, 0.125],
        &[1., 2., 3.].map(|v| v / 512.),
        &MeanVarianceConfig {
            forecast_scale: 1. / 64.,
            risk_aversion: 1.,
            allow_cash: true,
            ..model(RiskModel::Total)
        },
    )
    .unwrap();
    for (&actual, expected) in result.weights.iter().zip([0.375, 0.25, 0.125]) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
    }
    assert_abs_diff_eq!(
        1. - result.weights.iter().sum::<f64>(),
        0.25,
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(result.risk, 5. / 64., epsilon = 1e-10);
}

#[test]
fn risk_controls_also_redistribute_bound_excess() {
    let limits = PortfolioConstraints {
        min_weight: 0.15,
        max_weight: 0.30,
        ..Default::default()
    };
    let mut cov = [0.0; 16];
    for (i, variance) in [0.0001, 0.5, 1.0, 2.0].into_iter().enumerate() {
        cov[i * 4 + i] = variance;
    }
    for method in [
        OptimizationMethod::RiskParity,
        OptimizationMethod::MinVariance,
        OptimizationMethod::EqualWeight,
        OptimizationMethod::MeanVariance,
    ] {
        let result = optimize(method, &symbols(4), &[0.0; 4], &cov, &limits).unwrap();
        assert_abs_diff_eq!(result.weights.iter().sum::<f64>(), 1.0, epsilon = 1e-12);
        assert!(result.weights.iter().all(|w| (0.15..=0.3).contains(w)));
    }
}

#[test]
fn monthly_example_matches_independent_proximal_solver_and_higher_costs_reduce_turnover() {
    let names = symbols(8);
    let limits = PortfolioConstraints {
        max_weight: 0.25,
        ..Default::default()
    };
    let sigma = [0.18, 0.30, 0.21, 0.26, 0.23, 0.32, 0.16, 0.25];
    let annual: Vec<f64> = (0..64)
        .map(|k| {
            let (i, j) = (k / 8, k % 8);
            sigma[i] * sigma[j] * if i == j { 1.0 } else { 0.2 }
        })
        .collect();
    let monthly: Vec<_> = annual.iter().map(|x| x / 12.0).collect();
    let held = optimize(
        OptimizationMethod::RiskParity,
        &names,
        &[0.0; 8],
        &annual,
        &limits,
    )
    .unwrap()
    .weights;
    let scores = [0.90, 0.65, 0.40, 0.15, -0.15, -0.40, -0.65, -0.90];
    let config = MeanVarianceConfig {
        forecast_scale: 0.004,
        risk_model: RiskModel::Active,
        ..Default::default()
    };
    let mut previous = 1.0;
    for bp in 0..=50 {
        let cost = bp as f64 / 10_000.0;
        let weights = optimize_mean_variance(
            &names, &scores, &monthly, &limits, &held, &[cost; 8], &config,
        )
        .unwrap()
        .weights;
        let delta: Vec<_> = weights.iter().zip(&held).map(|(w, h)| w - h).collect();
        let turnover = delta.iter().map(|x| x.abs()).sum::<f64>() / 2.0;
        assert!(turnover <= previous + 1e-10);
        previous = turnover;
        if bp == 10 {
            // Rebalance review prototype, same inputs, independent numerical method.
            assert_abs_diff_eq!(turnover, 0.08309662153123226, epsilon = 1e-8);
            let gross = delta
                .iter()
                .zip(scores)
                .map(|(d, s)| d * s * config.forecast_scale)
                .sum::<f64>();
            assert_abs_diff_eq!(
                (gross - 2.0 * turnover * cost) * 1e4,
                3.4267779178669,
                epsilon = 1e-8
            );
        }
        if bp >= 36 {
            assert_eq!(weights, held);
        }
    }
}

#[test]
fn rejects_unusable_inputs_and_unsupported_constraints() {
    let names = symbols(2);
    let model = model(RiskModel::Active);
    let limits = PortfolioConstraints::default();
    let reject = |scores: &[f64],
                  cov: &[f64],
                  held: &[f64],
                  costs: &[f64],
                  config: &MeanVarianceConfig,
                  bounds: &PortfolioConstraints| {
        assert!(optimize_mean_variance(&names, scores, cov, bounds, held, costs, config).is_err());
    };
    let zero = [0.0; 2];
    for invalid in [&[0.0][..], &[f64::NAN, 0.0], &[f64::INFINITY, 0.0]] {
        reject(invalid, &PAIR, &zero, &zero, &model, &limits);
        reject(&zero, &PAIR, invalid, &zero, &model, &limits);
        reject(&zero, &PAIR, &zero, invalid, &model, &limits);
    }
    reject(&[1.1, 0.0], &PAIR, &zero, &zero, &model, &limits);
    reject(&zero, &PAIR, &[0.4, 0.7], &zero, &model, &limits);
    reject(&zero, &PAIR, &[-0.1, 0.5], &zero, &model, &limits);
    reject(&zero, &PAIR, &zero, &[-0.01, 0.0], &model, &limits);
    for invalid in [
        &[0.0][..],
        &[f64::NAN; 4],
        &[0.04, 0.0, 0.01, 0.04],
        &[0.02, 0.03, 0.03, 0.02],
        &[-0.01, 0.0, 0.0, 0.04],
    ] {
        reject(&zero, invalid, &zero, &zero, &model, &limits);
    }
    for bad in [
        MeanVarianceConfig {
            risk_aversion: 0.0,
            ..model
        },
        MeanVarianceConfig {
            risk_aversion: f64::INFINITY,
            ..model
        },
        MeanVarianceConfig {
            forecast_scale: -0.1,
            ..model
        },
        MeanVarianceConfig {
            forecast_scale: f64::NAN,
            ..model
        },
    ] {
        reject(&zero, &PAIR, &zero, &zero, &bad, &limits);
    }
    for bad in [
        PortfolioConstraints {
            min_weight: 0.6,
            ..Default::default()
        },
        PortfolioConstraints {
            max_weight: 0.4,
            ..Default::default()
        },
        PortfolioConstraints {
            max_weight: f64::NAN,
            ..Default::default()
        },
        PortfolioConstraints {
            long_only: false,
            ..Default::default()
        },
        PortfolioConstraints {
            max_sector_weight: 0.5,
            ..Default::default()
        },
    ] {
        reject(&zero, &PAIR, &zero, &zero, &model, &bad);
    }
    for names in [
        vec!["A".into(), "a".into()],
        vec![" aapl ".into(), "AAPL".into()],
        vec!["".into(), "B".into()],
        vec!["A".into(), "  ".into()],
    ] {
        assert!(
            optimize_mean_variance(&names, &zero, &PAIR, &limits, &zero, &zero, &model).is_err()
        );
    }
}

#[test]
fn cash_floor_is_a_hard_limit_even_with_profitable_drifted_holdings() {
    let solve = |floor, allow_cash| {
        optimize_mean_variance(
            &symbols(2),
            &[1., 1.],
            &[0.; 4],
            &PortfolioConstraints::default(),
            &[0.6, 0.4],
            &[0.001; 2],
            &MeanVarianceConfig {
                cash_floor: floor,
                allow_cash,
                ..model(RiskModel::Active)
            },
        )
    };
    for reserve in [0., 0.25, 0.95, 1.] {
        let weights = solve(reserve, true).unwrap().weights;
        assert_abs_diff_eq!(weights.iter().sum::<f64>(), 1. - reserve, epsilon = 1e-10);
    }
    assert!(solve(0.3, false).is_err());
    for reserve in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert!(solve(reserve, true).is_err());
    }
}

#[test]
fn correlated_grid_with_overweight_holding_and_binding_cash_floor() {
    let result = optimize_mean_variance(
        &["A".into(), "B".into(), "C".into()],
        &[0.625, 0.125, 0.875],
        &[
            1. / 64.,
            0.,
            1. / 64.,
            0.,
            1. / 64.,
            1. / 64.,
            1. / 64.,
            1. / 64.,
            2. / 64.,
        ],
        &PortfolioConstraints {
            max_weight: 0.375,
            ..Default::default()
        },
        &[0.125, 0.5, 0.125],
        &[1. / 512., 2. / 512., 3. / 512.],
        &MeanVarianceConfig {
            forecast_scale: 1. / 64.,
            risk_aversion: 1.,
            risk_model: RiskModel::Total,
            allow_cash: true,
            cash_floor: 0.25,
        },
    );
    assert!(result.is_ok());
    let result = result.unwrap();
    let w = result.weights;
    assert_eq!(w[0], 24. / 64.);
    assert_eq!(w[1], 16. / 64.);
    assert_eq!(w[2], 8. / 64.);
    assert_eq!(result.risk, 5. / 64.);

    // Exact integer utility in units of 1/(2 × 64³). C carries both
    // independent shocks, so the two exposures are A+C and B+C.
    let utility = |a: i32, b: i32, c: i32| {
        let cost = (a - 8).abs() + 2 * (b - 32).abs() + 3 * (c - 8).abs();
        16 * (5 * a + b + 7 * c - cost) - (a + c) * (a + c) - (b + c) * (b + c)
    };

    let optimum = utility(24, 16, 8);
    let mut count = 0;
    for a in 0..=24 {
        for b in 0..=24 {
            for c in 0..=24.min(48 - a - b) {
                count += 1;
                let other = utility(a, b, c);
                assert!(other <= optimum);
                assert_eq!(other == optimum, [a, b, c] == [24, 16, 8]);
            }
        }
    }
    assert_eq!(count, 13_025);
}
