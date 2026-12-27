//! Constrained mean-variance allocation with proportional trading costs.

use serde::{Deserialize, Serialize};

use super::{
    checked_result, invalid, project_budget, validate_problem, OptimizationMethod,
    OptimizationResult, PortfolioConstraints, PortfolioResult, BUDGET_TOLERANCE,
};

/// Which weights incur the quadratic risk penalty.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RiskModel {
    /// Total target portfolio variance.
    Total,
    /// Variance of the change from the existing portfolio (tracking error).
    Active,
}

/// Match the time horizon of the forecast to the input covariance.
/// For example, 40 bp per unit score over a month is `forecast_scale: 0.004`
/// with a *monthly* covariance. No annualization is performed by the solver.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MeanVarianceConfig {
    /// Expected decimal return per unit of dimensionless signal, >= 0.
    pub forecast_scale: f64,
    /// Positive coefficient multiplying one half of the selected variance.
    pub risk_aversion: f64,
    pub risk_model: RiskModel,
    /// Permit a residual cash balance with zero return, risk, and cost.
    /// When false, invest the entire budget, even if forecasts are negative.
    pub allow_cash: bool,
    /// Fraction of NAV reserved as cash, even with positive forecasts.
    /// Must be zero for compulsory full investment.
    #[serde(default)]
    pub cash_floor: f64,
}

impl Default for MeanVarianceConfig {
    /// Illustrative daily conversion of 2 basis points per unit score,
    /// risk aversion 20, total variance, fully invested. These assumptions
    /// are not estimated from market data. Calibrate on training data only.
    fn default() -> Self {
        Self {
            forecast_scale: 0.0002,
            risk_aversion: 20.0,
            risk_model: RiskModel::Total,
            allow_cash: false,
            cash_floor: 0.,
        }
    }
}

/// Maximize `μ·w − (λ/2)(w−b)ᵀΣ(w−b) − ∑ cᵢ|wᵢ−hᵢ|` within long-only bounds.
///
/// `μ = alpha_scores * config.forecast_scale`, `λ = config.risk_aversion`,
/// `h = current_weights`, and `b` is zero (Total) or `h` (Active). Scores
/// must lie in [-1, 1]. Each `one_way_costs` entry is a nonnegative fraction
/// of traded notional (0.001 for 10 bp), charged on purchases and sales.
/// Costs penalize changes in the objective; targets are fractions of NAV
/// before execution. Budget for fees separately when sizing actual orders.
///
/// Supply all vectors in symbol order and a symmetric positive semidefinite
/// row-major covariance. Holdings may include implicit cash and may have
/// drifted outside target bounds. The output contains risky assets only,
/// with cash equal to one minus the sum of weights if allowed. Sector caps
/// cannot be enforced without memberships and are rejected.
///
/// ```
/// use quant_portfolio::{
///     optimize_mean_variance, MeanVarianceConfig, PortfolioConstraints, RiskModel,
/// };
/// let config = MeanVarianceConfig {
///     forecast_scale: 0.004, // illustrative monthly return per score unit
///     risk_aversion: 20.0,
///     risk_model: RiskModel::Active,
///     allow_cash: true,
///     cash_floor: 0.,
/// };
/// let held = [0.4, 0.5]; // remaining 10% in cash
/// let result = optimize_mean_variance(
///     &["A".into(), "B".into()], &[0.1, -0.1],
///     &[0.003, 0.0, 0.0, 0.004], // monthly covariance
///     &PortfolioConstraints::default(), &held,
///     &[0.001; 2], // 10 bp per side
///     &config,
/// )?;
/// assert_eq!(result.weights, held); // forecast is too small to cover costs
/// # Ok::<(), quant_portfolio::PortfolioError>(())
/// ```
pub fn optimize_mean_variance(
    symbols: &[String],
    alpha_scores: &[f64],
    cov: &[f64],
    constraints: &PortfolioConstraints,
    current_weights: &[f64],
    one_way_costs: &[f64],
    config: &MeanVarianceConfig,
) -> PortfolioResult<OptimizationResult> {
    validate_problem(symbols, cov, constraints, config.allow_cash)?;
    let n = symbols.len();
    if [alpha_scores, current_weights, one_way_costs]
        .iter()
        .any(|x| x.len() != n)
    {
        return Err(invalid(
            "scores, holdings and costs must match the symbol count",
        ));
    }
    if !alpha_scores.iter().all(|s| (-1.0..=1.0).contains(s)) {
        return Err(invalid("expected finite scores in [-1, 1]"));
    }
    if !current_weights.iter().all(|w| (0.0..=1.0).contains(w))
        || current_weights.iter().sum::<f64>() > 1.0 + BUDGET_TOLERANCE
    {
        return Err(invalid(
            "expected long-only holdings within the portfolio budget",
        ));
    }
    if !one_way_costs.iter().all(|c| c.is_finite() && *c >= 0.0) {
        return Err(invalid("one-way costs must be finite and nonnegative"));
    }
    if !config.forecast_scale.is_finite()
        || config.forecast_scale < 0.0
        || !config.risk_aversion.is_finite()
        || config.risk_aversion <= 0.0
    {
        return Err(invalid(
            "expected finite nonnegative forecast scale and positive risk aversion",
        ));
    }

    let budget = 1.0 - config.cash_floor;
    if !(0.0..=1.0).contains(&config.cash_floor)
        || (!config.allow_cash && config.cash_floor != 0.)
        || constraints.min_weight * n as f64 > budget + BUDGET_TOLERANCE
    {
        return Err(invalid("infeasible cash reserve"));
    }
    let mut weights = current_weights.to_vec();
    project_budget(&mut weights, constraints, config.allow_cash, budget);
    // Include the optional cash slot in the first allocation.
    let mut legs = Vec::with_capacity(n + usize::from(config.allow_cash));
    for i in 0..n {
        legs.push(Leg {
            weight: weights[i],
            held: current_weights[i],
            lower: constraints.min_weight,
            upper: constraints.max_weight,
            cost: one_way_costs[i],
            forecast: config.forecast_scale * alpha_scores[i],
        });
    }
    // Treat optional cash as a zero-risk asset, keeping a single budget equality.
    if config.allow_cash {
        legs.push(Leg {
            weight: (1.0 - weights.iter().sum::<f64>()).max(config.cash_floor),
            held: 0.0,
            lower: config.cash_floor,
            upper: 1.0,
            cost: 0.0,
            forecast: 0.0,
        });
    }

    solve(&mut legs, cov, n, config)?;
    let result = checked_result(
        symbols,
        cov,
        constraints,
        legs[..n].iter().map(|l| l.weight).collect(),
        OptimizationMethod::MeanVariance,
        config.allow_cash,
    )?;
    if result.weights.iter().sum::<f64>() > budget + BUDGET_TOLERANCE {
        return Err(invalid("solver violated cash reserve"));
    }
    Ok(result)
}

struct Leg {
    weight: f64,
    held: f64,
    lower: f64,
    upper: f64,
    cost: f64,
    forecast: f64,
}

/// Marginal utility of increasing this leg, or the utility given up when
/// decreasing it. Stop at the next bound or cost kink, whichever comes first.
#[derive(Clone, Copy)]
struct Move {
    index: usize,
    marginal: f64,
    limit: f64,
}

fn best_transfer(legs: &[Leg], gradient: &[f64], n_risky: usize) -> Option<(Move, Move)> {
    let mut buy: Option<Move> = None;
    let mut sell: Option<Move> = None;
    for (i, (leg, &g)) in legs.iter().zip(gradient).enumerate() {
        // Cash follows the risky legs. Prefer it on an exact tie so a
        // flat marginal does not repeatedly dislodge an asset at its cap.
        let cash = i == n_risky;
        if leg.weight < leg.upper {
            let covering = leg.weight < leg.held;
            let marginal = if covering { g + leg.cost } else { g - leg.cost };
            if buy.is_none_or(|m| marginal > m.marginal || (cash && marginal == m.marginal)) {
                buy = Some(Move {
                    index: i,
                    marginal,
                    limit: if covering {
                        leg.held.min(leg.upper)
                    } else {
                        leg.upper
                    },
                });
            }
        }
        if leg.weight > leg.lower {
            let unwinding = leg.weight > leg.held;
            let marginal = if unwinding {
                g - leg.cost
            } else {
                g + leg.cost
            };
            if sell.is_none_or(|m| marginal < m.marginal || (cash && marginal == m.marginal)) {
                sell = Some(Move {
                    index: i,
                    marginal,
                    limit: if unwinding {
                        leg.held.max(leg.lower)
                    } else {
                        leg.lower
                    },
                });
            }
        }
    }
    buy.zip(sell)
}

/// Pairwise coordinate ascent. A feasible transfer buys one leg and sells
/// another. If none improves utility, the subgradient optimality conditions
/// hold for this concave objective with box bounds and one budget constraint.
fn solve(
    legs: &mut [Leg],
    cov: &[f64],
    n: usize,
    config: &MeanVarianceConfig,
) -> PortfolioResult<()> {
    let q = |i: usize, j: usize| {
        if i < n && j < n {
            config.risk_aversion * cov[i * n + j]
        } else {
            0.0
        }
    };
    let scale = legs
        .iter()
        .map(|l| l.forecast.abs() + l.cost)
        .chain((0..n).map(|i| q(i, i)))
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(());
    }
    if !scale.is_finite() || scale > f64::MAX / 16.0 {
        return Err(invalid("mean-variance parameters exceed numerical range"));
    }
    let mut gradient = vec![0.0; legs.len()];
    // Recompute periodically and confirm convergence using a fresh gradient.
    let mut refresh = true;
    for iter in 0..50_000 {
        if refresh {
            for (i, g) in gradient.iter_mut().enumerate() {
                *g = legs[i].forecast
                    - legs[..n]
                        .iter()
                        .enumerate()
                        .map(|(j, l)| {
                            let offset = match config.risk_model {
                                RiskModel::Total => l.weight,
                                RiskModel::Active => l.weight - l.held,
                            };
                            q(i, j) * offset
                        })
                        .sum::<f64>();
            }
        }
        let Some((buy, sell)) = best_transfer(legs, &gradient, n) else {
            return Ok(());
        };
        let gap = buy.marginal - sell.marginal;
        if gap <= 1e-11 * scale {
            if refresh {
                return Ok(());
            }
            refresh = true;
            continue;
        }
        let (i, j) = (buy.index, sell.index);
        let up = buy.limit - legs[i].weight;
        let down = legs[j].weight - sell.limit;
        // Exact quadratic line search on the current linear cost segment.
        // A flat covariance direction simply runs to the next breakpoint.
        let curvature = q(i, i) + q(j, j) - 2.0 * q(i, j);
        let mut step = up.min(down);
        if curvature > 0.0 {
            step = step.min(gap / curvature);
        }
        // Bring both legs to their exact breakpoints when only rounding
        // separates them. Otherwise liquidating to cash can leave a tiny lot.
        legs[i].weight = if up - step <= 8.0 * f64::EPSILON {
            buy.limit
        } else {
            legs[i].weight + step
        };
        legs[j].weight = if down - step <= 8.0 * f64::EPSILON {
            sell.limit
        } else {
            legs[j].weight - step
        };
        for (k, g) in gradient.iter_mut().enumerate() {
            *g -= step * (q(k, i) - q(k, j));
        }
        refresh = (iter + 1) % 256 == 0;
    }
    Err(invalid("mean-variance solver did not converge"))
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Exhaust all 8² forecast pairs and 4² cost pairs on a binary grid.
    /// With equal 50% holdings, a 25–75% box and diagonal covariance 1/256,
    /// transferring d from B to A changes active utility by
    /// ((a-b)d − (ca+cb)|d|)/1024 − d²/256. Its maximizer is an exact
    /// integer number of eighths, including the no-trade and capped cases.
    #[kani::proof]
    #[kani::unwind(4)]
    fn portfolio_active_solver_matches_exact_pair() {
        let a = i16::from(kani::any::<u8>() % 8) - 4;
        let b = i16::from(kani::any::<u8>() % 8) - 4;
        let ca = i16::from(kani::any::<u8>() % 4);
        let cb = i16::from(kani::any::<u8>() % 4);
        let leg = |signal: i16, cost: i16| Leg {
            held: 0.5,
            weight: 0.5,
            lower: 0.25,
            upper: 0.75,
            forecast: f64::from(signal) / 1024.0,
            cost: f64::from(cost) / 1024.0,
        };
        let mut legs = [leg(a, ca), leg(b, cb)];
        let cov = [1.0 / 256.0, 0.0, 0.0, 1.0 / 256.0];
        let config = MeanVarianceConfig {
            risk_aversion: 1.0,
            risk_model: RiskModel::Active,
            ..Default::default()
        };
        assert!(solve(&mut legs, &cov, 2, &config).is_ok());

        let delta = (a - b - ca - cb).clamp(0, 2) - (b - a - ca - cb).clamp(0, 2);
        assert!(legs[0].weight == f64::from(4 + delta) / 8.0);
        assert!(legs[1].weight == f64::from(4 - delta) / 8.0);
        kani::cover!(delta == 0 && a != b, "costs cancel forecast advantage");
        kani::cover!(delta == 1, "interior buy");
        kani::cover!(delta == -1, "interior sell");
        kani::cover!(delta == 2, "upper cap binds");
        kani::cover!(delta == -2, "lower cap binds");
    }

    /// Exercise the public total-risk solver on a singular, correlated book
    /// with B initially overweight. Check against every competing portfolio
    /// in sixty-fourths with the same caps and binding 25% cash reserve.
    #[kani::proof]
    #[kani::unwind(10)]
    fn portfolio_total_public_correlated_with_cash() {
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
        let a = i32::from(kani::any::<u8>());
        let b = i32::from(kani::any::<u8>());
        let c = i32::from(kani::any::<u8>());
        kani::assume(a <= 24 && b <= 24 && c <= 24 && a + b + c <= 48);
        let other = utility(a, b, c);
        let best = utility(24, 16, 8);
        assert!(other <= best);
        assert_eq!(other == best, a == 24 && b == 16 && c == 8);
        kani::cover!(other == best);
        kani::cover!(a == 0 && b == 0 && c == 0);
        kani::cover!(c == 24 && a + b == 24);
        kani::cover!(a == 8 && b == 24 && c == 8);
    }
}
