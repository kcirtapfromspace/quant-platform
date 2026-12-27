//! Long-only portfolio allocation. Controls invest the full budget.
//! The configurable mean-variance solver can keep a cash reserve.

mod mean_variance;
pub use mean_variance::{optimize_mean_variance, MeanVarianceConfig, RiskModel};

use serde::{Deserialize, Serialize};

use crate::error::{PortfolioError, PortfolioResult};

// ── Result type ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationResult {
    pub symbols: Vec<String>,
    /// Asset weights in symbol order. Any unallocated fraction is cash.
    pub weights: Vec<f64>,
    /// Total portfolio standard deviation over the input covariance horizon.
    pub risk: f64,
    pub method: OptimizationMethod,
}

// ── Method enum ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizationMethod {
    EqualWeight,
    RiskParity,
    MinVariance,
    MeanVariance,
}

// ── Constraints ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortfolioConstraints {
    pub long_only: bool,
    pub max_weight: f64,
    pub min_weight: f64,
    /// Must be 1.0 until asset-to-sector memberships are available.
    pub max_sector_weight: f64,
}

impl Default for PortfolioConstraints {
    fn default() -> Self {
        Self {
            long_only: true,
            max_weight: 1.0,
            min_weight: 0.0,
            max_sector_weight: 1.0,
        }
    }
}

// ── Optimizer trait ───────────────────────────────────────────────────────────

pub trait Optimizer: Send + Sync {
    fn optimize(
        &self,
        symbols: &[String],
        alpha_scores: &[f64],
        cov: &[f64],
        constraints: &PortfolioConstraints,
    ) -> PortfolioResult<OptimizationResult>;
}

// ── Equal-weight optimizer ────────────────────────────────────────────────────

pub struct EqualWeightOptimizer;

impl Optimizer for EqualWeightOptimizer {
    fn optimize(
        &self,
        symbols: &[String],
        _alpha_scores: &[f64],
        cov: &[f64],
        constraints: &PortfolioConstraints,
    ) -> PortfolioResult<OptimizationResult> {
        validate_problem(symbols, cov, constraints, false)?;
        let n = symbols.len();
        checked_result(
            symbols,
            cov,
            constraints,
            vec![1.0 / n as f64; n],
            OptimizationMethod::EqualWeight,
            false,
        )
    }
}

// ── Risk-parity optimizer ─────────────────────────────────────────────────────

/// Risk parity: each asset contributes equally to portfolio variance.
///
/// Uses the iterative equal-risk-contribution (ERC) algorithm.
pub struct RiskParityOptimizer {
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for RiskParityOptimizer {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tol: 1e-8,
        }
    }
}

impl Optimizer for RiskParityOptimizer {
    fn optimize(
        &self,
        symbols: &[String],
        _alpha_scores: &[f64],
        cov: &[f64],
        constraints: &PortfolioConstraints,
    ) -> PortfolioResult<OptimizationResult> {
        validate_problem(symbols, cov, constraints, false)?;
        let n = symbols.len();

        // Initialize with equal weights.
        let mut w = vec![1.0_f64 / n as f64; n];

        for _ in 0..self.max_iter {
            let sigma = portfolio_vol(&w, cov, n);
            if sigma < 1e-12 {
                break;
            }

            // Marginal risk contributions: MRC_i = (Σw)_i / σ
            let mrc = marginal_risk_contributions(&w, cov, n);
            // Risk contributions: RC_i = w_i * MRC_i
            let rc: Vec<f64> = w.iter().zip(mrc.iter()).map(|(wi, mi)| wi * mi).collect();
            let rc_sum: f64 = rc.iter().sum();

            if rc_sum < 1e-12 {
                break;
            }

            // ERC gradient: each asset should contribute rc_sum / n
            let target = rc_sum / n as f64;
            let mut max_change = 0.0_f64;
            for i in 0..n {
                let gradient = rc[i] - target;
                let learning_rate = 0.5;
                let delta = -learning_rate * gradient * w[i] / (mrc[i].abs().max(1e-12));
                let new_w = (w[i] + delta).max(0.0);
                max_change = max_change.max((new_w - w[i]).abs());
                w[i] = new_w;
            }

            // Renormalise.
            let w_sum: f64 = w.iter().sum();
            if w_sum > 1e-12 {
                for wi in w.iter_mut() {
                    *wi /= w_sum;
                }
            }

            if max_change < self.tol {
                break;
            }
        }

        project_budget(&mut w, constraints, false, 1.);
        checked_result(
            symbols,
            cov,
            constraints,
            w,
            OptimizationMethod::RiskParity,
            false,
        )
    }
}

// ── Min-variance optimizer ────────────────────────────────────────────────────

/// Minimum-variance portfolio via iterative gradient descent.
pub struct MinVarianceOptimizer {
    pub max_iter: usize,
    pub learning_rate: f64,
    pub tol: f64,
}

impl Default for MinVarianceOptimizer {
    fn default() -> Self {
        Self {
            max_iter: 500,
            learning_rate: 0.01,
            tol: 1e-8,
        }
    }
}

impl Optimizer for MinVarianceOptimizer {
    fn optimize(
        &self,
        symbols: &[String],
        _alpha_scores: &[f64],
        cov: &[f64],
        constraints: &PortfolioConstraints,
    ) -> PortfolioResult<OptimizationResult> {
        validate_problem(symbols, cov, constraints, false)?;
        let n = symbols.len();
        let mut w = vec![1.0_f64 / n as f64; n];

        for _ in 0..self.max_iter {
            // Gradient of portfolio variance: 2Σw.
            let grad = mat_vec_mul(cov, &w, n);
            let mut max_change = 0.0_f64;

            for i in 0..n {
                let new_w = (w[i] - self.learning_rate * grad[i]).max(0.0);
                max_change = max_change.max((new_w - w[i]).abs());
                w[i] = new_w;
            }

            // Normalize candidate weights before the final cap projection.
            let w_sum: f64 = w.iter().sum();
            if w_sum > 1e-12 {
                for wi in w.iter_mut() {
                    *wi /= w_sum;
                }
            }

            if max_change < self.tol {
                break;
            }
        }

        project_budget(&mut w, constraints, false, 1.);
        checked_result(
            symbols,
            cov,
            constraints,
            w,
            OptimizationMethod::MinVariance,
            false,
        )
    }
}

// ── Public dispatch ───────────────────────────────────────────────────────────

/// Allocate using the three forecast-independent controls or a fully invested
/// mean-variance model. The latter uses the documented daily score conversion
/// in [MeanVarianceConfig::default], total risk, and no costs. Use
/// [optimize_mean_variance] for calibrated scales, actual holdings, or cash.
pub fn optimize(
    method: OptimizationMethod,
    symbols: &[String],
    alpha_scores: &[f64],
    cov: &[f64],
    constraints: &PortfolioConstraints,
) -> PortfolioResult<OptimizationResult> {
    match method {
        OptimizationMethod::EqualWeight => {
            EqualWeightOptimizer.optimize(symbols, alpha_scores, cov, constraints)
        }
        OptimizationMethod::MeanVariance => {
            let zeros = vec![0.0; symbols.len()];
            optimize_mean_variance(
                symbols,
                alpha_scores,
                cov,
                constraints,
                &zeros,
                &zeros,
                &MeanVarianceConfig::default(),
            )
        }
        OptimizationMethod::RiskParity => {
            RiskParityOptimizer::default().optimize(symbols, alpha_scores, cov, constraints)
        }
        OptimizationMethod::MinVariance => {
            MinVarianceOptimizer::default().optimize(symbols, alpha_scores, cov, constraints)
        }
    }
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// Portfolio variance: w^T Σ w.
fn portfolio_variance(w: &[f64], cov: &[f64], n: usize) -> f64 {
    let cov_w = mat_vec_mul(cov, w, n);
    w.iter().zip(cov_w.iter()).map(|(wi, ci)| wi * ci).sum()
}

/// Portfolio volatility = sqrt(variance).
pub fn portfolio_vol(w: &[f64], cov: &[f64], n: usize) -> f64 {
    portfolio_variance(w, cov, n).max(0.0).sqrt()
}

/// Matrix-vector product: Σw.
fn mat_vec_mul(cov: &[f64], w: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (0..n).map(|j| cov[i * n + j] * w[j]).sum())
        .collect()
}

/// Marginal risk contributions: MRC_i = (Σw)_i / σ_p.
fn marginal_risk_contributions(w: &[f64], cov: &[f64], n: usize) -> Vec<f64> {
    let cov_w = mat_vec_mul(cov, w, n);
    let sigma = portfolio_variance(w, cov, n).max(1e-24).sqrt();
    cov_w.iter().map(|v| v / sigma).collect()
}

const BUDGET_TOLERANCE: f64 = 1e-10;

fn invalid(reason: &str) -> PortfolioError {
    PortfolioError::OptimizationFailed(reason.to_owned())
}

/// The minimum allocations must fit and, without cash, the caps must be
/// able to absorb the whole budget.
fn feasible_bounds(n: usize, limits: &PortfolioConstraints, allow_cash: bool) -> bool {
    n > 0
        && (0.0..=1.0).contains(&limits.min_weight)
        && (limits.min_weight..=1.0).contains(&limits.max_weight)
        && limits.min_weight * n as f64 <= 1.0 + BUDGET_TOLERANCE
        && (allow_cash || limits.max_weight * n as f64 >= 1.0 - BUDGET_TOLERANCE)
}

fn validate_problem(
    symbols: &[String],
    cov: &[f64],
    limits: &PortfolioConstraints,
    allow_cash: bool,
) -> PortfolioResult<()> {
    let n = symbols.len();
    if n == 0 {
        return Err(PortfolioError::EmptyUniverse);
    }
    // An allocation already consumes a square covariance matrix. Check
    // the same set of pairs without allocating normalized symbol strings.
    if symbols.iter().enumerate().any(|(i, candidate)| {
        let key = candidate.trim();
        key.is_empty()
            || symbols[..i]
                .iter()
                .any(|s| key.eq_ignore_ascii_case(s.trim()))
    }) {
        return Err(PortfolioError::SymbolMismatch(
            "empty or duplicate symbol".into(),
        ));
    }
    if !limits.long_only {
        return Err(invalid("only long-only allocation is supported"));
    }
    if limits.max_sector_weight != 1.0 {
        return Err(invalid(
            "sector caps require sector memberships; max_sector_weight must be 1.0",
        ));
    }
    if !feasible_bounds(n, limits, allow_cash) {
        return Err(invalid("infeasible long-only portfolio bounds"));
    }
    if n.checked_mul(n) != Some(cov.len()) || !cov.iter().all(|v| v.is_finite()) {
        return Err(invalid(
            "expected a finite square covariance matrix in symbol order",
        ));
    }

    // A covariance can be singular. Test Cholesky with a roundoff-sized
    // diagonal shift on a scaled copy; use the original matrix for allocation.
    let scale = cov.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        return Ok(());
    }
    let tolerance = 64.0 * f64::EPSILON * n as f64;
    let mut lower = vec![0.0; cov.len()];
    for i in 0..n {
        for j in 0..=i {
            let a = cov[i * n + j] / scale;
            if (a - cov[j * n + i] / scale).abs() > tolerance {
                return Err(invalid("covariance matrix must be symmetric"));
            }
            let cross: f64 = (0..j).map(|k| lower[i * n + k] * lower[j * n + k]).sum();
            lower[i * n + j] = if i == j {
                let pivot = a + tolerance - cross;
                if a < 0.0 || !pivot.is_finite() || pivot <= 0.0 {
                    return Err(invalid("covariance matrix must be positive semidefinite"));
                }
                pivot.sqrt()
            } else {
                (a - cross) / lower[j * n + j]
            };
        }
    }
    Ok(())
}

/// Euclidean projection onto the capped simplex. A common shift and clipping
/// preserve the budget even when multiple caps bind. With optional cash, stop
/// at the clipped weights if they already fit within the budget.
fn project_budget(w: &mut [f64], limits: &PortfolioConstraints, allow_cash: bool, budget: f64) {
    let clip = |v: f64| v.clamp(limits.min_weight, limits.max_weight);
    let total = |shift: f64| w.iter().map(|x| clip(x + shift)).sum::<f64>();
    // All starting values are normalized long-only weights.
    let (mut lo, mut hi) = (-1.0, 1.0);
    let clipped = total(0.0);
    let shift = if (clipped - budget).abs() <= 1e-14 || (allow_cash && clipped <= budget) {
        0.0
    } else {
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if total(mid) < budget {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    for weight in w {
        *weight = clip(*weight + shift);
    }
}

/// Final gate shared by all allocation methods after solving.
fn within_budget(weights: &[f64], limits: &PortfolioConstraints, allow_cash: bool) -> bool {
    // Check each weight before arithmetic, including NaN and both infinities.
    if weights
        .iter()
        .any(|w| !(limits.min_weight..=limits.max_weight).contains(w))
    {
        return false;
    }
    let total: f64 = weights.iter().sum();
    total <= 1.0 + BUDGET_TOLERANCE && (allow_cash || total >= 1.0 - BUDGET_TOLERANCE)
}

fn checked_result(
    symbols: &[String],
    cov: &[f64],
    limits: &PortfolioConstraints,
    weights: Vec<f64>,
    method: OptimizationMethod,
    allow_cash: bool,
) -> PortfolioResult<OptimizationResult> {
    if symbols.len() != weights.len() || !within_budget(&weights, limits, allow_cash) {
        return Err(invalid(
            "solver returned weights outside the feasible budget",
        ));
    }
    let risk = portfolio_vol(&weights, cov, symbols.len());
    if !risk.is_finite() {
        return Err(invalid("non-finite portfolio risk"));
    }
    Ok(OptimizationResult {
        symbols: symbols.to_vec(),
        weights,
        risk,
        method,
    })
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_cov(n: usize) -> Vec<f64> {
        let mut cov = vec![0.0_f64; n * n];
        for i in 0..n {
            cov[i * n + i] = 1.0;
        }
        cov
    }

    fn symbols(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("S{i}")).collect()
    }

    #[test]
    fn test_equal_weight_3_assets() {
        let syms = symbols(3);
        let cov = identity_cov(3);
        let alphas = vec![0.0; 3];
        let constraints = PortfolioConstraints::default();
        let result = EqualWeightOptimizer
            .optimize(&syms, &alphas, &cov, &constraints)
            .unwrap();
        for &w in &result.weights {
            assert!((w - 1.0 / 3.0).abs() < 1e-9, "got {w}");
        }
        let sum: f64 = result.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_risk_parity_equal_variance() {
        // With identity covariance, risk parity should give equal weights.
        let syms = symbols(4);
        let cov = identity_cov(4);
        let alphas = vec![0.0; 4];
        let constraints = PortfolioConstraints::default();
        let result = RiskParityOptimizer::default()
            .optimize(&syms, &alphas, &cov, &constraints)
            .unwrap();
        for &w in &result.weights {
            assert!((w - 0.25).abs() < 1e-4, "expected 0.25, got {w}");
        }
    }

    #[test]
    fn test_min_variance_identity_cov() {
        let syms = symbols(3);
        let cov = identity_cov(3);
        let alphas = vec![0.0; 3];
        let constraints = PortfolioConstraints::default();
        let result = MinVarianceOptimizer::default()
            .optimize(&syms, &alphas, &cov, &constraints)
            .unwrap();
        let sum: f64 = result.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "weights don't sum to 1: {sum}");
    }

    #[test]
    fn infeasible_fully_invested_cap_is_rejected() {
        let constraints = PortfolioConstraints {
            max_weight: 0.4,
            ..Default::default()
        };
        for method in [
            OptimizationMethod::EqualWeight,
            OptimizationMethod::RiskParity,
            OptimizationMethod::MinVariance,
            OptimizationMethod::MeanVariance,
        ] {
            assert!(optimize(
                method,
                &symbols(2),
                &[0.0; 2],
                &identity_cov(2),
                &constraints
            )
            .is_err());
        }
    }

    #[test]
    fn test_empty_universe_returns_error() {
        let cov: Vec<f64> = vec![];
        let alphas: Vec<f64> = vec![];
        let constraints = PortfolioConstraints::default();
        assert!(EqualWeightOptimizer
            .optimize(&[], &alphas, &cov, &constraints)
            .is_err());
        assert!(RiskParityOptimizer::default()
            .optimize(&[], &alphas, &cov, &constraints)
            .is_err());
        assert!(MinVarianceOptimizer::default()
            .optimize(&[], &alphas, &cov, &constraints)
            .is_err());
    }

    #[test]
    fn test_optimize_dispatch_equal_weight() {
        let syms = symbols(3);
        let cov = identity_cov(3);
        let alphas = vec![0.0; 3];
        let constraints = PortfolioConstraints::default();
        let result = optimize(
            OptimizationMethod::EqualWeight,
            &syms,
            &alphas,
            &cov,
            &constraints,
        )
        .unwrap();
        assert_eq!(result.method, OptimizationMethod::EqualWeight);
        let sum: f64 = result.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn only_mean_variance_reacts_to_reversed_scores() {
        let symbols = symbols(4);
        let cov = identity_cov(4);
        let limits = PortfolioConstraints::default();
        for method in [
            OptimizationMethod::EqualWeight,
            OptimizationMethod::RiskParity,
            OptimizationMethod::MinVariance,
            OptimizationMethod::MeanVariance,
        ] {
            let solve = |sign: f64| {
                optimize(method, &symbols, &[sign, 0.0, 0.0, -sign], &cov, &limits).unwrap()
            };
            let pos = solve(1.0);
            let neg = solve(-1.0);
            assert_eq!(pos.method, method);
            if method == OptimizationMethod::MeanVariance {
                assert!(pos.weights[0] > pos.weights[3]);
                assert!(neg.weights[0] < neg.weights[3]);
            } else {
                assert_eq!(pos.weights, neg.weights);
            }
        }
    }

    #[test]
    fn test_weights_always_sum_to_one() {
        let syms = symbols(5);
        let cov = identity_cov(5);
        let alphas = vec![0.1, -0.2, 0.3, 0.0, -0.1];
        let constraints = PortfolioConstraints::default();
        for method in [
            OptimizationMethod::EqualWeight,
            OptimizationMethod::RiskParity,
            OptimizationMethod::MinVariance,
        ] {
            let result = optimize(method, &syms, &alphas, &cov, &constraints).unwrap();
            let sum: f64 = result.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "{method:?} weights sum to {sum}");
        }
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Compare floating feasibility to an exact integer budget. One to 16
    /// names, floors/caps in sixteenths (including values above 100%).
    #[kani::proof]
    fn portfolio_bounds_match_integer_budget() {
        let n = 1 + u16::from(kani::any::<u8>() % 16);
        let min = u16::from(kani::any::<u8>() % 32);
        let max = u16::from(kani::any::<u8>() % 32);
        let cash = kani::any();
        let bounds = PortfolioConstraints {
            min_weight: f64::from(min) / 16.0,
            max_weight: f64::from(max) / 16.0,
            ..Default::default()
        };
        let accepted = feasible_bounds(n.into(), &bounds, cash);
        let feasible = min <= max && max <= 16 && n * min <= 16 && (cash || n * max >= 16);
        assert!(accepted == feasible);
        kani::cover!(
            accepted && !cash && n * max == 16,
            "fully invested at the cap"
        );
        kani::cover!(accepted && cash && n * max < 16, "residual cash");
        kani::cover!(!accepted && n * min > 16, "excessive floors");
    }

    /// No assumptions on the two IEEE 754 inputs. In either cash mode an
    /// accepted book must be finite, long-only, under the cap and in budget.
    #[kani::proof]
    #[kani::unwind(4)]
    fn portfolio_output_rejects_nonfinite_or_overweight() {
        let w: [f64; 2] = kani::any();
        let cash = kani::any();
        let bounds = PortfolioConstraints {
            max_weight: 0.75,
            ..Default::default()
        };
        let accepted = within_budget(&w, &bounds, cash);
        if accepted {
            assert!(w[0].is_finite() && w[1].is_finite());
            assert!(w[0] >= 0.0 && w[1] >= 0.0);
            assert!(w[0] <= 0.75 && w[1] <= 0.75);
            assert!(w[0] + w[1] <= 1.0 + 1e-10);
            assert!(cash || w[0] + w[1] >= 1.0 - 1e-10);
        }
        kani::cover!(accepted && !cash, "fully invested result");
        kani::cover!(accepted && cash && w[0] + w[1] < 0.5, "partial investment");
        kani::cover!(!accepted && w[1].is_nan(), "NaN rejected");
        kani::cover!(
            !accepted && w[0] == 0.875 && w[1] == 0.125,
            "over cap at full budget"
        );
        kani::cover!(
            !accepted && w[0] == 0.75 && w[1] == 0.75,
            "over budget at legal caps"
        );
    }
}
