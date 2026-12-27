//! `quant-portfolio` — Pure-Rust portfolio construction engine.
//!
//! Provides:
//! - Alpha score combination (equal-weight, static-weight, conviction)
//! - Covariance matrix estimation from return histories
//! - Portfolio optimizers: equal-weight, risk-parity, min-variance, mean-variance
//! - Threshold-based rebalancing with trade generation

pub mod alpha;
pub mod covariance;
pub mod error;
pub mod optimizer;
pub mod rebalancer;

pub use alpha::{AlphaCombiner, AlphaScore, CombinationMethod};
pub use covariance::estimate_covariance;
pub use error::{PortfolioError, PortfolioResult};
pub use optimizer::{
    optimize_mean_variance, MeanVarianceConfig, OptimizationMethod, OptimizationResult, Optimizer,
    PortfolioConstraints, RiskModel,
};
pub use rebalancer::{RebalanceResult, Rebalancer, Trade};
