//! Pure-Rust risk engine: position sizing, exposure limits, circuit breaker.

pub mod circuit_breaker;
pub mod limits;
#[cfg(kani)]
mod proofs;
pub mod sizing;
mod trading;
pub use trading::{buy_budget, reserve_debit, sell_quantity, updated_peak, TradingHalt};

pub use circuit_breaker::DrawdownCircuitBreaker;
pub use limits::ExposureLimits;
pub use sizing::{
    kelly_fraction, position_size_fixed_fraction, position_size_vol_target, SizingMethod,
};
