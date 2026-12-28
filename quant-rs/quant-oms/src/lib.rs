//! `quant-oms` — Pure-Rust Order Management System.
//!
//! Provides:
//! - `Order`, `Fill`, `Position` data models with enumerations
//! - `SqliteStateStore` — write-through SQLite persistence
//! - `OrderManagementSystem` — stateful order book + position tracker
//!
//! No Python dependency — usable from any Rust context or via PyO3 bindings.

pub mod accounting;
pub mod alpaca;
pub mod broker;
pub mod error;
pub mod models;
mod settlement;
pub mod store;
pub mod system;

pub use alpaca::{buy_limit_price, AlpacaBrokerAdapter};
pub use broker::{AccountInfo, Broker, BrokerError, BrokerOrder, BrokerPosition};
pub use error::{OmsError, OmsResult};
pub use models::{Fill, Order, OrderSide, OrderStatus, OrderType, Position, TimeInForce};
pub use store::{SqliteStateStore, PROGRAM_SINCE};
pub use system::OrderManagementSystem;
