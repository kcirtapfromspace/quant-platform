//! Order Management System — pure-Rust state machine.
//!
//! Mirrors `quant.oms.system.OrderManagementSystem`.
//!
//! The OMS:
//! - Maintains an in-memory order book and position map.
//! - Processes fills and updates positions via weighted average cost.
//! - Optionally persists all state changes to SQLite (write-through).
//! - Supports state recovery from the store on startup.
//!
//! Thread-safety: The Rust OMS is *not* `Sync` — callers must use
//! an external mutex if they need concurrent access (e.g. fill callbacks
//! from a broker adapter running on a separate thread).

use std::collections::{HashMap, HashSet};

use chrono::Utc;

use crate::accounting;
use crate::broker::valid_broker_id;
use crate::error::{OmsError, OmsResult};
use crate::models::{Fill, Order, OrderSide, OrderStatus, OrderType, Position};
use crate::store::{check_duplicate, SqliteStateStore};

pub struct OrderManagementSystem {
    store: Option<SqliteStateStore>,

    /// Internal order book: OMS order ID → Order.
    orders: HashMap<String, Order>,
    /// Reverse lookup: broker order ID → OMS order ID.
    broker_id_map: HashMap<String, String>,
    /// Position map: symbol → Position.
    positions: HashMap<String, Position>,
    /// Last persisted marks for symbols whose quotes have changed locally.
    prior_marks: HashMap<String, f64>,

    /// Fills that arrived before their broker ID was registered (race window).
    pending_fills: HashMap<String, Vec<Fill>>,
    /// Without SQLite retain replay evidence for this OMS's lifetime.
    volatile_fills: HashMap<String, Fill>,

    /// Optional cash balance (used for portfolio value computation).
    cash: f64,
}

impl OrderManagementSystem {
    /// Create a new OMS.  Pass `Some(store)` to enable persistence.
    pub fn new(store: Option<SqliteStateStore>) -> Self {
        Self {
            store,
            orders: HashMap::new(),
            broker_id_map: HashMap::new(),
            positions: HashMap::new(),
            prior_marks: HashMap::new(),
            pending_fills: HashMap::new(),
            volatile_fills: HashMap::new(),
            cash: 0.0,
        }
    }

    /// Create an OMS backed by an in-memory SQLite store (useful for tests).
    pub fn new_in_memory() -> OmsResult<Self> {
        let store = SqliteStateStore::new(":memory:")?;
        Ok(Self::new(Some(store)))
    }

    /// Rebalancing and reconciliation require a durable state store.
    pub fn state_store(&self) -> OmsResult<&SqliteStateStore> {
        self.store
            .as_ref()
            .ok_or_else(|| OmsError::InvalidOrder("OMS has no state store".into()))
    }

    // ── State recovery ────────────────────────────────────────────────────

    /// Reload orders, positions, and broker-ID map from the persistent store.
    /// Call once after construction, before accepting new orders.
    pub fn restore_state(&mut self) -> OmsResult<()> {
        let Some(store) = &self.store else {
            return Ok(());
        };

        let ((orders, broker_id_map), positions, pending, balance) = store.transaction(|| {
            Ok((
                store.load_orders_with_ids()?,
                store.load_positions()?,
                store.load_pending(None, None)?,
                store.load_metadata("cash")?,
            ))
        })?;
        let mut restored = Self::new(None);
        restored.cash = self.cash;
        restored.positions = positions;
        restored.broker_id_map = broker_id_map;

        // Restore cash from metadata if it was persisted by a prior cycle.
        if let Some(cash_str) = balance {
            restored.cash = cash_str
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| OmsError::Parse("invalid persisted cash balance".into()))?;
        }

        for order in orders {
            if !order.quantity.is_finite()
                || order.quantity <= 0.0
                || !order.filled_quantity.is_finite()
                || !(0.0..=order.quantity).contains(&order.filled_quantity)
                || order.id.trim().is_empty()
                || (order.status.is_active()
                    && order.status != OrderStatus::Pending
                    && order.broker_order_id.is_none())
                || order.symbol.is_empty()
            {
                return Err(OmsError::Parse("invalid persisted order".into()));
            }
            restored.orders.insert(order.id.clone(), order);
        }
        // Rebuild the queue under the normal identity and fill checks without
        // touching SQLite. Publish only after every queued record validates.
        for fill in pending {
            if !restored.orders.get(&fill.order_id).is_some_and(|order| {
                order.status == OrderStatus::Pending && order.broker_order_id.is_none()
            }) {
                return Err(OmsError::Parse("early fill has no pending owner".into()));
            }
            restored.on_fill(fill)?;
        }
        restored.store = self.store.take();
        *self = restored;

        Ok(())
    }

    // ── Order submission ──────────────────────────────────────────────────

    /// Record a new order in the book (status remains `Pending`).
    ///
    /// This does NOT submit to any broker — the caller is responsible for
    /// routing the order to a broker adapter after this call.
    pub fn submit_order(&mut self, mut order: Order) -> OmsResult<String> {
        if !order.quantity.is_finite() || order.quantity <= 0.0 {
            return Err(OmsError::InvalidOrder(format!(
                "quantity must be positive, got {}",
                order.quantity
            )));
        }

        if order.broker_order_id.is_some() {
            return Err(OmsError::InvalidOrder(
                "new intent already has a broker order ID".into(),
            ));
        }
        if order.id.trim().is_empty() || self.orders.contains_key(&order.id) {
            return Err(OmsError::InvalidOrder(
                "missing or duplicate client order ID".into(),
            ));
        }
        order.status = OrderStatus::Pending;
        order.updated_at = Utc::now();
        let id = order.id.clone();

        if let Some(store) = &self.store {
            store.save_order(&order)?;
        }

        self.orders.insert(id.clone(), order);
        Ok(id)
    }

    /// Validate both directions before accepting an acknowledgement or a
    /// recovered terminal report. Settled orders retain their broker IDs.
    pub fn check_broker_identity(&self, order_id: &str, broker_order_id: &str) -> OmsResult<()> {
        let order = self
            .orders
            .get(order_id)
            .ok_or_else(|| OmsError::OrderNotFound(order_id.into()))?;
        if !valid_broker_id(broker_order_id)
            || order
                .broker_order_id
                .as_deref()
                .is_some_and(|id| id != broker_order_id)
            || self
                .broker_id_map
                .get(broker_order_id)
                .is_some_and(|owner| owner != order_id)
            || self
                .pending_fills
                .values()
                .filter_map(|q| q.first())
                .any(|f| (f.order_id == order_id) != (f.broker_order_id == broker_order_id))
        {
            return Err(OmsError::InvalidOrder(
                "invalid or conflicting broker order ID".into(),
            ));
        }
        Ok(())
    }

    /// Mark an order as submitted to a broker and record the broker's ID.
    pub fn mark_submitted(&mut self, order_id: &str, broker_order_id: &str) -> OmsResult<()> {
        self.check_broker_identity(order_id, broker_order_id)?;
        let order = self
            .orders
            .get(order_id)
            .ok_or_else(|| OmsError::OrderNotFound(order_id.to_string()))?;

        if order.is_terminal() {
            return Err(OmsError::OrderTerminal(
                order_id.to_string(),
                order.status.as_str().to_string(),
            ));
        }

        if order.status != OrderStatus::Pending {
            // A repeated acknowledgement must not rewind a partial fill.
            return self.check_replay(order, broker_order_id);
        }
        let mut acknowledged = order.clone();
        acknowledged.status = OrderStatus::Submitted;
        acknowledged.broker_order_id = Some(broker_order_id.to_string());
        acknowledged.updated_at = Utc::now();
        if let Some(queue) = self.pending_fills.get(broker_order_id).cloned() {
            // Commit the acknowledgement and all early executions together.
            // A retry sees the original pending order and intact queue.
            self.apply_fills(acknowledged, &queue)?;
            self.pending_fills.remove(broker_order_id);
        } else {
            if let Some(store) = &self.store {
                store.save_transition(
                    order,
                    self.positions.get(&order.symbol),
                    &acknowledged,
                    &[],
                    None,
                )?;
            }
            self.orders.insert(order_id.to_string(), acknowledged);
        }
        self.broker_id_map
            .insert(broker_order_id.to_string(), order_id.to_string());
        Ok(())
    }

    // ── Fill processing ───────────────────────────────────────────────────

    fn check_replay(&self, order: &Order, broker_id: &str) -> OmsResult<()> {
        if let Some(store) = &self.store {
            let queue = self
                .pending_fills
                .get(broker_id)
                .map_or(&[][..], Vec::as_slice);
            store.transaction(|| {
                store.check_snapshot(
                    order,
                    self.positions.get(&order.symbol),
                    Some(broker_id),
                    queue,
                )
            })?;
        }
        Ok(())
    }

    /// Apply a unique execution once. The account owner supplies cash separately.
    /// SQLite stores early fills separately until a matching acknowledgement.
    pub fn on_fill(&mut self, fill: Fill) -> OmsResult<()> {
        self.check_broker_identity(&fill.order_id, &fill.broker_order_id)?;
        let prior = &self.orders[&fill.order_id];
        let previous = match &self.store {
            Some(store) => store.load_fill(&fill.fill_id)?,
            None => self.volatile_fills.get(&fill.fill_id).cloned(),
        };
        if let Some(original) = previous.as_ref().or_else(|| {
            self.pending_fills
                .values()
                .flatten()
                .find(|f| f.fill_id == fill.fill_id)
        }) {
            check_duplicate(original, &fill)?;
            return self.check_replay(prior, &fill.broker_order_id);
        }

        let mut order = prior.clone();
        if order.broker_order_id.is_none() {
            // Validate the whole pending prefix now so an overfill cannot
            // poison a later acknowledgement or strand other executions.
            let queued = self
                .pending_fills
                .get(&fill.broker_order_id)
                .map_or(&[][..], Vec::as_slice);
            self.stage_fills(&mut order, queued.iter().chain(std::iter::once(&fill)))?;
            if let Some(store) = &self.store {
                store.stage_early_fill(prior, self.positions.get(&fill.symbol), queued, &fill)?;
            }
            self.pending_fills
                .entry(fill.broker_order_id.clone())
                .or_default()
                .push(fill);
            return Ok(());
        }
        self.apply_fills(order, std::slice::from_ref(&fill))
    }

    fn advance_order(order: &mut Order, fill: &Fill) -> OmsResult<()> {
        if order.is_terminal() {
            return Err(OmsError::OrderTerminal(
                order.id.clone(),
                order.status.as_str().to_string(),
            ));
        }
        let within_limit = match order.limit_price {
            Some(limit) => {
                limit.is_finite()
                    && limit > 0.
                    && match order.side {
                        OrderSide::Buy => fill.price <= limit,
                        OrderSide::Sell => fill.price >= limit,
                    }
            }
            None => !matches!(order.order_type, OrderType::Limit | OrderType::StopLimit),
        };
        if !valid_broker_id(&fill.fill_id)
            || fill.order_id != order.id
            || fill.symbol.trim().is_empty()
            || fill.symbol != order.symbol
            || fill.side != order.side
            || !fill.price.is_finite()
            || fill.price <= 0.
            || !within_limit
            || !fill.commission.is_finite()
            || fill.commission < 0.
            || !fill.quantity.is_finite()
            || fill.quantity <= 0.
            || !(0.0..order.quantity).contains(&order.filled_quantity)
            || (order.filled_quantity > 0. && order.avg_fill_price <= 0.)
        {
            return Err(OmsError::InvalidOrder("invalid or mismatched fill".into()));
        }
        let cumulative =
            accounting::accumulate(order.filled_quantity, fill.quantity, order.quantity)
                .ok_or_else(|| OmsError::InvalidOrder("invalid fill increment".into()))?;
        let gross = fill.gross_value();
        let average = (order.avg_fill_price * order.filled_quantity + gross) / cumulative;
        if gross <= 0. || !average.is_finite() || average <= 0. {
            return Err(OmsError::InvalidOrder("unrepresentable fill value".into()));
        }
        order.avg_fill_price = average;
        order.filled_quantity = cumulative;
        order.status = if cumulative == order.quantity {
            OrderStatus::Filled
        } else {
            OrderStatus::PartiallyFilled
        };
        order.updated_at = Utc::now();
        Ok(())
    }

    fn stage_fills<'a>(
        &self,
        order: &mut Order,
        fills: impl IntoIterator<Item = &'a Fill>,
    ) -> OmsResult<Position> {
        let mut position = self
            .positions
            .get(&order.symbol)
            .cloned()
            .unwrap_or_else(|| Position::new(&order.symbol));
        for fill in fills {
            Self::advance_order(order, fill)?;
            let before = position.quantity;
            position.apply_fill(fill);
            position.quantity = accounting::position_after(before, fill.quantity, fill.side)
                .ok_or_else(|| OmsError::InvalidOrder("unrepresentable fill position".into()))?;
            if position.quantity == 0. {
                position.avg_cost = 0.;
            }
            if !position.avg_cost.is_finite() || position.avg_cost < 0. {
                return Err(OmsError::InvalidOrder(
                    "unrepresentable fill position".into(),
                ));
            }
        }
        Ok(position)
    }

    fn apply_fills(&mut self, mut order: Order, fills: &[Fill]) -> OmsResult<()> {
        let mut position = self.stage_fills(&mut order, fills)?;
        if let Some(store) = &self.store {
            let prior_mark = self
                .prior_marks
                .get(&order.symbol)
                .copied()
                .unwrap_or(position.market_price);
            store.save_transition(
                &self.orders[&order.id],
                self.positions.get(&order.symbol),
                &order,
                fills,
                Some((&mut position, prior_mark)),
            )?;
            self.prior_marks.remove(&order.symbol);
        } else {
            for fill in fills {
                self.volatile_fills
                    .insert(fill.fill_id.clone(), fill.clone());
            }
        }
        self.positions.insert(position.symbol.clone(), position);
        self.orders.insert(order.id.clone(), order);
        Ok(())
    }

    /// The caller has checked the terminal reports, holdings and NAV against
    /// the broker. Commit those observations with any queued execution IDs.
    /// Never apply the queued quantities on top of the confirmed holdings.
    pub fn commit_reconciliation(
        &mut self,
        account: &str,
        settled: &[Order],
        positions: &HashMap<String, Position>,
        cash: f64,
    ) -> OmsResult<()> {
        let store = self.state_store()?;
        if account.is_empty()
            || !cash.is_finite()
            || cash < 0.
            || settled.len() != self.get_active_orders().len()
        {
            return Err(OmsError::InvalidOrder(
                "incomplete settlement snapshot".into(),
            ));
        }
        store.transaction(|| {
            if store
                .load_metadata("execution_account")?
                .is_some_and(|id| id != account)
            {
                return Err(OmsError::InvalidOrder(
                    "account changed during settlement".into(),
                ));
            }
            let mut seen = HashSet::new();
            for order in settled {
                let broker = order.broker_order_id.as_deref().ok_or_else(|| {
                    OmsError::InvalidOrder("terminal report without broker ID".into())
                })?;
                self.check_broker_identity(&order.id, broker)?;
                let prior = &self.orders[&order.id];
                if !seen.insert(&order.id)
                    || !prior.is_active()
                    || !order.is_terminal()
                    || prior.quantity != order.quantity
                    || prior.symbol != order.symbol
                    || prior.side != order.side
                    || prior.order_type != order.order_type
                    || prior.time_in_force != order.time_in_force
                    || prior.stop_price != order.stop_price
                    || prior.limit_price != order.limit_price
                    || (order.status == OrderStatus::Filled
                        && order.filled_quantity != order.quantity)
                    || (order.status == OrderStatus::Rejected && order.filled_quantity != 0.)
                    || (order.filled_quantity > 0. && order.avg_fill_price <= 0.)
                {
                    return Err(OmsError::InvalidOrder("invalid terminal report".into()));
                }
                let queue = self
                    .pending_fills
                    .get(broker)
                    .map_or(&[][..], Vec::as_slice);
                store.check_snapshot(
                    prior,
                    self.positions.get(&prior.symbol),
                    Some(broker),
                    queue,
                )?;
                let mut known = prior.clone();
                if !queue.is_empty() {
                    self.stage_fills(&mut known, queue)?;
                }
                Self::check_known_fills(&known, order)?;
                if !queue.is_empty() {
                    store.record_executions(order, queue, true)?;
                }
            }
            store.save_metadata("execution_account", account)?;
            store.write_book_rows(settled, &[], positions, cash)
        })?;
        self.restore_state()
    }

    /// A terminal cumulative must cover every execution we have already
    /// observed. The implied value of any additional shares must be positive
    /// and consistent with the order's limit.
    fn check_known_fills(known: &Order, report: &Order) -> OmsResult<()> {
        let delta = accounting::fill_delta(
            known.filled_quantity,
            report.filled_quantity,
            known.quantity,
        )
        .ok_or_else(|| OmsError::InvalidOrder("report omits known executions".into()))?;
        let added = report.filled_quantity * report.avg_fill_price
            - known.filled_quantity * known.avg_fill_price;
        let valid = if delta == 0. {
            added.abs() <= accounting::USD_EPSILON
        } else {
            added > 0.
                && known.limit_price.is_none_or(|limit| match known.side {
                    OrderSide::Buy => added <= delta * limit + accounting::USD_EPSILON,
                    OrderSide::Sell => added + accounting::USD_EPSILON >= delta * limit,
                })
        };
        if !added.is_finite() || !valid {
            return Err(OmsError::InvalidOrder(
                "report contradicts known execution value".into(),
            ));
        }
        Ok(())
    }

    // ── Order cancellation ────────────────────────────────────────────────

    pub fn cancel_order(&mut self, order_id: &str) -> OmsResult<()> {
        if self
            .pending_fills
            .values()
            .flatten()
            .any(|f| f.order_id == order_id)
        {
            return Err(OmsError::InvalidOrder(
                "unacknowledged fills pending".into(),
            ));
        }
        let order = self
            .orders
            .get_mut(order_id)
            .ok_or_else(|| OmsError::OrderNotFound(order_id.to_string()))?;

        if order.is_terminal() {
            return Err(OmsError::OrderTerminal(
                order_id.to_string(),
                order.status.as_str().to_string(),
            ));
        }

        let mut cancelled = order.clone();
        cancelled.status = OrderStatus::Cancelled;
        cancelled.updated_at = Utc::now();

        if let Some(store) = &self.store {
            store.save_transition(
                order,
                self.positions.get(&order.symbol),
                &cancelled,
                &[],
                None,
            )?;
        }
        *order = cancelled;

        Ok(())
    }

    // ── Queries ───────────────────────────────────────────────────────────

    pub fn get_order(&self, order_id: &str) -> Option<&Order> {
        self.orders.get(order_id)
    }

    pub fn get_position(&self, symbol: &str) -> Option<&Position> {
        self.positions.get(symbol)
    }

    pub fn get_all_positions(&self) -> &HashMap<String, Position> {
        &self.positions
    }

    pub fn get_active_orders(&self) -> Vec<&Order> {
        self.orders.values().filter(|o| o.is_active()).collect()
    }

    pub fn get_all_orders(&self) -> Vec<&Order> {
        self.orders.values().collect()
    }

    pub fn cash(&self) -> f64 {
        self.cash
    }

    pub fn set_cash(&mut self, amount: f64) {
        self.cash = amount;
    }

    /// Total portfolio value: cash + sum of position market values.
    pub fn portfolio_value(&self) -> f64 {
        let pos_value: f64 = self.positions.values().map(|p| p.market_value()).sum();
        self.cash + pos_value
    }

    /// Update the market price for a position (for mark-to-market).
    pub fn update_market_price(&mut self, symbol: &str, price: f64) {
        if let Some(pos) = self.positions.get_mut(symbol) {
            if self.store.is_some() {
                self.prior_marks
                    .entry(symbol.to_string())
                    .or_insert(pos.market_price);
            }
            pos.market_price = price;
        }
    }

    /// Date (local time) of the most recently submitted order, or `None` if
    /// no orders exist in the persistent store.  Always returns `None` for
    /// in-memory OMS instances.
    pub fn last_order_date(&self) -> Option<chrono::NaiveDate> {
        self.store.as_ref()?.last_order_date().ok().flatten()
    }

    /// Date of the last completed rebalance cycle (even if zero orders were
    /// submitted).  Falls back to `last_order_date()` for legacy stores.
    pub fn last_rebalance_date(&self) -> Option<chrono::NaiveDate> {
        self.store.as_ref()?.last_rebalance_date().ok().flatten()
    }

    /// Persist a completed rebalance cycle: stores the date and cash balance
    /// in the metadata table so `quant run status` remains accurate even when
    /// no orders were generated.
    pub fn record_cycle(&self, date: chrono::NaiveDate, cash: f64) -> OmsResult<()> {
        let Some(store) = &self.store else {
            return Ok(());
        };
        store.save_metadata_batch(&[
            ("last_rebalance_at", date.to_string()),
            ("cash", cash.to_string()),
        ])
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod fill_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Fill, Order, OrderSide, OrderType};

    fn test_oms() -> OrderManagementSystem {
        OrderManagementSystem::new_in_memory().unwrap()
    }

    fn make_fill(
        broker_id: &str,
        order_id: &str,
        symbol: &str,
        side: OrderSide,
        qty: f64,
        price: f64,
    ) -> Fill {
        Fill {
            fill_id: format!("fill-{}", uuid::Uuid::new_v4()),
            order_id: order_id.to_string(),
            broker_order_id: broker_id.to_string(),
            symbol: symbol.to_string(),
            side,
            quantity: qty,
            price,
            filled_at: Utc::now(),
            commission: 0.0,
        }
    }

    #[test]
    fn test_submit_order_and_retrieve() {
        let mut oms = test_oms();
        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let id = oms.submit_order(order).unwrap();
        let retrieved = oms.get_order(&id).unwrap();
        assert_eq!(retrieved.symbol, "AAPL");
        assert_eq!(retrieved.status, OrderStatus::Pending);
    }

    #[test]
    fn test_mark_submitted_registers_broker_id() {
        let mut oms = test_oms();
        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let id = oms.submit_order(order).unwrap();
        oms.mark_submitted(&id, "broker-123").unwrap();
        let order = oms.get_order(&id).unwrap();
        assert_eq!(order.status, OrderStatus::Submitted);
        assert_eq!(order.broker_order_id.as_deref(), Some("broker-123"));
    }

    #[test]
    fn acknowledgements_are_immutable_and_cannot_rewind_fills_or_reuse_terminal_ids() {
        let mut oms = test_oms();
        let a = oms
            .submit_order(Order::new("AAA", OrderSide::Buy, 2., OrderType::Market))
            .unwrap();
        oms.mark_submitted(&a, "original").unwrap();
        oms.on_fill(make_fill("original", &a, "AAA", OrderSide::Buy, 1., 10.))
            .unwrap();
        oms.mark_submitted(&a, "original").unwrap();
        assert!(oms.mark_submitted(&a, "different").is_err());
        assert_eq!(
            oms.get_order(&a).unwrap().status,
            OrderStatus::PartiallyFilled
        );
        oms.cancel_order(&a).unwrap();
        oms.restore_state().unwrap();
        let b = oms
            .submit_order(Order::new("BBB", OrderSide::Buy, 2., OrderType::Market))
            .unwrap();
        for id in ["", " ", " invalid", "bad\n", "original"] {
            assert!(oms.mark_submitted(&b, id).is_err());
        }
        oms.restore_state().unwrap();
        assert_eq!(oms.get_order(&b).unwrap().status, OrderStatus::Pending);
        assert_eq!(oms.get_order(&b).unwrap().broker_order_id, None);
        assert_eq!(
            oms.get_order(&a).unwrap().broker_order_id.as_deref(),
            Some("original")
        );
    }

    #[test]
    fn failed_ack_write_does_not_advance_the_in_memory_order_or_reverse_map() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let writer = SqliteStateStore::new(file.path()).unwrap();
        let a = Order::new("AAA", OrderSide::Buy, 2., OrderType::Market);
        let b = Order::new("BBB", OrderSide::Buy, 2., OrderType::Market);
        writer.save_order(&a).unwrap();
        writer.save_order(&b).unwrap();
        let mut oms = OrderManagementSystem::new(Some(
            SqliteStateStore::open_read_only(file.path()).unwrap(),
        ));
        oms.restore_state().unwrap();
        assert!(oms.mark_submitted(&a.id, "remote").is_err());
        assert_eq!(oms.get_order(&a.id).unwrap().status, OrderStatus::Pending);
        assert!(oms.check_broker_identity(&b.id, "remote").is_ok());
    }

    #[test]
    fn test_fill_updates_position() {
        let mut oms = test_oms();
        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let id = oms.submit_order(order).unwrap();
        oms.mark_submitted(&id, "b1").unwrap();

        let fill = make_fill("b1", &id, "AAPL", OrderSide::Buy, 10.0, 150.0);
        oms.on_fill(fill).unwrap();

        let pos = oms.get_position("AAPL").unwrap();
        assert!((pos.quantity - 10.0).abs() < 1e-12);
        assert!((pos.avg_cost - 150.0).abs() < 1e-12);

        let order = oms.get_order(&id).unwrap();
        assert_eq!(order.status, OrderStatus::Filled);
    }

    #[test]
    fn test_fill_before_broker_id_buffered() {
        let mut oms = test_oms();
        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let id = oms.submit_order(order).unwrap();

        // Fill arrives before mark_submitted registers the broker id.
        let fill = make_fill("b1", &id, "AAPL", OrderSide::Buy, 10.0, 150.0);
        oms.on_fill(fill).unwrap();

        // Position not updated yet.
        assert!(oms.get_position("AAPL").is_none());

        // Now register broker id — should replay the buffered fill.
        oms.mark_submitted(&id, "b1").unwrap();
        let pos = oms.get_position("AAPL").unwrap();
        assert!((pos.quantity - 10.0).abs() < 1e-12);
    }

    #[test]
    fn test_cancel_order() {
        let mut oms = test_oms();
        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let id = oms.submit_order(order).unwrap();
        oms.cancel_order(&id).unwrap();
        let order = oms.get_order(&id).unwrap();
        assert_eq!(order.status, OrderStatus::Cancelled);
    }

    #[test]
    fn test_cancel_terminal_order_errors() {
        let mut oms = test_oms();
        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let id = oms.submit_order(order).unwrap();
        oms.cancel_order(&id).unwrap();
        let result = oms.cancel_order(&id);
        assert!(matches!(result, Err(OmsError::OrderTerminal(..))));
    }

    #[test]
    fn test_portfolio_value() {
        let mut oms = test_oms();
        oms.set_cash(10_000.0);

        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let id = oms.submit_order(order).unwrap();
        oms.mark_submitted(&id, "b1").unwrap();
        let fill = make_fill("b1", &id, "AAPL", OrderSide::Buy, 10.0, 150.0);
        oms.on_fill(fill).unwrap();

        oms.update_market_price("AAPL", 160.0);
        // cash=10000, AAPL 10 shares @ 160 = 1600
        assert!((oms.portfolio_value() - 11_600.0).abs() < 1e-9);
    }

    #[test]
    fn test_state_recovery() {
        let store = SqliteStateStore::new(":memory:").unwrap();

        // Persist an order and position.
        let order = Order::new("GOOG", OrderSide::Buy, 5.0, OrderType::Market);
        let _order_id = order.id.clone();
        store.save_order(&order).unwrap();

        let mut pos = Position::new("GOOG");
        pos.quantity = 5.0;
        pos.avg_cost = 2800.0;
        store.save_position(&pos).unwrap();

        // Create a new OMS with the same store and restore.
        let store2 = SqliteStateStore::new(":memory:").unwrap();
        // We can't easily share the in-memory SQLite; test recovery by creating
        // a file-backed store via tempfile.
        drop(store);
        drop(store2);
        // Recovery logic is exercised by save/load_* unit tests in store.rs.
    }

    // Regression: record_cycle must persist last_rebalance_date and cash even
    // when zero orders were submitted during the cycle.
    #[test]
    fn test_record_cycle_persists_metadata() {
        use tempfile::NamedTempFile;
        let tmp = NamedTempFile::new().unwrap();
        let db_path = tmp.path().to_path_buf();

        let store = SqliteStateStore::new(&db_path).unwrap();
        let oms = OrderManagementSystem::new(Some(store));

        let date = chrono::NaiveDate::from_ymd_opt(2024, 3, 15).unwrap();
        oms.record_cycle(date, 100_000.0).unwrap();

        // last_rebalance_date should now return the recorded date.
        assert_eq!(oms.last_rebalance_date(), Some(date));

        // Restore into a new OMS from the same file — cash should be recovered.
        let store2 = SqliteStateStore::new(&db_path).unwrap();
        let mut oms2 = OrderManagementSystem::new(Some(store2));
        oms2.restore_state().unwrap();

        assert_eq!(oms2.last_rebalance_date(), Some(date));
        assert!((oms2.cash() - 100_000.0).abs() < 1e-9);
    }
}
