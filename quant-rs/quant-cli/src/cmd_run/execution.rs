//! Convert a reconciled, long-only book into a bounded batch of share orders.
//! Outstanding or ambiguous broker orders block the batch rather than being
//! treated as unfilled buys or as proceeds available to spend.

use super::risk::{Assessment, RiskLimits};
use std::collections::{HashMap, HashSet};

use anyhow::{ensure, Context, Result};
use chrono::{NaiveDate, Utc};
use quant_oms::{
    accounting::{self, SHARE_TICK, USD_EPSILON},
    buy_limit_price, AlpacaBrokerAdapter, Broker, Fill, Order, OrderManagementSystem, OrderSide,
    OrderStatus, OrderType, Position,
};
use quant_portfolio::{RebalanceResult, Rebalancer};
use quant_risk::{buy_budget, reserve_debit, sell_quantity, ExposureLimits};

pub(super) struct Book {
    pub nav: f64,
    pub cash: f64,
    pub buying_power: f64,
    pub prior_close: Option<f64>,
    pub positions: HashMap<String, Position>,
}

impl Book {
    pub fn weights(&self) -> HashMap<String, f64> {
        self.positions
            .values()
            .filter(|p| p.quantity > 0.)
            .map(|p| (p.symbol.clone(), p.market_value() / self.nav))
            .collect()
    }
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// Confirm cumulative execution only once. The client ID is persisted before
/// transmission, including when the network dropped the acknowledgement.
fn confirm_intents(
    oms: &OrderManagementSystem,
    broker: &dyn Broker,
    expected: &mut HashMap<String, Position>,
) -> Result<Vec<Order>> {
    let mut settled = Vec::new();
    let mut reported_ids = HashSet::new();
    for intent in oms.get_active_orders() {
        AlpacaBrokerAdapter::validate_order(intent).context("invalid persisted order terms")?;
        let report = broker.get_order_by_client_id(&intent.id).with_context(|| {
            format!(
                "unresolved intent {}: broker reconciliation required",
                intent.id
            )
        })?;
        // Check prior owners, including settled orders, and assignments first
        // observed together in this still-uncommitted reconciliation batch.
        oms.check_broker_identity(&intent.id, &report.id)?;
        ensure!(
            reported_ids.insert(report.id.clone())
                && report.client_order_id == intent.id
                && report.symbol == intent.symbol
                && report.side == intent.side
                && report.quantity == intent.quantity,
            "order identity or quantity mismatch for {}",
            intent.symbol
        );
        ensure!(
            report.status.is_terminal()
                && (intent.filled_quantity..=intent.quantity).contains(&report.filled_quantity)
                && (report.status != OrderStatus::Filled
                    || report.filled_quantity == intent.quantity)
                && (report.status != OrderStatus::Rejected || report.filled_quantity == 0.)
                && (report.filled_quantity == 0.
                    || (positive(report.avg_fill_price)
                        && intent.limit_price.is_none_or(|limit| match intent.side {
                            OrderSide::Buy => report.avg_fill_price <= limit,
                            OrderSide::Sell => report.avg_fill_price >= limit,
                        }))),
            "unsettled or invalid order for {}",
            intent.symbol
        );
        let newly_filled = accounting::fill_delta(
            intent.filled_quantity,
            report.filled_quantity,
            intent.quantity,
        )
        .with_context(|| format!("unrepresentable cumulative fill for {}", intent.symbol))?;
        if newly_filled > 0. {
            let position = expected
                .entry(intent.symbol.clone())
                .or_insert_with(|| Position::new(&intent.symbol));
            position.quantity =
                accounting::position_after(position.quantity, newly_filled, intent.side)
                    .with_context(|| format!("unrepresentable position for {}", intent.symbol))?;
        }
        let mut order = intent.clone();
        order.broker_order_id = Some(report.id);
        order.status = report.status;
        order.filled_quantity = report.filled_quantity;
        order.avg_fill_price = report.avg_fill_price;
        order.updated_at = Utc::now();
        settled.push(order);
    }
    Ok(settled)
}

/// Never infer a flat book from a failed read. Only an empty, reconciled
/// account can bootstrap a new broker-backed OMS. Unowned holdings are not
/// silently adopted, even if their symbol is present in this strategy.
pub(super) fn reconcile(
    oms: &mut OrderManagementSystem,
    broker: Option<&dyn Broker>,
    prices: &HashMap<String, f64>,
    capital: f64,
) -> Result<Book> {
    let store = oms.state_store()?;
    let mut positions = oms.get_all_positions().clone();
    let saved_account = store.load_metadata("execution_account")?;
    ensure!(
        saved_account.is_some() || (positions.is_empty() && oms.get_all_orders().is_empty()),
        "unidentified pre-existing OMS holdings or orders require manual reconciliation"
    );
    let mut settled = Vec::new();
    let mut prior_close = None;
    let mut nav = None;
    let mut buying_power = None;
    let mut cash = oms.cash();
    let account_id;
    for p in positions.values() {
        ensure!(
            p.quantity.is_finite()
                && p.quantity >= 0.
                && (p.quantity == 0. || positive(p.avg_cost)),
            "invalid persisted position for {}",
            p.symbol
        );
    }
    if let Some(b) = broker {
        let account = b.get_account().context("broker NAV unavailable")?;
        ensure!(
            account.status == "ACTIVE" && account.currency == "USD" && !account.id.is_empty(),
            "broker account must be active and USD denominated"
        );
        ensure!(
            positive(account.equity)
                && positive(account.last_equity)
                && (account.equity - account.portfolio_value).abs() <= 0.01
                && account.buying_power.is_finite()
                && account.buying_power >= 0.0,
            "unusable broker balances"
        );
        account_id = format!("paper:{}", account.id);
        ensure!(
            saved_account.as_ref().is_none_or(|id| id == &account_id),
            "broker account or mode changed"
        );
        ensure!(
            !b.has_open_orders()?,
            "outstanding broker orders must settle before rebalancing"
        );
        settled = confirm_intents(oms, b, &mut positions)?;
        let mut confirmed = HashMap::new();
        for p in b.get_positions()? {
            ensure!(
                positive(p.qty)
                    && positive(p.market_value)
                    && positive(p.market_value / p.qty)
                    && positive(p.avg_entry_price)
                    && prices.contains_key(&p.symbol),
                "unexpected or invalid broker position for {}",
                p.symbol
            );
            ensure!(
                positions.contains_key(&p.symbol),
                "unmanaged broker holding for {}",
                p.symbol
            );
            let symbol = p.symbol.clone();
            ensure!(
                confirmed.insert(symbol, p).is_none(),
                "duplicate broker position"
            );
        }
        for (symbol, pos) in &mut positions {
            let actual = confirmed.get(symbol);
            let qty = actual.map_or(0., |p| p.qty);
            ensure!(
                (qty - pos.quantity).abs() < SHARE_TICK / 2.,
                "unreconciled position for {symbol}"
            );
            pos.quantity = qty;
            pos.avg_cost = actual.map_or(0., |p| p.avg_entry_price);
            pos.market_price = actual.map_or(0., |p| p.market_value / p.qty);
        }
        cash = account.cash;
        nav = Some(account.equity);
        buying_power = Some(account.buying_power);
        prior_close = Some(account.last_equity);
    } else {
        account_id = "local".to_string();
        ensure!(
            saved_account.as_ref().is_none_or(|id| id == &account_id),
            "cannot simulate on a broker book"
        );
        ensure!(
            oms.get_active_orders().is_empty(),
            "unresolved local order requires reconciliation"
        );
        if store.load_metadata("cash")?.is_none() {
            ensure!(
                positions.is_empty() && oms.get_all_orders().is_empty() && saved_account.is_none(),
                "existing book has no cash balance"
            );
            cash = capital;
        }
        for (symbol, p) in &mut positions {
            if p.quantity > 0.0 {
                p.market_price = *prices
                    .get(symbol)
                    .with_context(|| format!("price missing for existing position {symbol}"))?;
            }
        }
    }
    ensure!(cash.is_finite() && cash >= 0., "invalid available cash");
    let value = cash + positions.values().map(Position::market_value).sum::<f64>();
    let nav = nav.unwrap_or(value);
    ensure!(
        positive(nav) && (nav - value).abs() <= 0.01 * (1 + positions.len()) as f64,
        "cash and positions do not reconcile to NAV"
    );
    // No new order may be issued until every snapshot check has passed.
    oms.commit_reconciliation(&account_id, &settled, &positions, cash)?;
    Ok(Book {
        cash,
        nav,
        buying_power: buying_power.unwrap_or(cash),
        prior_close,
        positions,
    })
}

/// Alpaca accepts at most nine fractional digits. Round down, never to the
/// nearest share, including when an intent would otherwise oversell.
fn order_quantity_from_notional(notional: f64, price: f64) -> Result<f64> {
    ensure!(
        positive(notional) && positive(price),
        "invalid notional or price"
    );
    let q = ((notional / price) * 1e9).floor() / 1e9;
    ensure!(
        positive(q) && q * price <= notional + USD_EPSILON,
        "unrepresentable share quantity"
    );
    Ok(q)
}

pub(super) struct OrderPlan {
    pub orders: Vec<Order>,
    pub skipped: usize,
    pub turnover: f64,
    one_way_cost: f64,
}

/// Validate the *complete* batch before recording or sending the first order.
/// Cash and exposure are reserved against buys without assuming sells fill first.
pub(super) fn plan(
    book: &Book,
    targets: &HashMap<String, f64>,
    prices: &HashMap<String, f64>,
    budget: f64,
    minimum: f64,
    one_way_cost: f64,
    limits: &ExposureLimits,
) -> Result<OrderPlan> {
    ensure!(
        positive(book.nav)
            && positive(budget)
            && minimum.is_finite()
            && minimum >= 0.
            && (0.0..1.).contains(&one_way_cost),
        "invalid book or trade budget"
    );
    ensure!(
        budget <= book.nav
            && book.cash.is_finite()
            && book.cash >= 0.
            && book.buying_power.is_finite()
            && book.buying_power >= 0.
            && positive(limits.max_position_fraction)
            && positive(limits.max_gross_fraction)
            && positive(limits.max_net_fraction),
        "invalid capital or exposure limits"
    );
    let cap = limits.max_position_fraction * budget;
    let gross_cap = limits
        .max_gross_fraction
        .min(limits.max_net_fraction)
        .min(1.)
        * budget;
    for p in book.positions.values().filter(|p| p.quantity != 0.) {
        ensure!(
            targets.contains_key(&p.symbol) && positive(p.quantity) && positive(p.market_price),
            "missing target or invalid existing position {}",
            p.symbol
        );
    }
    for (sym, &target) in targets {
        ensure!(
            target >= 0. && target * book.nav <= cap + USD_EPSILON,
            "position limit exceeded for {sym}"
        );
        ensure!(
            prices.get(sym).is_some_and(|p| positive(*p)),
            "invalid price for {sym}"
        );
    }
    ensure!(
        targets.values().sum::<f64>() * book.nav <= gross_cap + USD_EPSILON,
        "exposure limit exceeded"
    );

    let existing = book
        .positions
        .values()
        .map(Position::market_value)
        .sum::<f64>();
    // A market move can take a position above its cap, even if turnover is
    // below the normal dead band. Permit reductions only until reconciled.
    let reduce_only = existing > gross_cap + USD_EPSILON
        || book
            .positions
            .values()
            .any(|p| p.market_value() > cap + USD_EPSILON);
    let rebalancer = if reduce_only {
        tracing::warn!("Current exposure exceeds a limit, restricting orders to reductions");
        Rebalancer {
            threshold: 0.,
            min_trade_weight: 0.,
        }
    } else {
        Rebalancer::default()
    };
    let RebalanceResult {
        trades, turnover, ..
    } = rebalancer.rebalance(targets, &book.weights(), book.nav);
    // One extra dollar of reserved costs can require at most a dollar
    // of additional cap trims across a long-only book. Include their fees
    // and at most one rounded-up share tick per holding.
    let requested = trades.iter().map(|t| t.dollar_amount).sum::<f64>();
    let projected = |notional: f64| -> Result<f64> {
        let rounding = book
            .positions
            .values()
            .map(|p| p.market_price * SHARE_TICK)
            .sum::<f64>();
        let fee_buffer = one_way_cost * (notional + rounding) / (1. - one_way_cost);
        ensure!(
            fee_buffer.is_finite() && fee_buffer < book.nav,
            "insufficient NAV for cost reserve"
        );
        Ok(budget.min(book.nav - fee_buffer))
    };
    let post_budget = projected(requested)?;
    let buy_cap = limits.max_position_fraction * post_budget;
    let gross_limit = limits
        .max_net_fraction
        .min(limits.max_gross_fraction)
        .min(1.);
    let desired_buys = trades
        .iter()
        .filter(|t| t.trade_weight > 0.)
        .map(|t| t.dollar_amount)
        .sum::<f64>();
    // Hold separate gross and debit limits. Never count unsettled proceeds.
    let mut available = buy_budget(book.cash, book.buying_power, gross_cap - existing)
        .context("invalid settled funds or gross headroom")?;
    let mut headroom = (post_budget * gross_limit - existing).max(0.);
    let funded = desired_buys > 0. && desired_buys <= available + USD_EPSILON;
    let scale = if funded {
        ((available / (1. + one_way_cost)).min(headroom) / desired_buys).min(1.)
    } else {
        1.
    };
    let mut orders = Vec::new();
    let mut skipped = 0;
    for trade in trades {
        let symbol = trade.symbol;
        let mandatory_sale = trade.trade_weight < 0. && (reduce_only || trade.target_weight == 0.);
        if (reduce_only && trade.trade_weight > 0.)
            || (!mandatory_sale && trade.dollar_amount < minimum)
        {
            tracing::warn!("Skipping {symbol} below minimum or in reduction-only mode");
            skipped += 1;
            continue;
        }
        let position = book.positions.get(&symbol);
        let held = position.map_or(0., |p| p.quantity);
        let price = position
            .filter(|p| p.quantity > 0.)
            .map_or(prices[&symbol], |p| p.market_price);
        let requested = if trade.trade_weight > 0. {
            (trade.dollar_amount * scale).min((buy_cap - held * price).max(0.))
        } else {
            trade.dollar_amount
        };
        // Close a zero target exactly. Dividing weights back into shares
        // otherwise leaves a residual fractional share from roundoff.
        let mut quantity = if trade.target_weight == 0. {
            held
        } else if mandatory_sale {
            // Round a forced reduction up so one residual tick cannot keep
            // the holding above its cap. Inventory still bounds the result.
            ((requested / price) * 1e9).ceil() / 1e9
        } else if requested / price < SHARE_TICK {
            skipped += 1;
            continue;
        } else {
            order_quantity_from_notional(requested, price)?
        };
        let side = if trade.trade_weight < 0. {
            quantity = sell_quantity(quantity, held)
                .with_context(|| format!("invalid sale or inventory for {symbol}"))?;
            OrderSide::Sell
        } else {
            ensure!(
                (held + quantity) * price <= buy_cap + USD_EPSILON,
                "post-buy limit exceeded for {symbol}"
            );
            OrderSide::Buy
        };
        // Summed floating-point debits may put the last otherwise
        // funded leg just over budget. Reduce the quantity by a tick,
        // never loosen the comparison or authorize an overdraft.
        let reserve = |qty: f64| {
            let dollars = qty * price;
            Some((
                reserve_debit(available, dollars + dollars * one_way_cost)?,
                reserve_debit(headroom, dollars)?,
            ))
        };
        if side == OrderSide::Buy && funded && reserve(quantity).is_none() {
            quantity = ((quantity * 1e9).round() - 1.) / 1e9;
        }
        if !mandatory_sale && (quantity <= 0. || quantity * price < minimum) {
            skipped += 1;
            continue;
        }
        if side == OrderSide::Buy {
            let Some((rest, space)) = reserve(quantity) else {
                tracing::warn!("Skipping {symbol} pending confirmed funds for price and costs");
                skipped += 1;
                continue;
            };
            let gross = quantity * price;
            let fee = gross * one_way_cost;
            // Keep the native funding and one-tick retry decisions. Check
            // both rounding steps before any part of the batch can leave.
            ensure!(
                (one_way_cost == 0. || fee > 0.)
                    && accounting::cash_after_fill(available, gross, fee, side) == Some(rest)
                    && accounting::post(headroom, gross, side) == Some(space),
                "unrepresentable cash reservation for {symbol}"
            );
            available = rest;
            headroom = space;
        }
        let mut order = Order::new(symbol, side, quantity, OrderType::Market);
        if book.prior_close.is_some() {
            // A Day limit caps the next-session buy at the price reserved
            // above. It may expire unfilled and must still be reconciled.
            if side == OrderSide::Buy {
                order.order_type = OrderType::Limit;
                order.limit_price = Some(buy_limit_price(price)?);
            }
        }
        orders.push(order);
    }
    if !orders.is_empty() && one_way_cost > 0. {
        // Even an unchanged holding on the cap can be overweight after
        // other fills reduce NAV. Recompute using only executable legs.
        let marked = |o: &Order| {
            let price = book
                .positions
                .get(&o.symbol)
                .filter(|p| p.quantity > 0.)
                .map_or(prices[&o.symbol], |p| p.market_price);
            o.quantity * price
        };
        let net_cap = projected(orders.iter().map(marked).sum())? * limits.max_position_fraction;
        for p in book
            .positions
            .values()
            .filter(|p| p.market_value() > net_cap + USD_EPSILON)
        {
            let trim = (((p.market_value() - net_cap) / p.market_price) * 1e9).ceil() / 1e9;
            let shares = sell_quantity(trim, p.quantity).context("invalid cost-adjusted sale")?;
            if let Some(sale) = orders.iter_mut().find(|o| o.symbol == p.symbol) {
                ensure!(
                    sale.side == OrderSide::Sell,
                    "conflicting orders for {}",
                    p.symbol
                );
                sale.quantity = sale.quantity.max(shares);
            } else {
                orders.push(Order::new(
                    &p.symbol,
                    OrderSide::Sell,
                    shares,
                    OrderType::Market,
                ));
            }
        }
    }
    orders.sort_by(|a, b| {
        (a.side == OrderSide::Buy, &a.symbol).cmp(&(b.side == OrderSide::Buy, &b.symbol))
    });
    if book.prior_close.is_some() {
        for order in &orders {
            AlpacaBrokerAdapter::validate_order(order)?;
        }
    }
    Ok(OrderPlan {
        orders,
        skipped,
        turnover,
        one_way_cost,
    })
}

pub(super) struct Session {
    pub date: NaiveDate,
    pub capital: f64,
    pub risk: RiskLimits,
}

/// Persist intention before POST. If a response is missing, reconciliation
/// on the next cycle is the only way to resolve the pending intent.
pub(super) fn execute(
    oms: &mut OrderManagementSystem,
    broker: Option<&dyn Broker>,
    mut book: Book,
    prices: &HashMap<String, f64>,
    plan: OrderPlan,
    session: Session,
) -> Result<Option<Assessment>> {
    let OrderPlan {
        mut orders,
        one_way_cost,
        ..
    } = plan;
    if let Some(b) = broker {
        // The first broker side effect can outlive this process. The local
        // simulator instead claims the session in its settlement transaction.
        ensure!(
            oms.state_store()?.claim_session(session.date)?,
            "session already claimed, refusing to replay an order batch"
        );
        for order in orders {
            let id = oms.submit_order(order.clone())?;
            let broker_id = b.submit_order(&order).with_context(|| {
                format!("unknown outcome for intent {id}, reconciliation required")
            })?;
            oms.mark_submitted(&id, &broker_id)?;
        }
        oms.record_cycle(session.date, oms.cash())?;
        Ok(None)
    } else {
        // Only the explicit local simulator can create synthetic fills. Persist
        // fills, cash and positions in one transaction, even across a crash.
        let mut fills = Vec::new();
        for order in &mut orders {
            let price = prices[&order.symbol];
            let simulated_id = format!("sim-{}", order.id);
            let fill = Fill {
                fill_id: simulated_id.clone(),
                order_id: order.id.clone(),
                broker_order_id: simulated_id.clone(),
                symbol: order.symbol.clone(),
                side: order.side,
                quantity: order.quantity,
                price,
                filled_at: Utc::now(),
                commission: order.quantity * price * one_way_cost,
            };
            ensure!(
                one_way_cost == 0. || fill.commission > 0.,
                "simulated commission vanished for {}",
                order.symbol
            );
            let position = book
                .positions
                .entry(order.symbol.clone())
                .or_insert_with(|| Position::new(&order.symbol));
            let adjusted = accounting::position_after(position.quantity, fill.quantity, fill.side)
                .filter(|q| *q >= 0.)
                .with_context(|| format!("invalid simulated position for {}", order.symbol))?;
            position.apply_fill(&fill);
            position.quantity = adjusted;
            if adjusted == 0. {
                position.avg_cost = 0.;
            }
            position.market_price = price;
            book.cash = accounting::cash_after_fill(
                book.cash,
                order.quantity * price,
                fill.commission,
                order.side,
            )
            .with_context(|| format!("invalid or unfunded simulated fill for {}", order.symbol))?;
            order.status = OrderStatus::Filled;
            order.broker_order_id = Some(simulated_id);
            order.filled_quantity = order.quantity;
            order.avg_fill_price = price;
            order.updated_at = fill.filled_at;
            fills.push(fill);
        }
        let cash = book.cash;
        let nav = cash
            + book
                .positions
                .values()
                .map(Position::market_value)
                .sum::<f64>();
        let store = oms.state_store()?;
        let assessment = session
            .risk
            .assess(store, session.date, session.capital, nav, None)?;
        store.save_simulation(
            &orders,
            &fills,
            &book.positions,
            cash,
            session.date,
            &assessment.entries,
        )?;
        oms.restore_state()?;
        Ok(Some(assessment))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_simulation_does_not_consume_the_session() {
        let mut oms = OrderManagementSystem::new_in_memory().unwrap();
        let prices = HashMap::from([("ABC".to_string(), 100.)]);
        // Leave clear space below the fee-adjusted position cap.
        let targets = HashMap::from([("ABC".to_string(), 0.05)]);
        let date = NaiveDate::from_ymd_opt(2026, 3, 30).unwrap();
        let risk = RiskLimits {
            max_drawdown: 0.08,
            daily_halt: -0.03,
        };
        let run = |oms: &mut OrderManagementSystem, cost, corrupt_fill: bool| {
            let book = reconcile(oms, None, &prices, 10_000.)?;
            let mut batch = plan(
                &book,
                &targets,
                &prices,
                book.nav,
                0.,
                cost,
                &ExposureLimits::default(),
            )?;
            assert_eq!(batch.orders.len(), 1);
            if corrupt_fill {
                batch.one_way_cost = 1e-24;
            }
            risk.check(oms.state_store()?, date, 10_000., book.nav, None)?;
            execute(
                oms,
                None,
                book,
                &prices,
                batch,
                Session {
                    date,
                    capital: 10_000.,
                    risk,
                },
            )
        };
        let reservation = run(&mut oms, 1e-24, false).err().unwrap();
        assert!(reservation
            .to_string()
            .contains("unrepresentable cash reservation"));
        let failure = run(&mut oms, 0.001, true).err().unwrap();
        assert!(failure
            .to_string()
            .contains("invalid or unfunded simulated fill"));
        let store = oms.state_store().unwrap();
        assert_eq!(store.load_metadata("execution_session").unwrap(), None);
        assert!(store.load_fills().unwrap().is_empty());
        assert!(store.load_orders().unwrap().is_empty());
        run(&mut oms, 0.001, false).unwrap();
        assert_eq!(oms.state_store().unwrap().load_fills().unwrap().len(), 1);
        assert_eq!(oms.cash(), 9_499.50);
    }

    #[test]
    fn share_conversion_is_bounded_to_nine_decimal_places() {
        assert_eq!(
            order_quantity_from_notional(6_684.40, 112.).unwrap(),
            59.682142857
        );
        assert_eq!(
            order_quantity_from_notional(100., 3.).unwrap(),
            33.333333333
        );
        for invalid in [0., -1., f64::INFINITY, f64::NAN] {
            assert!(order_quantity_from_notional(100., invalid).is_err());
            assert!(order_quantity_from_notional(invalid, 100.).is_err());
        }
    }
}
