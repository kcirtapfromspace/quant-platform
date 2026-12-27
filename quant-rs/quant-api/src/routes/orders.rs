use anyhow::ensure;
use axum::{extract::State, Json};
use quant_oms::{store::OrderSnapshot, Fill, Order, OrderStatus, SqliteStateStore};
use serde::Serialize;
use std::{collections::HashMap, sync::Arc};

use crate::{error::ApiResult, AppState};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OrderView {
    pub execution_mode: Option<&'static str>,
    pub market_session: Option<chrono::NaiveDate>,
    pub id: String,
    pub symbol: String,
    pub side: String,
    pub r#type: String,
    pub quantity: f64,
    pub filled_quantity: f64,
    pub limit_price: Option<f64>,
    pub fill_price: Option<f64>,
    /// Total recorded execution costs in USD, including measured zero.
    pub commission: Option<f64>,
    pub status: String,
    pub created_at: i64,
    pub filled_at: Option<i64>,
}

pub async fn get_orders(State(state): State<Arc<AppState>>) -> ApiResult<Json<Vec<OrderView>>> {
    let oms_path = match &state.oms_db_path {
        Some(p) => p.clone(),
        None => return Ok(Json(vec![])),
    };

    let views = tokio::task::spawn_blocking(move || {
        let store = SqliteStateStore::open_read_only(&oms_path)?;
        recent_orders(store.load_order_snapshot()?)
    })
    .await??;

    Ok(Json(views))
}

fn recent_orders(snapshot: OrderSnapshot) -> anyhow::Result<Vec<OrderView>> {
    let OrderSnapshot {
        mut orders,
        fills,
        execution_mode,
        simulation_sessions,
    } = snapshot;
    orders.sort_by_key(|order| std::cmp::Reverse(order.created_at));
    orders.truncate(100);
    let mut executions: HashMap<_, Vec<Fill>> = orders
        .iter()
        .map(|order| (order.id.clone(), Vec::new()))
        .collect();
    for fill in fills {
        if let Some(records) = executions.get_mut(&fill.order_id) {
            records.push(fill);
        }
    }

    orders
        .into_iter()
        .map(|order| {
            let filled = order.filled_quantity > 0.0;
            let complete = same_quantity(order.filled_quantity, order.quantity);
            ensure!(
                !order.id.trim().is_empty()
                    && !order.symbol.trim().is_empty()
                    && order.quantity.is_finite()
                    && order.quantity > 0.0
                    && order.filled_quantity.is_finite()
                    && order.filled_quantity >= 0.0
                    && (order.filled_quantity <= order.quantity || complete)
                    && order.limit_price.is_none_or(|p| p.is_finite() && p > 0.0)
                    && (!filled
                        || (order.avg_fill_price.is_finite() && order.avg_fill_price > 0.0))
                    && match order.status {
                        OrderStatus::Filled => complete,
                        OrderStatus::PartiallyFilled => filled && !complete,
                        OrderStatus::Rejected => !filled,
                        _ => true,
                    },
                "invalid OMS order"
            );
            let (commission, filled_at) =
                covered_executions(&order, &executions[&order.id]).unzip();
            Ok(OrderView {
                execution_mode,
                market_session: simulation_sessions.get(&order.id).copied(),
                id: order.id,
                symbol: order.symbol,
                side: order.side.as_str().to_string(),
                r#type: order.order_type.as_str().to_string(),
                quantity: order.quantity,
                filled_quantity: order.filled_quantity,
                limit_price: order.limit_price,
                fill_price: filled.then_some(order.avg_fill_price),
                commission,
                status: order.status.as_str().to_string(),
                created_at: order.created_at.timestamp_millis(),
                filled_at,
            })
        })
        .collect()
}

// Allow binary rounding in sums like 0.1 + 0.2, never a missing 1e-9 share tick.
fn same_quantity(a: f64, b: f64) -> bool {
    (a - b).abs() <= (8.0 * f64::EPSILON * b).min(0.25e-9)
}

/// A broker reconciliation can advance the cumulative quantity without a
/// corresponding fill event. An earlier execution cannot date the full amount.
fn covered_executions(order: &Order, fills: &[Fill]) -> Option<(f64, i64)> {
    let first = fills.first()?;
    let broker_id = order
        .broker_order_id
        .as_deref()
        .unwrap_or(&first.broker_order_id);
    let mut latest = first.filled_at;
    let mut quantity = 0.0;
    let mut commission = 0.0;
    for fill in fills {
        if fill.fill_id.trim().is_empty()
            || broker_id.trim().is_empty()
            || fill.broker_order_id != broker_id
            || fill.symbol != order.symbol
            || fill.side != order.side
            || !fill.quantity.is_finite()
            || fill.quantity <= 0.0
            || !fill.price.is_finite()
            || fill.price <= 0.0
            || !fill.commission.is_finite()
            || fill.commission < 0.0
            || fill.filled_at < order.created_at
        {
            return None;
        }
        latest = latest.max(fill.filled_at);
        quantity += fill.quantity;
        commission += fill.commission;
    }
    (same_quantity(quantity, order.filled_quantity) && commission.is_finite())
        .then_some((commission, latest.timestamp_millis()))
}
