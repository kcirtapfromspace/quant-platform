use axum::{extract::State, Json};
use chrono::NaiveDate;
use quant_oms::{Position, SqliteStateStore, PROGRAM_SINCE};
use serde::Serialize;
use std::{collections::HashMap, sync::Arc};

use crate::{
    error::{ApiError, ApiResult},
    AppState,
};

/// Portfolio equity curve point for the frontend history chart.
#[derive(Serialize)]
pub struct EquityPoint {
    pub time: i64,
    pub value: f64,
}

pub async fn get_portfolio_history(
    State(_state): State<Arc<AppState>>,
) -> ApiResult<Json<Vec<EquityPoint>>> {
    Ok(Json(vec![]))
}

#[derive(Serialize)]
pub struct PositionView {
    pub symbol: String,
    pub quantity: f64,
    pub avg_cost: f64,
    pub market_price: f64,
    pub market_value: f64,
    pub unrealized_pnl: f64,
    pub weight: Option<f64>,
}

#[derive(Serialize)]
pub struct PortfolioResponse {
    pub execution_mode: Option<&'static str>,
    pub market_session: Option<chrono::NaiveDate>,
    pub positions: Vec<PositionView>,
    pub portfolio_value: Option<f64>,
    pub cash: Option<f64>,
    pub n_positions: usize,
}

pub(super) struct Book {
    pub execution_mode: Option<&'static str>,
    pub positions: Vec<Position>,
    pub cash: Option<f64>,
    pub nav: Option<f64>,
    pub risk: HashMap<String, String>,
    /// The first day that the daily program was there to trade.
    pub since: Option<NaiveDate>,
}

/// Missing cash on pre-migration books is unknown. Never report equity-only
/// exposure as NAV, or invent cash when the OMS cannot be opened.
pub(super) fn load_book(path: Option<&str>) -> ApiResult<Book> {
    let path = path.ok_or_else(|| ApiError::NotFound("no OMS snapshot configured".into()))?;
    let store = SqliteStateStore::open_read_only(path)?;
    let snapshot = store.load_book_snapshot()?;
    let mut positions = snapshot
        .positions
        .into_values()
        .filter(|p| p.quantity != 0.0)
        .collect::<Vec<_>>();
    for p in &positions {
        if !p.market_price.is_finite()
            || p.market_price <= 0.0
            || !p.market_value().is_finite()
            || !p.unrealized_pnl().is_finite()
        {
            return Err(ApiError::Internal(anyhow::anyhow!("invalid OMS position")));
        }
    }
    positions.sort_by(|a, b| {
        b.market_value()
            .abs()
            .total_cmp(&a.market_value().abs())
            .then_with(|| a.symbol.cmp(&b.symbol))
    });
    let cash = snapshot.cash;
    let market_value: f64 = positions.iter().map(Position::market_value).sum();
    let nav = cash
        .map(|balance| balance + market_value)
        .filter(|v| v.is_finite());
    Ok(Book {
        execution_mode: snapshot.execution_mode,
        positions,
        cash,
        nav,
        risk: snapshot.risk,
        since: store
            .load_metadata(PROGRAM_SINCE)?
            .and_then(|day| day.parse().ok()),
    })
}

pub async fn get_portfolio(
    State(state): State<Arc<AppState>>,
) -> ApiResult<Json<PortfolioResponse>> {
    let book =
        tokio::task::spawn_blocking(move || load_book(state.oms_db_path.as_deref())).await??;
    let n_positions = book.positions.len();
    let positions = book
        .positions
        .into_iter()
        .map(|p| PositionView {
            symbol: p.symbol.clone(),
            quantity: p.quantity,
            avg_cost: p.avg_cost,
            market_price: p.market_price,
            market_value: p.market_value(),
            unrealized_pnl: p.unrealized_pnl(),
            weight: book.nav.filter(|v| *v > 0.0).map(|v| p.market_value() / v),
        })
        .collect();
    Ok(Json(PortfolioResponse {
        execution_mode: book.execution_mode,
        market_session: book.risk.get("risk_session").and_then(|v| v.parse().ok()),
        positions,
        portfolio_value: book.nav,
        cash: book.cash,
        n_positions,
    }))
}
