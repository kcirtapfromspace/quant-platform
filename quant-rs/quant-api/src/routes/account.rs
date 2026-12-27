use axum::{
    extract::{Path, State},
    Json,
};
use std::sync::Arc;

use crate::{
    controls,
    error::ApiResult,
    live::{AccountView, PricesView},
    AppState,
};

/// The paper account at Alpaca: its value, positions and newest orders.
pub async fn get_account(State(state): State<Arc<AppState>>) -> Json<AccountView> {
    Json(state.live.account())
}

/// The live price of every stock that has traded today.
pub async fn get_live_prices(State(state): State<Arc<AppState>>) -> Json<PricesView> {
    Json(state.live.prices())
}

// Each answers with the account after the change.

pub async fn close_position(
    State(state): State<Arc<AppState>>,
    Path(symbol): Path<String>,
) -> ApiResult<Json<AccountView>> {
    controls::close(&state, symbol).await.map(Json)
}

pub async fn cancel_order(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<AccountView>> {
    controls::cancel(&state, id).await.map(Json)
}

pub async fn stop_trading(State(state): State<Arc<AppState>>) -> ApiResult<Json<AccountView>> {
    controls::stop(&state).await.map(Json)
}

pub async fn resume_trading(State(state): State<Arc<AppState>>) -> ApiResult<Json<AccountView>> {
    controls::resume(&state).await.map(Json)
}
