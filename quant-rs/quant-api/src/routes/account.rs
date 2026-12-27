use axum::{extract::State, Json};
use std::sync::Arc;

use crate::{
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
