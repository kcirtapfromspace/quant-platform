//! The real wallets that a person connects to look at them. Nothing here can use their money.

use std::sync::Arc;

use axum::{
    extract::{Path, State},
    Json,
};
use serde::Deserialize;

use crate::{crypto::CryptoView, error::ApiResult, wallet::Wallets, AppState};

#[derive(Deserialize)]
pub struct Connection {
    address: String,
    name: String,
}

/// Its history begins here, or goes on if the address was connected before.
pub async fn connect(
    State(state): State<Arc<AppState>>,
    Json(wish): Json<Connection>,
) -> ApiResult<Json<CryptoView>> {
    change(&state, |wallets| wallets.connect(&wish.address, &wish.name))
}

#[derive(Deserialize)]
pub struct Name {
    name: String,
}

pub async fn rename(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(wish): Json<Name>,
) -> ApiResult<Json<CryptoView>> {
    change(&state, |wallets| wallets.rename(&id, &wish.name))
}

#[derive(Deserialize)]
pub struct Order {
    ids: Vec<String>,
}

pub async fn arrange(
    State(state): State<Arc<AppState>>,
    Json(wish): Json<Order>,
) -> ApiResult<Json<CryptoView>> {
    change(&state, |wallets| wallets.arrange(&wish.ids))
}

#[derive(Deserialize)]
pub struct Removal {
    keep_history: bool,
}

pub async fn remove(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(wish): Json<Removal>,
) -> ApiResult<Json<CryptoView>> {
    let view = change(&state, |wallets| wallets.remove(&id, wish.keep_history))?;
    let ends = state.clone();
    let end = move || ends.balances.end(&id, wish.keep_history);
    tokio::task::spawn_blocking(end).await??;
    Ok(view)
}

fn change(
    state: &AppState,
    change: impl FnOnce(&Wallets) -> ApiResult<()>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    change(&desk.wallets)?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(desk.view()))
}
