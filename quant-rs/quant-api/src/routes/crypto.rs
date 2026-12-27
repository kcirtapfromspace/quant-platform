use axum::{
    extract::{Path, State},
    Json,
};
use std::sync::Arc;

use crate::{
    crypto::{CryptoView, OpenRequest, Preview, Wish},
    error::{ApiError, ApiResult},
    gmx::Candle,
    AppState,
};

/// The paper account for crypto: prices, positions and closed trades.
pub async fn get_crypto(State(state): State<Arc<AppState>>) -> Json<CryptoView> {
    Json(state.crypto.view())
}

/// Daily prices of a coin in UTC, oldest first. The last day is not over.
pub async fn get_history(
    State(state): State<Arc<AppState>>,
    Path(symbol): Path<String>,
) -> ApiResult<Json<Vec<Candle>>> {
    let days = state.crypto.desk()?.days(&symbol);
    days.map(Json)
        .ok_or_else(|| ApiError::NotFound(format!("There are no prices for {symbol}")))
}

/// What a trade would get now. Changes nothing.
pub async fn preview(
    State(state): State<Arc<AppState>>,
    Json(wish): Json<Wish>,
) -> ApiResult<Json<Preview>> {
    Ok(Json(state.crypto.desk()?.preview(&wish).await?))
}

pub async fn open(
    State(state): State<Arc<AppState>>,
    Json(request): Json<OpenRequest>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.open(request).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view))
}

pub async fn close(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.close(&id).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view))
}
