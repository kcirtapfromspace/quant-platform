use axum::{
    extract::{Path, State},
    Json,
};
use std::sync::Arc;

use crate::{
    crypto::AimWish,
    dydx::{Bar, DydxView, OpenRequest, Preview, Wish},
    error::{ApiError, ApiResult},
    AppState,
};

/// The paper account at dYdX's prices, with the order books.
pub async fn get_dydx(State(state): State<Arc<AppState>>) -> Json<DydxView> {
    Json(state.dydx.view())
}

/// Daily prices of a coin in UTC, oldest first. The last day is not over.
pub async fn get_days(
    State(state): State<Arc<AppState>>,
    Path(symbol): Path<String>,
) -> ApiResult<Json<Vec<Bar>>> {
    let days = state.dydx.desk()?.days(&symbol);
    days.map(Json)
        .ok_or_else(|| ApiError::NotFound(format!("There are no prices for {symbol}")))
}

/// Hourly prices of a coin, oldest first. The last hour is not over.
pub async fn get_hours(
    State(state): State<Arc<AppState>>,
    Path(symbol): Path<String>,
) -> ApiResult<Json<Vec<Bar>>> {
    let hours = state.dydx.desk()?.hours(&symbol);
    hours
        .map(Json)
        .ok_or_else(|| ApiError::NotFound(format!("There are no hourly prices for {symbol}")))
}

/// What a trade would get now. Changes nothing.
pub async fn preview(
    State(state): State<Arc<AppState>>,
    Json(wish): Json<Wish>,
) -> ApiResult<Json<Preview>> {
    Ok(Json(state.dydx.desk()?.preview(&wish).await?))
}

pub async fn open(
    State(state): State<Arc<AppState>>,
    Json(request): Json<OpenRequest>,
) -> ApiResult<Json<DydxView>> {
    let desk = state.dydx.desk()?;
    let view = desk.open(request).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view))
}

pub async fn close(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<DydxView>> {
    let desk = state.dydx.desk()?;
    let view = desk.close(&id).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view))
}

/// Sets the target of a position. `null` takes it away.
pub async fn set_target(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(wish): Json<Option<AimWish>>,
) -> ApiResult<Json<DydxView>> {
    let desk = state.dydx.desk()?;
    let view = desk.set_target(&id, wish).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view))
}

/// Closes every position of this account.
pub async fn everything_to_cash(State(state): State<Arc<AppState>>) -> ApiResult<Json<DydxView>> {
    let desk = state.dydx.desk()?;
    let view = desk.everything_to_cash().await;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view?))
}
