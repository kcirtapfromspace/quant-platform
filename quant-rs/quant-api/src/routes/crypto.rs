use axum::{
    extract::{Path, Query, State},
    http::header,
    response::IntoResponse,
    Json,
};
use serde::Deserialize;
use std::{collections::HashMap, sync::Arc};

use crate::{
    balances::{History, Range},
    crowd::Odds,
    crypto::{guards::StopWish, AimWish, CryptoView, HourBar, OpenRequest, Plan, Preview, Records},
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

/// Hourly prices of a coin from the last two weeks, oldest first. All of them are finished.
pub async fn get_hours(
    State(state): State<Arc<AppState>>,
    Path(symbol): Path<String>,
) -> ApiResult<Json<Vec<HourBar>>> {
    let hours = state.crypto.desk()?.hour_bars(&symbol);
    hours
        .map(Json)
        .ok_or_else(|| ApiError::NotFound(format!("There are no hourly prices for {symbol}")))
}

#[derive(Deserialize)]
pub struct Span {
    range: Range,
}

/// What an account was worth over time and what was at risk. "real" is all wallets together, and
/// "play" all accounts with play money.
pub async fn get_balances(
    State(state): State<Arc<AppState>>,
    Path(account): Path<String>,
    Query(span): Query<Span>,
) -> ApiResult<Json<History>> {
    let read = move || state.balances.history(&account, span.range);
    Ok(Json(tokio::task::spawn_blocking(read).await??))
}

/// Where the stops of positions were, by account and position: times in milliseconds, and the price
/// from then on.
pub async fn get_stops(State(state): State<Arc<AppState>>) -> ApiResult<impl IntoResponse> {
    let read = move || state.balances.stops();
    Ok(Json(tokio::task::spawn_blocking(read).await??))
}

/// How likely BTC and ETH are to reach certain prices, by what people bet. Null when this server does
/// not ask for that.
pub async fn get_odds(State(state): State<Arc<AppState>>) -> Json<Option<Vec<Odds>>> {
    Json(state.crowd.odds().await)
}

/// What a trade would get now. Changes nothing.
pub async fn preview(
    State(state): State<Arc<AppState>>,
    Json(plan): Json<Plan>,
) -> ApiResult<Json<Preview>> {
    Ok(Json(state.crypto.desk()?.preview(&plan).await?))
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

pub async fn set_stop(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(wish): Json<StopWish>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.set_stop(&id, wish).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view))
}

/// Sets the target of a position. `null` takes it away.
pub async fn set_target(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(wish): Json<Option<AimWish>>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.set_target(&id, wish).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view))
}

/// Stops every strategy and turns all positions into cash.
pub async fn everything_to_cash(State(state): State<Arc<AppState>>) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.everything_to_cash().await;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view?))
}

/// Sells every coin of the real wallet. It stays in dollars until [`resume_wallet`].
pub async fn wallet_to_cash(State(state): State<Arc<AppState>>) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    desk.trader()?.to_cash().await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(desk.view()))
}

pub async fn resume_wallet(State(state): State<Arc<AppState>>) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    desk.trader()?.resume().await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(desk.view()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bets {
    allowed: bool,
}

/// Whether the rule of the real wallet may bet on falling prices, with positions on GMX.
pub async fn allow_wallet_bets(
    State(state): State<Arc<AppState>>,
    Json(wish): Json<Bets>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    desk.trader()?.allow_bets(wish.allowed).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(desk.view()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leverage {
    times: f64,
}

/// How many times as large as the real wallet the positions of its rule may be together. The
/// wallet's program knows the most that it takes.
pub async fn set_wallet_leverage(
    State(state): State<Arc<AppState>>,
    Json(wish): Json<Leverage>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    desk.trader()?.set_leverage(wish.times).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(desk.view()))
}

/// A change of a position that the owner has opened on GMX with the real wallet.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PositionChange {
    change: String,
    amount: Option<f64>,
}

/// Sets, moves or removes a stop or a take-profit, or closes a part or all of it. The wallet's
/// program knows no other change, and checks this one.
pub async fn change_wallet_position(
    State(state): State<Arc<AppState>>,
    Path(key): Path<String>,
    Json(wish): Json<PositionChange>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let trader = desk.trader()?;
    trader
        .change_position(&key, &wish.change, wish.amount)
        .await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(desk.view()))
}

pub async fn stop_strategy(
    State(state): State<Arc<AppState>>,
    Path(key): Path<String>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.stop_strategy(&key).await;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view?))
}

pub async fn resume_strategy(
    State(state): State<Arc<AppState>>,
    Path(key): Path<String>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.resume_strategy(&key).await;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view?))
}

/// Opens the position that a moment offers, with its stop. Taking it twice opens one.
pub async fn take_moment(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.take_moment(&id).await;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view?))
}

pub async fn skip_moment(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let view = desk.skip_moment(&id).await;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(view?))
}

/// Asks the real wallet to buy the breakout of a moment. What was done with play money does not
/// matter, and is not changed.
pub async fn buy_moment_with_wallet(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<CryptoView>> {
    let desk = state.crypto.desk()?;
    let (symbol, hour) = desk.breakout(&id).await?;
    desk.trader()?.buy_moment(&symbol, hour).await?;
    let _ = state.broadcast_tx.send(desk.event());
    Ok(Json(desk.view()))
}

/// The orders and closed positions of every strategy.
pub async fn get_records(
    State(state): State<Arc<AppState>>,
) -> ApiResult<Json<HashMap<&'static str, Records>>> {
    Ok(Json(state.crypto.desk()?.records().await?))
}

/// What the strategies would have done since 2017.
pub async fn get_results(State(state): State<Arc<AppState>>) -> ApiResult<impl IntoResponse> {
    let answer = state.crypto.desk()?.results().await?;
    Ok(([(header::CONTENT_TYPE, "application/json")], answer))
}
