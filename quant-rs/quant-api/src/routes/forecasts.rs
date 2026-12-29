use std::sync::Arc;

use axum::{
    extract::{Query, State},
    Json,
};
use serde::Deserialize;

use crate::{error::ApiResult, forecasts::Line, AppState};

#[derive(Deserialize)]
pub struct From {
    /// In seconds.
    #[serde(default)]
    since: i64,
}

/// The log of the forecasts, to compare them with what happened.
pub async fn get_forecasts(
    State(state): State<Arc<AppState>>,
    Query(from): Query<From>,
) -> ApiResult<Json<Vec<Line>>> {
    let read = move || state.forecasts.lines(from.since);
    Ok(Json(tokio::task::spawn_blocking(read).await??))
}
