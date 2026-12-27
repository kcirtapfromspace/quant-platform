//! Read the runner's atomic textfile behind a metrics-only bearer token or
//! the normal API key. The metrics token grants no access to other routes.
use crate::AppState;
use axum::{
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use std::sync::Arc;

fn allowed(headers: &HeaderMap, key: Option<&str>, metrics: Option<&str>) -> bool {
    let Some(key) = key.filter(|k| !k.is_empty()) else {
        return false;
    };
    if let Some(provided) = headers.get("x-api-key") {
        return provided.as_bytes() == key.as_bytes();
    }
    let Some(token) = metrics.filter(|s| !s.is_empty() && *s != key) else {
        return false;
    };
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        == Some(token)
}

pub async fn get_metrics(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !allowed(
        &headers,
        state.api_key.as_deref(),
        state.metrics_token.as_deref(),
    ) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let file =
        tokio::task::spawn_blocking(move || std::fs::read_to_string(&state.metrics_file)).await;
    match file {
        Ok(Ok(data))
            if data.lines().any(|line| line.starts_with("quant_"))
                && data.lines().all(|line| {
                    line.is_empty()
                        || line.starts_with("quant_")
                        || line.starts_with("# HELP quant_")
                        || line.starts_with("# TYPE quant_")
                }) =>
        {
            (
                [
                    (
                        header::CONTENT_TYPE,
                        "text/plain; version=0.0.4; charset=utf-8",
                    ),
                    (header::CACHE_CONTROL, "no-store"),
                ],
                data,
            )
                .into_response()
        }
        _ => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}
