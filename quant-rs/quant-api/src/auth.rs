use axum::{
    extract::{Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;
use std::sync::Arc;

use crate::AppState;

/// API key middleware.
///
/// Checks the `X-API-Key` request header, or for WebSocket upgrades, where
/// browsers cannot set custom headers, an `api-key.<key>` entry in
/// `Sec-WebSocket-Protocol`. The key is never read from the URL, which ends up
/// in access logs.
///
/// Fail-closed: if no API key is configured in [`AppState`], or it is empty, the
/// request is rejected with 401 regardless of what the client sends.
pub async fn require_api_key(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = state.api_key.as_deref().filter(|key| !key.is_empty()) else {
        // No key configured — fail closed. The server should have been started
        // with QUANT_API_KEY set; if not, deny everything rather than exposing
        // the API unprotected.
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "server is not configured with an API key" })),
        )
            .into_response();
    };

    if provided_key(req.headers()) != Some(expected) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "invalid or missing X-API-Key" })),
        )
            .into_response();
    }

    next.run(req).await
}

fn provided_key(headers: &HeaderMap) -> Option<&str> {
    let text = |name| headers.get(name).and_then(|v| v.to_str().ok());
    text(header::HeaderName::from_static("x-api-key")).or_else(|| {
        text(header::SEC_WEBSOCKET_PROTOCOL)?
            .split(',')
            .find_map(|protocol| protocol.trim().strip_prefix("api-key."))
    })
}
