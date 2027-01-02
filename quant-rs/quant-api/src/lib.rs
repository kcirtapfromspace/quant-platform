//! `quant-api` — Axum REST + WebSocket API gateway for the quant engine.
//!
//! # Architecture
//!
//! - [`AppState`] is shared across all handlers via `Arc`.
//! - REST routes are under `/api/v1/` and need the API key, like `/ws`.
//! - The WebSocket endpoint at `/ws` pushes live price ticks and position updates.
//! - A background Tokio task drives the WebSocket broadcast channel.
//! - With a key for Alpaca, more tasks keep the paper account and live prices up to date.
//! - With a file for it, there is a second paper account, for leveraged crypto at GMX's prices,
//!   and a third one at dYdX's.

pub mod alpaca;
pub mod auth;
pub mod balances;
pub mod controls;
pub mod crowd;
pub mod crypto;
pub mod dydx;
pub mod error;
pub mod forecasts;
pub mod gmx;
pub mod live;
pub mod networks;
pub mod node;
pub mod routes;
pub mod trader;
pub mod wallet;
pub mod ws;

use std::sync::Arc;

use axum::{
    http::{header, HeaderName, HeaderValue, Method},
    middleware,
    routing::{get, post},
    Router,
};
use tokio::sync::broadcast;
use tower_http::{compression::CompressionLayer, cors::CorsLayer};
use tracing::info;

use ws::WsEvent;

/// Shared application state threaded through all handlers.
pub struct AppState {
    /// Path to the DuckDB market data file (`:memory:` for testing).
    pub db_path: String,
    /// Path to the SQLite OMS state file; `None` → no order/position data.
    pub oms_db_path: Option<String>,
    /// Optional API key loaded from `QUANT_API_KEY` env var.
    pub api_key: Option<String>,
    /// Separate bearer credential for internal monitoring, never valid for trading routes.
    pub metrics_token: Option<String>,
    /// Prometheus textfile written by `quant run once` (for risk metrics).
    pub metrics_file: String,
    /// Optional runner signal snapshot override, captured at service startup.
    pub strategy_file: Option<std::ffi::OsString>,
    /// Directory that contains per-run backtest results sub-folders.
    pub backtest_results_dir: String,
    /// Broadcast channel sender for WebSocket push events.
    pub broadcast_tx: broadcast::Sender<WsEvent>,
    /// What Alpaca last said. Empty unless [`live::start`] was called.
    pub live: live::Live,
    /// The paper account for crypto. Empty unless [`crypto::start`] was called.
    pub crypto: crypto::Crypto,
    /// The paper account at dYdX's prices. Empty unless [`dydx::start`] was called.
    pub dydx: dydx::Dydx,
    /// What people bet that BTC and ETH will reach. Empty unless [`crowd::start`] was called.
    pub crowd: crowd::Crowd,
    /// What the crypto accounts were worth. Empty unless [`balances::start`] was called.
    pub balances: balances::Balances,
    /// Chances for BTC and ETH, from before the outcome. Empty unless [`forecasts::start`] was called.
    pub forecasts: forecasts::Forecasts,
    /// Changes to the account at Alpaca. Refuses them unless [`live::start`] was called.
    pub controls: controls::Controls,
    /// What the strategies would have earned, until there are new prices.
    pub strategy_results: routes::strategy_results::Remembered,
}

impl AppState {
    /// Create state reading `QUANT_API_KEY` from the environment (production use).
    pub fn new(
        db_path: impl Into<String>,
        oms_db_path: Option<String>,
        metrics_file: impl Into<String>,
        backtest_results_dir: impl Into<String>,
    ) -> Arc<Self> {
        let api_key = std::env::var("QUANT_API_KEY").ok();
        Self::new_with_key(
            db_path,
            oms_db_path,
            metrics_file,
            backtest_results_dir,
            api_key,
        )
    }

    /// Create state with an explicit API key (used in tests to avoid env var pollution).
    pub fn new_with_key(
        db_path: impl Into<String>,
        oms_db_path: Option<String>,
        metrics_file: impl Into<String>,
        backtest_results_dir: impl Into<String>,
        api_key: Option<String>,
    ) -> Arc<Self> {
        let (broadcast_tx, _) = ws::new_broadcast();
        Arc::new(AppState {
            db_path: db_path.into(),
            oms_db_path,
            api_key,
            metrics_token: std::env::var("QUANT_METRICS_TOKEN").ok(),
            metrics_file: metrics_file.into(),
            strategy_file: std::env::var_os("RUN_E_STATE_PATH"),
            backtest_results_dir: backtest_results_dir.into(),
            broadcast_tx,
            live: live::Live::default(),
            crypto: crypto::Crypto::default(),
            dydx: dydx::Dydx::default(),
            crowd: crowd::Crowd::default(),
            balances: balances::Balances::default(),
            forecasts: forecasts::Forecasts::default(),
            controls: controls::Controls::default(),
            strategy_results: Default::default(),
        })
    }
}

/// Build the Axum router.  Call [`serve`] to bind and run it.
///
/// Security properties:
/// - `/health` is public (k8s liveness probe).
/// - `/metrics` accepts the API key or a dedicated metrics-only bearer token.
/// - `/api/v1/*` and `/ws` need the API key and refuse every request when none is
///   configured. See [`auth::require_api_key`] for how clients send it.
/// - CORS is restricted to `QUANT_API_CORS_ORIGIN` env var (default:
///   `https://dashboard.tail16ecc2.ts.net`).  Wildcard origin is rejected.
pub fn build_router(state: Arc<AppState>) -> Router {
    let auth_layer = middleware::from_fn_with_state(state.clone(), auth::require_api_key);

    let api_routes = Router::new()
        .route("/portfolio", get(routes::portfolio::get_portfolio))
        .route(
            "/portfolio/history",
            get(routes::portfolio::get_portfolio_history),
        )
        .route("/account", get(routes::account::get_account))
        .route(
            "/account/positions/{symbol}/close",
            post(routes::account::close_position),
        )
        .route(
            "/account/orders/{id}/cancel",
            post(routes::account::cancel_order),
        )
        .route("/account/stop", post(routes::account::stop_trading))
        .route("/account/resume", post(routes::account::resume_trading))
        .route("/orders", get(routes::orders::get_orders))
        .route("/risk", get(routes::risk::get_risk))
        .route("/risk/snapshot", get(routes::risk::get_risk_snapshot))
        .route("/signals", get(routes::signals::get_signals))
        .route("/strategies", get(routes::strategies::get_strategies))
        .route(
            "/strategies/results",
            get(routes::strategy_results::get_results),
        )
        .route("/history/{symbol}", get(routes::market::get_history))
        .route(
            "/backtest/latest",
            get(routes::backtest::get_backtest_latest),
        )
        .route("/market/quotes", get(routes::market::get_quotes))
        .route("/market/live", get(routes::account::get_live_prices))
        .route("/market/ohlcv", get(routes::market::get_ohlcv))
        .route("/market/past", get(routes::market::get_past))
        .route("/watchlist", get(routes::market::get_watchlist))
        .route("/crypto", get(routes::crypto::get_crypto))
        .route("/crypto/history/{symbol}", get(routes::crypto::get_history))
        .route("/crypto/hours/{symbol}", get(routes::crypto::get_hours))
        .route(
            "/crypto/balances/{account}",
            get(routes::crypto::get_balances),
        )
        .route("/crypto/wallets", post(routes::wallets::connect))
        .route("/crypto/wallets/order", post(routes::wallets::arrange))
        .route("/crypto/wallets/{id}/name", post(routes::wallets::rename))
        .route("/crypto/wallets/{id}/remove", post(routes::wallets::remove))
        .route("/crypto/stops", get(routes::crypto::get_stops))
        .route("/crypto/forecasts", get(routes::forecasts::get_forecasts))
        .route("/crypto/odds", get(routes::crypto::get_odds))
        .route(
            "/crypto/moments/{id}/take",
            post(routes::crypto::take_moment),
        )
        .route(
            "/crypto/moments/{id}/skip",
            post(routes::crypto::skip_moment),
        )
        .route(
            "/crypto/moments/{id}/wallet",
            post(routes::crypto::buy_moment_with_wallet),
        )
        .route("/crypto/preview", post(routes::crypto::preview))
        .route("/crypto/positions", post(routes::crypto::open))
        .route("/crypto/positions/{id}/close", post(routes::crypto::close))
        .route(
            "/crypto/positions/{id}/stop",
            post(routes::crypto::set_stop),
        )
        .route(
            "/crypto/positions/{id}/target",
            post(routes::crypto::set_target),
        )
        .route("/crypto/cash", post(routes::crypto::everything_to_cash))
        .route("/crypto/wallet/cash", post(routes::crypto::wallet_to_cash))
        .route("/crypto/wallet/resume", post(routes::crypto::resume_wallet))
        .route(
            "/crypto/wallet/bets",
            post(routes::crypto::allow_wallet_bets),
        )
        .route(
            "/crypto/wallet/leverage",
            post(routes::crypto::set_wallet_leverage),
        )
        .route(
            "/crypto/wallet/positions/{key}",
            post(routes::crypto::change_wallet_position),
        )
        .route(
            "/crypto/strategies/{key}/stop",
            post(routes::crypto::stop_strategy),
        )
        .route(
            "/crypto/strategies/{key}/resume",
            post(routes::crypto::resume_strategy),
        )
        .route(
            "/crypto/strategies/results",
            get(routes::crypto::get_results),
        )
        .route(
            "/crypto/strategies/trades",
            get(routes::crypto::get_records),
        )
        .route("/dydx", get(routes::dydx::get_dydx))
        .route("/dydx/days/{symbol}", get(routes::dydx::get_days))
        .route("/dydx/hours/{symbol}", get(routes::dydx::get_hours))
        .route("/dydx/preview", post(routes::dydx::preview))
        .route("/dydx/positions", post(routes::dydx::open))
        .route("/dydx/positions/{id}/close", post(routes::dydx::close))
        .route(
            "/dydx/positions/{id}/target",
            post(routes::dydx::set_target),
        )
        .route("/dydx/cash", post(routes::dydx::everything_to_cash))
        .route_layer(middleware::from_fn(auth::require_json_for_changes))
        .route_layer(auth_layer.clone());

    // CORS: read allowed origin from env; no wildcard fallback.
    let cors_origin = std::env::var("QUANT_API_CORS_ORIGIN")
        .unwrap_or_else(|_| "https://dashboard.tail16ecc2.ts.net".to_string());
    let allowed_origin: HeaderValue = cors_origin
        .parse()
        .expect("QUANT_API_CORS_ORIGIN is not a valid header value");

    Router::new()
        .route("/health", get(routes::health::health))
        .route("/metrics", get(routes::metrics::get_metrics))
        .nest("/api/v1", api_routes)
        .route("/ws", get(ws::ws_handler).route_layer(auth_layer))
        .layer(
            CorsLayer::new()
                .allow_origin(allowed_origin)
                .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
                .allow_headers([
                    header::CONTENT_TYPE,
                    header::AUTHORIZATION,
                    HeaderName::from_static("x-api-key"),
                ])
                .allow_credentials(false),
        )
        .layer(CompressionLayer::new())
        .with_state(state)
}

/// Bind, spawn the WebSocket background task, and serve until shutdown.
pub async fn serve(state: Arc<AppState>, port: u16) -> anyhow::Result<()> {
    serve_at(state, ([0, 0, 0, 0], port).into()).await
}

/// Bind to an explicit interface, including loopback for isolated reviews.
pub async fn serve_at(state: Arc<AppState>, addr: std::net::SocketAddr) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("quant-api listening on {}", listener.local_addr()?);

    // Push the latest price snapshots over the authenticated socket.
    tokio::spawn(ws::broadcast_task(state.clone()));

    let app = build_router(state);
    axum::serve(listener, app).await?;
    Ok(())
}
