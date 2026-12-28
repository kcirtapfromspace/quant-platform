//! How the dashboard's server talks to the trader: it can look, ask for cash, and let it trade
//! again. Nothing that is sent here can name an amount, a coin or an address.

use std::sync::Arc;

use axum::{
    extract::{Request, State},
    http::StatusCode,
    middleware::{from_fn_with_state, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use tracing::error;

use crate::{
    book::StopReason,
    chain::keccak,
    trader::{Trader, View},
};

const TOKEN: &str = "x-wallet-token";

#[derive(Clone)]
struct App {
    trader: Arc<Trader>,
    /// The hash of the token, so that comparing takes the same time for every guess.
    token: [u8; 32],
}

pub fn app(trader: Arc<Trader>, token: &str) -> Router {
    let app = App {
        trader,
        token: keccak(token.as_bytes()),
    };
    Router::new()
        .route("/status", get(status))
        .route("/cash", post(cash))
        .route("/resume", post(resume))
        .layer(from_fn_with_state(app.clone(), known))
        .with_state(app)
}

async fn known(State(app): State<App>, request: Request, next: Next) -> Response {
    let token = request.headers().get(TOKEN);
    if token.is_some_and(|token| keccak(token.as_bytes()) == app.token) {
        next.run(request).await
    } else {
        StatusCode::UNAUTHORIZED.into_response()
    }
}

async fn status(State(app): State<App>) -> Json<View> {
    Json(app.trader.view())
}

async fn cash(State(app): State<App>) -> Response {
    match app.trader.to_cash() {
        Ok(()) => Json(app.trader.view()).into_response(),
        Err(error) => broken(&error),
    }
}

async fn resume(State(app): State<App>) -> Response {
    match app.trader.resume() {
        Ok(true) => Json(app.trader.view()).into_response(),
        Ok(false) => (StatusCode::CONFLICT, "It still sells what it has").into_response(),
        Err(error) => broken(&error),
    }
}

fn broken(problem: &anyhow::Error) -> Response {
    error!("{problem:#}");
    StatusCode::INTERNAL_SERVER_ERROR.into_response()
}

/// The figures for the monitoring, on a port of their own. They need no token.
pub fn metrics(trader: Arc<Trader>) -> Router {
    Router::new()
        .route(
            "/metrics",
            get(|State(t): State<Arc<Trader>>| async move { figures(&t.view()) }),
        )
        .with_state(trader)
}

fn figures(view: &View) -> String {
    let midnight = |day: chrono::NaiveDate| day.and_time(chrono::NaiveTime::MIN).and_utc();
    let mut figures = vec![
        ("live", f64::from(view.live)),
        ("problem", f64::from(view.problem.is_some())),
        ("stopped", f64::from(view.stopped.is_some())),
        (
            "stopped_by_loss",
            f64::from((view.stopped.as_ref()).is_some_and(|stop| stop.by == StopReason::Loss)),
        ),
        ("busy", f64::from(view.busy)),
        ("network_fees_dollars", view.fees),
    ];
    // Before the first look the value would be a false zero.
    if let Some(at) = view.updated_at {
        figures.push(("value_dollars", view.value));
        figures.push(("drawdown_ratio", view.drawdown));
        figures.push(("updated_timestamp_seconds", at as f64 / 1000.0));
    }
    if let Some(day) = view.decided {
        let at = midnight(day).timestamp() as f64;
        figures.push(("decided_timestamp_seconds", at));
    }
    (figures.iter())
        .map(|(name, value)| {
            format!("# TYPE quant_wallet_{name} gauge\nquant_wallet_{name} {value}\n")
        })
        .collect()
}
