//! How the dashboard's server talks to the trader: it can look, ask for cash, let it trade again,
//! and ask for a breakout by its coin and its hour. The trader finds out itself whether there was
//! one.
//!
//! For a position that the wallet has on GMX it can also name the price of a stop or of a
//! take-profit, or the part to close. The trader checks all of them, and can only make a position
//! smaller with them. Nothing that is sent here can name an address or an amount of money.
//!
//! And it can say whether the rule may bet on falling prices, and how many times as large as the
//! wallet its positions may be together.

use std::sync::Arc;

use axum::{
    extract::{Request, State},
    http::StatusCode,
    middleware::{from_fn_with_state, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use tracing::error;

use crate::{
    book::{State as Is, StopReason},
    chain::keccak,
    gmx::{Change, Kind},
    trader::{
        leverage::{Leverage, MOST},
        moments::No,
        Trader, View,
    },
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
        .route("/moment", post(moment))
        .route("/position", post(position))
        .route("/bets", post(bets))
        .route("/leverage", post(leverage))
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Breakout {
    symbol: String,
    /// The end of the hour in which the price broke out, in milliseconds.
    hour: i64,
}

async fn moment(State(app): State<App>, Json(wish): Json<Breakout>) -> Response {
    let done = app.trader.buy_moment(&wish.symbol, wish.hour).await;
    answer(&app, done)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OfPosition {
    /// GMX's key of the position.
    position: String,
    change: String,
    /// The price in dollars, or the part to close. Missing when something is removed.
    amount: Option<f64>,
}

async fn position(State(app): State<App>, Json(wish): Json<OfPosition>) -> Response {
    let change = Change::named(&wish.change, wish.amount).filter(|change| change.is_for_people());
    let Some(change) = change else {
        let why = "The wallet's program knows no such change";
        return (StatusCode::UNPROCESSABLE_ENTITY, why).into_response();
    };
    let done = app.trader.change_position(&wish.position, change).await;
    answer(&app, done)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bets {
    allowed: bool,
}

async fn bets(State(app): State<App>, Json(wish): Json<Bets>) -> Response {
    match app.trader.allow_bets(wish.allowed) {
        Ok(()) => Json(app.trader.view()).into_response(),
        Err(error) => broken(&error),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OfAll {
    times: f64,
}

async fn leverage(State(app): State<App>, Json(wish): Json<OfAll>) -> Response {
    if !Leverage::is_allowed(wish.times) {
        let why = format!("The leverage is from 1 to {MOST}");
        return (StatusCode::UNPROCESSABLE_ENTITY, why).into_response();
    }
    match app.trader.set_leverage(wish.times) {
        Ok(()) => Json(app.trader.view()).into_response(),
        Err(error) => broken(&error),
    }
}

fn answer(app: &App, done: Result<(), No>) -> Response {
    match done {
        Ok(()) => Json(app.trader.view()).into_response(),
        Err(No::Refused(why)) => (StatusCode::UNPROCESSABLE_ENTITY, why).into_response(),
        Err(No::Broken(error)) => broken(&error),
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
    let open = || {
        view.moments
            .iter()
            .filter(|moment| moment.state == Is::Open)
    };
    // For how long a moment should have been sold already.
    let late = (open().filter_map(|moment| moment.hit_at).min())
        .map_or(0, |hit| chrono::Utc::now().timestamp_millis() - hit);
    let mut figures = vec![
        ("live", f64::from(view.live)),
        ("problem", f64::from(view.problem.is_some())),
        ("stopped", f64::from(view.stopped.is_some())),
        (
            "stopped_by_loss",
            f64::from((view.stopped.as_ref()).is_some_and(|stop| stop.by == StopReason::Loss)),
        ),
        ("busy", f64::from(view.busy)),
        ("shorts_allowed", f64::from(view.may_bet)),
        ("leverage", view.leverage),
        ("network_fees_dollars", view.fees),
        ("moments_open", open().count() as f64),
        ("moment_past_its_stop_seconds", late as f64 / 1000.0),
    ];
    // Before the first look there would be a false zero, and an alert would end too early.
    if let Some(positions) = &view.positions {
        let bare = (positions.iter()).filter(|position| {
            let mut orders = position.orders.iter();
            !orders.any(|order| order.kind == Kind::Stop && !order.leaves)
        });
        figures.push(("positions_open", positions.len() as f64));
        let bets = positions.iter().filter(|position| position.by_rule).count();
        figures.push(("shorts_open", bets as f64));
        figures.push(("positions_without_a_stop", bare.count() as f64));
    }
    let problem = view.positions_problem.is_some();
    figures.push(("positions_problem", f64::from(problem)));
    // Before the first look the value would be a false zero.
    if let Some(at) = view.updated_at {
        figures.push(("value_dollars", view.value));
        figures.push(("drawdown_ratio", view.drawdown));
        figures.push(("updated_timestamp_seconds", at as f64 / 1000.0));
    }
    if let Some(hour) = view.decided {
        figures.push(("decided_timestamp_seconds", hour.timestamp() as f64));
    }
    (figures.iter())
        .map(|(name, value)| {
            format!("# TYPE quant_wallet_{name} gauge\nquant_wallet_{name} {value}\n")
        })
        .collect()
}
