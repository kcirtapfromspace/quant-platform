//! The owner's accounts at E*TRADE, for the quant dashboard. See README.md.
//!
//! In front of it is a gate, which lets only the owner's requests through. It takes everything out of
//! them that this program does not need, such as the trading server's API key and the cookie of the
//! dashboard, and adds a password of its own. Without that password this program answers nobody.

mod etrade;
mod history;
mod prices;

use std::{path::Path, sync::Arc, time::Duration};

use anyhow::{ensure, Context};
use axum::{
    extract::{Path as Part, Query, Request, State},
    http::{header, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use subtle::ConstantTimeEq;
use tokio::signal::unix::{signal, SignalKind};

use etrade::{
    orders::{Preview, Sent, Wish},
    Etrade, Keys, Refused, Rules, View,
};
use history::{Balances, Event, History, Range};
use prices::Prices;

const PORT: u16 = 8099;
/// Where the cluster puts the key: the files `key` and `secret`.
const KEY_FOLDER: &str = "/key";
/// The key of E*TRADE's sandbox. Practicing is off without it.
const PRACTICE_FOLDER: &str = "/practice";
const HISTORY_FILE: &str = "/history/etrade.db";
/// The password that this program shares with the gate.
const PASSWORD_FILE: &str = "/gate/password";
const PASSWORD_HEADER: &str = "x-etrade-gate";
/// A shorter one is a mistake.
const SHORTEST_PASSWORD: usize = 32;
/// There is nothing here for a browser to show.
const PAGE_RULES: &str = "default-src 'none'; frame-ancestors 'none'";
/// Where the accounts are in the dashboard.
const IN_THE_DASHBOARD: &str = "/#etrade";
/// One order buys for this many dollars at most, unless LARGEST_BUY says something else.
const LARGEST_BUY: f64 = 1_000.0;
const EVENTS_SHOWN: u32 = 500;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Not RUST_LOG: more detail than this could show what is sent.
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .init();
    let host = std::env::var("PUBLIC_HOST").context("PUBLIC_HOST is missing")?;
    ensure!(!host.is_empty(), "PUBLIC_HOST is empty");
    let password = std::fs::read_to_string(PASSWORD_FILE).context("the gate has no password")?;
    let password = password.trim().to_owned();
    ensure!(
        password.len() >= SHORTEST_PASSWORD,
        "the gate's password is too short"
    );
    let practice = Path::new(PRACTICE_FOLDER);
    let practice = practice
        .join("key")
        .exists()
        .then(|| Keys::from_folder(practice))
        .transpose()?;
    let rules = Rules {
        // Only this one word, so that a typing mistake sends nothing.
        sends_orders: std::env::var("REAL_ORDERS").is_ok_and(|v| v == "on"),
        largest_buy: match std::env::var("LARGEST_BUY") {
            Ok(dollars) => dollars.parse().context("LARGEST_BUY is not a number")?,
            Err(_) => LARGEST_BUY,
        },
        has_practice: practice.is_some(),
    };
    ensure!(
        rules.largest_buy.is_finite() && rules.largest_buy >= 0.0,
        "LARGEST_BUY is not a number of dollars"
    );
    // The accounts matter more than their history, so they go on without it.
    let history = History::open(Path::new(HISTORY_FILE))
        .inspect_err(|error| tracing::error!("there is no history: {error:#}"));
    // The gate answers there. Without it the accounts keep the prices of the last login.
    let prices = match std::env::var("PRICES") {
        Ok(address) => Some(Prices::new(&address)?),
        Err(_) => None,
    };
    let keys = Keys::from_folder(Path::new(KEY_FOLDER))?;
    let etrade = Arc::new(Etrade::new(keys, rules, history.ok(), prices)?);
    let practice = practice
        .map(|keys| Etrade::practice(keys, rules))
        .transpose()?;
    let written = etrade.clone();
    tokio::spawn(async move {
        // At once after a start: the graph needs the prices.
        loop {
            written.write_down().await;
            tokio::time::sleep(Duration::from_secs(20)).await;
        }
    });
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", PORT)).await?;
    let orders = if rules.sends_orders { "on" } else { "off" };
    println!("E*TRADE is ready for {host}, with real orders {orders}");
    let app = router(etrade, practice.map(Arc::new), Gate { host, password });
    axum::serve(listener, app)
        .with_graceful_shutdown(stop())
        .await?;
    Ok(())
}

/// The cluster asks with SIGTERM.
async fn stop() {
    let mut asked = signal(SignalKind::terminate()).expect("signals work");
    asked.recv().await;
}

/// What a request has to bring along.
struct Gate {
    host: String,
    password: String,
}

/// Everything is below `/etrade/`, because the dashboard's address sends only that here.
fn router(etrade: Arc<Etrade>, practice: Option<Arc<Etrade>>, gate: Gate) -> Router {
    let to_the_dashboard = || async { Redirect::temporary(IN_THE_DASHBOARD) };
    let mut all = Router::new()
        .route("/etrade", get(to_the_dashboard))
        .route("/etrade/", get(to_the_dashboard))
        .nest("/etrade", place(etrade));
    if let Some(practice) = practice {
        all = all.nest("/etrade/practice", place(practice));
    }
    all.fallback(|| async { StatusCode::NOT_FOUND })
        .layer(middleware::from_fn_with_state(
            Arc::new(gate),
            only_through_the_gate,
        ))
        // For the cluster, which only wants to know whether the program runs.
        .route("/health", get(|| async { "ok" }))
}

/// The same for the real accounts and for the sandbox, each with a login of its own.
fn place(etrade: Arc<Etrade>) -> Router {
    Router::new()
        .route("/accounts", get(accounts))
        .route("/login", post(begin_login))
        .route("/login/finish", post(finish_login))
        .route("/logout", post(log_out))
        .route("/orders/preview", post(preview))
        .route("/orders/send", post(send))
        .route("/orders/cancel", post(cancel))
        .route("/balances/{account}", get(balances))
        .route("/events/{account}", get(events))
        .with_state(etrade)
}

impl Gate {
    /// The password proves that the gate has let the owner in. The rest is about other websites in
    /// the owner's browser: they cannot send JSON here, because nobody gives them the permission.
    fn lets_in(&self, request: &Request) -> bool {
        let header = |name: &str| {
            request
                .headers()
                .get(name)
                .map_or(&b""[..], |v| v.as_bytes())
        };
        let known = header(PASSWORD_HEADER).ct_eq(self.password.as_bytes());
        bool::from(known)
            && header("host") == self.host.as_bytes()
            && (request.method() == Method::GET || header("content-type") == b"application/json")
    }
}

async fn only_through_the_gate(
    State(gate): State<Arc<Gate>>,
    request: Request,
    next: Next,
) -> Response {
    if !gate.lets_in(&request) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut answer = next.run(request).await;
    let headers = answer.headers_mut();
    headers.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    headers.insert(header::CONTENT_SECURITY_POLICY, PAGE_RULES.parse().unwrap());
    headers.insert(header::REFERRER_POLICY, "no-referrer".parse().unwrap());
    answer
}

impl IntoResponse for Refused {
    fn into_response(self) -> Response {
        let body = Json(json!({ "error": self.0 }));
        (StatusCode::UNPROCESSABLE_ENTITY, body).into_response()
    }
}

#[derive(Serialize)]
struct LoginPage {
    url: String,
}

#[derive(Deserialize)]
struct Code {
    code: String,
}

type Shared = State<Arc<Etrade>>;

async fn accounts(State(etrade): Shared) -> Json<View> {
    Json(etrade.view().await)
}

/// Where the person logs in. E*TRADE shows a code there, for [`finish_login`].
async fn begin_login(State(etrade): Shared) -> Result<Json<LoginPage>, Refused> {
    let url = etrade.begin_login().await?;
    Ok(Json(LoginPage { url }))
}

async fn finish_login(
    State(etrade): Shared,
    Json(Code { code }): Json<Code>,
) -> Result<Json<View>, Refused> {
    etrade.finish_login(&code).await.map(Json)
}

async fn log_out(State(etrade): Shared) -> Json<View> {
    Json(etrade.log_out().await)
}

/// What an order would do. Nothing is sent to the market.
async fn preview(State(etrade): Shared, Json(wish): Json<Wish>) -> Result<Json<Preview>, Refused> {
    etrade.prepare(wish).await.map(Json)
}

#[derive(Deserialize)]
struct Yes {
    /// Of the preview that the person has seen.
    id: String,
}

/// Goes on when the browser goes away: an order that is on its way must not be half done.
async fn send(State(etrade): Shared, Json(Yes { id }): Json<Yes>) -> Result<Json<Sent>, Refused> {
    let sent = tokio::spawn(async move { etrade.send(&id).await });
    finished(sent.await)
}

#[derive(Deserialize)]
struct Order {
    account: String,
    order: i64,
}

async fn cancel(
    State(etrade): Shared,
    Json(Order { account, order }): Json<Order>,
) -> Result<Json<View>, Refused> {
    let done = tokio::spawn(async move { etrade.cancel(&account, order).await });
    finished(done.await)
}

fn finished<T>(
    done: Result<Result<T, Refused>, tokio::task::JoinError>,
) -> Result<Json<T>, Refused> {
    let broken = "This program broke down. Look at the waiting orders before you try again";
    done.unwrap_or_else(|_| Err(Refused(broken.into())))
        .map(Json)
}

#[derive(Deserialize)]
struct Span {
    range: Range,
}

async fn balances(
    State(etrade): Shared,
    Part(account): Part<String>,
    Query(Span { range }): Query<Span>,
) -> Result<Json<Balances>, Refused> {
    readable(etrade.balances(&account, range))
}

async fn events(
    State(etrade): Shared,
    Part(account): Part<String>,
) -> Result<Json<Vec<Event>>, Refused> {
    readable(match etrade.history() {
        Some(history) => history.events(&account, EVENTS_SHOWN),
        None => Ok(vec![]),
    })
}

fn readable<T>(found: anyhow::Result<T>) -> Result<Json<T>, Refused> {
    found.map(Json).map_err(|error| {
        tracing::warn!("cannot read the history: {error:#}");
        Refused("The history cannot be read".into())
    })
}

#[cfg(test)]
mod tests;
