//! Shows the owner's accounts at E*TRADE on the quant dashboard, at `/etrade/`. See README.md.
//!
//! In front of it is a gate, which lets only the owner's requests through. It takes everything out of
//! them that this program does not need, such as the trading server's API key and the cookie of the
//! dashboard, and adds a password of its own. Without that password this program answers nobody.

mod etrade;

use std::{path::Path, sync::Arc};

use anyhow::{ensure, Context};
use axum::{
    extract::{Request, State},
    http::{header, Method, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Redirect, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use subtle::ConstantTimeEq;
use tokio::signal::unix::{signal, SignalKind};

use etrade::{Etrade, Keys, Refused, View};

const PORT: u16 = 8099;
/// Where the cluster puts the key: the files `key` and `secret`.
const KEY_FOLDER: &str = "/key";
/// The password that this program shares with the gate.
const PASSWORD_FILE: &str = "/gate/password";
const PASSWORD_HEADER: &str = "x-etrade-gate";
/// A shorter one is a mistake.
const SHORTEST_PASSWORD: usize = 32;
/// The page has its script and style in itself, and may load nothing else.
const PAGE_RULES: &str = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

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
    let etrade = Etrade::new(Keys::from_folder(Path::new(KEY_FOLDER))?)?;
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", PORT)).await?;
    println!("E*TRADE is ready for {host}/etrade/");
    let app = router(etrade, Gate { host, password });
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
fn router(etrade: Etrade, gate: Gate) -> Router {
    Router::new()
        .route("/etrade", get(|| async { Redirect::permanent("/etrade/") }))
        .route("/etrade/", get(page))
        .route("/etrade/accounts", get(accounts))
        .route("/etrade/login", post(begin_login))
        .route("/etrade/login/finish", post(finish_login))
        .route("/etrade/logout", post(log_out))
        .fallback(|| async { StatusCode::NOT_FOUND })
        .layer(middleware::from_fn_with_state(
            Arc::new(gate),
            only_through_the_gate,
        ))
        .with_state(Arc::new(etrade))
        // For the cluster, which only wants to know whether the program runs.
        .route("/health", get(|| async { "ok" }))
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

async fn page() -> Html<&'static str> {
    Html(include_str!("page.html"))
}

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

#[cfg(test)]
mod tests;
