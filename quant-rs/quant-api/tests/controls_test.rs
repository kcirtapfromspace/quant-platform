//! Closing, cancelling and stopping, with a server that keeps an account like Alpaca does.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    body::Body,
    extract::State,
    http::{header, Method, Request, StatusCode, Uri},
    Json, Router,
};
use http_body_util::BodyExt;
use quant_api::{alpaca::Alpaca, live, AppState};
use serde_json::{json, Value};
use tower::ServiceExt;

const API_KEY: &str = "test-api-key";

struct Broker {
    suspended: bool,
    /// Symbol and shares, negative for a short position.
    positions: Vec<(&'static str, f64)>,
    orders: Vec<Value>,
    /// Every change that was asked for, in order.
    changes: Vec<String>,
    /// An order that stays open whatever is sent.
    stuck: Option<&'static str>,
}

type Shared = Arc<Mutex<Broker>>;

fn order(id: &str, symbol: &str, side: &str, kind: &str, qty: f64, status: &str) -> Value {
    json!({
        "id": id, "symbol": symbol, "side": side, "type": kind, "qty": qty.to_string(),
        "filled_qty": "0", "filled_avg_price": null, "limit_price": null, "status": status,
        "created_at": "2026-12-27T15:00:00Z", "filled_at": null,
    })
}

async fn alpaca(
    State(broker): State<Shared>,
    method: Method,
    uri: Uri,
    body: String,
) -> (StatusCode, Json<Value>) {
    let mut broker = broker.lock().unwrap();
    let path = uri.path();
    if method != Method::GET {
        broker.changes.push(format!("{method} {path} {body}"));
    }
    let is_open =
        |order: &Value| !matches!(order["status"].as_str().unwrap(), "canceled" | "filled");
    let answer = match (method.as_str(), path) {
        ("GET", "/clock") => json!({
            "timestamp": "2026-12-27T19:00:00-05:00", "is_open": false,
            "next_open": "2026-12-28T09:30:00-05:00", "next_close": "2026-12-28T16:00:00-05:00",
        }),
        ("GET", "/account") => json!({
            "status": "ACTIVE", "equity": "100000", "last_equity": "100000", "cash": "90000",
            "buying_power": "90000", "trading_blocked": false, "account_blocked": false,
            "trade_suspended_by_user": broker.suspended,
        }),
        ("GET", "/positions") => Value::Array(
            broker
                .positions
                .iter()
                .map(|(symbol, qty)| {
                    json!({
                        "symbol": symbol, "qty": qty.to_string(), "avg_entry_price": "150",
                        "current_price": "165", "market_value": (qty * 165.0).to_string(),
                        "unrealized_pl": "0", "unrealized_intraday_pl": "0",
                    })
                })
                .collect(),
        ),
        ("GET", "/orders") => {
            let query = uri.query().unwrap_or_default();
            let symbol = query.split("symbols=").nth(1);
            let open = query.contains("status=open");
            let wanted = |order: &&Value| {
                (!open || is_open(order)) && symbol.is_none_or(|symbol| order["symbol"] == symbol)
            };
            Value::Array(broker.orders.iter().filter(wanted).cloned().collect())
        }
        ("PATCH", "/account/configurations") => {
            let settings: Value = serde_json::from_str(&body).unwrap();
            broker.suspended = settings["suspend_trade"].as_bool().unwrap();
            settings
        }
        ("DELETE", _) if path.starts_with("/orders/") => {
            let id = path.strip_prefix("/orders/").unwrap();
            if broker.stuck == Some(id) {
                let reason = json!({"code": 42210000, "message": "order is not cancelable"});
                return (StatusCode::UNPROCESSABLE_ENTITY, Json(reason));
            }
            let order = broker.orders.iter_mut().find(|order| order["id"] == id);
            order.unwrap()["status"] = json!("canceled");
            return (StatusCode::NO_CONTENT, Json(Value::Null));
        }
        ("DELETE", _) if path.starts_with("/positions/") => {
            let symbol = path.strip_prefix("/positions/").unwrap();
            if broker.suspended {
                let reason = json!({"code": 40310000, "message": "new orders are blocked"});
                return (StatusCode::FORBIDDEN, Json(reason));
            }
            let held = broker.positions.iter().find(|(held, _)| *held == symbol);
            let qty = held.unwrap().1;
            let side = if qty > 0.0 { "sell" } else { "buy" };
            let closing = order("closing", symbol, side, "market", qty.abs(), "accepted");
            broker.orders.insert(0, closing.clone());
            closing
        }
        ("GET", _) => return (StatusCode::NOT_FOUND, Json(json!({"message": "not here"}))),
        _ => panic!("unexpected change: {method} {path}"),
    };
    (StatusCode::OK, Json(answer))
}

struct Fixture {
    broker: Shared,
    state: Arc<AppState>,
}

impl Fixture {
    fn changes(&self) -> Vec<String> {
        std::mem::take(&mut self.broker.lock().unwrap().changes)
    }

    async fn post(&self, path: &str) -> (StatusCode, Value) {
        let kind = "application/json";
        send(&self.state, Method::POST, path, Some(API_KEY), kind).await
    }

    async fn account(&self) -> Value {
        let path = "/api/v1/account";
        send(&self.state, Method::GET, path, Some(API_KEY), "")
            .await
            .1
    }
}

async fn started() -> Fixture {
    let broker = Arc::new(Mutex::new(Broker {
        suspended: false,
        positions: vec![("AMD", 10.5), ("NVDA", -4.0)],
        orders: vec![
            order("amd-limit", "AMD", "sell", "limit", 10.5, "new"),
            order("ko-limit", "KO", "buy", "limit", 1.0, "accepted"),
            order("old", "AMD", "buy", "market", 10.5, "filled"),
        ],
        changes: Vec::new(),
        stuck: None,
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().fallback(alpaca).with_state(broker.clone());
    tokio::spawn(async move { axum::serve(listener, app).await });

    let state = AppState::new_with_key("", None, "", "", Some(API_KEY.to_string()));
    live::start(
        state.clone(),
        Alpaca::new("key", "secret", &url, &url).unwrap(),
    );
    let fixture = Fixture { broker, state };
    for _ in 0..200 {
        if !fixture.account().await["summary"].is_null() {
            return fixture;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the account never arrived");
}

async fn send(
    state: &Arc<AppState>,
    method: Method,
    path: &str,
    key: Option<&str>,
    kind: &str,
) -> (StatusCode, Value) {
    let mut request = Request::builder().method(method).uri(path);
    if let Some(key) = key {
        request = request.header("X-API-Key", key);
    }
    let request = request.header(header::CONTENT_TYPE, kind);
    let answer = quant_api::build_router(state.clone())
        .oneshot(request.body(Body::from("{}")).unwrap())
        .await
        .unwrap();
    let status = answer.status();
    let body = answer.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

fn position<'a>(account: &'a Value, symbol: &str) -> &'a Value {
    let mut positions = account["positions"].as_array().unwrap().iter();
    positions.find(|p| p["symbol"] == symbol).unwrap()
}

#[tokio::test]
async fn closes_a_whole_position_once() {
    let fixture = started().await;
    let path = "/api/v1/account/positions/AMD/close";
    let (status, account) = fixture.post(path).await;
    assert_eq!(status, StatusCode::OK, "{account}");
    // Its own open order would hold the shares back. The one of another stock stays.
    assert_eq!(
        fixture.changes(),
        ["DELETE /orders/amd-limit ", "DELETE /positions/AMD "]
    );
    assert_eq!(position(&account, "AMD")["closing"], true);
    assert_eq!(position(&account, "NVDA")["closing"], false);
    assert_eq!(account["orders"][0]["open"], true);

    let (status, answer) = fixture.post(path).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        answer["error"],
        "An order that closes AMD is already waiting."
    );
    assert_eq!(fixture.changes(), [""; 0]);
}

#[tokio::test]
async fn buys_back_a_short_position() {
    let fixture = started().await;
    let (_, account) = fixture.post("/api/v1/account/positions/NVDA/close").await;
    assert_eq!(fixture.changes(), ["DELETE /positions/NVDA "]);
    assert_eq!(account["orders"][0]["side"], "buy");
    assert_eq!(position(&account, "NVDA")["closing"], true);
}

#[tokio::test]
async fn what_is_not_in_the_account_changes_nothing() {
    let fixture = started().await;
    for path in [
        "/api/v1/account/positions/TSLA/close",
        "/api/v1/account/positions/..%2Forders/close",
        "/api/v1/account/orders/old/cancel",
        "/api/v1/account/orders/..%2Fpositions%2FAMD/cancel",
    ] {
        assert_eq!(fixture.post(path).await.0, StatusCode::NOT_FOUND, "{path}");
    }
    assert_eq!(fixture.changes(), [""; 0]);
}

#[tokio::test]
async fn cancels_one_order() {
    let fixture = started().await;
    let path = "/api/v1/account/orders/ko-limit/cancel";
    let (status, account) = fixture.post(path).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fixture.changes(), ["DELETE /orders/ko-limit "]);
    let open: Vec<&Value> = account["orders"].as_array().unwrap().iter().collect();
    assert_eq!(open.iter().filter(|o| o["open"] == true).count(), 1);
}

#[tokio::test]
async fn stopping_blocks_new_orders_before_it_cancels_the_open_ones() {
    let fixture = started().await;
    let (status, account) = fixture.post("/api/v1/account/stop").await;
    assert_eq!(status, StatusCode::OK, "{account}");
    assert_eq!(
        fixture.changes(),
        [
            r#"PATCH /account/configurations {"suspend_trade":true}"#,
            "DELETE /orders/amd-limit ",
            "DELETE /orders/ko-limit ",
        ]
    );
    assert_eq!(account["summary"]["stopped"], true);
    assert_eq!(account["summary"]["blocked"], false);
    let text = live::metrics(State(fixture.state.clone())).await;
    let text = axum::response::IntoResponse::into_response(text).into_body();
    let text = text.collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&text).contains("\nquant_account_blocked 1\n"));

    // A stop is never lifted to get something else done.
    let path = "/api/v1/account/positions/AMD/close";
    let (status, answer) = fixture.post(path).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        answer["error"],
        "Alpaca refused this: new orders are blocked"
    );
    assert_eq!(fixture.changes(), ["DELETE /positions/AMD "]);
    assert_eq!(fixture.account().await["summary"]["stopped"], true);

    let (status, account) = fixture.post("/api/v1/account/resume").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(account["summary"]["stopped"], false);
    assert_eq!(fixture.post(path).await.0, StatusCode::OK);
}

#[tokio::test]
async fn an_order_that_stays_open_is_told_and_trading_is_stopped_anyway() {
    let fixture = started().await;
    fixture.broker.lock().unwrap().stuck = Some("ko-limit");
    let (status, answer) = fixture.post("/api/v1/account/stop").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        answer["error"],
        "New orders are blocked, but not every open order is cancelled. \
         Alpaca refused this: order is not cancelable"
    );
    let account = fixture.account().await;
    assert_eq!(account["summary"]["stopped"], true);
    let open = |o: &&Value| o["open"] == true;
    let orders = account["orders"].as_array().unwrap();
    assert_eq!(orders.iter().filter(open).count(), 1);
}

#[tokio::test]
async fn stopping_goes_on_when_the_browser_is_gone() {
    let fixture = started().await;
    let stop = fixture.post("/api/v1/account/stop");
    let hung_up = tokio::time::timeout(Duration::from_millis(1), stop).await;
    assert!(hung_up.is_err(), "this has to end before the answer comes");
    for _ in 0..200 {
        if fixture.broker.lock().unwrap().changes.len() == 3 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("only did {:?}", fixture.changes());
}

#[tokio::test]
async fn needs_the_key_and_json() {
    let fixture = started().await;
    for path in [
        "stop",
        "resume",
        "positions/AMD/close",
        "orders/ko-limit/cancel",
    ] {
        let path = format!("/api/v1/account/{path}");
        let send = |key, kind| send(&fixture.state, Method::POST, &path, key, kind);
        let (status, _) = send(None, "application/json").await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _) = send(Some(API_KEY), "application/x-www-form-urlencoded").await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }
    assert_eq!(fixture.changes(), [""; 0]);
}

#[tokio::test]
async fn without_an_account_there_is_nothing_to_stop() {
    let state = AppState::new_with_key("", None, "", "", Some(API_KEY.to_string()));
    let kind = "application/json";
    let path = "/api/v1/account/stop";
    let (status, answer) = send(&state, Method::POST, path, Some(API_KEY), kind).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(answer["error"], "No trading account is connected.");
}
