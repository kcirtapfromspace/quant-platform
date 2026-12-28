//! The paper account at dYdX's prices against a pretend dYdX.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::Body,
    extract::{Path, Query, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use chrono::{DateTime, SecondsFormat, Utc};
use http_body_util::BodyExt;
use quant_api::{
    build_router,
    dydx::{self, Indexer, Settings},
    live, AppState,
};
use serde_json::{json, Value};
use tower::ServiceExt;

const HOUR: i64 = 3_600_000;

struct Pretend {
    /// Dollars for an ETH.
    ether: AtomicU64,
    /// Coins at each price of the book.
    waiting: AtomicU64,
    crossed: AtomicBool,
    /// How old the newest block is, in milliseconds.
    behind: AtomicI64,
    forbidden: AtomicBool,
    paused: AtomicBool,
    chain_down: AtomicBool,
    questions: AtomicU64,
}

fn now() -> i64 {
    Utc::now().timestamp_millis()
}

fn iso(time: i64) -> String {
    let time = DateTime::<Utc>::from_timestamp_millis(time).unwrap();
    time.to_rfc3339_opts(SecondsFormat::Millis, true)
}

impl Pretend {
    fn price(&self, ticker: &str) -> f64 {
        match ticker {
            "ETH-USD" => self.ether.load(Ordering::Relaxed) as f64,
            "BTC-USD" => 50_000.0,
            "SOL-USD" => 100.0,
            other => panic!("an unknown market: {other}"),
        }
    }
}

type Dydx = State<Arc<Pretend>>;

async fn guard(State(dydx): Dydx, request: Request, next: Next) -> Response {
    dydx.questions.fetch_add(1, Ordering::Relaxed);
    if dydx.forbidden.load(Ordering::Relaxed) {
        let why = json!({ "errors": [{ "code": "GEOBLOCKED", "msg": "not from there" }] });
        return (StatusCode::FORBIDDEN, Json(why)).into_response();
    }
    next.run(request).await
}

async fn height(State(dydx): Dydx) -> Json<Value> {
    let time = iso(now() - dydx.behind.load(Ordering::Relaxed));
    Json(json!({ "height": "1", "time": time }))
}

#[derive(serde::Deserialize)]
struct Ticker {
    ticker: String,
}

async fn markets(State(dydx): Dydx, Query(Ticker { ticker }): Query<Ticker>) -> Json<Value> {
    let price = dydx.price(&ticker);
    let paused = ticker == "ETH-USD" && dydx.paused.load(Ordering::Relaxed);
    let market = json!({
        "clobPairId": if ticker == "ETH-USD" { "1" } else { "0" }, "ticker": ticker,
        "status": if paused { "PAUSED" } else { "ACTIVE" },
        "oraclePrice": price.to_string(), "priceChange24H": (price / 5.0).to_string(),
        "volume24H": "1000000", "trades24H": 5, "nextFundingRate": "0.0001",
        "initialMarginFraction": "0.05", "maintenanceMarginFraction": "0.03",
        "openInterest": "1000", "openInterestLowerCap": "0", "openInterestUpperCap": "0",
        "tickSize": "0.1", "stepSize": "0.001",
    });
    Json(json!({ "markets": { ticker: market } }))
}

/// Ten prices on each side, 0.1% apart. The first ones are 0.1% away from the middle.
async fn book(State(dydx): Dydx, Path(ticker): Path<String>) -> Json<Value> {
    let price = dydx.price(&ticker);
    let size = dydx.waiting.load(Ordering::Relaxed);
    let level = |away: f64| json!({ "price": (price * (1.0 + away)).to_string(), "size": size.to_string() });
    let side = |sign: f64| {
        (1..=10)
            .map(|n| level(sign * 0.001 * n as f64))
            .collect::<Vec<_>>()
    };
    let mut bids = side(-1.0);
    if dydx.crossed.load(Ordering::Relaxed) {
        bids.insert(0, level(0.002));
    }
    Json(json!({ "bids": bids, "asks": side(1.0) }))
}

#[derive(serde::Deserialize)]
struct Limit {
    limit: i64,
    resolution: Option<String>,
}

async fn candles(
    State(dydx): Dydx,
    Path(ticker): Path<String>,
    Query(ask): Query<Limit>,
) -> Json<Value> {
    let length = match ask.resolution.as_deref() {
        Some("1HOUR") => HOUR,
        Some("1DAY") => 24 * HOUR,
        other => panic!("an unknown length: {other:?}"),
    };
    assert!(ask.limit <= 1_000);
    let price = dydx.price(&ticker);
    let candles: Vec<Value> = (0..ask.limit)
        .map(|ago| {
            // 1% up and down in every hour is about 4.9% on a normal day.
            let time = now() / length - ago;
            let close = price * if time % 2 == 0 { 1.0 } else { 1.01 };
            let volume = if ago == 0 { "900" } else { "300" };
            json!({
                "startedAt": iso(time * length), "ticker": ticker,
                "open": close.to_string(), "close": close.to_string(),
                "low": close.to_string(), "high": close.to_string(),
                "usdVolume": volume, "trades": 3, "orderbookMidPriceClose": null,
            })
        })
        .collect();
    Json(json!({ "candles": candles }))
}

async fn trades(Path(ticker): Path<String>) -> Json<Value> {
    let trade = |id: &str, side: &str, kind: &str| {
        json!({ "id": id, "side": side, "size": "0.5", "price": "2001", "type": kind,
                "createdAt": iso(now()), "createdAtHeight": "1" })
    };
    assert!(ticker.ends_with("-USD"));
    Json(json!({ "trades": [trade("b", "SELL", "LIQUIDATED"), trade("a", "BUY", "LIMIT")] }))
}

/// 0.01% at the end of every hour, always at $2,000.
async fn funding(Path(ticker): Path<String>, Query(ask): Query<Limit>) -> Json<Value> {
    let payments: Vec<Value> = (0..ask.limit)
        .map(|ago| {
            json!({ "ticker": ticker, "rate": "0.0001", "price": "2000", "effectiveAtHeight": "1",
                    "effectiveAt": iso((now() / HOUR - ago) * HOUR + 1_500) })
        })
        .collect();
    Json(json!({ "historicalFunding": payments }))
}

async fn fees(State(dydx): Dydx, Path(what): Path<String>) -> Result<Json<Value>, StatusCode> {
    if dydx.chain_down.load(Ordering::Relaxed) {
        return Err(StatusCode::BAD_GATEWAY);
    }
    let tier = |taker: u32| json!({ "name": "1", "maker_fee_ppm": 100, "taker_fee_ppm": taker });
    Ok(Json(match what.as_str() {
        "perpetual_fee_params" => json!({ "params": { "tiers": [tier(400), tier(300)] } }),
        // ETH is half as expensive for now.
        _ => json!({ "params": [{ "clob_pair_id": 1, "charge_ppm": 500_000,
            "start_time": "2026-01-01T00:00:00Z", "end_time": "2999-01-01T00:00:00Z" }] }),
    }))
}

struct Fixture {
    folder: tempfile::TempDir,
    dydx: Arc<Pretend>,
    address: String,
    state: Arc<AppState>,
}

fn new_state(folder: &tempfile::TempDir, address: &str) -> Arc<AppState> {
    let state = AppState::new_with_key(":memory:", None, "", "", Some("secret".into()));
    let indexer = Indexer::new(Some(address.into()), Some(address.into())).unwrap();
    let settings = Settings {
        start: 5_000.0,
        max_leverage: 10.0,
    };
    let path = folder.path().join("dydx.db");
    dydx::start(state.clone(), indexer, &path, settings).unwrap();
    state
}

async fn begin(prepare: fn(&Pretend)) -> Fixture {
    let dydx = Arc::new(Pretend {
        ether: AtomicU64::new(2_000),
        waiting: AtomicU64::new(100),
        crossed: AtomicBool::new(false),
        behind: AtomicI64::new(1_000),
        forbidden: AtomicBool::new(false),
        paused: AtomicBool::new(false),
        chain_down: AtomicBool::new(false),
        questions: AtomicU64::new(0),
    });
    prepare(&dydx);
    let app = Router::new()
        .route("/height", get(height))
        .route("/perpetualMarkets", get(markets))
        .route("/orderbooks/perpetualMarket/{ticker}", get(book))
        .route("/candles/perpetualMarkets/{ticker}", get(candles))
        .route("/trades/perpetualMarket/{ticker}", get(trades))
        .route("/historicalFunding/{ticker}", get(funding))
        .route("/dydxprotocol/v4/feetiers/{what}", get(fees))
        .layer(middleware::from_fn_with_state(dydx.clone(), guard))
        .with_state(dydx.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let folder = tempfile::TempDir::new().unwrap();
    let state = new_state(&folder, &address);
    Fixture {
        folder,
        dydx,
        address,
        state,
    }
}

async fn started() -> Fixture {
    let fixture = begin(|_| ()).await;
    fixture.until(|view| view["account"].is_object()).await;
    fixture
}

impl Fixture {
    async fn send(&self, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
        let request = Request::builder()
            .method(method)
            .uri(format!("/api/v1/dydx{path}"))
            .header("x-api-key", "secret")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let router = build_router(self.state.clone());
        let answer = router.oneshot(request).await.unwrap();
        let status = answer.status();
        let bytes = answer.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    async fn post(&self, path: &str, body: Value) -> (StatusCode, Value) {
        self.send("POST", path, body).await
    }

    async fn open(&self, order: Value) -> Value {
        let (status, view) = self.post("/positions", order).await;
        assert_eq!(status, StatusCode::OK, "{view}");
        view
    }

    async fn view(&self) -> Value {
        self.send("GET", "", json!(null)).await.1
    }

    async fn until(&self, ready: impl Fn(&Value) -> bool) -> Value {
        for _ in 0..600 {
            let view = self.view().await;
            if ready(&view) {
                return view;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("it did not happen: {}", self.view().await);
    }

    /// Sets the price of ETH, and waits until the account has seen it.
    async fn ether(&self, price: u64) -> Value {
        self.dydx.ether.store(price, Ordering::Relaxed);
        self.until(|view| view["markets"][1]["price"] == price as f64)
            .await
    }

    async fn figure(&self, name: &str) -> Option<f64> {
        let answer = live::metrics(State(self.state.clone())).await;
        let bytes = answer.into_response().into_body().collect().await.unwrap();
        let text = String::from_utf8(bytes.to_bytes().to_vec()).unwrap();
        for hidden in ["BTC", "ETH", "5000", "secret"] {
            assert!(!text.contains(hidden), "{hidden} in\n{text}");
        }
        text.lines()
            .find_map(|line| line.strip_prefix(name)?.trim().parse().ok())
    }
}

fn wish(id: &str, side: &str, stop: f64, leverage: f64) -> Value {
    json!({ "id": id, "symbol": "ETH", "side": side, "stop": stop, "trailing": false,
            "risk": 0.01, "leverage": leverage })
}

fn with(mut wish: Value, name: &str, value: Value) -> Value {
    wish[name] = value;
    wish
}

#[track_caller]
fn near(value: &Value, expected: f64) {
    let value = value
        .as_f64()
        .unwrap_or_else(|| panic!("no number: {value}"));
    assert!((value - expected).abs() < 0.02, "{value} is not {expected}");
}

fn count(list: &Value) -> usize {
    list.as_array().unwrap().len()
}

#[tokio::test]
async fn shows_the_markets_and_a_new_account() {
    let dydx = started().await;
    let view = dydx
        .until(|view| view["markets"][1]["hour"].is_object())
        .await;
    assert_eq!(
        (view["active"].as_bool(), view["blocked"].as_bool()),
        (Some(true), Some(false))
    );
    assert_eq!(view["problem"], json!(null));
    assert_eq!(view["fees_known"], true);
    near(&view["account"]["value"], 5_000.0);
    let ether = &view["markets"][1];
    assert_eq!(ether["symbol"], "ETH");
    near(&ether["price"], 2_000.0);
    near(&ether["day_change"], 0.25);
    near(&ether["bid"], 1_998.0);
    near(&ether["ask"], 2_002.0);
    // Half of 0.04%, and all of it for BTC.
    assert_eq!(
        (&ether["fee"], &view["markets"][0]["fee"]),
        (&json!(0.0002), &json!(0.0004))
    );
    near(&ether["max_leverage"], 10.0);
    assert!((ether["normal_day"].as_f64().unwrap() - 0.0487).abs() < 0.0002);
    near(&ether["open_interest"], 2_000_000.0);
    near(&ether["hour"]["so_far"], 900.0);
    near(&ether["hour"]["last"], 300.0);
    near(&ether["hour"]["usual"], 300.0);
    // Two prices of 100 coins are within 0.25%.
    near(&ether["depth"][1]["asks"], 100.0 * (2_002.0 + 2_004.0));
    assert_eq!(ether["depth"][4]["asks"], json!(null));
    assert_eq!(count(&ether["large_asks"]), 0);
    let prints = &ether["prints"];
    assert_eq!(
        (&prints[0]["forced"], &prints[0]["bought"]),
        (&json!(true), &json!(false))
    );
    assert_eq!(
        (&prints[1]["forced"], &prints[1]["bought"]),
        (&json!(false), &json!(true))
    );

    let (_, hours) = dydx.send("GET", "/hours/ETH", json!(null)).await;
    assert_eq!(count(&hours), 1_000);
    assert!(hours[0]["time"].as_i64() < hours[1]["time"].as_i64());
    let (status, _) = dydx.send("GET", "/days/DOGE", json!(null)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    for _ in 0..200 {
        let (status, found) = dydx.send("GET", "/days/BTC", json!(null)).await;
        if status == StatusCode::OK {
            assert_eq!(count(&found), 1_000);
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    assert_eq!(dydx.figure("quant_dydx_blocked").await, Some(0.0));
    assert_eq!(dydx.figure("quant_dydx_positions").await, Some(0.0));
    assert_eq!(dydx.figure("quant_dydx_drawdown_ratio").await, Some(0.0));
    let success = dydx
        .figure("quant_dydx_last_success_timestamp_seconds")
        .await;
    assert!(success.unwrap() > 1.7e9);
}

#[tokio::test]
async fn a_server_without_the_account_says_so() {
    let state = AppState::new_with_key(":memory:", None, "", "", Some("secret".into()));
    let get = |path: &str| {
        let request = Request::builder().uri(path).header("x-api-key", "secret");
        build_router(state.clone()).oneshot(request.body(Body::empty()).unwrap())
    };
    let answer = get("/api/v1/dydx").await.unwrap();
    let bytes = answer.into_body().collect().await.unwrap().to_bytes();
    let view: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(view["active"], false);
    let missing = get("/api/v1/dydx/hours/ETH").await.unwrap();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    // Nobody gets in without the key.
    let request = Request::builder().uri("/api/v1/dydx").body(Body::empty());
    let answer = build_router(state.clone()).oneshot(request.unwrap()).await;
    assert_eq!(answer.unwrap().status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn opens_what_it_has_shown_and_closes_it_once() {
    let dydx = started().await;
    let order = wish("first-trade", "long", 1_900.0, 5.0);
    let (status, preview) = dydx.post("/preview", order.clone()).await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    // One coin loses $102 and two fees of 0.02%, and $50 may be lost.
    let coins = f64::floor(50.0 / (102.0 + 0.0002 * 3_902.0) * 1_000.0) / 1_000.0;
    near(&preview["coins"], coins);
    near(&preview["price"], 2_002.0);
    near(&preview["size"], coins * 2_002.0);
    near(&preview["payment"], coins * 2_002.0 / 5.0);
    near(&preview["fee"], coins * 2_002.0 * 0.0002);
    near(&preview["spread_cost"], coins * 2.0);
    near(&preview["funding_per_day"], coins * 2_000.0 * 0.0001 * 24.0);
    assert!((49.8..=50.0).contains(&preview["loss_at_stop"].as_f64().unwrap()));
    assert_eq!(count(&dydx.view().await["positions"]), 0);

    // Sent twice, as after a lost answer: one position.
    for _ in 0..2 {
        let view = dydx.open(order.clone()).await;
        assert_eq!(count(&view["positions"]), 1);
        let position = &view["positions"][0];
        assert_eq!(position["liquidation_price"], preview["liquidation_price"]);
        assert_eq!(position["risk"], preview["loss_at_stop"]);
        near(&view["account"]["cash"], 5_000.0 - coins * 2_002.0 / 5.0);
        // Both ways of the spread and both fees are gone.
        near(&position["gain"], -coins * (4.0 + 0.0002 * 4_000.0));
    }
    let again = with(order.clone(), "id", json!("second-trade"));
    let (status, answer) = dydx.post("/positions", again).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{answer}");

    dydx.ether(2_100).await;
    // Asking about a trade within two seconds gives the price that everybody sees.
    let (status, view) = dydx.post("/positions/first-trade/close", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(count(&view["positions"]), 0);
    let trade = &view["trades"][0];
    assert_eq!(trade["closed_by"], "person");
    near(&trade["exit_price"], 2_097.9);
    let gain = coins * (95.9 - 0.0002 * (2_002.0 + 2_097.9));
    near(&trade["gain"], gain);
    near(&view["account"]["cash"], 5_000.0 + gain);
    // Pressed twice: paid out once.
    let (status, view) = dydx.post("/positions/first-trade/close", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    near(&view["account"]["cash"], 5_000.0 + gain);
    assert_eq!(count(&dydx.open(order).await["positions"]), 0);
    let (status, _) = dydx.post("/positions/nobody-knows/close", json!({})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn refuses_what_is_not_safe() {
    let dydx = started().await;
    let long = |stop: f64, leverage: f64| wish("a-new-trade", "long", stop, leverage);
    let cases = [
        (long(2_100.0, 5.0), "has to be below the price"),
        (
            wish("a-new-trade", "short", 1_900.0, 5.0),
            "has to be above the price",
        ),
        (long(1_999.0, 5.0), "hit by chance"),
        // At 10 times, dYdX closes it after about 7%.
        (long(1_840.0, 10.0), "before your stop"),
        (long(1_900.0, 11.0), "from 1 to 10"),
        (long(1_900.0, 0.5), "from 1 to 10"),
        (long(0.0, 5.0), "needs a stop"),
        (long(-5.0, 5.0), "needs a stop"),
        (with(long(1_900.0, 5.0), "risk", json!(0.06)), "at most 5%"),
        (
            with(long(1_900.0, 5.0), "risk", json!(0.0)),
            "more than nothing",
        ),
        (
            with(long(1_900.0, 5.0), "risk", json!(0.0002)),
            "The least is $10",
        ),
        (
            with(long(1_900.0, 5.0), "id", json!("../x")),
            "no proper id",
        ),
    ];
    for (order, reason) in cases {
        let (status, answer) = dydx.post("/positions", order.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{order} {answer}");
        let text = answer["error"].as_str().unwrap();
        assert!(text.contains(reason), "{text}");
    }
    // 5% at a stop that is 0.6% away is 8 times the account.
    let large = with(long(1_990.0, 2.0), "risk", json!(0.05));
    let (status, answer) = dydx.post("/positions", large).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        answer["error"].as_str().unwrap().contains("in cash"),
        "{answer}"
    );
    let mut without = long(1_900.0, 5.0);
    without.as_object_mut().unwrap().remove("stop");
    let (status, _) = dydx.post("/positions", without).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let coin = with(long(1_900.0, 5.0), "symbol", json!("DOGE"));
    assert_eq!(dydx.post("/positions", coin).await.0, StatusCode::NOT_FOUND);
    dydx.dydx.paused.store(true, Ordering::Relaxed);
    dydx.until(|view| view["markets"][1]["open"] == false).await;
    let (_, answer) = dydx.post("/positions", long(1_900.0, 5.0)).await;
    assert!(answer["error"]
        .as_str()
        .unwrap()
        .contains("does not trade ETH"));
    let view = dydx.view().await;
    near(&view["account"]["cash"], 5_000.0);
    assert_eq!(count(&view["positions"]) + count(&view["trades"]), 0);
}

#[tokio::test]
async fn a_stop_closes_by_itself_and_can_follow_the_price() {
    let dydx = started().await;
    let order = with(
        wish("follows-the-price", "short", 2_040.0, 5.0),
        "trailing",
        json!(true),
    );
    let view = dydx.open(order).await;
    near(&view["positions"][0]["entry_price"], 1_998.0);
    near(&view["positions"][0]["stop"], 2_040.0);
    // The first stop was $42 away. It now is four times that behind the best price.
    dydx.ether(1_700).await;
    let view = dydx
        .until(|view| view["positions"][0]["stop"] != 2_040.0)
        .await;
    near(&view["positions"][0]["stop"], 1_700.0 + 4.0 * 42.0);
    // It never goes back.
    let view = dydx.ether(1_850).await;
    near(&view["positions"][0]["stop"], 1_868.0);
    dydx.ether(1_900).await;
    let view = dydx.until(|view| count(&view["positions"]) == 0).await;
    let trade = &view["trades"][0];
    assert_eq!(trade["closed_by"], "stop");
    // The price jumped over the stop, so it is worse than the stop.
    near(&trade["exit_price"], 1_901.9);
    assert!(trade["gain"].as_f64().unwrap() > trade["risk"].as_f64().unwrap());
}

#[tokio::test]
async fn a_target_closes_half_once_and_a_new_one_the_rest() {
    let mut dydx = started().await;
    let target = |from: f64, then: &str| json!({ "from": from, "to": from - 50.0, "then": then });
    let order = wish("with-a-target", "short", 2_040.0, 5.0);
    let wrong = with(order.clone(), "target", target(2_010.0, "half"));
    for path in ["/preview", "/positions"] {
        let (status, answer) = dydx.post(path, wrong.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let text = answer["error"].as_str().unwrap();
        assert!(text.contains("has to be below the price"), "{text}");
    }
    let view = dydx
        .open(with(order, "target", target(1_900.0, "half")))
        .await;
    let before = view["positions"][0].clone();
    assert_eq!(before["target"]["to"], 1_850.0);

    dydx.ether(1_895).await;
    let view = dydx.until(|view| count(&view["trades"]) == 1).await;
    let (rest, sold) = (&view["positions"][0], &view["trades"][0]);
    assert_eq!(sold["closed_by"], "target");
    assert_eq!(rest["id"], "with-a-target");
    let number = |value: &Value| value.as_f64().unwrap();
    for part in ["coins", "payment", "risk"] {
        assert!(
            (number(&rest[part]) / number(&before[part]) - 0.5).abs() < 0.01,
            "{part}"
        );
    }
    let (cash, back) = (
        &view["account"]["cash"],
        number(&sold["payment"]) + number(&sold["gain"]),
    );
    near(cash, 5_000.0 - number(&before["payment"]) + back);
    assert!(rest["target"]["reached_at"].is_i64());

    // The price stays there, also over a restart, and nothing more is closed. The server before never
    // ends in this test, so it keeps a file of its own.
    let folder = tempfile::TempDir::new().unwrap();
    let file = |folder: &tempfile::TempDir| folder.path().join("dydx.db");
    std::fs::copy(file(&dydx.folder), file(&folder)).unwrap();
    dydx.state = new_state(&folder, &dydx.address);
    dydx.folder = folder;
    let view = dydx.until(|view| view["account"].is_object()).await;
    assert_eq!((count(&view["positions"]), count(&view["trades"])), (1, 1));
    assert_eq!(view["trades"][0]["closed_by"], "target");
    near(&view["positions"][0]["coins"], number(&rest["coins"]));

    let path = "/positions/with-a-target/target";
    let (status, _) = dydx.post(path, target(1_800.0, "all")).await;
    assert_eq!(status, StatusCode::OK);
    dydx.ether(1_790).await;
    let view = dydx.until(|view| count(&view["positions"]) == 0).await;
    assert_eq!(view["trades"][0]["closed_by"], "target");
    let gains = view["trades"].as_array().unwrap().iter();
    let gains: f64 = gains.map(|trade| number(&trade["gain"])).sum();
    near(&view["account"]["cash"], 5_000.0 + gains);
    assert_eq!(dydx.post(path, json!(null)).await.0, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_jump_over_everything_takes_what_was_put_in_and_no_more() {
    let dydx = started().await;
    let view = dydx
        .open(wish("jumps-too-far", "long", 1_900.0, 10.0))
        .await;
    let payment = view["positions"][0]["payment"].as_f64().unwrap();
    let distance = dydx.figure("quant_dydx_forced_close_distance_ratio").await;
    assert!((0.06..0.08).contains(&distance.unwrap()), "{distance:?}");
    assert_eq!(
        dydx.figure("quant_dydx_last_forced_close_timestamp_seconds")
            .await,
        Some(0.0)
    );
    dydx.ether(1_000).await;
    let view = dydx.until(|view| count(&view["positions"]) == 0).await;
    assert_eq!(view["trades"][0]["closed_by"], "dydx");
    near(&view["trades"][0]["gain"], -payment);
    near(&view["account"]["value"], 5_000.0 - payment);
    let forced = dydx
        .figure("quant_dydx_last_forced_close_timestamp_seconds")
        .await;
    assert!(forced.unwrap() > 1.7e9);
}

#[tokio::test]
async fn a_thin_book_opens_nothing_and_holds_up_a_stop_until_it_fills() {
    let dydx = started().await;
    let order = wish("needs-a-book", "long", 1_990.0, 10.0);
    let risky = with(order.clone(), "risk", json!(0.05));
    dydx.open(risky.clone()).await;
    // Ten coins wait on each side now, and it has more than that.
    dydx.dydx.waiting.store(1, Ordering::Relaxed);
    dydx.ether(1_985).await;
    let view = dydx
        .until(|view| view["positions"][0]["stuck"] == true)
        .await;
    assert!(
        view["positions"][0]["coins"].as_f64().unwrap() > 10.0,
        "{view}"
    );
    assert_eq!(dydx.figure("quant_dydx_stops_stuck").await, Some(1.0));
    let (status, answer) = dydx.post("/positions/needs-a-book/close", json!({})).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(answer["error"].as_str().unwrap().contains("too few orders"));
    let other = with(
        with(risky, "symbol", json!("SOL")),
        "id",
        json!("another-one"),
    );
    let (status, answer) = dydx
        .post("/preview", with(other, "stop", json!(99.0)))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        answer["error"].as_str().unwrap().contains("too few orders"),
        "{answer}"
    );
    dydx.dydx.waiting.store(100, Ordering::Relaxed);
    let view = dydx.until(|view| count(&view["positions"]) == 0).await;
    assert_eq!(view["trades"][0]["closed_by"], "stop");
}

#[tokio::test]
async fn counts_the_funding_of_the_hours_when_it_was_not_running() {
    // The payment of an hour is asked for 20 seconds after it.
    let into = now() % HOUR;
    if !(25_000..HOUR - 30_000).contains(&into) {
        tokio::time::sleep(Duration::from_millis(60_000)).await;
    }
    let dydx = started().await;
    let view = dydx
        .open(wish("pays-every-hour", "short", 2_100.0, 5.0))
        .await;
    let coins = view["positions"][0]["coins"].as_f64().unwrap();
    let path = dydx.folder.path().join("dydx.db");
    let file = rusqlite::Connection::open(&path).unwrap();
    // As if it had been open for three full hours.
    let hour = now() / HOUR * HOUR;
    file.execute(
        "UPDATE positions SET funded_until = ?1",
        [hour - 3 * HOUR + 60_000],
    )
    .unwrap();
    drop(file);
    for _ in 0..2 {
        let state = new_state(&dydx.folder, &dydx.address);
        let again = Fixture {
            folder: tempfile::TempDir::new().unwrap(),
            dydx: dydx.dydx.clone(),
            address: String::new(),
            state,
        };
        // A short gets it, once for each of the three hours.
        let view = again
            .until(|view| {
                view["positions"][0]["funding"]
                    .as_f64()
                    .is_some_and(|paid| paid < 0.0)
            })
            .await;
        near(
            &view["positions"][0]["funding"],
            -coins * 2_000.0 * 0.0001 * 3.0,
        );
        assert_eq!(view["positions"][0]["stop"], 2_100.0);
    }
}

#[tokio::test]
async fn trades_nothing_with_old_or_impossible_answers() {
    let dydx = started().await;
    let order = wish("not-with-these", "long", 1_900.0, 5.0);
    dydx.dydx.crossed.store(true, Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(2_100)).await;
    let (status, answer) = dydx.post("/positions", order.clone()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(answer["error"]
        .as_str()
        .unwrap()
        .contains("nothing was traded"));
    dydx.dydx.crossed.store(false, Ordering::Relaxed);
    assert_eq!(dydx.post("/preview", order.clone()).await.0, StatusCode::OK);
    dydx.dydx.behind.store(45_000, Ordering::Relaxed);
    for _ in 0..400 {
        let (status, _) = dydx.post("/preview", order.clone()).await;
        if status == StatusCode::SERVICE_UNAVAILABLE {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("it trades at old prices");
}

#[tokio::test]
async fn a_server_that_dydx_refuses_stops_asking() {
    let dydx = started().await;
    dydx.open(wish("before-the-end", "long", 1_900.0, 5.0))
        .await;
    dydx.dydx.forbidden.store(true, Ordering::Relaxed);
    let view = dydx.until(|view| view["blocked"] == true).await;
    assert_eq!(view["problem"], "dYdX does not answer from here");
    assert_eq!(dydx.figure("quant_dydx_blocked").await, Some(1.0));
    let questions = dydx.dydx.questions.load(Ordering::Relaxed);
    // Nothing a person does asks again either.
    let (status, answer) = dydx.post("/preview", wish("x", "long", 1_900.0, 5.0)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        answer["error"].as_str().unwrap().contains("from here"),
        "{answer}"
    );
    let (status, _) = dydx
        .post("/positions/before-the-end/close", json!({}))
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let (status, _) = dydx.post("/cash", json!({})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    tokio::time::sleep(Duration::from_millis(6_000)).await;
    assert_eq!(dydx.dydx.questions.load(Ordering::Relaxed), questions);
    let view = dydx.view().await;
    assert_eq!(
        (view["blocked"].as_bool(), count(&view["positions"])),
        (Some(true), 1)
    );
}

#[tokio::test]
async fn many_readers_share_one_answer() {
    let dydx = started().await;
    dydx.until(|view| view["markets"][2]["hour"].is_object())
        .await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let before = dydx.dydx.questions.load(Ordering::Relaxed);
    let begun = now();
    for _ in 0..30 {
        dydx.view().await;
        dydx.send("GET", "/hours/ETH", json!(null)).await;
        assert_eq!(
            dydx.post("/preview", wish("x", "long", 1_900.0, 5.0))
                .await
                .0,
            StatusCode::OK
        );
    }
    let rounds = (now() - begun) as u64 / 2_000 + 1;
    let asked = dydx.dydx.questions.load(Ordering::Relaxed) - before;
    // A market and its book, and one round of the background with 7 to 13 questions.
    assert!(asked <= rounds * 2 + 13, "{asked}");
}

#[tokio::test]
async fn everything_to_cash_closes_all_of_them() {
    let dydx = begin(|dydx| dydx.chain_down.store(true, Ordering::Relaxed)).await;
    let view = dydx.until(|view| view["account"].is_object()).await;
    // The usual fee stands in when the chain does not tell it.
    assert_eq!(
        (&view["fees_known"], &view["markets"][1]["fee"]),
        (&json!(false), &json!(0.0005))
    );
    dydx.open(wish("the-first-one", "long", 1_900.0, 5.0)).await;
    let bitcoin = with(
        wish("the-second-one", "short", 52_000.0, 5.0),
        "symbol",
        json!("BTC"),
    );
    assert_eq!(count(&dydx.open(bitcoin).await["positions"]), 2);
    let (status, view) = dydx.post("/cash", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!((count(&view["positions"]), count(&view["trades"])), (0, 2));
    assert_eq!(view["account"]["cash"], view["account"]["value"]);
}
