//! The paper account for crypto against a pretend GMX.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::Body,
    extract::State,
    http::{Request, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use http_body_util::BodyExt;
use quant_api::{
    build_router,
    crypto::{self, Settings},
    gmx::Gmx,
    live, AppState,
};
use serde_json::{json, Value};
use tower::ServiceExt;

const BTC: &str = "0x47904963fc8b2340414262125aF798B9655E58Cd";
const WBTC: &str = "0x2f2a2543B76A4166549F7aaB2e75Bef0aefC5B0f";
const ETH: &str = "0x82aF49447D8a07e3bd95BD0d56f35241523fBab1";
const USDC_E: &str = "0xFF970A61A04b1cA14834A43f5dE4533eBDDB5CC8";
const USDC: &str = "0xaf88d065e77c8cC2239327C5EDb3A432268e5831";

/// Dollars for a BTC, and whether the chain answers.
struct Pretend {
    btc: AtomicU64,
    chain_down: AtomicBool,
    /// Whether the wallet has a position in a market that the paper account does not know.
    wallet_position: AtomicBool,
}

const OWNER: &str = "1111111111111111111111111111111111111111";
const SOL_MARKET: &str = "2222222222222222222222222222222222222222";
const SOL: &str = "3333333333333333333333333333333333333333";

fn word(value: i128) -> String {
    let filler = if value < 0 { "f" } else { "0" };
    format!("{}{:032x}", filler.repeat(32), value)
}

async fn tickers(State(gmx): State<Arc<Pretend>>) -> Json<Value> {
    let btc = gmx.btc.load(Ordering::Relaxed);
    let now = chrono::Utc::now().timestamp();
    let ticker = |token: &str, price: u64, zeros: usize| {
        let price = format!("{price}{}", "0".repeat(zeros));
        json!({ "tokenAddress": token, "tokenSymbol": "X", "minPrice": price, "maxPrice": price,
                "updatedAt": now * 1000, "timestamp": now })
    };
    Json(json!([
        ticker(BTC, btc, 22),
        ticker(WBTC, btc, 22),
        ticker(ETH, 2_000, 12),
        ticker(USDC, 1, 24),
        ticker(USDC_E, 1, 24),
        ticker(&format!("0x{SOL}"), 100, 21),
    ]))
}

async fn infos() -> Json<Value> {
    let rate = |percent: i64| format!("{percent}{}", "0".repeat(28));
    let market = |token: &str| {
        json!({ "marketToken": token, "netRateLong": rate(10), "netRateShort": rate(-5),
                "availableLiquidityLong": format!("40000{}", "0".repeat(30)),
                "availableLiquidityShort": format!("40000{}", "0".repeat(30)) })
    };
    Json(json!({ "markets": [
        // A market without leverage has no such rates.
        { "marketToken": "0x0000000000000000000000000000000000000001" },
        market("0x47c031236e19d024b42f8AE6780E44A573170703"),
        market("0x70d95587d40A2caf56bd97485aB3Eec10Bee6336"),
    ]}))
}

async fn candles() -> Json<Value> {
    // GMX sends the newest day first.
    Json(json!({ "period": "1d", "candles": [
        [1_798_329_600, 40_000.0, 51_000.0, 39_000.0, 50_000.0],
        [1_798_243_200, 38_000.0, 41_000.0, 37_000.0, 40_000.0],
    ]}))
}

async fn markets() -> Json<Value> {
    let (market, index) = (format!("0x{SOL_MARKET}"), format!("0x{SOL}"));
    Json(json!({ "markets": [{ "marketToken": market, "indexToken": index, "name": "SOL" }] }))
}

async fn tokens() -> Json<Value> {
    Json(json!({ "tokens": [
        { "symbol": "SOL", "address": format!("0x{SOL}"), "decimals": 9, "synthetic": true },
        { "symbol": "USDC", "address": USDC, "decimals": 6 },
    ]}))
}

async fn chain(State(gmx): State<Arc<Pretend>>, Json(call): Json<Value>) -> Json<Value> {
    if gmx.chain_down.load(Ordering::Relaxed) {
        return Json(json!({ "error": { "code": -32000, "message": "node is down" } }));
    }
    if call["method"] == "eth_getBalance" {
        assert_eq!(call["params"][0], format!("0x{OWNER}"));
        return Json(json!({ "jsonrpc": "2.0", "id": 1, "result": "0x6f05b59d3b20000" }));
    }
    let data = call["params"][0]["data"].as_str().unwrap();
    assert_eq!(call["method"], "eth_call");
    let words = match &data[2..10] {
        // Every setting is 0.1%.
        "bd02d0f5" => word(10i128.pow(27)),
        "689031a2" => {
            let at = |index: usize| {
                let start = 10 + 64 * index;
                i128::from_str_radix(&data[start + 32..start + 64], 16).unwrap_or_else(|_| {
                    u128::from_str_radix(&data[start + 32..start + 64], 16).unwrap() as i128
                })
            };
            let (price, change) = (at(2), at(10));
            // An effect of 0.1% against the trader, on the way in and on the way out.
            let impact = -change.abs() / 1000;
            [impact, price, 0, impact, 2 * impact, 0].map(word).concat()
        }
        "70a08231" => {
            assert_eq!(&data[34..], OWNER);
            let token = call["params"][0]["to"].as_str().unwrap();
            word(match token {
                USDC_E => 9_000_000,
                USDC => 4_000,
                _ => 0,
            })
        }
        "77cfb162" if gmx.wallet_position.load(Ordering::Relaxed) => {
            // A short of $300 in 2 coins with $100 behind it. The price has fallen from 150 to 100.
            let address = |hex: &str| format!("{hex:0>64}");
            let numbers = [
                300 * 10i128.pow(30),
                2 * 10i128.pow(9),
                100_000_000,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                0,
            ];
            let addresses = [OWNER, SOL_MARKET, &USDC[2..]].map(address).concat();
            [word(32), word(1), addresses, numbers.map(word).concat()].concat()
        }
        "77cfb162" => [word(32), word(0)].concat(),
        other => panic!("an unknown call: {other}"),
    };
    Json(json!({ "jsonrpc": "2.0", "id": 1, "result": format!("0x{words}") }))
}

struct Fixture {
    folder: tempfile::TempDir,
    gmx: Arc<Pretend>,
    address: String,
    state: Arc<AppState>,
}

fn new_state(folder: &tempfile::TempDir, address: &str) -> Arc<AppState> {
    new_state_with(folder, address, None)
}

fn new_state_with(
    folder: &tempfile::TempDir,
    address: &str,
    wallet: Option<&str>,
) -> Arc<AppState> {
    let state = AppState::new_with_key(":memory:", None, "", "", Some("secret".into()));
    let gmx = Gmx::new(Some(address.into()), Some(format!("{address}/chain"))).unwrap();
    let settings = Settings {
        start: 25_000.0,
        max_leverage: 3.0,
        wallet: wallet.map(|address| address.parse().unwrap()),
    };
    crypto::start(
        state.clone(),
        gmx,
        &folder.path().join("crypto.db"),
        settings,
    )
    .unwrap();
    state
}

async fn started() -> Fixture {
    let gmx = Arc::new(Pretend {
        btc: AtomicU64::new(50_000),
        chain_down: AtomicBool::new(false),
        wallet_position: AtomicBool::new(false),
    });
    let app = Router::new()
        .route("/prices/tickers", get(tickers))
        .route("/prices/candles", get(candles))
        .route("/markets/info", get(infos))
        .route("/markets", get(markets))
        .route("/tokens", get(tokens))
        .route("/chain", post(chain))
        .with_state(gmx.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let folder = tempfile::TempDir::new().unwrap();
    let state = new_state(&folder, &address);
    let fixture = Fixture {
        folder,
        gmx,
        address,
        state,
    };
    fixture.until(|view| view["account"].is_object()).await;
    fixture
}

impl Fixture {
    async fn send(&self, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
        let request = Request::builder()
            .method(method)
            .uri(format!("/api/v1/crypto{path}"))
            .header("x-api-key", "secret")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let answer = build_router(self.state.clone())
            .oneshot(request)
            .await
            .unwrap();
        let status = answer.status();
        let bytes = answer.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    async fn view(&self) -> Value {
        self.send("GET", "", json!(null)).await.1
    }

    async fn until(&self, ready: impl Fn(&Value) -> bool) -> Value {
        for _ in 0..400 {
            let view = self.view().await;
            if ready(&view) {
                return view;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("it did not happen: {}", self.view().await);
    }
}

/// The value of a monitoring figure, if there is one.
async fn figure(state: &Arc<AppState>, name: &str) -> Option<f64> {
    let answer = live::metrics(State(state.clone())).await.into_response();
    let bytes = answer.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    for hidden in ["BTC", "ETH", "25000", "secret"] {
        assert!(!text.contains(hidden), "{hidden} in\n{text}");
    }
    text.lines()
        .find_map(|line| line.strip_prefix(name)?.trim().parse().ok())
}

fn wish(id: &str, side: &str, payment: f64, leverage: f64) -> Value {
    json!({ "id": id, "symbol": "BTC", "side": side, "payment": payment, "leverage": leverage })
}

fn near(value: &Value, expected: f64) {
    let value = value
        .as_f64()
        .unwrap_or_else(|| panic!("no number: {value}"));
    assert!((value - expected).abs() < 0.02, "{value} is not {expected}");
}

#[tokio::test]
async fn shows_coins_and_a_new_account() {
    let gmx = started().await;
    let view = gmx.view().await;
    assert_eq!(view["active"], true);
    assert_eq!(view["max_leverage"], 3.0);
    let btc = &view["coins"][0];
    assert_eq!(btc["symbol"], "BTC");
    near(&btc["price"], 50_000.0);
    near(&btc["day_change"], 0.25);
    near(&btc["cost_long"], 0.10);
    near(&btc["cost_short"], -0.05);
    near(&view["coins"][1]["price"], 2_000.0);
    near(&view["account"]["value"], 25_000.0);

    let (_, days) = gmx.send("GET", "/history/BTC", json!(null)).await;
    assert_eq!(days.as_array().unwrap().len(), 2);
    near(&days[0]["open"], 38_000.0);
    let (status, _) = gmx.send("GET", "/history/DOGE", json!(null)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn opens_and_closes_a_position() {
    let gmx = started().await;
    let order = wish("first-trade", "long", 10_000.0, 3.0);

    let (status, preview) = gmx.send("POST", "/preview", order.clone()).await;
    assert_eq!(status, StatusCode::OK);
    near(&preview["size"], 30_000.0);
    near(&preview["fee"], 30.0);
    near(&preview["impact"], -30.0);
    near(&preview["cost_per_day"], 30_000.0 * 0.10 / 365.0);
    assert!(gmx.view().await["positions"].as_array().unwrap().is_empty());

    // Sent twice, as after a lost answer: one position.
    for _ in 0..2 {
        let (status, view) = gmx.send("POST", "/positions", order.clone()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(view["positions"].as_array().unwrap().len(), 1);
        near(&view["account"]["cash"], 15_000.0);
        assert_eq!(
            view["positions"][0]["liquidation_price"],
            preview["liquidation_price"]
        );
    }

    gmx.gmx.btc.store(55_000, Ordering::Relaxed);
    let (status, view) = gmx
        .send("POST", "/positions/first-trade/close", json!(null))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert!(view["positions"].as_array().unwrap().is_empty());
    // 10% of $30,000, without two fees of $30 and $60 for the effect on the market.
    near(&view["trades"][0]["gain"], 3_000.0 - 60.0 - 60.0);
    near(&view["account"]["cash"], 27_880.0);
    near(&view["account"]["highest"], 27_880.0);

    // Pressed twice: paid out once.
    let (status, again) = gmx
        .send("POST", "/positions/first-trade/close", json!(null))
        .await;
    assert_eq!(status, StatusCode::OK);
    near(&again["account"]["cash"], 27_880.0);
    let (_, again) = gmx.send("POST", "/positions", order).await;
    assert!(again["positions"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn refuses_what_the_account_does_not_allow() {
    let gmx = started().await;
    let (status, _) = gmx
        .send("POST", "/positions", wish("open-one", "long", 5_000.0, 2.0))
        .await;
    assert_eq!(status, StatusCode::OK);
    for (order, reason) in [
        (
            wish("too-much", "short", 20_001.0, 1.0),
            "only $20000.00 in cash",
        ),
        (
            wish("too-high", "short", 1_000.0, 3.1),
            "Leverage goes from 1 to 3",
        ),
        (
            wish("below-one", "short", 1_000.0, 0.5),
            "Leverage goes from 1 to 3",
        ),
        (wish("negative", "short", -1_000.0, 2.0), "at least $10"),
        (
            wish("the-same", "long", 1_000.0, 2.0),
            "already have a position",
        ),
        (wish("too-large", "short", 15_000.0, 3.0), "no room"),
        (wish("x", "short", 1_000.0, 2.0), "no proper id"),
    ] {
        let (status, answer) = gmx.send("POST", "/positions", order).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reason}");
        let text = answer["error"].as_str().unwrap();
        assert!(text.contains(reason), "{text} does not say: {reason}");
    }
    let mut order = wish("other-coin", "long", 1_000.0, 2.0);
    order["symbol"] = json!("DOGE");
    let (status, _) = gmx.send("POST", "/positions", order).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = gmx
        .send("POST", "/positions/nothing-here/close", json!(null))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    near(&gmx.view().await["account"]["cash"], 20_000.0);
}

#[tokio::test]
async fn two_orders_at_once_cannot_spend_the_same_money() {
    let gmx = started().await;
    let (long, short) = tokio::join!(
        gmx.send(
            "POST",
            "/positions",
            wish("order-one", "long", 15_000.0, 1.0)
        ),
        gmx.send(
            "POST",
            "/positions",
            wish("order-two", "short", 15_000.0, 1.0)
        ),
    );
    let mut answers = [long.0, short.0];
    answers.sort();
    assert_eq!(answers, [StatusCode::OK, StatusCode::UNPROCESSABLE_ENTITY]);
    near(&gmx.view().await["account"]["cash"], 10_000.0);
}

#[tokio::test]
async fn trades_nothing_while_the_chain_is_silent() {
    let gmx = started().await;
    let (_, _) = gmx
        .send(
            "POST",
            "/positions",
            wish("kept-open", "long", 5_000.0, 2.0),
        )
        .await;
    gmx.gmx.chain_down.store(true, Ordering::Relaxed);
    for (path, body) in [
        ("/positions", wish("new-order", "short", 5_000.0, 2.0)),
        ("/positions/kept-open/close", json!(null)),
    ] {
        let (status, answer) = gmx.send("POST", path, body).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(answer["error"]
            .as_str()
            .unwrap()
            .contains("nothing was traded"));
    }
    let view = gmx.view().await;
    assert_eq!(view["positions"].as_array().unwrap().len(), 1);
    near(&view["account"]["cash"], 20_000.0);
}

#[tokio::test]
async fn closes_a_position_that_runs_out_of_collateral_also_after_a_restart() {
    let mut gmx = started().await;
    let (_, view) = gmx
        .send(
            "POST",
            "/positions",
            wish("risky-one", "long", 10_000.0, 3.0),
        )
        .await;
    let limit = view["positions"][0]["liquidation_price"].as_f64().unwrap();
    assert!((33_000.0..34_000.0).contains(&limit), "{limit}");
    let distance = figure(&gmx.state, "quant_crypto_forced_close_distance_ratio").await;
    assert!((distance.unwrap() - (1.0 - limit / 50_000.0)).abs() < 1e-6);
    let last = "quant_crypto_last_forced_close_timestamp_seconds";
    assert_eq!(figure(&gmx.state, last).await, Some(0.0));

    // The price falls while this server is off.
    gmx.gmx.btc.store(limit as u64 - 1, Ordering::Relaxed);
    gmx.state = new_state(&gmx.folder, &gmx.address);
    let view = gmx.until(|view| view["trades"][0].is_object()).await;
    assert_eq!(view["trades"][0]["liquidated"], true);
    assert!(view["positions"].as_array().unwrap().is_empty());
    let (cash, gain) = (
        &view["account"]["cash"],
        view["trades"][0]["gain"].as_f64().unwrap(),
    );
    near(cash, 25_000.0 + gain);
    let now = chrono::Utc::now().timestamp() as f64;
    assert!(figure(&gmx.state, last).await.unwrap() > now - 60.0);
    assert!(
        figure(&gmx.state, "quant_crypto_last_success_timestamp_seconds").await > Some(now - 60.0)
    );
    assert_eq!(
        figure(&gmx.state, "quant_crypto_positions").await,
        Some(0.0)
    );
    assert!(
        (figure(&gmx.state, "quant_crypto_drawdown_ratio")
            .await
            .unwrap()
            + gain / 25_000.0)
            .abs()
            < 1e-3
    );
    let nearest = "quant_crypto_forced_close_distance_ratio";
    assert_eq!(figure(&gmx.state, nearest).await, None);
    assert!((-10_000.0..-9_900.0).contains(&gain), "{gain}");
}

#[tokio::test]
async fn shows_a_wallet_without_touching_the_paper_account() {
    let mut gmx = started().await;
    assert_eq!(gmx.view().await["wallet"], json!(null));

    let owner = format!("0x{OWNER}");
    gmx.state = new_state_with(&gmx.folder, &gmx.address, Some(&owner));
    let read = |view: &Value| view["wallet"]["updated_at"].is_i64() && view["account"].is_object();
    let view = gmx.until(read).await;
    let wallet = &view["wallet"];
    assert_eq!(wallet["address"], owner);
    // Half a coin at $2,000, and $9.
    near(&wallet["value"], 1_009.0);
    assert_eq!(wallet["holdings"].as_array().unwrap().len(), 2);
    assert_eq!(wallet["holdings"][0]["symbol"], "ETH");
    near(&wallet["holdings"][0]["amount"], 0.5);
    assert_eq!(wallet["holdings"][1]["symbol"], "USDC.e");
    assert!(wallet["positions"].as_array().unwrap().is_empty());
    near(&view["account"]["value"], 25_000.0);

    gmx.gmx.wallet_position.store(true, Ordering::Relaxed);
    gmx.state = new_state_with(&gmx.folder, &gmx.address, Some(&owner));
    let view = gmx.until(read).await;
    let position = &view["wallet"]["positions"][0];
    assert_eq!(
        (&position["symbol"], &position["side"]),
        (&json!("SOL"), &json!("short"))
    );
    near(&position["entry_price"], 150.0);
    near(&position["price"], 100.0);
    near(&position["gain"], 100.0);
    near(&position["value"], 200.0);
    near(&view["wallet"]["value"], 1_209.0);
    assert!(view["positions"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn needs_the_key_and_a_json_body() {
    let gmx = started().await;
    let order = wish("no-key-one", "long", 1_000.0, 2.0).to_string();
    // A page elsewhere can send a form or plain text with someone's login, but not JSON.
    let form = "application/x-www-form-urlencoded";
    let (_, view) = gmx
        .send(
            "POST",
            "/positions",
            wish("stays-open", "short", 1_000.0, 2.0),
        )
        .await;
    assert_eq!(view["positions"].as_array().unwrap().len(), 1);
    for (path, key, kind, expected) in [
        ("", "wrong", "application/json", StatusCode::UNAUTHORIZED),
        (
            "",
            "secret",
            "text/plain",
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
        ),
        (
            "/stays-open/close",
            "wrong",
            "application/json",
            StatusCode::UNAUTHORIZED,
        ),
        (
            "/stays-open/close",
            "secret",
            form,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
        ),
        (
            "/stays-open/close",
            "secret",
            "text/plain",
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
        ),
    ] {
        let request = Request::post(format!("/api/v1/crypto/positions{path}"))
            .header("x-api-key", key)
            .header("content-type", kind)
            .body(Body::from(order.clone()))
            .unwrap();
        let answer = build_router(gmx.state.clone())
            .oneshot(request)
            .await
            .unwrap();
        assert_eq!(answer.status(), expected);
    }
    let positions = &gmx.view().await["positions"];
    assert_eq!(positions.as_array().unwrap().len(), 1);
    assert_eq!(positions[0]["id"], "stays-open");
}

#[tokio::test]
async fn without_a_file_there_is_no_account() {
    let state = AppState::new_with_key(":memory:", None, "", "", Some("secret".into()));
    assert_eq!(figure(&state, "quant_crypto_positions").await, None);
    let request = Request::get("/api/v1/crypto")
        .header("x-api-key", "secret")
        .body(Body::empty())
        .unwrap();
    let answer = build_router(state).oneshot(request).await.unwrap();
    let bytes = answer.into_body().collect().await.unwrap().to_bytes();
    let view: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        (&view["active"], &view["account"]),
        (&json!(false), &json!(null))
    );
}
