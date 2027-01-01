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
    extract::{Path, Query, State},
    http::{Request, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use chrono::{Days, NaiveDate};
use http_body_util::BodyExt;
use quant_api::{
    balances, build_router,
    crypto::{self, Settings, StrategySettings},
    gmx::Gmx,
    live, networks,
    node::{Block, Node},
    trader::Trader,
    AppState,
};
use serde_json::{json, Value};
use tiny_keccak::{Hasher, Keccak};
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
    /// Millionths of a dollar in the wallet.
    dollars: AtomicU64,
    /// Whether the node of Ethereum answers.
    ethereum_down: AtomicBool,
    /// Whether the price history from before GMX can be read.
    history_down: AtomicBool,
    /// Whether BTC rises on Coinbase, and has just left its range. Otherwise no price moves there.
    breaks_out: AtomicBool,
    /// Whether BTC falls on Coinbase as steadily as it rises otherwise.
    falls: AtomicBool,
}

const OWNER: &str = "1111111111111111111111111111111111111111";
/// The wallet of another person, with letters that tell a mistake.
const FRIEND: &str = "5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed";
const SOL_MARKET: &str = "2222222222222222222222222222222222222222";
const SOL: &str = "3333333333333333333333333333333333333333";
/// The one that GMX really has.
const SOLANA: &str = "0x2bcC6D6CdBbDC0a4071e48bb3B969b06B3330c07";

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
        ticker(SOLANA, 100, 21),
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
        market("0x09400D9DB990D5ed3f35D7be61DfAEB900Af03C9"),
    ]}))
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct Coin {
    token_symbol: String,
}

/// BTC rises and ETH falls, by a little every day, with small swings.
fn close(symbol: &str, day: NaiveDate) -> f64 {
    let days = (day - "2016-05-18".parse::<NaiveDate>().unwrap()).num_days();
    let swing = if days % 2 == 0 { 1.0 } else { 1.012 };
    // Enough to be higher or lower than a week ago on every day, whatever the swing.
    let rate = if symbol == "BTC" { 1.003 } else { 0.997 };
    1_000.0 * f64::powf(rate, days as f64) * swing
}

fn seconds(day: NaiveDate) -> i64 {
    day.and_time(Default::default()).and_utc().timestamp()
}

fn today() -> NaiveDate {
    chrono::Utc::now().date_naive()
}

async fn candles(Query(coin): Query<Coin>) -> Json<Value> {
    let begin: NaiveDate = "2021-10-25".parse().unwrap();
    let mut days: Vec<Value> = (begin.iter_days().take_while(|day| *day < today()))
        .map(|day| {
            let close = close(&coin.token_symbol, day);
            json!([seconds(day), 38_000.0, close, close, close])
        })
        .collect();
    days.push(json!([
        seconds(today()),
        40_000.0,
        51_000.0,
        39_000.0,
        50_000.0
    ]));
    // GMX sends the newest day first.
    days.reverse();
    Json(json!({ "period": "1d", "candles": days }))
}

#[derive(serde::Deserialize)]
struct Span {
    start: String,
    end: String,
    granularity: i64,
}

const HOUR: i64 = 3_600;

/// The hours of a coin. BTC rises a little every hour, and by 2% in the last one, up to $50,000.
fn hours(breaks_out: bool, falls: bool, symbol: &str, span: &Span) -> Json<Value> {
    let time = |text: &str| {
        let time = chrono::DateTime::parse_from_rfc3339(text).unwrap();
        time.timestamp()
    };
    let (first, end) = (time(&span.start), time(&span.end));
    assert!(end - first < 300 * HOUR);
    // The one that is not over yet.
    let current = chrono::Utc::now().timestamp() / HOUR * HOUR;
    let first = (first + HOUR - 1) / HOUR * HOUR;
    let hours: Vec<Value> = (first..=end.min(current))
        .step_by(HOUR as usize)
        .map(|time| {
            let ago = (current - time) / HOUR;
            let (close, volume) = match ago {
                _ if falls && symbol == "BTC" => {
                    let swing = if ago % 2 == 0 { 0.998 } else { 1.0 };
                    (50_000.0 * (1.0 + 5e-5 * ago as f64) * swing, 100.0)
                }
                _ if !breaks_out || symbol != "BTC" => (1_000.0, 1.0),
                ..=1 => (50_000.0, 900.0),
                _ => {
                    let swing = if ago % 2 == 0 { 0.998 } else { 1.0 };
                    (49_000.0 * (1.0 - 5e-5 * ago as f64) * swing, 100.0)
                }
            };
            json!([time, close, close, close, close, volume])
        })
        .collect();
    Json(json!(hours))
}

/// The pretend Coinbase.
async fn earlier(
    State(gmx): State<Arc<Pretend>>,
    Path(product): Path<String>,
    Query(span): Query<Span>,
) -> Result<Json<Value>, StatusCode> {
    if gmx.history_down.load(Ordering::Relaxed) {
        return Err(StatusCode::TOO_MANY_REQUESTS);
    }
    if span.granularity == HOUR {
        let breaks_out = gmx.breaks_out.load(Ordering::Relaxed);
        let falls = gmx.falls.load(Ordering::Relaxed);
        let symbol = product.trim_end_matches("-USD");
        return Ok(hours(breaks_out, falls, symbol, &span));
    }
    let day = |text: &str| text[..10].parse::<NaiveDate>().unwrap();
    let (first, last) = (day(&span.start), day(&span.end));
    assert!(last - first < chrono::TimeDelta::days(300));
    let symbol = product.trim_end_matches("-USD");
    let mut days: Vec<Value> = (first.iter_days().take_while(|day| *day <= last))
        .map(|day| json!([seconds(day), 1.0, 1.0, 1.0, close(symbol, day), 9.0]))
        .collect();
    days.reverse();
    Ok(Json(json!(days)))
}

/// GMX's settings for the network fee. Together they are 5 million units of work for an order.
fn setting(key: &str) -> i128 {
    let known = |name: &str| {
        let mut text = [[0; 32]; 3];
        text[0][31] = 32;
        text[1][31] = name.len() as u8;
        let padded = [text[0].to_vec(), text[1].to_vec(), {
            let mut name = name.as_bytes().to_vec();
            name.resize(name.len().div_ceil(32) * 32, 0);
            name
        }];
        let mut hash = [0; 32];
        let mut keccak = Keccak::v256();
        keccak.update(&padded.concat());
        keccak.finalize(&mut hash);
        hash.iter().map(|b| format!("{b:02x}")).collect::<String>() == key
    };
    match key {
        key if known("ESTIMATED_GAS_FEE_BASE_AMOUNT_V2_1") => 1_000_000,
        key if known("ESTIMATED_GAS_FEE_PER_ORACLE_PRICE") => 500_000,
        key if known("ESTIMATED_GAS_FEE_MULTIPLIER_FACTOR") => 10i128.pow(30),
        key if known("INCREASE_ORDER_GAS_LIMIT") => 2_500_000,
        // Every other setting is 0.1%.
        _ => 10i128.pow(27),
    }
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

async fn day_changes() -> Json<Value> {
    Json(json!([{ "tokenSymbol": "ETH", "open": 1_600.0, "close": 2_000.0 }]))
}

/// Answers a question that holds many: how much a wallet has of each token. The token without an
/// address is ETH.
fn count_tokens(data: &str, amount: impl Fn(&str, &str) -> i128) -> String {
    let words: Vec<&str> = (0..(data.len() - 10) / 64)
        .map(|n| &data[10 + 64 * n..74 + 64 * n])
        .collect();
    let number = |at: usize| usize::from_str_radix(words[at], 16).unwrap();
    let count = number(1);
    let answers = (0..count).map(|n| {
        let place = 2 + number(2 + n) / 32;
        let bytes = words[place + 4..place + 6].concat();
        let (token, wallet) = (&words[place][24..], &bytes[32..72]);
        let token = match &bytes[..8] {
            "4d2301cc" => "",
            "70a08231" => token,
            other => panic!("a wallet is asked for {other}"),
        };
        [1, 64, 32, amount(token, wallet)].map(word).concat()
    });
    let places = (0..count).map(|n| word(32 * (count + 4 * n) as i128));
    let list = [word(32), word(count as i128)].into_iter().chain(places);
    list.chain(answers).collect()
}

fn is(token: &str, address: &str) -> bool {
    token.eq_ignore_ascii_case(address.trim_start_matches("0x"))
}

/// The pretend Ethereum. Everybody has 1 ETH and 0.01 cbBTC there.
async fn ethereum(State(gmx): State<Arc<Pretend>>, Json(call): Json<Value>) -> impl IntoResponse {
    if gmx.ethereum_down.load(Ordering::Relaxed) {
        return StatusCode::TOO_MANY_REQUESTS.into_response();
    }
    assert_eq!(
        (&call["method"], &call["params"][1]),
        (&json!("eth_call"), &json!("latest"))
    );
    let data = call["params"][0]["data"].as_str().unwrap();
    let words = count_tokens(data, |token, _| match token {
        "" => 10i128.pow(18),
        token if is(token, "cbB7C0000aB88B473b1f5aFd9ef808440eed33Bf") => 1_000_000,
        _ => 0,
    });
    Json(json!({ "jsonrpc": "2.0", "id": 1, "result": format!("0x{words}") })).into_response()
}

async fn chain(State(gmx): State<Arc<Pretend>>, Json(call): Json<Value>) -> Json<Value> {
    if gmx.chain_down.load(Ordering::Relaxed) {
        return Json(json!({ "error": { "code": -32000, "message": "node is down" } }));
    }
    if call["method"] == "eth_gasPrice" {
        // 50 million for each of 5 million units are 0.00025 ether, or $0.50.
        return Json(json!({ "jsonrpc": "2.0", "id": 1, "result": "0x2faf080" }));
    }
    if call["method"] == "eth_blockNumber" {
        return Json(json!({ "jsonrpc": "2.0", "id": 1, "result": "0x9" }));
    }
    let data = call["params"][0]["data"].as_str().unwrap();
    assert_eq!(call["method"], "eth_call");
    // All that belongs to the wallet is asked about the same block.
    let of_wallet = ["82ad56cb", "77cfb162", "42a6f8d3"].contains(&&data[2..10]);
    assert_eq!(call["params"][1], if of_wallet { "0x9" } else { "latest" });
    let owns = data.contains(OWNER);
    let words = match &data[2..10] {
        "bd02d0f5" => word(setting(&data[10..])),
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
        "82ad56cb" => count_tokens(data, |token, wallet| match (token, wallet) {
            // Half a coin. The other wallet has only a quarter.
            ("", OWNER) => 5 * 10i128.pow(17),
            ("", _) => 25 * 10i128.pow(16),
            (token, OWNER) if is(token, USDC_E) => gmx.dollars.load(Ordering::Relaxed).into(),
            (token, OWNER) if is(token, USDC) => 4_000,
            _ => 0,
        }),
        // Only the owner has one.
        "77cfb162" if owns && gmx.wallet_position.load(Ordering::Relaxed) => {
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
        "42a6f8d3" if owns && gmx.wallet_position.load(Ordering::Relaxed) => {
            let order = |kind: i128, size: i128, dollars: i128, price: i128, frozen: i128| {
                let address = |hex: &str| format!("{hex:0>64}");
                let mut order = vec![word(7), word(32 * 2)];
                // The place of the addresses, 13 numbers, four signs, and then the addresses.
                let numbers = [kind, 0, size, dollars, price, 0, 0, 0, 0, 0, 0, 0, 0];
                order.push(word(32 * 18));
                order.extend(numbers.map(word));
                order.extend([0, 0, frozen, 1].map(word));
                let nobody = "0".repeat(40);
                let who = [
                    OWNER,
                    OWNER,
                    &nobody,
                    &nobody,
                    &nobody,
                    SOL_MARKET,
                    &USDC[2..],
                ];
                order.extend(who.map(address));
                order
            };
            let dollar = 10i128.pow(30);
            let price = |dollars: i128| dollars * 10i128.pow(21);
            let orders = [
                // Half of the short is closed at $110, and a stop that GMX could not carry out.
                order(6, 150 * dollar, 0, price(110), 0),
                order(6, 300 * dollar, 0, price(105), 1),
                // For all of it, GMX's own page and the wallet's program send the largest number.
                order(5, -1, 0, price(80), 0),
                // It opens a position later. GMX has its $25 already.
                order(3, 100 * dollar, 25_000_000, price(90), 0),
            ];
            let mut places = Vec::new();
            let mut at = orders.len();
            for order in &orders {
                places.push(word(32 * at as i128));
                at += order.len();
            }
            [
                vec![word(32), word(orders.len() as i128)],
                places,
                orders.concat(),
            ]
            .concat()
            .concat()
        }
        "42a6f8d3" => [word(32), word(0)].concat(),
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

/// With strategies that trade on their own.
fn play_money(address: &str) -> StrategySettings {
    StrategySettings {
        start: 5_000.0,
        loss_limit: 0.25,
        history: Some(address.into()),
    }
}

fn new_state_with_strategies(folder: &tempfile::TempDir, address: &str) -> Arc<AppState> {
    start(folder, address, None, Some(play_money(address)), None)
}

fn new_state_with(
    folder: &tempfile::TempDir,
    address: &str,
    wallet: Option<&str>,
) -> Arc<AppState> {
    start(folder, address, wallet, None, None)
}

fn start(
    folder: &tempfile::TempDir,
    address: &str,
    wallet: Option<&str>,
    strategies: Option<StrategySettings>,
    trader: Option<Trader>,
) -> Arc<AppState> {
    start_on(folder, address, wallet, strategies, trader, Vec::new())
}

fn start_on(
    folder: &tempfile::TempDir,
    address: &str,
    wallet: Option<&str>,
    strategies: Option<StrategySettings>,
    trader: Option<Trader>,
    networks: Vec<networks::On>,
) -> Arc<AppState> {
    let state = AppState::new_with_key(":memory:", None, "", "", Some("secret".into()));
    let gmx = Gmx::new(Some(address.into()), Some(format!("{address}/chain"))).unwrap();
    let settings = Settings {
        start: 25_000.0,
        max_leverage: 3.0,
        wallet: wallet.map(|address| address.parse().unwrap()),
        networks,
        strategies,
    };
    crypto::start(
        state.clone(),
        gmx,
        &folder.path().join("crypto.db"),
        settings,
        trader,
    )
    .unwrap();
    state
}

/// A pretend trader of the wallet that notes what it is told.
async fn pretend_trader() -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
    let told = Arc::new(std::sync::Mutex::new(Vec::new()));
    let hear = told.clone();
    let app = Router::new().fallback(move |request: Request<Body>| {
        let hear = hear.clone();
        async move {
            let token = request.headers().get("x-wallet-token");
            if token.is_none_or(|token| token != "a token") {
                return StatusCode::UNAUTHORIZED.into_response();
            }
            let path = request.uri().path().to_owned();
            let method = request.method().clone();
            let body = request.into_body().collect().await.unwrap().to_bytes();
            let body = String::from_utf8(body.to_vec()).unwrap();
            let mut told = hear.lock().unwrap();
            if path != "/status" {
                told.push(format!("{method} {path} {body}").trim_end().to_owned());
            }
            if path == "/position" && body.contains("9999") {
                let why = "A stop has to be below the price, which is 1500.00 now";
                return (StatusCode::UNPROCESSABLE_ENTITY, why).into_response();
            }
            if path == "/moment" && told.len() == 1 {
                let why = "The breakout is over";
                return (StatusCode::UNPROCESSABLE_ENTITY, why).into_response();
            }
            // It still sells right after it was told to.
            if path == "/resume" && told.len() == 2 {
                return StatusCode::CONFLICT.into_response();
            }
            Json(json!({ "live": true, "value": 56.0, "told": told.len() })).into_response()
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (address, told)
}

async fn started() -> Fixture {
    begin(new_state).await
}

async fn begin(new_state: fn(&tempfile::TempDir, &str) -> Arc<AppState>) -> Fixture {
    begin_with(new_state, false).await
}

async fn begin_with(
    new_state: fn(&tempfile::TempDir, &str) -> Arc<AppState>,
    breaks_out: bool,
) -> Fixture {
    let gmx = Arc::new(Pretend {
        btc: AtomicU64::new(50_000),
        chain_down: AtomicBool::new(false),
        wallet_position: AtomicBool::new(false),
        dollars: AtomicU64::new(9_000_000),
        ethereum_down: AtomicBool::new(false),
        history_down: AtomicBool::new(false),
        breaks_out: AtomicBool::new(breaks_out),
        falls: AtomicBool::new(false),
    });
    let app = Router::new()
        .route("/prices/tickers", get(tickers))
        .route("/prices/candles", get(candles))
        .route("/products/{product}/candles", get(earlier))
        .route("/markets/info", get(infos))
        .route("/markets", get(markets))
        .route("/tokens", get(tokens))
        .route("/chain", post(chain))
        .route("/ethereum", post(ethereum))
        .route("/prices/24h", get(day_changes))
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
    let friend = &FRIEND.to_lowercase()[..8];
    // What GMX asks of everybody says nothing about anybody.
    let of_the_market = |line: &&str| {
        line.starts_with("quant_crypto_holding_cost_yearly_ratio{")
            || line.starts_with("quant_crypto_room_dollars{")
    };
    for hidden in ["BTC", "ETH", "25000", "secret", &OWNER[..8], friend] {
        let mut others = text.lines().filter(|line| !of_the_market(line));
        assert!(
            !others.any(|line| line.contains(hidden)),
            "{hidden} in\n{text}"
        );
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
    assert!(days.as_array().unwrap().len() > 1_800);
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
    assert_eq!(view["trades"][0]["closed_by"], "gmx");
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

fn with(mut wish: Value, name: &str, value: Value) -> Value {
    wish[name] = value;
    wish
}

#[tokio::test]
async fn a_stop_closes_by_itself_and_can_follow_the_price() {
    let gmx = started().await;
    let order = with(
        wish("with-a-stop", "long", 10_000.0, 3.0),
        "stop",
        json!(49_000.0),
    );
    let (_, preview) = gmx.send("POST", "/preview", order.clone()).await;
    // 2% of $30,000, two fees of $30, and $30 for the effect on the market on the way in.
    near(&preview["loss_at_stop"], 600.0 + 60.0 + 29.4);
    let (status, view) = gmx.send("POST", "/positions", order).await;
    assert_eq!(status, StatusCode::OK, "{view}");
    let position = &view["positions"][0];
    assert_eq!(
        (&position["stop"], &position["trailing"]),
        (&json!(49_000.0), &json!(false))
    );
    near(&position["lost_at_stop"], 600.0 - 0.6);
    near(&view["account"]["exposure"]["at_stops"], 600.0 - 0.6);
    near(&view["account"]["exposure"]["without_stop"], 0.0);

    // It moves closer and follows from here on, but it never moves away.
    let closer = json!({ "stop": 49_500.0, "trailing": true });
    let (status, view) = gmx
        .send("POST", "/positions/with-a-stop/stop", closer)
        .await;
    assert_eq!(status, StatusCode::OK, "{view}");
    assert_eq!(view["positions"][0]["stop"], 49_500.0);
    let away = json!({ "stop": 49_000.0 });
    let (status, view) = gmx.send("POST", "/positions/with-a-stop/stop", away).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(view["error"].as_str().unwrap().contains("closer"));

    // $500 away when it was set, so it stays four times that behind the best price.
    gmx.gmx.btc.store(55_000, Ordering::Relaxed);
    gmx.until(|view| view["positions"][0]["stop"] == 53_000.0)
        .await;
    gmx.gmx.btc.store(52_000, Ordering::Relaxed);
    let view = gmx.until(|view| len(&view["positions"]) == 0).await;
    assert_eq!(view["trades"][0]["closed_by"], "stop");
    // The price jumped over the stop: 4% of $30,000, two fees and twice the effect on the market.
    near(&view["trades"][0]["gain"], 1_200.0 - 60.0 - 60.0);
}

#[tokio::test]
async fn a_target_closes_half_once_and_a_new_one_the_rest() {
    let mut gmx = started().await;
    let target = json!({ "from": 56_000.0, "to": 54_000.0, "then": "half" });
    let order = with(
        wish("with-a-target", "long", 10_000.0, 3.0),
        "target",
        target,
    );
    let (status, view) = gmx.send("POST", "/positions", order).await;
    assert_eq!(status, StatusCode::OK, "{view}");
    // It begins where the price comes first.
    let expected = json!({ "from": 54_000.0, "to": 56_000.0, "then": "half", "reached_at": null });
    assert_eq!(view["positions"][0]["target"], expected);

    // Another server knows it too.
    gmx.restart_as(new_state);
    gmx.gmx.btc.store(55_000, Ordering::Relaxed);
    let view = gmx.until(|view| view["trades"][0].is_object()).await;
    let (rest, sold) = (&view["positions"][0], &view["trades"][0]);
    assert_eq!(
        (&rest["id"], &sold["closed_by"]),
        (&json!("with-a-target"), &json!("target"))
    );
    near(&rest["size"], 15_000.0);
    near(&rest["payment"], 5_000.0);
    near(&sold["size"], 15_000.0);
    near(&sold["gain"], 1_500.0 - 30.0 - 30.0);
    near(&view["account"]["cash"], 20_000.0 + 1_440.0);
    assert!(rest["target"]["reached_at"].is_i64());

    // The price is still there, and nothing more is closed.
    let since = view["updated_at"].as_i64();
    let view = gmx.until(|view| view["updated_at"].as_i64() > since).await;
    assert_eq!((len(&view["positions"]), len(&view["trades"])), (1, 1));

    let path = "/positions/with-a-target/target";
    let only_shown = json!({ "from": 57_000.0, "to": 57_000.0, "then": "show" });
    let (status, view) = gmx.send("POST", path, only_shown).await;
    assert_eq!(status, StatusCode::OK, "{view}");
    assert_eq!(view["positions"][0]["target"]["reached_at"], json!(null));
    gmx.gmx.btc.store(58_000, Ordering::Relaxed);
    let reached = |view: &Value| view["positions"][0]["target"]["reached_at"].is_i64();
    let view = gmx.until(reached).await;
    near(&view["positions"][0]["size"], 15_000.0);

    let all = json!({ "from": 60_000.0, "to": 61_000.0, "then": "all" });
    assert_eq!(gmx.send("POST", path, all).await.0, StatusCode::OK);
    gmx.gmx.btc.store(60_000, Ordering::Relaxed);
    let view = gmx.until(|view| len(&view["positions"]) == 0).await;
    assert_eq!(view["trades"][0]["closed_by"], "target");
    near(&view["trades"][0]["gain"], 3_000.0 - 30.0 - 30.0);
    near(&view["account"]["cash"], 25_000.0 + 1_440.0 + 2_940.0);
}

#[tokio::test]
async fn refuses_stops_and_targets_that_make_no_sense() {
    let gmx = started().await;
    let order = |side: &str| wish("not-this-one", side, 10_000.0, 3.0);
    let target = |from: f64, to: f64| json!({ "from": from, "to": to, "then": "all" });
    for (order, reason) in [
        (
            with(order("long"), "stop", json!(50_100.0)),
            "has to be below the price of $50000.00",
        ),
        (
            with(order("short"), "stop", json!(49_900.0)),
            "has to be above",
        ),
        (with(order("long"), "stop", json!(49_900.0)), "by chance"),
        (with(order("long"), "stop", json!(-1.0)), "needs a stop"),
        (
            with(order("long"), "stop", json!(47_900.0)),
            "The most is 5% of the account, $1250.00",
        ),
        (
            with(
                wish("not-this-one", "long", 100.0, 3.0),
                "stop",
                json!(33_000.0),
            ),
            "GMX would close this position at",
        ),
        (
            with(order("long"), "target", target(49_000.0, 52_000.0)),
            "The target of a long has to be above the price of $50000.00",
        ),
        (
            with(order("short"), "target", target(49_000.0, 52_000.0)),
            "The target of a short has to be below",
        ),
    ] {
        for path in ["/preview", "/positions"] {
            let (status, answer) = gmx.send("POST", path, order.clone()).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reason}");
            let text = answer["error"].as_str().unwrap();
            assert!(text.contains(reason), "{text} does not say: {reason}");
        }
    }
    for path in [
        "/positions/not-this-one/stop",
        "/positions/not-this-one/target",
    ] {
        let body = json!({ "stop": 1.0, "from": 1.0, "to": 1.0, "then": "all" });
        assert_eq!(gmx.send("POST", path, body).await.0, StatusCode::NOT_FOUND);
    }
    assert_eq!(len(&gmx.view().await["positions"]), 0);
}

#[tokio::test]
async fn an_open_position_gets_a_stop_and_a_target_later_and_loses_a_target_again() {
    let gmx = started().await;
    // It has more at risk than a new one may have, and every stop makes it safer.
    let order = wish("without-a-stop", "short", 10_000.0, 3.0);
    let (_, view) = gmx.send("POST", "/positions", order).await;
    near(&view["account"]["exposure"]["without_stop"], 30_000.0);
    let stop = json!({ "stop": 55_000.0 });
    let (status, view) = gmx
        .send("POST", "/positions/without-a-stop/stop", stop)
        .await;
    assert_eq!(status, StatusCode::OK, "{view}");
    assert_eq!(view["positions"][0]["stop"], 55_000.0);
    near(&view["account"]["exposure"]["without_stop"], 0.0);

    let path = "/positions/without-a-stop/target";
    let target = json!({ "from": 40_000.0, "to": 42_000.0, "then": "show" });
    let (_, view) = gmx.send("POST", path, target).await;
    assert_eq!(view["positions"][0]["target"]["from"], 42_000.0);
    let (status, view) = gmx.send("POST", path, json!(null)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["positions"][0]["target"], json!(null));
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
    assert_eq!(position["opened_at"], 1_000);
    let exits = json!([
        { "kind": "stop", "price": 110.0, "share": 0.5 },
        { "kind": "target", "price": 80.0, "share": 1.0 },
    ]);
    assert_eq!(position["exits"], exits);
    // With the $25 that GMX keeps for an order.
    near(&view["wallet"]["waiting"], 25.0);
    near(&view["wallet"]["value"], 1_234.0);
    // Half of 2 coins has a stop, which is $10 away. The ether and the other half have none.
    let risk = &view["wallet"]["exposure"];
    near(&risk["long"], 1_000.0);
    near(&risk["short"], 200.0);
    near(&risk["at_stops"], 10.0);
    near(&risk["without_stop"], 1_100.0);
    assert!(view["positions"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn passes_its_wishes_on_to_the_trader_of_the_wallet_and_no_others() {
    let fixture = started().await;
    let (status, answer) = fixture.send("POST", "/wallet/cash", json!({})).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{answer}");

    let (address, told) = pretend_trader().await;
    let folder = tempfile::TempDir::new().unwrap();
    let trader = Trader::new(address, "a token".into()).unwrap();
    let state = start(&folder, &fixture.address, None, None, Some(trader));
    let fixture = Fixture {
        folder,
        gmx: fixture.gmx.clone(),
        address: fixture.address.clone(),
        state,
    };
    let view = fixture
        .until(|view| view["trader"]["report"].is_object())
        .await;
    assert_eq!(view["trader"]["silence"], Value::Null);
    near(&view["trader"]["report"]["value"], 56.0);

    let send = |wish: &str| {
        let (path, fixture) = (format!("/wallet/{wish}"), &fixture);
        let body = json!({ "amount": 1, "to": "0xabc" });
        async move { fixture.send("POST", &path, body).await }
    };
    let (status, view) = send("cash").await;
    assert_eq!(
        (status, &view["trader"]["report"]["told"]),
        (StatusCode::OK, &json!(1))
    );
    let (status, answer) = send("resume").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(answer["error"].as_str().unwrap().contains("still sells"));
    assert_eq!(send("resume").await.0, StatusCode::OK);
    assert_eq!(send("transfer").await.0, StatusCode::NOT_FOUND);
    let bets = |body: Value| fixture.send("POST", "/wallet/bets", body);
    assert_eq!(bets(json!({ "allowed": true })).await.0, StatusCode::OK);
    for wrong in [json!({}), json!({ "allowed": true, "dollars": 9 })] {
        assert_eq!(bets(wrong).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    }
    let leverage = |body: Value| fixture.send("POST", "/wallet/leverage", body);
    assert_eq!(leverage(json!({ "times": 1.5 })).await.0, StatusCode::OK);
    for wrong in [
        json!({}),
        json!({ "times": "3" }),
        json!({ "times": 3, "to": "0xabc" }),
    ] {
        let (status, _) = leverage(wrong).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
    let wishes = [
        "POST /cash",
        "POST /resume",
        "POST /resume",
        "POST /bets {\"allowed\":true}",
        "POST /leverage {\"times\":1.5}",
    ];
    assert_eq!(*told.lock().unwrap(), wishes);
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

// ── Strategies that trade on their own ────────────────────────────────────────

fn strategy<'a>(view: &'a Value, key: &str) -> &'a Value {
    let all = view["strategies"].as_array().unwrap();
    all.iter().find(|strategy| strategy["key"] == key).unwrap()
}

/// Those that decide once a day. The others do nothing while no price moves on Coinbase.
fn daily(view: &Value) -> impl Iterator<Item = &Value> {
    let all = view["strategies"].as_array().unwrap();
    all.iter().filter(|strategy| strategy["every"] == "day")
}

fn all_decided(view: &Value) -> bool {
    let all = view["strategies"].as_array().unwrap();
    !all.is_empty() && all.iter().all(|strategy| strategy["decided"].is_string())
}

fn len(list: &Value) -> usize {
    list.as_array().unwrap().len()
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

/// Makes the last decision of every strategy one of the day before.
fn a_day_later(folder: &tempfile::TempDir) {
    let earlier = (today() - Days::new(2)).to_string();
    for file in std::fs::read_dir(folder.path()).unwrap() {
        let path = file.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if name.starts_with("strategy-") && name.ends_with(".db") {
            let file = rusqlite::Connection::open(path).unwrap();
            file.execute("UPDATE strategy SET decided = ?1", [&earlier])
                .unwrap();
            file.execute("UPDATE targets SET day = ?1", [&earlier])
                .unwrap();
        }
    }
}

#[tokio::test]
async fn strategies_trade_once_a_day_with_their_own_money() {
    let mut gmx = begin(new_state_with_strategies).await;
    let view = gmx.until(all_decided).await;
    assert_eq!(view["loss_limit"], 0.25);
    let yesterday = (today() - Days::new(1)).to_string();
    for key in ["breakout", "momentum", "slow", "slow-short"] {
        let it = strategy(&view, key);
        assert_eq!(it["decided"], yesterday, "{key}");
        let [btc, eth] = [0, 1].map(|n| number(&it["targets"][n]["share"]));
        // BTC rises and ETH falls. Both swing by 1.2% a day, or about 23% in a year.
        assert!((0.4..0.6).contains(&btc), "{key} {btc}");
        let short = key == "slow-short";
        assert!(if short { eth < -0.4 } else { eth == 0.0 }, "{key} {eth}");
        assert_eq!(len(&it["positions"]), 1 + usize::from(short), "{key}");
        let position = |symbol: &str| {
            let all = it["positions"].as_array().unwrap();
            all.iter().find(|p| p["symbol"] == symbol).cloned().unwrap()
        };
        near(&position("BTC")["size"], btc * 5_000.0);
        assert_eq!(position("BTC")["side"], "long");
        if short {
            near(&position("ETH")["size"], -eth * 5_000.0);
            assert_eq!(position("ETH")["side"], "short");
        }
        let orders = len(&it["orders"]) as f64;
        near(&it["network_fees"], 0.5 * orders);
        // 0.1% for each trade, and as much again to get out. The same twice for the market impact.
        let size: f64 = [btc, eth].map(|share| share.abs() * 5_000.0).iter().sum();
        near(
            &it["account"]["value"],
            5_000.0 - size * 0.003 - 0.5 * orders,
        );
    }
    // None of them has a target, and all of them get out somewhere.
    for key in ["breakout", "momentum", "slow", "slow-short"] {
        for position in strategy(&view, key)["positions"].as_array().unwrap() {
            let (way, long) = (&position["way_out"], position["side"] == "long");
            assert_eq!(
                (&position["target"], &way["below"]),
                (&json!(null), &json!(long))
            );
            let midnight = seconds(today() + Days::new(1)) * 1000;
            assert_eq!(way["at"], midnight, "{key}");
            // Their prices are the ones of the pretend days, far from the pretend price of now.
            let last = close(position["symbol"].as_str().unwrap(), today() - Days::new(1));
            let away = number(&way["price"]) / last - 1.0;
            assert!(if long { away < 0.0 } else { away > 0.0 }, "{key} {away}");
        }
    }
    let (_, records) = gmx.send("GET", "/strategies/trades", json!(null)).await;
    assert_eq!(records["slow"]["orders"], strategy(&view, "slow")["orders"]);
    assert_eq!(len(&records["slow"]["trades"]), 0);

    // The account of the owner has nothing to do with it.
    near(&view["account"]["cash"], 25_000.0);

    // A restart on the same day trades nothing, and forgets nothing.
    gmx.state = new_state_with_strategies(&gmx.folder, &gmx.address);
    let again =
        gmx.until(|view| all_decided(view) && strategy(view, "slow-short")["account"].is_object());
    let again = again.await;
    for key in ["breakout", "slow-short"] {
        for part in ["orders", "targets", "network_fees", "decided"] {
            assert_eq!(
                strategy(&again, key)[part],
                strategy(&view, key)[part],
                "{key}"
            );
        }
    }

    // On the next day the price is much higher, so the position is too large and a part is sold.
    a_day_later(&gmx.folder);
    gmx.gmx.btc.store(80_000, Ordering::Relaxed);
    gmx.state = new_state_with_strategies(&gmx.folder, &gmx.address);
    let later = gmx
        .until(|view| strategy(view, "slow")["decided"] == yesterday)
        .await;
    let (before, after) = (strategy(&view, "slow"), strategy(&later, "slow"));
    assert_eq!(len(&after["orders"]), 2);
    let (_, records) = gmx.send("GET", "/strategies/trades", json!(null)).await;
    assert_eq!(records["slow"]["trades"][0]["closed_by"], "rule");
    let sale = &after["orders"][0];
    assert!(number(&sale["size"]) < 0.0 && sale["symbol"] == "BTC");
    // 60% more on the coins that it had, without the costs.
    let coins = number(&before["positions"][0]["size"]) / 50_000.0;
    let value = number(&after["account"]["value"]);
    let gained = coins * 30_000.0;
    let costs = 5_000.0 + gained - value;
    assert!((0.0..40.0).contains(&costs), "{costs}");
    let kept = &after["positions"][0];
    let share = number(&kept["size"]) / 50_000.0 * 80_000.0 / value;
    let target = number(&after["targets"][0]["share"]);
    assert!((share - target).abs() < 0.01, "{share} is not {target}");
}

#[tokio::test]
async fn a_stopped_strategy_goes_to_cash_and_stays_there_until_a_person_resumes_it() {
    let mut gmx = begin(new_state_with_strategies).await;
    gmx.until(all_decided).await;
    let (status, view) = gmx.send("POST", "/strategies/slow/stop", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    let slow = strategy(&view, "slow");
    assert_eq!((len(&slow["positions"]), len(&slow["orders"])), (0, 2));
    assert_eq!(slow["stopped"]["by"], "person");
    assert_eq!(slow["account"]["cash"], slow["account"]["value"]);
    assert_eq!(strategy(&view, "momentum")["stopped"], json!(null));

    a_day_later(&gmx.folder);
    gmx.state = new_state_with_strategies(&gmx.folder, &gmx.address);
    let yesterday = (today() - Days::new(1)).to_string();
    let view = gmx
        .until(|view| strategy(view, "momentum")["decided"] == yesterday)
        .await;
    assert_eq!(len(&strategy(&view, "slow")["positions"]), 0);

    let (status, view) = gmx.send("POST", "/strategies/slow/resume", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(strategy(&view, "slow")["stopped"], json!(null));
    let view = gmx
        .until(|view| len(&strategy(view, "slow")["positions"]) == 1)
        .await;
    assert_eq!(len(&strategy(&view, "slow")["orders"]), 3);
    let (status, _) = gmx
        .send("POST", "/strategies/nothing/stop", json!({}))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_strategy_that_loses_too_much_stops_on_its_own() {
    let mut gmx = begin(new_state_with_strategies).await;
    gmx.until(all_decided).await;
    gmx.gmx.btc.store(20_000, Ordering::Relaxed);
    let view = gmx
        .until(|view| strategy(view, "slow")["stopped"].is_object())
        .await;
    let slow = strategy(&view, "slow");
    assert_eq!(slow["stopped"]["by"], "loss");
    assert!(number(&slow["account"]["drawdown"]) > 0.25);
    let view = gmx
        .until(|view| len(&strategy(view, "slow")["positions"]) == 0)
        .await;
    assert_eq!(len(&strategy(&view, "slow")["orders"]), 2);
    let figures = [
        ("quant_crypto_strategy_stopped{strategy=\"slow\"}", 1.0),
        ("quant_crypto_strategies_stopped_by_loss", 4.0),
    ];
    gmx.until(|view| daily(view).all(|strategy| strategy["stopped"]["by"] == "loss"))
        .await;
    for (name, expected) in figures {
        assert_eq!(figure(&gmx.state, name).await, Some(expected), "{name}");
    }

    // It starts again from what is left, and the old loss does not stop it again.
    let (status, _) = gmx.send("POST", "/strategies/slow/resume", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    gmx.state = new_state_with_strategies(&gmx.folder, &gmx.address);
    let view = gmx
        .until(|view| len(&strategy(view, "slow")["positions"]) == 1)
        .await;
    assert_eq!(strategy(&view, "slow")["stopped"], json!(null));
}

#[tokio::test]
async fn everything_goes_to_cash_also_when_gmx_is_silent_at_first() {
    let gmx = begin(new_state_with_strategies).await;
    gmx.until(all_decided).await;
    let own = wish("own-trade", "short", 5_000.0, 2.0);
    let (status, _) = gmx.send("POST", "/positions", own).await;
    assert_eq!(status, StatusCode::OK);

    gmx.gmx.chain_down.store(true, Ordering::Relaxed);
    let (status, answer) = gmx.send("POST", "/cash", json!({})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(answer["error"]
        .as_str()
        .unwrap()
        .contains("does not answer"));
    let view = gmx.view().await;
    for strategy in view["strategies"].as_array().unwrap() {
        assert_eq!(strategy["stopped"]["by"], "person");
    }
    assert!(daily(&view).all(|strategy| len(&strategy["positions"]) > 0));

    // Nobody presses again: the strategies sell on their own.
    gmx.gmx.chain_down.store(false, Ordering::Relaxed);
    gmx.until(|view| {
        let all = view["strategies"].as_array().unwrap();
        all.iter().all(|strategy| len(&strategy["positions"]) == 0)
    })
    .await;
    // The position of the owner needs the second press.
    assert_eq!(len(&gmx.view().await["positions"]), 1);
    let (status, view) = gmx.send("POST", "/cash", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(len(&view["positions"]), 0);
    assert_eq!(view["account"]["cash"], view["account"]["value"]);
}

#[tokio::test]
async fn shows_what_the_strategies_would_have_done() {
    let gmx = begin(new_state_with_strategies).await;
    gmx.until(all_decided).await;
    let (status, results) = gmx.send("GET", "/strategies/results", json!(null)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(results["start"], "2017-05-24");
    assert_eq!(results["as_of"], (today() - Days::new(1)).to_string());
    let all = results["strategies"].as_array().unwrap();
    let keys: Vec<_> = all.iter().map(|s| s["key"].as_str().unwrap()).collect();
    assert_eq!(keys, ["hold", "breakout", "momentum", "slow", "slow-short"]);
    for strategy in all {
        assert_eq!(len(&strategy["book"]["values"]), len(&results["days"]));
    }
    assert!(number(&all[4]["book"]["all"]["yearly"]) > 0.0);
}

#[tokio::test]
async fn without_the_earlier_prices_nothing_is_traded() {
    let mut gmx = begin(new_state_with_strategies).await;
    gmx.until(all_decided).await;
    // Another server, whose Coinbase refuses.
    gmx.folder = tempfile::TempDir::new().unwrap();
    gmx.gmx.history_down.store(true, Ordering::Relaxed);
    gmx.state = new_state_with_strategies(&gmx.folder, &gmx.address);
    let view = gmx
        .until(|view| strategy(view, "slow")["account"].is_object())
        .await;
    assert_eq!(strategy(&view, "slow")["decided"], json!(null));
    assert_eq!(len(&strategy(&view, "slow")["orders"]), 0);
    let (status, answer) = gmx.send("GET", "/strategies/results", json!(null)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(answer["error"].as_str().unwrap().contains("not here yet"));
}

#[tokio::test]
async fn the_strategies_need_the_key_and_a_json_body_too() {
    let gmx = begin(new_state_with_strategies).await;
    gmx.until(all_decided).await;
    for path in ["cash", "strategies/slow/stop", "strategies/slow/resume"] {
        for (key, kind, expected) in [
            ("wrong", "application/json", StatusCode::UNAUTHORIZED),
            ("secret", "text/plain", StatusCode::UNSUPPORTED_MEDIA_TYPE),
        ] {
            let request = Request::post(format!("/api/v1/crypto/{path}"))
                .header("x-api-key", key)
                .header("content-type", kind)
                .body(Body::from("{}"))
                .unwrap();
            let answer = build_router(gmx.state.clone()).oneshot(request).await;
            assert_eq!(answer.unwrap().status(), expected, "{path}");
        }
    }
    let view = gmx.view().await;
    assert_eq!(strategy(&view, "slow")["stopped"], json!(null));
    assert_eq!(len(&strategy(&view, "slow")["positions"]), 1);
}

// ── Strategies that decide every hour ─────────────────────────────────────────

/// With a moment that waits: BTC has just left its range on Coinbase.
async fn with_a_moment() -> (Fixture, Value) {
    let gmx = begin_with(new_state_with_strategies, true).await;
    let view = gmx.until(|view| len(&moments(view)["waiting"]) == 1).await;
    let moment = moments(&view)["waiting"][0].clone();
    (gmx, moment)
}

fn moments(view: &Value) -> &Value {
    &strategy(view, "moments")["moments"]
}

/// What a moment brought, once its position is closed.
fn result(view: &Value) -> Option<f64> {
    moments(view)["past"][0]["taken"]["result"].as_f64()
}

impl Fixture {
    async fn answer(&self, moment: &Value, answer: &str) -> (StatusCode, Value) {
        let path = format!("/moments/{}/{answer}", moment["id"].as_str().unwrap());
        self.send("POST", &path, json!({})).await
    }

    fn restart(&mut self) {
        self.restart_as(new_state_with_strategies);
    }

    /// Another server with the files as they are now. The one before never ends in these tests, so it
    /// keeps files of its own.
    fn restart_as(&mut self, new_state: fn(&tempfile::TempDir, &str) -> Arc<AppState>) {
        let folder = tempfile::TempDir::new().unwrap();
        for file in std::fs::read_dir(self.folder.path()).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), folder.path().join(file.file_name())).unwrap();
        }
        self.state = new_state(&folder, &self.address);
        self.folder = folder;
    }

    /// As if the last decision of these strategies had been one for the hour before.
    fn decided_an_hour_ago(&self, keys: &[&str]) {
        let hour = chrono::Utc::now().timestamp() / HOUR * HOUR;
        let earlier = chrono::DateTime::from_timestamp(hour - HOUR, 0).unwrap();
        let earlier = earlier.format("%Y-%m-%dT%H:%M:%SZ").to_string();
        for key in keys {
            let path = self.folder.path().join(format!("strategy-{key}.db"));
            let file = rusqlite::Connection::open(path).unwrap();
            file.busy_timeout(Duration::from_secs(5)).unwrap();
            for change in [
                "UPDATE strategy SET decided = ?1",
                "UPDATE targets SET day = ?1",
            ] {
                file.execute(change, [&earlier]).unwrap();
            }
        }
    }

    fn change_moments(&self, change: &str) {
        let path = self.folder.path().join("strategy-moments.db");
        let file = rusqlite::Connection::open(path).unwrap();
        file.busy_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(file.execute(change, []).unwrap(), 1);
    }
}

#[tokio::test]
async fn the_wave_follows_every_hour_and_trades_it_once() {
    let mut gmx = begin_with(new_state_with_strategies, true).await;
    let view = gmx
        .until(|view| strategy(view, "wave")["decided"].is_string())
        .await;
    let wave = strategy(&view, "wave");
    assert_eq!(wave["every"], "hour");
    let hour = chrono::Utc::now().timestamp() / HOUR * HOUR;
    let decided_at = wave["decided"].clone();
    let decided = chrono::DateTime::parse_from_rfc3339(decided_at.as_str().unwrap()).unwrap();
    assert_eq!(decided.timestamp(), hour);
    // BTC rises and the others stay where they are.
    let shares: Vec<f64> = (wave["targets"].as_array().unwrap().iter())
        .map(|target| number(&target["share"]))
        .collect();
    assert_eq!((shares.len(), shares[1], shares[2]), (3, 0.0, 0.0));
    assert!((0.05..0.67).contains(&shares[0]), "{shares:?}");
    assert_eq!((len(&wave["positions"]), len(&wave["orders"])), (1, 1));
    near(&wave["positions"][0]["size"], shares[0] * 5_000.0);

    gmx.restart();
    let again = gmx.until(|view| len(&strategy(view, "wave")["positions"]) == 1);
    let again = again.await;
    for part in ["orders", "targets", "decided"] {
        assert_eq!(strategy(&again, "wave")[part], wave[part]);
    }
    let figure = |name: &'static str| figure(&gmx.state, name);
    assert_eq!(
        figure("quant_crypto_strategy_decided_timestamp_seconds{strategy=\"wave\"}").await,
        Some(hour as f64)
    );
    let cost = |way: &str| {
        let name = "quant_crypto_holding_cost_yearly_ratio{symbol=\"BTC\",way=\"";
        format!("{name}{way}\"}}")
    };
    let coin = &again["coins"][0];
    assert_eq!(coin["symbol"], "BTC");
    for (way, known) in [("long", &coin["cost_long"]), ("short", &coin["cost_short"])] {
        let shown = self::figure(&gmx.state, &cost(way)).await.unwrap();
        near(known, shown);
    }

    // In this hour the rise is gone, so the coin is sold.
    gmx.gmx.breaks_out.store(false, Ordering::Relaxed);
    gmx.decided_an_hour_ago(&["wave"]);
    gmx.restart();
    let sold = |view: &Value| {
        let wave = strategy(view, "wave");
        wave["decided"] == decided_at && len(&wave["orders"]) == 2
    };
    let view = gmx.until(sold).await;
    let wave = strategy(&view, "wave");
    assert_eq!(len(&wave["positions"]), 0);
    let shares = wave["targets"].as_array().unwrap().iter();
    assert!(shares
        .map(|t| number(&t["share"]))
        .all(|share| share == 0.0));
}

#[tokio::test]
async fn the_rule_of_the_wallet_turns_with_the_price_only_where_it_may_bet_on_a_fall() {
    const KEYS: [&str; 3] = ["wallet-longs", "wallet-both", "wallet-more"];
    let mut gmx = begin_with(new_state_with_strategies, true).await;
    let all_have = |view: &Value, orders: [usize; 3]| {
        KEYS.into_iter().zip(orders).all(|(key, orders)| {
            let it = strategy(view, key);
            it["decided"].is_string() && len(&it["orders"]) == orders
        })
    };
    let view = gmx.until(|view| all_have(view, [1, 1, 1])).await;
    let mut long = 0.0;
    for key in KEYS {
        let it = strategy(&view, key);
        assert_eq!(it["every"], "hour");
        // Only the coins of the wallet, and nothing is borrowed but by the last one.
        assert_eq!(len(&it["targets"]), 2, "{key}");
        let times = if key == KEYS[2] { 1.5 } else { 1.0 };
        let share = number(&it["targets"][0]["share"]);
        if key == KEYS[0] {
            long = share;
        }
        assert!((0.2..=1.0).contains(&long), "{key} {long}");
        assert!((share - times * long).abs() < 1e-9, "{key} {share}");
        assert_eq!(it["positions"][0]["side"], "long");
        near(&it["positions"][0]["size"], share * 5_000.0);
    }

    gmx.gmx.breaks_out.store(false, Ordering::Relaxed);
    gmx.gmx.falls.store(true, Ordering::Relaxed);
    gmx.decided_an_hour_ago(&KEYS);
    gmx.restart();
    let view = gmx.until(|view| all_have(view, [2, 3, 3])).await;
    let longs = strategy(&view, KEYS[0]);
    assert_eq!(len(&longs["positions"]), 0);
    assert_eq!(longs["targets"][0]["share"], 0.0);
    let both = strategy(&view, KEYS[1]);
    let short = number(&both["targets"][0]["share"]);
    assert!(short < -0.2 && short > -0.6 * long.max(0.9), "{short}");
    assert_eq!(both["positions"][0]["side"], "short");
    let value = number(&both["account"]["value"]);
    let size = number(&both["positions"][0]["size"]);
    assert!((size / value + short).abs() < 0.01, "{size} of {value}");
    let more = number(&strategy(&view, KEYS[2])["targets"][0]["share"]);
    assert!((more - 1.5 * short).abs() < 1e-9, "{more}");
    // It gets out when the price turns, and says where that is.
    let out = &both["positions"][0]["way_out"];
    assert_eq!(out["below"], false);
    assert!(number(&out["price"]) > 50_000.0);
}

#[tokio::test]
async fn everything_to_cash_stops_the_wave_too() {
    let gmx = begin_with(new_state_with_strategies, true).await;
    gmx.until(|view| len(&strategy(view, "wave")["positions"]) == 1)
        .await;
    let (status, view) = gmx.send("POST", "/cash", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    let wave = strategy(&view, "wave");
    assert_eq!((len(&wave["positions"]), len(&wave["orders"])), (0, 2));
    assert_eq!(wave["stopped"]["by"], "person");
}

#[tokio::test]
async fn a_moment_says_what_it_would_do_and_can_be_skipped() {
    let (gmx, moment) = with_a_moment().await;
    assert_eq!(
        (&moment["symbol"], &moment["side"]),
        (&json!("BTC"), &json!("long"))
    );
    assert_eq!(moment["state"], "waiting");
    let day = number(&moment["day"]);
    assert!((0.01..0.02).contains(&day), "{day}");
    let offer = &moment["offer"];
    near(&offer["price"], 50_000.0);
    near(&offer["stop"], 50_000.0 * (1.0 - day));
    near(&offer["risk"], 50.0);
    near(&offer["size"], 50.0 / day);
    near(&offer["payment"], 50.0 / day / 3.0);
    assert_eq!(
        number(&moment["ends_at"]) - number(&moment["at"]),
        7_200_000.0
    );
    let waiting = "quant_crypto_moments_waiting";
    assert_eq!(figure(&gmx.state, waiting).await, Some(1.0));

    let (status, hours) = gmx.send("GET", "/hours/BTC", json!(null)).await;
    assert_eq!((status, len(&hours)), (StatusCode::OK, 14 * 24));
    near(&hours[335]["close"], 50_000.0);
    assert_eq!(
        number(&hours[335]["time"]) * 1000.0 + 3.6e6,
        number(&moment["at"])
    );
    let (status, _) = gmx.send("GET", "/hours/DOGE", json!(null)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    for _ in 0..2 {
        let (status, view) = gmx.answer(&moment, "skip").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(len(&moments(&view)["waiting"]), 0);
        assert_eq!(moments(&view)["past"][0]["state"], "skipped");
        assert_eq!(moments(&view)["skipped"]["count"], 1);
    }
    let (status, answer) = gmx.answer(&moment, "take").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(answer["error"].as_str().unwrap().contains("have skipped"));
    assert_eq!(len(&strategy(&gmx.view().await, "moments")["positions"]), 0);
    assert_eq!(figure(&gmx.state, waiting).await, Some(0.0));
    let (status, _) = gmx.send("POST", "/moments/BTC-1/take", json!({})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_moment_that_is_taken_twice_opens_one_position_whose_stop_follows_the_price() {
    let (mut gmx, moment) = with_a_moment().await;
    let (one, two) = tokio::join!(gmx.answer(&moment, "take"), gmx.answer(&moment, "take"));
    assert_eq!((one.0, two.0), (StatusCode::OK, StatusCode::OK));
    let view = gmx.view().await;
    let it = strategy(&view, "moments");
    assert_eq!((len(&it["positions"]), len(&it["orders"])), (1, 1));
    let taken = moments(&view)["past"][0]["taken"].clone();
    // The effect on the market makes the price 0.1% worse. The stop starts from what was paid.
    let (entry, day) = (number(&taken["entry"]), number(&moment["day"]));
    near(&taken["stop"], entry * (1.0 - day));
    near(&it["positions"][0]["size"], 50.0 / day);
    near(&taken["risk"], 50.0);
    let limit = number(&it["positions"][0]["liquidation_price"]);
    assert!(limit < number(&taken["stop"]) - 5_000.0, "{limit}");
    let (status, _) = gmx.answer(&moment, "skip").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // The stop is four normal days behind the best price, also after a restart.
    gmx.gmx.btc.store(60_000, Ordering::Relaxed);
    let follows = 60_000.0 - 4.0 * day * entry;
    let moved = |view: &Value| number(&moments(view)["past"][0]["taken"]["stop"]) > 55_000.0;
    let view = gmx.until(moved).await;
    near(&moments(&view)["past"][0]["taken"]["stop"], follows);
    gmx.gmx.btc.store(follows as u64 + 1, Ordering::Relaxed);
    gmx.restart();
    let view = gmx
        .until(|view| strategy(view, "moments")["account"].is_object())
        .await;
    near(&moments(&view)["past"][0]["taken"]["stop"], follows);
    assert_eq!(len(&strategy(&view, "moments")["positions"]), 1);

    gmx.gmx.btc.store(follows as u64 - 1, Ordering::Relaxed);
    let view = gmx.until(|view| result(view).is_some()).await;
    let it = strategy(&view, "moments");
    assert_eq!((len(&it["positions"]), len(&it["orders"])), (0, 2));
    let (value, brought) = (number(&it["account"]["value"]), result(&view).unwrap());
    // What it brought is what the account gained, in parts of the $50 at risk.
    assert!(
        (brought - (value - 5_000.0) / 50.0).abs() < 1e-6,
        "{brought}"
    );
    // Fees, the effect on the market and the network fee are about a third of the $50.
    let ideal = (follows - entry) / (day * entry);
    assert!(
        (ideal - 0.4..ideal).contains(&brought),
        "{brought} of {ideal}"
    );
    assert_eq!(moments(&view)["result"], json!(brought));
    assert!(moments(&view)["past"][0]["taken"]["closed_at"].is_i64());
    // The rule's own trade is still open, so there is no score yet.
    assert_eq!(moments(&view)["taken"]["count"], 1);
    assert_eq!(moments(&view)["taken"]["finished"], 0);
}

#[tokio::test]
async fn a_price_that_jumps_over_the_stop_costs_more_and_a_silent_chain_only_delays_the_sale() {
    let (gmx, moment) = with_a_moment().await;
    gmx.gmx.chain_down.store(true, Ordering::Relaxed);
    let (status, answer) = gmx.answer(&moment, "take").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let nothing = answer["error"].as_str().unwrap();
    assert!(nothing.contains("nothing was traded"));
    assert_eq!(len(&moments(&gmx.view().await)["waiting"]), 1);
    gmx.gmx.chain_down.store(false, Ordering::Relaxed);
    assert_eq!(gmx.answer(&moment, "take").await.0, StatusCode::OK);

    // The price falls by a tenth at once, while the chain is silent.
    gmx.gmx.chain_down.store(true, Ordering::Relaxed);
    gmx.gmx.btc.store(45_000, Ordering::Relaxed);
    let view = gmx
        .until(|view| strategy(view, "moments")["problem"].is_string())
        .await;
    assert_eq!(len(&strategy(&view, "moments")["positions"]), 1);
    gmx.gmx.chain_down.store(false, Ordering::Relaxed);
    let view = gmx.until(|view| result(view).is_some()).await;
    let (day, brought) = (number(&moment["day"]), result(&view).unwrap());
    assert!(
        (-0.1 / day - 0.4..-0.1 / day).contains(&brought),
        "{brought}"
    );
    // A tenth of the position and the costs, and not more.
    let lost = 5_000.0 - number(&strategy(&view, "moments")["account"]["value"]);
    let size = 50.0 / day;
    assert!(
        (0.1 * size..0.105 * size + 1.0).contains(&lost),
        "{lost} of {size}"
    );
}

#[tokio::test]
async fn a_moment_is_missed_when_nobody_answers_or_the_price_goes_back() {
    for late in [true, false] {
        let (gmx, moment) = with_a_moment().await;
        if late {
            gmx.change_moments("UPDATE moments SET ends_at = 1");
        } else {
            gmx.gmx.btc.store(48_000, Ordering::Relaxed);
        }
        // Whether it was noticed before or not.
        let (status, answer) = gmx.answer(&moment, "take").await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(answer["error"].as_str().unwrap().contains("too late"));
        let view = gmx.view().await;
        assert_eq!(moments(&view)["past"][0]["state"], "missed");
        assert_eq!(moments(&view)["missed"]["count"], 1);
        assert_eq!(
            gmx.answer(&moment, "skip").await.0,
            StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(len(&strategy(&view, "moments")["orders"]), 0);
    }
}

#[tokio::test]
async fn everything_to_cash_and_a_stop_end_moments_too() {
    let (gmx, moment) = with_a_moment().await;
    assert_eq!(gmx.answer(&moment, "take").await.0, StatusCode::OK);
    let (status, view) = gmx.send("POST", "/cash", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    let it = strategy(&view, "moments");
    assert_eq!((len(&it["positions"]), len(&it["orders"])), (0, 2));
    assert_eq!(it["account"]["cash"], it["account"]["value"]);
    // Only the costs: 0.4% of the size, and twice the network fee.
    let costs = 50.0 / number(&moment["day"]) * 0.004 + 1.0;
    assert!((result(&view).unwrap() + costs / 50.0).abs() < 0.01);

    let (gmx, moment) = with_a_moment().await;
    let (status, view) = gmx
        .send("POST", "/strategies/moments/stop", json!({}))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(moments(&view)["past"][0]["state"], "missed");
    assert_eq!(
        gmx.answer(&moment, "take").await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    let (status, view) = gmx
        .send("POST", "/strategies/moments/resume", json!({}))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(strategy(&view, "moments")["stopped"], json!(null));
    // The same hour does not make another one.
    tokio::time::sleep(Duration::from_millis(6_000)).await;
    let view = gmx.view().await;
    assert_eq!(
        (
            len(&moments(&view)["waiting"]),
            len(&moments(&view)["past"])
        ),
        (0, 1)
    );
}

#[tokio::test]
async fn moments_need_the_key_and_a_json_body_too() {
    let (gmx, moment) = with_a_moment().await;
    for (key, kind, expected) in [
        ("wrong", "application/json", StatusCode::UNAUTHORIZED),
        ("secret", "text/plain", StatusCode::UNSUPPORTED_MEDIA_TYPE),
    ] {
        for answer in ["take", "skip"] {
            let id = moment["id"].as_str().unwrap();
            let request = Request::post(format!("/api/v1/crypto/moments/{id}/{answer}"))
                .header("x-api-key", key)
                .header("content-type", kind)
                .body(Body::from("{}"))
                .unwrap();
            let answer = build_router(gmx.state.clone()).oneshot(request).await;
            assert_eq!(answer.unwrap().status(), expected);
        }
    }
    assert_eq!(len(&moments(&gmx.view().await)["waiting"]), 1);
}

#[tokio::test]
async fn the_wallet_hears_only_the_coin_and_the_hour_of_a_moment() {
    let (gmx, moment) = with_a_moment().await;
    let (status, _) = gmx.answer(&moment, "wallet").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "there is no wallet here");

    let (address, told) = pretend_trader().await;
    let folder = tempfile::TempDir::new().unwrap();
    let trader = Trader::new(address, "a token".into()).unwrap();
    let play = play_money(&gmx.address);
    let state = start(&folder, &gmx.address, None, Some(play), Some(trader));
    let gmx = Fixture {
        folder,
        gmx: gmx.gmx.clone(),
        address: gmx.address.clone(),
        state,
    };
    gmx.until(|view| view["account"].is_object()).await;
    let view = gmx.until(|view| len(&moments(view)["waiting"]) == 1).await;
    let moment = moments(&view)["waiting"][0].clone();
    let (status, _) = gmx.send("POST", "/moments/BTC-1/wallet", json!({})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(told.lock().unwrap().is_empty());

    // The wallet's own reason reaches the person who asked.
    let (status, answer) = gmx.answer(&moment, "wallet").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(answer["error"], "The breakout is over");
    let path = format!("/moments/{}/wallet", moment["id"].as_str().unwrap());
    let (status, view) = gmx.send("POST", &path, json!({ "amount": 1_000 })).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["trader"]["report"]["told"], 2);
    let hour = &moment["at"];
    let wish = format!("POST /moment {{\"hour\":{hour},\"symbol\":\"BTC\"}}");
    assert_eq!(*told.lock().unwrap(), [wish.clone(), wish]);
    // Play money is asked apart from that.
    assert_eq!(moments(&view)["waiting"][0]["state"], "waiting");
    assert_eq!(gmx.answer(&moment, "take").await.0, StatusCode::OK);
    assert_eq!(told.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn the_wallet_hears_only_the_kind_and_the_amount_of_a_change_of_a_position() {
    let fixture = started().await;
    let stop = json!({ "change": "stop", "amount": 1_400.5 });
    let (status, _) = fixture
        .send("POST", "/wallet/positions/0xaa", stop.clone())
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "there is no wallet here");

    let (address, told) = pretend_trader().await;
    let folder = tempfile::TempDir::new().unwrap();
    let trader = Trader::new(address, "a token".into()).unwrap();
    let state = start(&folder, &fixture.address, None, None, Some(trader));
    let fixture = Fixture {
        folder,
        gmx: fixture.gmx.clone(),
        address: fixture.address.clone(),
        state,
    };
    let send = |body: Value| fixture.send("POST", "/wallet/positions/0xaa", body);
    for more in ["receiver", "to", "size", "collateral", "leverage", "market"] {
        let mut wish = stop.clone();
        wish[more] = json!("0xabc");
        assert_eq!(send(wish).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    }
    for wrong in [json!({}), json!({ "change": "stop", "amount": "all" })] {
        assert_eq!(send(wrong).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    }
    assert!(told.lock().unwrap().is_empty());

    let (status, view) = send(stop).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["trader"]["report"]["told"], 1);
    assert_eq!(
        send(json!({ "change": "remove_stop" })).await.0,
        StatusCode::OK
    );
    // The wallet's own reason reaches the person who asked.
    let (status, answer) = send(json!({ "change": "stop", "amount": 9999 })).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(answer["error"]
        .as_str()
        .unwrap()
        .contains("below the price"));
    let wish = |amount: &str, change: &str| {
        format!(
            "POST /position {{\"amount\":{amount},\"change\":\"{change}\",\"position\":\"0xaa\"}}"
        )
    };
    let wishes = [
        wish("1400.5", "stop"),
        wish("null", "remove_stop"),
        wish("9999.0", "stop"),
    ];
    assert_eq!(*told.lock().unwrap(), wishes);
}

// ── What the accounts were worth over time ────────────────────────────────────

/// Writes the history of these accounts, in the file next to them.
fn with_history(folder: &tempfile::TempDir, address: &str) -> Arc<AppState> {
    let owner = format!("0x{OWNER}");
    let money = Some(play_money(address));
    let state = start(folder, address, Some(&owner), money, None);
    balances::start(state.clone(), &folder.path().join("history.db")).unwrap();
    state
}

/// With the owner's wallet, and with Ethereum turned on.
fn with_ethereum(folder: &tempfile::TempDir, address: &str) -> Arc<AppState> {
    let ethereum = networks::On {
        node: Some(format!("{address}/ethereum")),
        ..networks::On::read("ethereum").unwrap()
    };
    let owner = format!("0x{OWNER}");
    let state = start_on(folder, address, Some(&owner), None, None, vec![ethereum]);
    balances::start(state.clone(), &folder.path().join("history.db")).unwrap();
    state
}

#[tokio::test]
async fn a_connected_wallet_can_be_looked_at_on_every_network_that_is_on() {
    let mut gmx = begin(with_ethereum).await;
    let wish = json!({ "address": format!("0x{}", FRIEND.to_lowercase()), "name": " Savings " });
    let (status, view) = gmx.send("POST", "/wallets", wish.clone()).await;
    assert_eq!(status, StatusCode::OK, "{view}");
    let new = &view["wallets"][0];
    assert_eq!(
        (&new["name"], &new["place"]),
        (&json!("Savings"), &json!(1))
    );
    // It is written with the letters that tell a mistake, whatever was pasted.
    assert_eq!(new["address"], format!("0x{FRIEND}"));
    assert_eq!(new["updated_at"], json!(null));

    // It is looked at right away and not in the next minute.
    let read = |view: &Value| view["wallets"][0]["updated_at"].is_i64();
    let view = gmx.until(read).await;
    let wallet = &view["wallets"][0];
    // A quarter of an ETH at $2,000 on Arbitrum. On Ethereum a whole one, and 0.01 BTC at $50,000.
    near(&wallet["value"], 500.0 + 2_000.0 + 500.0);
    let holdings: Vec<_> = (wallet["holdings"].as_array().unwrap().iter())
        .map(|h| {
            (
                h["symbol"].as_str().unwrap(),
                h["network"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(holdings[0], ("ETH", "ethereum"));
    assert!(holdings.contains(&("cbBTC", "ethereum")) && holdings.contains(&("ETH", "arbitrum")));
    near(&wallet["holdings"][0]["price"], 2_000.0);
    near(&wallet["holdings"][0]["day_change"], 0.25);
    let networks: Vec<_> = (wallet["networks"].as_array().unwrap().iter())
        .map(|n| (n["name"].as_str().unwrap(), n["state"].as_str().unwrap()))
        .collect();
    let expected = [
        ("Arbitrum", "counted"),
        ("Ethereum", "counted"),
        ("Base", "off"),
    ];
    assert_eq!(networks, expected);
    near(&wallet["exposure"]["without_stop"], 3_000.0);
    // Real and play money have nothing to do with each other.
    near(&view["account"]["value"], 25_000.0);

    let id = wallet["id"].as_str().unwrap().to_owned();
    let key = format!("0x{}", "ab".repeat(32));
    let mistake = format!("0x{}D", &FRIEND[..39]);
    let owner = format!("0x{OWNER}");
    let same = wish["address"].as_str().unwrap();
    for (address, name, reason) in [
        (same, "Again", "already have this wallet, as Savings"),
        (
            &owner,
            "Mine",
            "already have this wallet, as Trading wallet",
        ),
        (&mistake, "Wrong", "has a mistake in it"),
        (&key, "A key", "Never paste a key"),
        ("vitalik.eth", "A name", "0x and 40 digits"),
    ] {
        let wish = json!({ "address": address, "name": name });
        let (status, answer) = gmx.send("POST", "/wallets", wish).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reason}");
        let text = answer["error"].as_str().unwrap();
        assert!(text.contains(reason) && !text.contains("abab"), "{text}");
    }

    let named = json!({ "name": "Cold storage" });
    let path = format!("/wallets/{id}/name");
    assert_eq!(gmx.send("POST", &path, named).await.0, StatusCode::OK);
    for name in ["", "  ", "two\nlines", &"x".repeat(41)] {
        let (status, _) = gmx.send("POST", &path, json!({ "name": name })).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
    let order = json!({ "ids": [id, "wallet"] });
    let (_, view) = gmx.send("POST", "/wallets/order", order).await;
    assert_eq!(
        (&view["wallets"][0]["place"], &view["wallet"]["place"]),
        (&json!(0), &json!(1))
    );
    let order = json!({ "ids": ["wallet"] });
    let (status, _) = gmx.send("POST", "/wallets/order", order).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    gmx.restart_as(with_ethereum);
    let view = gmx.until(read).await;
    assert_eq!(view["wallets"][0]["name"], "Cold storage");
    assert_eq!(
        (&view["wallets"][0]["place"], &view["wallet"]["place"]),
        (&json!(0), &json!(1))
    );
    // Nothing that is measured for the monitoring names a wallet.
    assert_eq!(
        figure(&gmx.state, "quant_crypto_positions").await,
        Some(0.0)
    );

    let gone = json!({ "keep_history": false });
    let (status, answer) = gmx
        .send("POST", "/wallets/wallet/remove", gone.clone())
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(answer["error"]
        .as_str()
        .unwrap()
        .contains("stays on the list"));
    let path = format!("/wallets/{id}/remove");
    let (status, view) = gmx.send("POST", &path, gone.clone()).await;
    assert_eq!((status, len(&view["wallets"])), (StatusCode::OK, 0));
    assert_eq!(gmx.send("POST", &path, gone).await.0, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_network_that_does_not_answer_is_named_and_leaves_a_gap() {
    let gmx = begin(with_history).await;
    // The same files with Ethereum turned on, which is silent from the start.
    gmx.gmx.ethereum_down.store(true, Ordering::Relaxed);
    let mut gmx = gmx;
    gmx.restart_as(with_ethereum);
    let read = |view: &Value| view["wallet"]["updated_at"].is_i64();
    let view = gmx.until(read).await;
    assert_eq!(view["wallet"]["networks"][1]["state"], "silent");
    near(&view["wallet"]["value"], 1_009.0);
    // This value is too small, so nobody writes it down.
    let before = len(&gmx.history("wallet").await["points"]);
    balances::note(&gmx.state).await.unwrap();
    assert_eq!(len(&gmx.history("wallet").await["points"]), before);

    gmx.gmx.ethereum_down.store(false, Ordering::Relaxed);
    gmx.restart_as(with_ethereum);
    let view = gmx.until(read).await;
    assert_eq!(view["wallet"]["networks"][1]["state"], "counted");
    near(&view["wallet"]["value"], 1_009.0 + 2_500.0);
}

#[tokio::test]
async fn an_error_of_a_node_does_not_repeat_whose_wallet_it_was() {
    // Nodes like to answer with the question, and what comes of it goes to the log.
    let repeat = |Json(call): Json<Value>| async move {
        Json(json!({ "error": { "code": -32000, "message": call.to_string() } }))
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().route("/key-of-the-operator", post(repeat));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let wallet = FRIEND.to_lowercase();
    for (address, reason) in [
        (format!("{address}/key-of-the-operator"), "-32000"),
        (format!("{address}/nothing-of-the-operator"), "404"),
        ("http://127.0.0.1:9/of-the-operator".into(), "error sending"),
    ] {
        let node = Node::new("Ethereum", address).unwrap();
        let friend = format!("0x{wallet}").parse().unwrap();
        let tokens = std::iter::empty();
        let answer = node.balances(&friend, tokens, &Block::newest()).await;
        let error = format!("{:#}", answer.unwrap_err());
        assert!(error.contains(reason), "{error}");
        assert!(!error.to_lowercase().contains(&wallet[..8]) && !error.contains("operator"));
    }
}

#[tokio::test]
async fn the_history_of_a_wallet_goes_with_it_or_waits_for_it() {
    let gmx = begin(with_ethereum).await;
    let connect = || async {
        let wish = json!({ "address": format!("0x{FRIEND}"), "name": "Savings" });
        let (status, view) = gmx.send("POST", "/wallets", wish).await;
        assert_eq!(status, StatusCode::OK, "{view}");
        view["wallets"][0]["id"].as_str().unwrap().to_owned()
    };
    let remove = |id: String, keep: bool| {
        let (gmx, path) = (&gmx, format!("/wallets/{id}/remove"));
        async move {
            let body = json!({ "keep_history": keep });
            assert_eq!(gmx.send("POST", &path, body).await.0, StatusCode::OK);
        }
    };
    gmx.until_history("wallet", 1).await;
    let id = connect().await;
    let first = gmx.until_history(&id, 1).await;
    near(&first["points"][0]["value"], 3_000.0);
    let both = gmx.until_history("real", 1).await;
    near(&both["points"][0]["value"], 3_509.0 + 3_000.0);

    remove(id.clone(), true).await;
    assert_eq!(gmx.history(&id).await["points"], first["points"]);
    let again = connect().await;
    assert_eq!(again, id);
    remove(id.clone(), false).await;
    balances::note(&gmx.state).await.unwrap();
    assert_eq!(len(&gmx.history(&id).await["points"]), 0);
    let alone = gmx.until_history("real", 1).await;
    near(&alone["points"][0]["value"], 3_509.0);
    assert_ne!(connect().await, id);
}

#[tokio::test]
async fn only_so_many_wallets_can_be_connected() {
    let gmx = begin(with_history).await;
    for n in 1..=21 {
        let wish = json!({ "address": format!("0x{n:040}"), "name": format!("Number {n}") });
        let (status, answer) = gmx.send("POST", "/wallets", wish).await;
        if n <= 20 {
            assert_eq!(status, StatusCode::OK, "{answer}");
        } else {
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
            assert!(answer["error"].as_str().unwrap().contains("at most 20"));
        }
    }
}

impl Fixture {
    async fn history(&self, account: &str) -> Value {
        let path = format!("/balances/{account}?range=day");
        let (status, history) = self.send("GET", &path, json!(null)).await;
        assert_eq!(status, StatusCode::OK, "{history}");
        history
    }

    async fn until_history(&self, account: &str, points: usize) -> Value {
        for _ in 0..400 {
            balances::note(&self.state).await.unwrap();
            let history = self.history(account).await;
            if history["points"].as_array().unwrap().len() >= points {
                return history;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("no history: {}", self.history(account).await);
    }
}

#[tokio::test]
async fn writes_down_what_every_account_is_worth() {
    let mut gmx = begin(with_history).await;
    let wallet = gmx.until_history("wallet", 1).await;
    let point = &wallet["points"][0];
    near(&point["value"], 1_009.0);
    near(&point["exposure"]["long"], 1_000.0);
    near(&point["exposure"]["without_stop"], 1_000.0);
    assert_eq!(point["worked_out"], false);
    assert_eq!(wallet["since"], point["at"]);
    near(&wallet["highest"]["value"], 1_009.0);
    near(
        &gmx.until_history("real", 1).await["points"][0]["value"],
        1_009.0,
    );

    // Six strategies with $5,000 each, and $25,000 by hand. The strategies trade right away, so
    // they have paid a little.
    let play = gmx.until_history("play", 1).await;
    let value = play["points"][0]["value"].as_f64().unwrap();
    assert!((54_800.0..=55_000.1).contains(&value), "{value}");
    assert!(play["moves"].as_array().unwrap().is_empty());

    // Another look within the same five minutes, and one after a restart, write nothing new.
    balances::note(&gmx.state).await.unwrap();
    gmx.state = with_history(&gmx.folder, &gmx.address);
    gmx.until(|view| view["wallet"]["updated_at"].is_i64())
        .await;
    balances::note(&gmx.state).await.unwrap();
    let again = gmx.history("gmx").await;
    assert!(again["points"].as_array().unwrap().len() <= 2, "{again}");
    assert!(again["moves"].as_array().unwrap().is_empty());
    let last = "quant_crypto_history_last_timestamp_seconds";
    let now = chrono::Utc::now().timestamp() as f64;
    assert!(figure(&gmx.state, last).await.unwrap() > now - 60.0);
}

#[tokio::test]
async fn money_that_the_owner_moves_is_written_down_as_such() {
    let mut gmx = begin(with_history).await;
    gmx.until_history("wallet", 1).await;
    // As if that had been an hour ago. Then $100 comes in while this server is off.
    let file = rusqlite::Connection::open(gmx.folder.path().join("history.db")).unwrap();
    let earlier = "UPDATE lines SET at = at - 3600000";
    file.execute(earlier, []).unwrap();
    gmx.gmx.dollars.store(109_000_000, Ordering::Relaxed);
    gmx.state = with_history(&gmx.folder, &gmx.address);
    let history = gmx.until_history("wallet", 2).await;
    near(&history["points"][1]["value"], 1_109.0);
    assert_eq!(history["moves"].as_array().unwrap().len(), 1);
    near(&history["moves"][0]["amount"], 100.0);
    assert_eq!(history["moves"][0]["at"], history["points"][1]["at"]);
}

#[tokio::test]
async fn what_happened_before_the_first_line_comes_from_the_books_or_not_at_all() {
    let mut gmx = started().await;
    let order = wish("first-trade", "long", 10_000.0, 3.0);
    let (status, _) = gmx.send("POST", "/positions", order).await;
    assert_eq!(status, StatusCode::OK);
    // As if the position had been closed an hour ago, after an hour.
    gmx.send("POST", "/positions/first-trade/close", json!(null))
        .await;
    let file = rusqlite::Connection::open(gmx.folder.path().join("crypto.db")).unwrap();
    let hour = 3_600_000;
    file.execute(
        "UPDATE trades SET opened_at = opened_at - ?1, closed_at = closed_at - ?2",
        [2 * hour, hour],
    )
    .unwrap();
    let cash: f64 = file
        .query_row("SELECT cash FROM account", [], |row| row.get(0))
        .unwrap();
    gmx.state = with_history(&gmx.folder, &gmx.address);
    let history = gmx.until_history("gmx", 3).await;
    let points = history["points"].as_array().unwrap();
    // At the beginning of the trade, every five minutes after its end, and the first real line.
    assert!((13..=15).contains(&points.len()), "{}", points.len());
    near(&points[0]["value"], 25_000.0);
    near(&points[1]["value"], cash);
    assert_eq!(
        (&points[0]["gap"], &points[1]["gap"]),
        (&json!(false), &json!(true))
    );
    assert_eq!(points[1]["worked_out"], true);
    let newest = &points[points.len() - 1];
    assert_eq!(newest["worked_out"], false);
    assert_eq!(history["since"], newest["at"]);
    assert_eq!(gmx.history("nobody").await["points"], json!([]));
}

#[tokio::test]
async fn only_somebody_with_the_key_can_read_the_history() {
    let gmx = begin(with_history).await;
    for path in ["balances/wallet?range=day", "stops"] {
        let request = Request::builder()
            .uri(format!("/api/v1/crypto/{path}"))
            .body(Body::empty())
            .unwrap();
        let answer = build_router(gmx.state.clone()).oneshot(request).await;
        assert_eq!(answer.unwrap().status(), StatusCode::UNAUTHORIZED);
    }
    let (status, _) = gmx
        .send("GET", "/balances/wallet?range=year", json!(null))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}
