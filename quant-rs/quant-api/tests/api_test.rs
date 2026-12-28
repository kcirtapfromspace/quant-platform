use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
    response::Response,
};
use chrono::{Duration, TimeZone, Utc};
use http_body_util::BodyExt;
use quant_data::{MarketDataStore, OhlcvRecord};
use quant_oms::{
    Order, OrderSide, OrderStatus, OrderType, Position, SqliteStateStore, TimeInForce,
};
use serde_json::{json, Value};
use tempfile::TempDir;
use tower::ServiceExt;

const API_KEY: &str = "test-api-key";

struct TestFixture {
    _tmp: TempDir,
    state: Arc<quant_api::AppState>,
}

impl TestFixture {
    fn seeded() -> Self {
        let tmp = TempDir::new().unwrap();
        let market_db = tmp.path().join("market.duckdb");
        let oms_db = tmp.path().join("oms.sqlite");
        let metrics_file = tmp.path().join("metrics.prom");
        let results_dir = tmp.path().join("backtests");
        let run_dir = results_dir.join("run-001");

        seed_market_data(&market_db);
        seed_oms_data(&oms_db);
        std::fs::write(
            &metrics_file,
            "quant_max_drawdown 0.1234\nquant_rolling_vol_30d 0.1875\n",
        )
        .unwrap();
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::write(
            run_dir.join("results.json"),
            serde_json::to_vec(&json!({
                "symbol": "AAPL",
                "sharpe_ratio": 1.42,
                "max_drawdown": 0.1234,
                "total_return": 0.311,
            }))
            .unwrap(),
        )
        .unwrap();

        let state = quant_api::AppState::new_with_key(
            market_db.to_string_lossy().into_owned(),
            Some(oms_db.to_string_lossy().into_owned()),
            metrics_file.to_string_lossy().into_owned(),
            results_dir.to_string_lossy().into_owned(),
            Some(API_KEY.to_string()),
        );

        Self { _tmp: tmp, state }
    }

    fn auth_only() -> Self {
        let tmp = TempDir::new().unwrap();
        let metrics_file = tmp.path().join("metrics.prom");
        let results_dir = tmp.path().join("backtests");
        std::fs::create_dir_all(&results_dir).unwrap();
        std::fs::write(&metrics_file, "").unwrap();

        let state = quant_api::AppState::new_with_key(
            ":memory:",
            None,
            metrics_file.to_string_lossy().into_owned(),
            results_dir.to_string_lossy().into_owned(),
            Some(API_KEY.to_string()),
        );

        Self { _tmp: tmp, state }
    }
}

fn seed_market_data(path: &std::path::Path) {
    let store = MarketDataStore::open(path).unwrap();
    let end = chrono::Local::now().date_naive();
    let start = end - Duration::days(279);

    let aapl: Vec<OhlcvRecord> = (0..280)
        .map(|idx| {
            let date = start + Duration::days(idx as i64);
            let base = 150.0 + idx as f64 * 0.35;
            OhlcvRecord {
                symbol: "AAPL".to_string(),
                date,
                open: base,
                high: base + 1.5,
                low: base - 1.0,
                close: base + 0.8,
                volume: 1_000_000.0 + idx as f64 * 2500.0,
                adj_close: base + 0.8,
            }
        })
        .collect();

    let msft = OhlcvRecord {
        symbol: "MSFT".to_string(),
        date: end,
        open: 410.0,
        high: 414.0,
        low: 408.5,
        close: 412.25,
        volume: 875_000.0,
        adj_close: 412.25,
    };

    let mut all = aapl;
    all.push(msft);
    store.upsert(&all).unwrap();
}

fn seed_oms_data(path: &std::path::Path) {
    let store = SqliteStateStore::new(path).unwrap();

    let mut order = Order::new("AAPL", OrderSide::Buy, 25.0, OrderType::Limit);
    order.id = "ord-aapl-001".to_string();
    order.limit_price = Some(182.5);
    order.avg_fill_price = 183.1;
    order.filled_quantity = 25.0;
    order.status = OrderStatus::Filled;
    order.time_in_force = TimeInForce::Day;
    order.created_at = Utc
        .with_ymd_and_hms(2026, 3, 27, 14, 0, 0)
        .single()
        .unwrap();
    order.updated_at = Utc
        .with_ymd_and_hms(2026, 3, 27, 14, 1, 0)
        .single()
        .unwrap();
    store.save_order(&order).unwrap();

    let mut position = Position::new("AAPL");
    position.quantity = 25.0;
    position.avg_cost = 180.0;
    position.market_price = 183.1;
    store.save_position(&position).unwrap();
    store.save_metadata("cash", "0").unwrap();
}

async fn json_response(
    state: Arc<quant_api::AppState>,
    uri: &str,
    api_key: Option<&str>,
) -> (StatusCode, Value) {
    let response = send_request(state, uri, api_key).await;
    let status = response.status();
    let json = body_json(response.into_body()).await;
    (status, json)
}

async fn send_request(
    state: Arc<quant_api::AppState>,
    uri: &str,
    api_key: Option<&str>,
) -> Response {
    let mut builder = Request::builder().uri(uri);
    if let Some(api_key) = api_key {
        builder = builder.header("X-API-Key", api_key);
    }

    quant_api::build_router(state)
        .oneshot(builder.body(Body::empty()).unwrap())
        .await
        .unwrap()
}

async fn body_json(body: Body) -> Value {
    let bytes = body.collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

fn assert_order_shape(order: &Value) {
    assert_eq!(order["id"], "ord-aapl-001");
    assert_eq!(order["symbol"], "AAPL");
    assert_eq!(order["side"], "buy");
    assert_eq!(order["type"], "limit");
    assert_eq!(order["status"], "filled");
    assert_eq!(order["quantity"], 25.0);
    assert_eq!(order["filledQuantity"], 25.0);
    assert_eq!(order["limitPrice"], 182.5);
    assert_eq!(order["fillPrice"], 183.1);
    assert!(order["createdAt"].as_i64().is_some());
    // This reconciled aggregate has no execution records.
    assert_eq!(order.get("filledAt"), Some(&Value::Null));
    assert_eq!(order.get("commission"), Some(&Value::Null));
}

#[tokio::test]
async fn health_returns_public_status_payload() {
    let fixture = TestFixture::auth_only();
    let (status, json) = json_response(fixture.state, "/health", None).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["status"], "ok");
    assert_eq!(json["service"], "quant-api");
    assert!(json["version"].as_str().is_some());
}

const PROTECTED: [&str; 14] = [
    "/metrics",
    "/api/v1/portfolio",
    "/api/v1/portfolio/history",
    "/api/v1/orders",
    "/api/v1/risk",
    "/api/v1/risk/snapshot",
    "/api/v1/signals",
    "/api/v1/strategies",
    "/api/v1/history/AAPL",
    "/api/v1/backtest/latest",
    "/api/v1/market/quotes",
    "/api/v1/market/ohlcv?symbol=AAPL&interval=5m",
    "/api/v1/watchlist",
    "/ws",
];

#[tokio::test]
async fn api_routes_and_websocket_need_the_key() {
    let fixture = TestFixture::seeded();

    for uri in PROTECTED {
        for key in [None, Some("wrong-key"), Some("")] {
            let response = send_request(fixture.state.clone(), uri, key).await;
            assert_eq!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "{uri} with {key:?}"
            );
        }
        let response = send_request(fixture.state.clone(), uri, Some(API_KEY)).await;
        assert_ne!(response.status(), StatusCode::UNAUTHORIZED, "{uri}");
    }
}

#[tokio::test]
async fn a_key_in_the_url_is_not_accepted() {
    let fixture = TestFixture::auth_only();

    for path in ["/ws", "/api/v1/orders"] {
        let uri = format!("{path}?api_key={API_KEY}");
        let response = send_request(fixture.state.clone(), &uri, None).await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
    }
}

#[tokio::test]
async fn nothing_is_served_when_the_server_has_no_key() {
    for configured in [None, Some(String::new())] {
        let state = quant_api::AppState::new_with_key(":memory:", None, "", "", configured.clone());
        for key in [None, Some(""), Some(API_KEY)] {
            let response = send_request(state.clone(), "/api/v1/orders", key).await;
            assert_eq!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "server key {configured:?}, client key {key:?}"
            );
        }
    }
}

/// Over a real connection, as a browser does it: the key is a subprotocol, and the answer
/// must name one that the browser offered.
#[tokio::test]
async fn websocket_takes_the_key_as_a_subprotocol() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let fixture = TestFixture::auth_only();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = quant_api::build_router(fixture.state.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    for (offered, status) in [
        (format!("quant, api-key.{API_KEY}"), "101"),
        ("quant, api-key.wrong-key".to_string(), "401"),
        ("quant".to_string(), "401"),
    ] {
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        let request = format!(
            "GET /ws HTTP/1.1\r\nHost: {address}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\
             Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Protocol: {offered}\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buffer = [0; 1024];
        let read = stream.read(&mut buffer).await.unwrap();
        let answer = String::from_utf8_lossy(&buffer[..read]).to_lowercase();

        assert!(
            answer.starts_with(&format!("http/1.1 {status} ")),
            "{offered}: {answer}"
        );
        assert_eq!(
            answer.contains("sec-websocket-protocol: quant\r\n"),
            status == "101",
            "{answer}"
        );
    }
}

#[tokio::test]
async fn portfolio_returns_positions_and_weights() {
    let fixture = TestFixture::seeded();
    let (status, json) = json_response(fixture.state, "/api/v1/portfolio", Some(API_KEY)).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["n_positions"], 1);
    assert_eq!(json["cash"], 0.0);
    assert!(json["portfolio_value"].as_f64().unwrap() > 0.0);

    let positions = json["positions"].as_array().unwrap();
    assert_eq!(positions.len(), 1);
    assert_eq!(positions[0]["symbol"], "AAPL");
    assert_eq!(positions[0]["quantity"], 25.0);
    assert_eq!(positions[0]["avg_cost"], 180.0);
    assert!(positions[0]["weight"].as_f64().unwrap() > 0.99);
}

#[tokio::test]
async fn orders_returns_recent_oms_rows() {
    let fixture = TestFixture::seeded();
    let (status, json) = json_response(fixture.state, "/api/v1/orders", Some(API_KEY)).await;

    assert_eq!(status, StatusCode::OK);
    let orders = json.as_array().unwrap();
    assert_eq!(orders.len(), 1);
    assert_order_shape(&orders[0]);
}

#[tokio::test]
async fn risk_returns_metrics_and_prometheus_gauges() {
    let fixture = TestFixture::seeded();
    let (status, json) = json_response(fixture.state, "/api/v1/risk", Some(API_KEY)).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["n_long"], 1);
    assert_eq!(json["n_short"], 0);
    assert_eq!(json["max_drawdown"], 0.1234);
    assert_eq!(json["rolling_vol_30d"], 0.1875);
    assert!(json["gross_exposure"].as_f64().unwrap() > 0.0);
    assert!(json["portfolio_value"].as_f64().unwrap() > 0.0);
}

#[tokio::test]
async fn signals_returns_ranked_signal_views() {
    let fixture = TestFixture::seeded();
    let (status, json) = json_response(fixture.state, "/api/v1/signals", Some(API_KEY)).await;

    assert_eq!(status, StatusCode::OK);
    let signals = json.as_array().unwrap();
    assert!(!signals.is_empty());
    assert_eq!(signals[0]["symbol"], "AAPL");
    assert!(signals[0]["combined_target"].as_f64().is_some());
    assert!(signals[0]["rsi"].as_f64().is_some());
    assert!(signals[0]["momentum_confidence"].as_f64().is_some());
}

#[tokio::test]
async fn market_quotes_returns_latest_bar_per_symbol() {
    let fixture = TestFixture::seeded();
    let (status, json) = json_response(fixture.state, "/api/v1/market/quotes", Some(API_KEY)).await;

    assert_eq!(status, StatusCode::OK);
    let quotes = json.as_array().unwrap();
    assert_eq!(quotes.len(), 2);
    assert_eq!(quotes[0]["symbol"], "AAPL");
    assert_eq!(quotes[1]["symbol"], "MSFT");
    assert!(quotes.iter().all(|quote| quote["date"].as_str().is_some()));
}

#[tokio::test]
async fn backtest_latest_returns_latest_results_fixture() {
    let fixture = TestFixture::seeded();
    let (status, json) =
        json_response(fixture.state, "/api/v1/backtest/latest", Some(API_KEY)).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["symbol"], "AAPL");
    assert_eq!(json["sharpe_ratio"], 1.42);
    assert_eq!(json["max_drawdown"], 0.1234);
}

#[tokio::test]
async fn backtest_latest_returns_not_found_when_results_are_missing() {
    let fixture = TestFixture::auth_only();
    let (status, json) =
        json_response(fixture.state, "/api/v1/backtest/latest", Some(API_KEY)).await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json["error"], "no backtest results found");
}

#[tokio::test]
async fn risk_snapshot_uses_frontend_camel_case_shape() {
    let fixture = TestFixture::seeded();
    let (status, json) = json_response(fixture.state, "/api/v1/risk/snapshot", Some(API_KEY)).await;

    assert_eq!(status, StatusCode::OK);
    assert!(json.get("maxDrawdown").is_some());
    assert!(json.get("circuitBreakerArmed").is_some());
    assert!(json.get("positionLimitUtilization").is_some());
}

#[tokio::test]
async fn ohlcv_and_watchlist_routes_match_frontend_contract() {
    let fixture = TestFixture::seeded();

    let (watchlist_status, watchlist_json) =
        json_response(fixture.state.clone(), "/api/v1/watchlist", Some(API_KEY)).await;
    assert_eq!(watchlist_status, StatusCode::OK);
    let watchlist = watchlist_json.as_array().unwrap();
    assert_eq!(watchlist.first().unwrap(), "AAPL");
    assert!(watchlist.iter().any(|symbol| symbol == "MSFT"));

    let (ohlcv_status, ohlcv_json) = json_response(
        fixture.state,
        "/api/v1/market/ohlcv?symbol=AAPL&interval=5m",
        Some(API_KEY),
    )
    .await;
    assert_eq!(ohlcv_status, StatusCode::OK);
    let bars = ohlcv_json.as_array().unwrap();
    assert!(!bars.is_empty());
    assert!(bars[0]["time"].as_i64().is_some());
    assert!(bars[0]["open"].as_f64().is_some());
    assert!(bars[0]["close"].as_f64().is_some());
}

#[tokio::test]
async fn risk_and_portfolio_use_the_same_nav_and_persisted_halt() {
    let fixture = TestFixture::seeded();
    let store = SqliteStateStore::new(fixture.state.oms_db_path.as_ref().unwrap()).unwrap();
    store
        .save_metadata_batch(&[
            ("cash", "5422.5".into()),
            ("risk_session", Utc::now().date_naive().to_string()),
            ("risk_capital_budget", "10000".into()),
            ("risk_peak_nav", "11000".into()),
            ("risk_last_nav", "10000".into()),
            ("risk_day_start_nav", "10500".into()),
            ("risk_halted", "daily".into()),
            ("risk_max_drawdown", "0.11".into()),
            ("risk_max_drawdown_limit", "0.12".into()),
            ("risk_daily_halt_limit", "-0.03".into()),
            ("risk_updated_at", Utc::now().to_rfc3339()),
        ])
        .unwrap();
    let get = |uri| json_response(fixture.state.clone(), uri, Some(API_KEY));
    let (_, a) = get("/api/v1/portfolio").await;
    assert_eq!(a["cash"], 5422.5);
    assert_eq!(a["portfolio_value"], 10000.0);
    assert_eq!(a["positions"][0]["weight"], 0.45775);
    let (_, b) = get("/api/v1/risk").await;
    assert_eq!(b["max_drawdown"], 0.11);
    assert_eq!(b["net_exposure_pct"], 0.45775);
    assert_eq!(b["gross_exposure_pct"], 0.45775);
    assert_eq!(b["portfolio_value"], a["portfolio_value"]);
    let (_, c) = get("/api/v1/risk/snapshot").await;
    assert_eq!(c["source"], "oms");
    assert_eq!(c["dataStatus"], "available");
    assert_eq!(c["drawdownLimit"], 0.12);
    assert_eq!(c["dailyHaltLimit"], -0.03);
    assert!((c["drawdown"].as_f64().unwrap() - 1000.0 / 11000.0).abs() < 1e-12);
    assert_eq!(c["haltReason"], "daily");
    assert_eq!(c["circuitBreakerArmed"], true);
    assert_eq!(c["var95"], Value::Null);
    assert_eq!(c["var99"], Value::Null);
    assert_eq!(c["positionLimitUtilization"][0]["utilization"], 4.5775);
    assert_eq!(c["since"], Value::Null);
    assert_eq!(c["startValue"], Value::Null);
    store.save_metadata("risk_initial_nav", "9800").unwrap();
    store.save_metadata("program_since", "2026-03-30").unwrap();
    let (_, started) = get("/api/v1/risk/snapshot").await;
    assert_eq!(started["since"], "2026-03-30");
    assert_eq!(started["startValue"], 9800.0);
    assert_eq!(started["lastValue"], 10000.0);
    store.save_metadata("risk_halted", "none").unwrap();
    let (_, bad) = get("/api/v1/risk/snapshot").await;
    assert_eq!(bad["circuitBreakerArmed"], Value::Null);
    assert_eq!(bad["dataStatus"], "invalid");
    store.save_metadata("risk_day_start_nav", "10000").unwrap();
    let (_, fresh) = get("/api/v1/risk/snapshot").await;
    assert_eq!(fresh["circuitBreakerArmed"], false);
    assert_eq!(fresh["dailyReturn"], 0.0);
    store.save_metadata("risk_capital_budget", "5000").unwrap();
    let (_, limited) = get("/api/v1/risk/snapshot").await;
    assert_eq!(limited["positionLimitUtilization"][0]["utilization"], 9.155);
    // Newly generated files for an old simulated session must not look current.
    store.save_metadata("risk_session", "2020-01-02").unwrap();
    let (_, historical) = get("/api/v1/risk/snapshot").await;
    assert_eq!(historical["dataStatus"], "stale");
    assert_eq!(historical["circuitBreakerArmed"], Value::Null);
    assert_eq!(historical["marketSession"], "2020-01-02");
    store
        .save_metadata("risk_session", &Utc::now().date_naive().to_string())
        .unwrap();
    store
        .save_metadata("risk_updated_at", "2020-01-02T00:05:00Z")
        .unwrap();
    let (_, d) = get("/api/v1/risk/snapshot").await;
    assert_eq!(d["dataStatus"], "stale");
    assert_eq!(d["circuitBreakerArmed"], Value::Null);
}

#[tokio::test]
async fn unreadable_books_are_told_apart_from_none() {
    let fixture = TestFixture::seeded();
    let source = || async {
        let state = fixture.state.clone();
        let (status, json) = json_response(state, "/api/v1/risk/snapshot", Some(API_KEY)).await;
        assert_eq!(status, StatusCode::OK);
        (json["source"].clone(), json["circuitBreakerArmed"].clone())
    };
    let path = fixture.state.oms_db_path.as_ref().unwrap();
    std::fs::write(
        path,
        "not a database, and long enough to look like one".repeat(40),
    )
    .unwrap();
    assert_eq!(source().await, ("unreadable".into(), Value::Null));
    std::fs::remove_file(path).unwrap();
    assert_eq!(source().await, ("metrics".into(), Value::Null));
}

#[tokio::test]
async fn missing_risk_does_not_report_a_safe_or_flat_portfolio() {
    let fixture = TestFixture::auth_only();
    let (status, risk) = json_response(
        fixture.state.clone(),
        "/api/v1/risk/snapshot",
        Some(API_KEY),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(risk["dataStatus"], "unavailable");
    for key in [
        "var95",
        "var99",
        "drawdown",
        "maxDrawdown",
        "circuitBreakerArmed",
        "drawdownLimit",
        "cashWeight",
    ] {
        assert_eq!(risk.get(key), Some(&Value::Null));
    }
    let (status, _) = json_response(fixture.state, "/api/v1/portfolio", Some(API_KEY)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn legacy_book_without_cash_keeps_positions_but_nav_and_weights_are_unknown() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("positions.sqlite");
    let store = SqliteStateStore::new(&db).unwrap();
    let mut p = Position::new("TEST");
    p.quantity = 3.0;
    p.avg_cost = 9.0;
    p.market_price = 10.0;
    store.save_position(&p).unwrap();
    let state = quant_api::AppState::new_with_key(
        ":memory:",
        Some(db.to_string_lossy().into_owned()),
        "",
        "",
        Some(API_KEY.into()),
    );
    let (_, view) = json_response(state, "/api/v1/portfolio", Some(API_KEY)).await;
    assert_eq!(view["cash"], Value::Null);
    assert_eq!(view["portfolio_value"], Value::Null);
    assert_eq!(view["positions"][0]["weight"], Value::Null);
    assert_eq!(view["positions"][0]["market_value"], 30.0);
}

#[tokio::test]
async fn monitoring_token_is_scoped_and_an_unavailable_file_never_fabricates_metrics() {
    let mut fixture = TestFixture::auth_only();
    Arc::get_mut(&mut fixture.state).unwrap().metrics_token = Some("scrape-only".into());
    let path = fixture.state.metrics_file.clone();
    let read = |uri: &str| {
        quant_api::build_router(fixture.state.clone()).oneshot(
            Request::builder()
                .uri(uri)
                .header("Authorization", "Bearer scrape-only")
                .body(Body::empty())
                .unwrap(),
        )
    };
    assert_eq!(
        read("/api/v1/portfolio").await.unwrap().status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        read("/metrics").await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    std::fs::write(&path, "quant_max_drawdown 0.04\n").unwrap();
    let response = read("/metrics").await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["cache-control"], "no-store");
    assert_eq!(
        response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .as_ref(),
        b"quant_max_drawdown 0.04\n"
    );
    std::fs::write(&path, "quant_max_drawdown 0.04\nunrelated file").unwrap();
    assert_eq!(
        read("/metrics").await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}
