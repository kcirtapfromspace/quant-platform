//! The account and live prices, with a server that answers like Alpaca.

use std::{sync::Arc, time::Duration};

use axum::{
    body::Body,
    extract::RawQuery,
    http::{HeaderMap, Method, Request, StatusCode, Uri},
    Json, Router,
};
use http_body_util::BodyExt;
use quant_api::{alpaca::Alpaca, live, AppState};
use quant_data::{MarketDataStore, OhlcvRecord};
use serde_json::{json, Value};
use tower::ServiceExt;

const API_KEY: &str = "test-api-key";

/// Answers of the real service, shortened. It writes most amounts as text.
async fn alpaca(
    method: Method,
    uri: Uri,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    assert_eq!(method, Method::GET, "this must never change anything");
    if headers["apca-api-key-id"] != "key" || headers["apca-api-secret-key"] != "secret" {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"message": "forbidden."})),
        );
    }
    let query = query.unwrap_or_default();
    let answer = match uri.path() {
        "/clock" => json!({
            "timestamp": "2026-12-29T19:00:00.393092527-05:00",
            "is_open": false,
            "next_open": "2026-12-30T09:30:00-05:00",
            "next_close": "2026-12-30T16:00:00-05:00",
        }),
        "/account" => json!({
            "id": "secret-id", "account_number": "secret-number", "status": "ACTIVE",
            "equity": "110000", "last_equity": "112000.0", "cash": "88000.5",
            "buying_power": "390387.15", "trading_blocked": false, "account_blocked": false,
            "trade_suspended_by_user": false,
        }),
        "/positions" => json!([
            position("AMD", "10", "5500", "500", "-120.5"),
            position("NVDA", "-100", "-16500", "-1500", "20"),
        ]),
        "/orders" => {
            assert_eq!(query, "status=all&direction=desc&limit=100");
            json!([
                {
                    "id": "order-2", "symbol": "AMD", "side": "buy", "type": "market",
                    "order_type": "market", "notional": "500", "qty": null, "filled_qty": "1.25",
                    "filled_avg_price": "400.1", "limit_price": null, "status": "partially_filled",
                    "created_at": "2026-12-29T15:00:00.5Z", "filled_at": "2026-12-29T15:00:01Z",
                },
                {
                    "id": "order-1", "symbol": "ORCL", "side": "buy", "type": "limit",
                    "order_type": "limit", "notional": null, "qty": "59.464542208",
                    "filled_qty": "0", "filled_avg_price": null, "limit_price": "138.32",
                    "status": "canceled", "created_at": "2026-04-01T20:05:26.488175Z",
                    "filled_at": null,
                },
            ])
        }
        "/account/portfolio/history" => json!({
            "timestamp": [1774656000, 1774915200, 1798149600],
            "equity": [100000.0, 125000.0, null],
            "base_value": 100000.0,
        }),
        "/calendar" => {
            assert_eq!(query, "start=2026-12-24&end=2026-12-29");
            json!([
                {"date": "2026-12-24", "open": "09:30", "close": "13:00"},
                {"date": "2026-12-28", "open": "09:30", "close": "16:00"},
                {"date": "2026-12-29", "open": "09:30", "close": "16:00"},
            ])
        }
        "/stocks/snapshots" => {
            // The stocks of the store and of the account, without the one it cannot understand.
            assert_eq!(query, "feed=iex&symbols=AAPL,AMD,NVDA");
            let bar = |day: &str, close: f64| json!({"t": format!("{day}T05:00:00Z"), "o": 1.0, "h": 200.0, "l": 0.5, "c": close, "v": 5});
            json!({
                "AAPL": {
                    "latestTrade": {"p": 150.5, "t": "2026-12-29T20:59:58Z"},
                    "latestQuote": {"bp": 150.0, "ap": 151.0},
                    "minuteBar": null,
                    "dailyBar": bar("2026-12-29", 150.5),
                    "prevDailyBar": bar("2026-12-28", 149.0),
                },
                "NVDA": null,
            })
        }
        "/stocks/bars" => {
            assert!(query.starts_with("feed=sip&symbols=IBM%2CNFLX&timeframe=1"));
            let bar = |start: &str, close: f64| json!({"t": start, "o": 1.0, "h": 1.0, "l": 1.0, "c": close, "v": 5, "n": 1, "vw": 1.0});
            if query.contains("timeframe=1Hour") {
                assert!(query.contains("adjustment=split"));
                json!({"next_page_token": null, "bars": {"NFLX": [
                    // Before the market opens, in its first hour, and after it has closed.
                    bar("2026-12-24T13:00:00Z", 92.0), bar("2026-12-24T14:00:00Z", 93.0),
                    bar("2026-12-24T21:00:00Z", 94.0),
                ]}})
            } else if query.contains("adjustment=raw") {
                json!({"next_page_token": null, "bars": {"NFLX": [
                    bar("2025-11-14T05:00:00Z", 1112.17), bar("2025-11-17T05:00:00Z", 110.29),
                ]}})
            } else if query.contains("page_token=bmV4dA%3D%3D") {
                json!({"next_page_token": null, "bars": {"NFLX": [bar("2025-11-17T05:00:00Z", 110.29)]}})
            } else {
                json!({"next_page_token": "bmV4dA==", "bars": {"NFLX": [bar("2025-11-14T05:00:00Z", 111.22)]}})
            }
        }
        path => panic!("unexpected request for {path}"),
    };
    (StatusCode::OK, Json(answer))
}

fn position(symbol: &str, qty: &str, value: &str, gain: &str, today: &str) -> Value {
    json!({
        "symbol": symbol, "qty": qty, "avg_entry_price": "150", "current_price": "165",
        "market_value": value, "unrealized_pl": gain, "unrealized_intraday_pl": today,
    })
}

struct Fixture {
    _tmp: tempfile::TempDir,
    state: Arc<AppState>,
}

async fn started(secret: &str) -> Fixture {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, Router::new().fallback(alpaca)).await });

    let tmp = tempfile::TempDir::new().unwrap();
    let path = tmp.path().join("market.duckdb");
    let path = path.to_str().unwrap();
    let store = MarketDataStore::open(path).unwrap();
    for symbol in ["AAPL", "BRK-B"] {
        let bar = OhlcvRecord {
            symbol: symbol.to_string(),
            date: "2026-12-24".parse().unwrap(),
            open: 1.0,
            high: 1.0,
            low: 1.0,
            close: 1.0,
            volume: 1.0,
            adj_close: 1.0,
        };
        store.upsert(&[bar]).unwrap();
    }
    drop(store);

    let state = AppState::new_with_key(path, None, "", "", Some(API_KEY.to_string()));
    let reader = Alpaca::new("key", secret, &url, &url).unwrap();
    live::start(state.clone(), reader);
    Fixture { _tmp: tmp, state }
}

async fn ask(state: &Arc<AppState>, path: &str) -> Value {
    let request = Request::get(path).header("X-API-Key", API_KEY);
    let answer = quant_api::build_router(state.clone())
        .oneshot(request.body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(answer.status(), StatusCode::OK);
    let bytes = answer.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

async fn ask_until(state: &Arc<AppState>, path: &str, ready: fn(&Value) -> bool) -> Value {
    for _ in 0..500 {
        let answer = ask(state, path).await;
        if ready(&answer) {
            return answer;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("{path} never got ready");
}

async fn metrics(state: &Arc<AppState>) -> String {
    use axum::response::IntoResponse;
    let answer = live::metrics(axum::extract::State(state.clone())).await;
    let body = answer.into_response().into_body();
    String::from_utf8(body.collect().await.unwrap().to_bytes().to_vec()).unwrap()
}

#[tokio::test]
async fn knows_past_prices_of_stocks_that_are_not_in_the_store() {
    let fixture = started("secret").await;
    let past =
        |every: &str| format!("/api/v1/market/past?symbols=NFLX,no-stock,,IBM&every={every}");
    // Of two pages, with the split between them. IBM has no prices here.
    assert_eq!(
        ask(&fixture.state, &past("day")).await,
        json!({"NFLX": [
            {"at": 1_763_154_000_000_i64, "close": 111.22, "shares": 10.0},
            {"at": 1_763_413_200_000_i64, "close": 110.29, "shares": 1.0},
        ]})
    );
    assert_eq!(
        ask(&fixture.state, &past("hour")).await,
        json!({"NFLX": [{"at": 1_798_124_400_000_i64, "close": 93.0}]})
    );
    let nothing = "/api/v1/market/past?symbols=&every=day";
    assert_eq!(ask(&fixture.state, nothing).await, json!({}));
}

#[tokio::test]
async fn shows_the_account_as_alpaca_reports_it() {
    let fixture = started("secret").await;
    let mut feed = fixture.state.broadcast_tx.subscribe();
    let account = ask_until(&fixture.state, "/api/v1/account", |a| {
        !a["updated_at"].is_null()
    })
    .await;

    assert_eq!(account["connected"], true);
    assert_eq!(account["problem"], Value::Null);
    assert_eq!(account["market"]["open"], false);
    assert_eq!(account["market"]["next_open"], 1_798_641_000_000_i64);
    let summary = &account["summary"];
    assert_eq!(summary["value"], 110_000.0);
    assert_eq!(summary["day_change"], -2000.0);
    assert_eq!(summary["unrealized_pnl"], -1000.0);
    assert_eq!(summary["gross_exposure"], 22_000.0);
    assert_eq!(summary["net_exposure"], -11_000.0);
    assert_eq!(
        (&summary["n_long"], &summary["n_short"]),
        (&json!(1), &json!(1))
    );
    assert_eq!(summary["blocked"], false);
    assert_eq!(
        summary["past"],
        json!({
            "highest": 125_000.0, "highest_on": "2026-03-30",
            "drawdown": 0.12, "max_drawdown": 0.12, "volatility": null,
        })
    );

    // The largest position comes first, also when it is short.
    assert_eq!(account["positions"][0]["symbol"], "NVDA");
    assert_eq!(account["positions"][0]["quantity"], -100.0);
    assert_eq!(account["positions"][0]["weight"], -0.15);
    assert_eq!(account["positions"][0]["closing"], false);
    assert_eq!(account["positions"][1]["day_pnl"], -120.5);
    assert_eq!(
        account["orders"][0],
        json!({
            "id": "order-2", "symbol": "AMD", "side": "buy", "type": "market",
            "quantity": 1.25, "filledQuantity": 1.25, "limitPrice": null, "fillPrice": 400.1,
            "status": "partially_filled", "open": true, "createdAt": 1_798_556_400_500_i64,
            "filledAt": 1_798_556_401_000_i64,
        })
    );
    assert_eq!(account["orders"][1]["quantity"], 59.464542208);
    assert!(
        !account.to_string().contains("secret"),
        "ids stay on the server"
    );

    let event = serde_json::to_value(feed.recv().await.unwrap()).unwrap();
    assert_eq!(
        (&event["type"], &event["data"]),
        (&json!("account"), &account)
    );
}

#[tokio::test]
async fn shows_live_prices_and_pushes_them() {
    let fixture = started("secret").await;
    let mut feed = fixture.state.broadcast_tx.subscribe();
    let live = ask_until(&fixture.state, "/api/v1/market/live", |a| {
        !a["prices"].as_array().unwrap().is_empty()
    })
    .await;
    let expected = json!([{
        "symbol": "AAPL", "date": "2026-12-29", "price": 150.5, "time": 1_798_577_998_000_i64,
        // The market is closed, so the offers mean nothing.
        "open": 1.0, "high": 200.0, "low": 0.5, "bid": null, "ask": null,
        "previous_date": "2026-12-28", "previous_close": 149.0,
    }]);
    assert_eq!(live["prices"], expected);
    loop {
        let event = serde_json::to_value(feed.recv().await.unwrap()).unwrap();
        if event["type"] == "prices" {
            assert_eq!(event["data"], expected);
            break;
        }
    }
}

#[tokio::test]
async fn the_monitoring_figures_name_no_amounts_and_no_stocks() {
    let fixture = started("secret").await;
    ask_until(&fixture.state, "/api/v1/account", |a| {
        !a["updated_at"].is_null()
    })
    .await;
    let text = metrics(&fixture.state).await;
    for line in [
        "quant_prices_missing_days 2",
        "quant_market_open 0",
        "quant_account_drawdown_ratio 0.12",
        "quant_account_day_change_ratio -0.017857142857142856",
        "quant_account_exposure_ratio 0.2",
        "quant_account_positions 2",
        "quant_account_blocked 0",
    ] {
        assert!(text.lines().any(|l| l == line), "no “{line}” in\n{text}");
    }
    for hidden in ["110000", "88000", "NVDA", "AMD", "secret"] {
        assert!(!text.contains(hidden), "{hidden} in\n{text}");
    }
}

#[tokio::test]
async fn a_refused_key_is_told_and_measured() {
    let fixture = started("wrong").await;
    let account = ask_until(&fixture.state, "/api/v1/account", |a| {
        !a["problem"].is_null()
    })
    .await;
    assert_eq!(account["connected"], true);
    assert_eq!(
        account["problem"],
        "Alpaca answered with error 403 Forbidden"
    );
    assert_eq!(account["summary"], Value::Null);
    let text = metrics(&fixture.state).await;
    assert!(text.contains("quant_alpaca_last_success_timestamp_seconds{what=\"account\"} 0\n"));
    assert!(!text.contains("\nquant_account_drawdown_ratio "));
}

#[tokio::test]
async fn without_a_key_the_account_is_not_connected() {
    let state = AppState::new_with_key(":memory:", None, "", "", Some(API_KEY.to_string()));
    let account = ask(&state, "/api/v1/account").await;
    assert_eq!(
        (&account["connected"], &account["problem"]),
        (&json!(false), &Value::Null)
    );
    assert_eq!(
        ask(&state, "/api/v1/market/live").await["prices"],
        json!([])
    );
    assert!(!metrics(&state).await.contains("quant_alpaca_last_success"));

    for path in ["/api/v1/account", "/api/v1/market/live"] {
        let request = Request::get(path).body(Body::empty()).unwrap();
        let answer = quant_api::build_router(state.clone())
            .oneshot(request)
            .await
            .unwrap();
        assert_eq!(answer.status(), StatusCode::UNAUTHORIZED, "{path}");
    }
}
