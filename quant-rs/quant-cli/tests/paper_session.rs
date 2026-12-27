//! Exercise the real CLI, DuckDB, SQLite and authenticated API in one test.
//! No TCP listener, broker, external credentials or market feed.
use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
    Router,
};
use chrono::{Datelike, Duration, NaiveDate, Weekday};
use quant_data::{MarketDataStore, OhlcvRecord};
use serde_json::Value;
use std::{process::Command, sync::Arc};
use tower::ServiceExt;

async fn get(app: &Router, path: &str) -> String {
    let request = Request::get(path)
        .header("X-API-Key", "local-fixture")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK, "{path}");
    String::from_utf8(
        to_bytes(response.into_body(), 2_000_000)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}

async fn json(app: &Router, path: &str) -> Value {
    serde_json::from_str(&get(app, path).await).unwrap()
}

#[tokio::test]
async fn fees_stops_and_unknown_attribution_survive_cli_restarts_and_api_reads() {
    let tmp = tempfile::tempdir().unwrap();
    let path = |name| tmp.path().join(name).to_str().unwrap().to_owned();
    let db = path("market.duckdb");
    let ledger = path("ledger.sqlite");
    let metrics = path("paper.prom");
    let strategies = path("run_e_state.json");
    let session: NaiveDate = "2020-06-30".parse().unwrap();
    let symbols = "A,B,C,D,E,F,G,H";
    let mut rows = Vec::new();
    for i in 0..390 {
        let date = session - Duration::days(i);
        if matches!(date.weekday(), Weekday::Sat | Weekday::Sun) {
            continue;
        }
        let price = if i == 0 { 87. } else { 100. };
        for symbol in symbols.split(',') {
            rows.push(OhlcvRecord {
                date,
                symbol: symbol.into(),
                volume: 1000.,
                open: price,
                close: price,
                high: price,
                low: price,
                adj_close: price,
            });
        }
    }
    MarketDataStore::open(&db)
        .unwrap()
        .append(rows.iter())
        .unwrap();

    let cycle = |date: &str| {
        Command::new(env!("CARGO_BIN_EXE_quant"))
            .env_clear()
            .args([
                "run",
                "once",
                "--db",
                &db,
                "--oms-db",
                &ledger,
                "--cash",
                "10000",
                "--as-of",
                date,
                "--symbols",
                symbols,
                "--signals",
                "momentum,bollinger,trend",
                "--metrics-file",
                &metrics,
                "--state-file",
                &strategies,
                "--one-way-cost-bps",
                "10",
            ])
            .output()
            .unwrap()
    };

    let mut state = quant_api::AppState::new_with_key(
        &db,
        Some(ledger.clone()),
        &metrics,
        path("reports"),
        Some("local-fixture".into()),
    );
    Arc::get_mut(&mut state).unwrap().strategy_file = Some(strategies.as_str().into());
    let api = quant_api::build_router(state);
    for _ in 0..2 {
        let result = cycle("2020-06-29");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let orders = json(&api, "/api/v1/orders").await;
    let active = orders.as_array().unwrap();
    assert_eq!(active.len(), 8);
    let mut costs = 0.;
    let mut paid = 0.;
    for order in active {
        assert_eq!(order["executionMode"], "simulation");
        assert_eq!(order["marketSession"], "2020-06-29");
        assert_eq!(order["quantity"], order["filledQuantity"]);
        assert!(order["filledAt"].is_number());
        costs += order["commission"].as_f64().unwrap();
        paid += order["filledQuantity"].as_f64().unwrap() * order["fillPrice"].as_f64().unwrap();
    }
    assert!(costs > 7.99 && (paid * 0.001 - costs).abs() < 1e-8);
    let book = json(&api, "/api/v1/portfolio").await;
    assert_eq!(book["n_positions"], 8);
    assert_eq!(book["execution_mode"], "simulation");
    assert_eq!(book["market_session"], "2020-06-29");
    assert!((book["cash"].as_f64().unwrap() + paid + costs - 10_000.).abs() < 1e-8);
    assert!((book["portfolio_value"].as_f64().unwrap() + costs - 10_000.).abs() < 1e-8);
    let risk = json(&api, "/api/v1/risk/snapshot").await;
    assert_eq!(risk["marketSession"], "2020-06-29");
    assert_eq!(risk["dataStatus"], "stale");
    assert!(risk["circuitBreakerArmed"].is_null());
    assert!((risk["drawdown"].as_f64().unwrap() - costs / 10_000.).abs() < 1e-9);

    for _ in 0..2 {
        let stopped = cycle("2020-06-30");
        assert!(!stopped.status.success());
        let output = format!(
            "{}{}",
            String::from_utf8_lossy(&stopped.stderr),
            String::from_utf8_lossy(&stopped.stdout)
        );
        assert!(output.contains("CIRCUIT BREAKER TRIPPED"), "{output}");
    }
    assert_eq!(orders, json(&api, "/api/v1/orders").await);
    let risk = json(&api, "/api/v1/risk/snapshot").await;
    assert_eq!(risk["marketSession"], "2020-06-30");
    assert_eq!(risk["dataStatus"], "stale");
    assert_eq!(risk["circuitBreakerArmed"], true);
    assert_eq!(risk["haltReason"], "drawdown");
    assert!(risk["drawdown"].as_f64().unwrap() > 0.10);
    let rows = json(&api, "/api/v1/strategies").await;
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 3);
    assert!(rows
        .iter()
        .any(|r| r["strategy_key"] == "bollinger_us_equity"));
    assert!(rows.iter().all(|r| r["status"] == "halted"
        && r["portfolio_positions"] == 8
        && r["positions"].is_null()
        && r["daily_pnl"].is_null()));
    let text = get(&api, "/metrics").await;
    assert!(text.lines().any(|l| l == "quant_paper_drawdown_halted 1"));
    let quotes = json(&api, "/api/v1/market/quotes").await;
    assert_eq!(quotes[0]["previous_close"], 100.0);
    assert_eq!(quotes[0]["date"], "2020-06-30");
    let signals = json(&api, "/api/v1/signals").await;
    assert_eq!(signals.as_array().unwrap().len(), 8);
    assert_eq!(signals[0]["date"], quotes[0]["date"]);
    assert_eq!(signals[0]["source"], "default_signal_diagnostic");
    let history = json(&api, "/api/v1/history/A?range=1mo").await;
    assert_eq!(history.as_array().unwrap().last().unwrap()["close"], 87.0);
}
