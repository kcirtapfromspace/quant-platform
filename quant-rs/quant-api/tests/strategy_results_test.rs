//! The strategies' results, from a price file like the real one.

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use chrono::NaiveDate;
use http_body_util::BodyExt;
use quant_api::AppState;
use quant_data::{MarketDataStore, OhlcvRecord};
use serde_json::{json, Value};
use tower::ServiceExt;

const API_KEY: &str = "test-api-key";
const STOCKS: [&str; 9] = [
    "AAPL", "AMZN", "GOOG", "JPM", "KO", "META", "MSFT", "NVDA", "XOM",
];

fn bar(stock: usize, date: NaiveDate) -> OhlcvRecord {
    let day = f64::from(date.to_epoch_days());
    let close = 100.0 + 20.0 * (day / (9.0 + stock as f64)).sin();
    OhlcvRecord {
        symbol: STOCKS[stock].into(),
        date,
        open: close,
        high: close,
        low: close,
        close,
        volume: 1.0,
        adj_close: close,
    }
}

async fn get(state: &Arc<AppState>, key: &str) -> (StatusCode, Value) {
    let request = Request::get("/api/v1/strategies/results").header("x-api-key", key);
    let response = quant_api::build_router(state.clone())
        .oneshot(request.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&body).unwrap())
}

#[tokio::test]
async fn results_follow_the_price_file() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("market.duckdb");
    let first = NaiveDate::from_ymd_opt(2020, 1, 2).unwrap();
    let last = NaiveDate::from_ymd_opt(2021, 3, 1).unwrap();
    let bars: Vec<_> = (0..STOCKS.len())
        .flat_map(|stock| {
            (first.iter_days().take_while(|day| *day <= last)).map(move |day| bar(stock, day))
        })
        .collect();
    MarketDataStore::open(&file)
        .unwrap()
        .append(bars.iter())
        .unwrap();
    let state = AppState::new_with_key(
        file.to_str().unwrap(),
        None,
        "",
        "",
        Some(API_KEY.to_string()),
    );

    assert_eq!(get(&state, "wrong").await.0, StatusCode::UNAUTHORIZED);
    let (status, results) = get(&state, API_KEY).await;
    assert_eq!(status, StatusCode::OK, "{results}");
    assert_eq!(results["start"], "2021-01-04");
    assert_eq!(results["as_of"], "2021-03-01");
    assert_eq!(results["left_out"], json!([]));
    let days = results["days"].as_array().unwrap().len();
    assert_eq!(days, 57);
    let strategies = results["strategies"].as_array().unwrap();
    assert_eq!(strategies[0]["key"], "equal");
    for strategy in strategies {
        let book = &strategy["book"];
        assert_eq!(strategy["problem"], Value::Null, "{strategy}");
        assert_eq!(book["values"].as_array().unwrap().len(), days);
        assert_eq!(book["values"][0], 1.0);
        assert!(book["all"]["gain"].is_f64());
        // Written years after these prices, and there is less than a year of them.
        assert_eq!(
            (&book["since"], &book["year"]),
            (&Value::Null, &Value::Null)
        );
        assert_eq!(book["changes"].is_array(), book["next_in"] == 1);
    }
    assert_eq!(get(&state, API_KEY).await.1, results);

    // Another day, on which one stock has no price any more for more than a week.
    let new_day = last + chrono::Days::new(10);
    let new: Vec<_> = (1..STOCKS.len()).map(|stock| bar(stock, new_day)).collect();
    MarketDataStore::open(&file)
        .unwrap()
        .append(new.iter())
        .unwrap();
    let (_, results) = get(&state, API_KEY).await;
    assert_eq!(results["as_of"], "2021-03-11");
    assert_eq!(results["left_out"], json!(["AAPL"]));
    // The others do not suffer when one strategy misses its stock.
    let missing = |key: &str| {
        let strategies = results["strategies"].as_array().unwrap();
        let strategy = strategies.iter().find(|s| s["key"] == key).unwrap();
        (strategy["book"].is_null(), strategy["problem"].is_string())
    };
    assert_eq!(missing("program"), (true, true));
    assert_eq!(missing("momentum"), (false, false));
}

#[tokio::test]
async fn too_short_a_history_is_an_error() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("market.duckdb");
    MarketDataStore::open(&file).unwrap();
    let state = AppState::new_with_key(file.to_str().unwrap(), None, "", "", Some(API_KEY.into()));
    let (status, answer) = get(&state, API_KEY).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(answer["error"].as_str().unwrap().contains("2021-01-04"));
}
