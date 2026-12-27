use std::path::Path;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use chrono::{Duration, TimeZone, Utc};
use http_body_util::BodyExt;
use quant_api::{build_router, AppState};
use quant_oms::{Fill, Order, OrderSide, OrderStatus, OrderType, SqliteStateStore};
use serde_json::Value;
use tower::ServiceExt;

async fn orders(path: &Path) -> (StatusCode, Value) {
    let state = AppState::new_with_key(
        ":memory:",
        Some(path.to_string_lossy().into_owned()),
        "",
        "",
        Some("test-key".into()),
    );
    let response = build_router(state)
        .oneshot(
            Request::get("/api/v1/orders")
                .header("x-api-key", "test-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&body).unwrap())
}

fn executed(id: &str, filled: f64, status: OrderStatus) -> Order {
    let mut order = Order::new("ABC", OrderSide::Sell, 1.0, OrderType::Market);
    order.id = id.into();
    order.broker_order_id = Some(format!("broker-{id}"));
    order.created_at = Utc.with_ymd_and_hms(2026, 3, 27, 14, 0, 0).unwrap();
    order.updated_at = order.created_at + Duration::days(1);
    order.filled_quantity = filled;
    order.avg_fill_price = 75.0;
    order.status = status;
    order
}

fn fill(order: &Order, seconds: i64, quantity: f64, commission: f64) -> Fill {
    Fill {
        fill_id: format!("{}-{seconds}", order.id),
        order_id: order.id.clone(),
        broker_order_id: order.broker_order_id.clone().unwrap(),
        symbol: order.symbol.clone(),
        side: order.side,
        quantity,
        price: order.avg_fill_price,
        filled_at: order.created_at + Duration::seconds(seconds),
        commission,
    }
}

#[tokio::test]
async fn cancelled_partial_execution_uses_actual_quantity_total_cost_and_latest_fill() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let store = SqliteStateStore::new(file.path()).unwrap();
    let partial = executed("partial", 0.3, OrderStatus::Cancelled);
    let mut full = executed("full", 1.0, OrderStatus::Filled);
    full.created_at -= Duration::minutes(1);
    let late = fill(&partial, 30, 0.2, 0.125);
    let expected_time = late.filled_at.timestamp_millis();
    store.save_order(&partial).unwrap();
    store.save_order(&full).unwrap();
    store.save_fill(&late).unwrap();
    store.save_fill(&fill(&full, 5, 1.0, 0.0)).unwrap();
    store.save_fill(&fill(&partial, 10, 0.1, 0.25)).unwrap();

    let (status, rows) = orders(file.path()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(rows[0]["status"], "cancelled");
    assert_eq!(rows[0]["quantity"], 1.0);
    assert_eq!(rows[0]["filledQuantity"], 0.3);
    assert_eq!(rows[0]["fillPrice"], 75.0);
    assert_eq!(rows[0]["commission"], 0.375);
    assert_eq!(rows[0]["filledAt"], expected_time);
    assert_eq!(rows[1]["id"], "full");
    assert_eq!(rows[1]["commission"], 0.0);
}

#[tokio::test]
async fn incomplete_or_inconsistent_records_never_imply_a_total_cost_or_execution_time() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let store = SqliteStateStore::new(file.path()).unwrap();
    for id in [
        "missing-tick",
        "overfill",
        "broker",
        "side",
        "symbol",
        "cost",
        "time",
        "overflow",
    ] {
        let order = executed(id, 1.0, OrderStatus::Filled);
        let mut event = fill(&order, 10, 1.0, 0.5);
        match id {
            "missing-tick" => event.quantity -= 1e-9,
            "overfill" => event.quantity += 1e-9,
            "broker" => event.broker_order_id = "another-broker-id".into(),
            "side" => event.side = OrderSide::Buy,
            "symbol" => event.symbol = "XYZ".into(),
            "cost" => event.commission = -0.50,
            "time" => event.filled_at -= Duration::days(1),
            "overflow" => {
                event.quantity = 0.5;
                event.commission = f64::MAX;
                store.save_fill(&fill(&order, 20, 0.5, f64::MAX)).unwrap();
            }
            _ => unreachable!(),
        }
        store.save_order(&order).unwrap();
        store.save_fill(&event).unwrap();
    }
    let (status, rows) = orders(file.path()).await;
    assert_eq!(status, StatusCode::OK);
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 8);
    for row in rows {
        assert_eq!(row["filledQuantity"], 1.0);
        assert_eq!(row.get("commission"), Some(&Value::Null), "{row}");
        assert_eq!(row.get("filledAt"), Some(&Value::Null), "{row}");
    }
}

#[tokio::test]
async fn missing_ledger_is_never_created_and_invalid_quantities_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("oms.db");
    assert_eq!(orders(&path).await.0, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!path.exists());
    let store = SqliteStateStore::new(&path).unwrap();
    let mut order = Order::new("XYZ", OrderSide::Buy, 1.0, OrderType::Market);
    store.save_order(&order).unwrap();
    let (status, rows) = orders(&path).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(rows[0]["filledQuantity"], 0.0);
    for field in ["fillPrice", "commission", "filledAt"] {
        assert_eq!(rows[0].get(field), Some(&Value::Null));
    }
    for amount in [-0.5, 1.5, f64::INFINITY] {
        order.filled_quantity = amount;
        order.avg_fill_price = 75.0;
        store.save_order(&order).unwrap();
        assert_eq!(orders(&path).await.0, StatusCode::INTERNAL_SERVER_ERROR);
    }
}
