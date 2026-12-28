//! dYdX is asked directly, whatever proxy the environment names, and nobody else is. Alone in its
//! file, because the environment belongs to the whole process.

use axum::{response::Redirect, routing::get, Json, Router};
use quant_api::dydx::{self, Indexer, Settings};
use quant_api::AppState;
use serde_json::json;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

#[tokio::test]
async fn no_proxy_stands_between_and_no_other_server_is_asked() {
    // Nobody listens there.
    for name in ["http_proxy", "https_proxy", "HTTPS_PROXY", "ALL_PROXY"] {
        std::env::set_var(name, "http://127.0.0.1:1");
    }
    let (other, other_asked) = server("").await;
    // This one is asked, and says that the answer is at the other one.
    let (address, asked) = server(&other).await;
    // An ordinary client obeys the environment, so this test would notice.
    assert!(reqwest::get(format!("{address}/height")).await.is_err());
    // One that follows would find the other server.
    let follows = reqwest::Client::builder().no_proxy().build().unwrap();
    let found = follows.get(format!("{address}/height")).send().await;
    assert!(found.unwrap().status().is_success());
    assert!(other_asked.swap(false, Ordering::Relaxed) && asked.swap(false, Ordering::Relaxed));

    let folder = tempfile::TempDir::new().unwrap();
    let state = AppState::new_with_key(":memory:", None, "", "", None);
    let settings = Settings {
        start: 5_000.0,
        max_leverage: 10.0,
    };
    let indexer = Indexer::new(Some(address.clone()), Some(address)).unwrap();
    dydx::start(state, indexer, &folder.path().join("dydx.db"), settings).unwrap();
    for _ in 0..200 {
        if asked.load(Ordering::Relaxed) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(asked.load(Ordering::Relaxed), "dYdX was not asked directly");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !other_asked.load(Ordering::Relaxed),
        "it followed to another server"
    );
}

/// Its address, and whether anybody asked it. It answers, or names the server that does.
async fn server(elsewhere: &str) -> (String, Arc<AtomicBool>) {
    let asked = Arc::new(AtomicBool::new(false));
    let heard = asked.clone();
    let elsewhere = elsewhere.to_owned();
    let app = Router::new().route(
        "/height",
        get(move || async move {
            heard.store(true, Ordering::Relaxed);
            if elsewhere.is_empty() {
                Ok(Json(json!({ "time": "2026-12-28T00:00:00.000Z" })))
            } else {
                Err(Redirect::temporary(&format!("{elsewhere}/height")))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (address, asked)
}
