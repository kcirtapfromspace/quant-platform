use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    response::Response,
};
use futures_util::{SinkExt, StreamExt};
use quant_data::LatestBar;
use serde::Serialize;
use std::{collections::HashMap, sync::Arc, time::Duration};
use tokio::sync::broadcast;

use crate::{
    crypto::CryptoView,
    dydx::DydxView,
    live::{AccountView, LivePrice},
    AppState,
};

/// Events pushed to WebSocket clients.
#[derive(Clone, Serialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum WsEvent {
    /// The same shape as an item of `/api/v1/market/quotes`.
    Quote(LatestBar),
    /// The same shape as `/api/v1/account`.
    Account(Box<AccountView>),
    /// The changed items of `/api/v1/market/live`.
    Prices(Vec<LivePrice>),
    /// The same shape as `/api/v1/crypto`.
    Crypto(Box<CryptoView>),
    /// The same shape as `/api/v1/dydx`.
    Dydx(Box<DydxView>),
    Heartbeat,
}

pub fn new_broadcast() -> (broadcast::Sender<WsEvent>, broadcast::Receiver<WsEvent>) {
    broadcast::channel(256)
}

pub async fn ws_handler(ws: WebSocketUpgrade, State(state): State<Arc<AppState>>) -> Response {
    // Browsers drop the connection unless the answer names a protocol they offered.
    ws.protocols(["quant"])
        .on_upgrade(move |socket| handle_socket(socket, state))
}

async fn handle_socket(socket: WebSocket, state: Arc<AppState>) {
    let mut rx = state.broadcast_tx.subscribe();
    let (mut sender, mut receiver) = socket.split();

    // Receive task — drain client pings/close frames
    let recv_task = tokio::spawn(async move {
        while let Some(Ok(msg)) = receiver.next().await {
            if let Message::Close(_) = msg {
                break;
            }
        }
    });

    // Send task — forward broadcast events to this client
    let send_task = tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(event) => {
                    let text = match serde_json::to_string(&event) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };
                    if sender.send(Message::Text(text.into())).await.is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    tokio::select! {
        _ = recv_task => {},
        _ = send_task => {},
    }
}

/// How often the store is read for new prices. They are daily bars.
const POLL: Duration = Duration::from_secs(5);

/// Sends a heartbeat on every tick, and a quote for each symbol whose newest bar changed. A
/// client reads the current prices from `/api/v1/market/quotes` when it connects.
pub async fn broadcast_task(state: Arc<AppState>) {
    let mut interval = tokio::time::interval(POLL);
    let mut sent: Option<HashMap<String, LatestBar>> = None;
    loop {
        interval.tick().await;
        let _ = state.broadcast_tx.send(WsEvent::Heartbeat);
        if state.broadcast_tx.receiver_count() == 0 {
            continue;
        }

        let db_path = state.db_path.clone();
        let latest = tokio::task::spawn_blocking(move || {
            quant_data::MarketDataStore::open_read_only(&db_path)?.latest_bars()
        })
        .await;
        // The importer may hold the store right now; the next tick tries again.
        let Ok(Ok(latest)) = latest else { continue };

        for quote in changed_quotes(&mut sent, latest) {
            let _ = state.broadcast_tx.send(WsEvent::Quote(quote));
        }
    }
}

/// The quotes that differ from the ones seen last. The first call only remembers them.
fn changed_quotes(
    sent: &mut Option<HashMap<String, LatestBar>>,
    latest: Vec<LatestBar>,
) -> Vec<LatestBar> {
    let changed = match sent {
        None => Vec::new(),
        Some(sent) => latest
            .iter()
            .filter(|quote| sent.get(&quote.bar.symbol) != Some(quote))
            .cloned()
            .collect(),
    };
    *sent = Some(
        latest
            .into_iter()
            .map(|quote| (quote.bar.symbol.clone(), quote))
            .collect(),
    );
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quote(symbol: &str, close: f64) -> LatestBar {
        LatestBar {
            bar: quant_data::OhlcvRecord {
                symbol: symbol.to_string(),
                date: chrono::NaiveDate::from_ymd_opt(2024, 1, 5).unwrap(),
                open: 1.0,
                high: 1.0,
                low: 1.0,
                close,
                volume: 1.0,
                adj_close: close,
            },
            previous_close: Some(1.0),
        }
    }

    #[test]
    fn only_changed_quotes_are_sent() {
        let mut sent = None;
        assert!(changed_quotes(&mut sent, vec![quote("AAPL", 1.0), quote("MSFT", 2.0)]).is_empty());
        assert!(changed_quotes(&mut sent, vec![quote("AAPL", 1.0), quote("MSFT", 2.0)]).is_empty());
        assert_eq!(
            changed_quotes(
                &mut sent,
                vec![quote("AAPL", 1.5), quote("MSFT", 2.0), quote("NVDA", 3.0)]
            ),
            [quote("AAPL", 1.5), quote("NVDA", 3.0)]
        );
    }
}
