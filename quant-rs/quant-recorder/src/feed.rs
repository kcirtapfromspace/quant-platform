//! The connection to dYdX. It hands over what arrives and when, and starts again after a gap.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc::Sender, watch};
use tokio::time::{sleep, timeout, Instant};
use tokio_tungstenite::{connect_async, tungstenite::Message};

use crate::{now, Event, What, MARKETS};

pub const STREAM: &str = "wss://indexer.dydx.trade/v4/ws";
/// Hundreds of messages arrive in a second, so this long without one means a dead line.
const SILENCE: Duration = Duration::from_secs(10);
/// Each book changes many times a second. After this long, a new connection brings a new one.
const FROZEN: Duration = Duration::from_secs(60);
const LONGEST_PAUSE: Duration = Duration::from_secs(30);
/// How many messages may overtake another: some seconds' worth. The first ones of a connection do.
const OVERTAKING: usize = 2_000;

/// Listens until the program stops, over as many connections as it takes.
pub async fn listen(
    stream: &str,
    send: Sender<Event>,
    mut stop: watch::Receiver<bool>,
) -> Result<()> {
    tokio::select! {
        () = keep_listening(stream, send) => Ok(()),
        _ = stop.wait_for(|stop| *stop) => Ok(()),
    }
}

/// Ends only when nobody records any more.
async fn keep_listening(stream: &str, send: Sender<Event>) {
    let mut pause = Duration::from_secs(1);
    loop {
        let begun = Instant::now();
        let Err(reason) = connection(stream, &send).await else {
            return;
        };
        let reason = format!("{reason:#}");
        tracing::warn!("connection lost: {reason}");
        let what = What::Lost(reason);
        if send.send(Event { at: now(), what }).await.is_err() {
            return;
        }
        if begun.elapsed() > Duration::from_secs(60) {
            pause = Duration::from_secs(1);
        }
        sleep(pause).await;
        pause = (pause * 2).min(LONGEST_PAUSE);
    }
}

fn wishes() -> Vec<Value> {
    let mut wishes = vec![json!({ "type": "subscribe", "channel": "v4_markets" })];
    for market in MARKETS {
        for channel in ["v4_trades", "v4_orderbook"] {
            // Bundles would hide what happened within a quarter of a second.
            wishes.push(json!({
                "type": "subscribe", "channel": channel, "id": market, "batched": false,
            }));
        }
    }
    wishes
}

/// One connection. Ends well only when nobody records any more.
async fn connection(stream: &str, send: &Sender<Event>) -> Result<()> {
    let (mut socket, _) = timeout(SILENCE, connect_async(stream))
        .await
        .context("no answer")??;
    for wish in wishes() {
        socket.send(Message::text(wish.to_string())).await?;
    }
    let what = What::Open;
    if send.send(Event { at: now(), what }).await.is_err() {
        return Ok(());
    }
    let mut order = Order::default();
    let mut changed = MARKETS.map(|_| Instant::now());
    loop {
        let message = timeout(SILENCE, socket.next()).await.context("silence")?;
        let at = now();
        match message.context("closed")?? {
            Message::Text(text) => {
                let head: Head = serde_json::from_str(&text).context("not a message")?;
                if !matches!(&*head.kind, "connected" | "subscribed" | "channel_data") {
                    bail!("dYdX says: {}", text.chars().take(300).collect::<String>());
                }
                for (market, changed) in MARKETS.iter().zip(&mut changed) {
                    ensure!(changed.elapsed() < FROZEN, "the book of {market} is frozen");
                    if head.channel == "v4_orderbook" && head.id == *market {
                        *changed = Instant::now();
                    }
                }
                let what = What::Message(text.as_str().to_owned());
                order.add(head.message_id, Event { at, what })?;
                while let Some(event) = order.next() {
                    if send.send(event).await.is_err() {
                        return Ok(());
                    }
                }
            }
            Message::Close(reason) => bail!("closed by dYdX: {reason:?}"),
            // The library answers a ping by itself.
            _ => {}
        }
    }
}

#[derive(Deserialize)]
struct Head {
    #[serde(rename = "type")]
    kind: String,
    message_id: u64,
    #[serde(default)]
    channel: String,
    #[serde(default)]
    id: String,
}

/// dYdX numbers the messages of a connection, and they do not always arrive in that order. This
/// puts them back in order. After a missing one it hands out nothing more, because the order book
/// would be wrong from there on.
#[derive(Debug, Default)]
struct Order {
    /// The number that is due.
    due: u64,
    waiting: BTreeMap<u64, Event>,
}

impl Order {
    fn add(&mut self, number: u64, event: Event) -> Result<()> {
        let is_new = number >= self.due && self.waiting.insert(number, event).is_none();
        ensure!(is_new, "message {number} came twice");
        let due = self.due;
        let is_missing = self.waiting.len() > OVERTAKING && !self.waiting.contains_key(&due);
        ensure!(!is_missing, "message {due} is missing");
        Ok(())
    }

    fn next(&mut self) -> Option<Event> {
        let event = self.waiting.remove(&self.due)?;
        self.due += 1;
        Some(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_messages_are_put_in_order_and_nothing_follows_a_missing_one() {
        let mut order = Order::default();
        let mut add = |number: u64| {
            let what = What::Message(number.to_string());
            order.add(number, Event { at: 0, what })?;
            let events = std::iter::from_fn(|| order.next());
            let numbers = events.map(|event| match event.what {
                What::Message(text) => text.parse().unwrap(),
                _ => unreachable!(),
            });
            Ok::<Vec<u64>, anyhow::Error>(numbers.collect())
        };
        // As they really arrived on 2026-12-31.
        let arrived = [0, 3, 4, 5, 6, 1, 2, 7];
        let handed_out = arrived.map(|number| add(number).unwrap());
        assert_eq!(handed_out.concat(), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(add(7).is_err());

        let last = 9 + OVERTAKING as u64;
        for number in 9..last {
            assert!(add(number).unwrap().is_empty());
        }
        let missing = add(last).unwrap_err();
        assert_eq!(missing.to_string(), "message 8 is missing");
    }

    #[tokio::test]
    async fn after_a_loss_it_connects_again_and_it_ends_when_told() {
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stream = format!("ws://{}", server.local_addr().unwrap());
        // The first connection ends with a refusal, the second is sound.
        tokio::spawn(async move {
            let mut open = Vec::new();
            for last in [
                r#"{"type":"error","message":"too many","message_id":1}"#,
                r#"{"type":"channel_data","message_id":1}"#,
            ] {
                let (socket, _) = server.accept().await.unwrap();
                let mut socket = tokio_tungstenite::accept_async(socket).await.unwrap();
                for wish in wishes() {
                    let asked = socket.next().await.unwrap().unwrap().into_text().unwrap();
                    assert_eq!(asked.as_str(), wish.to_string());
                }
                for text in [r#"{"type":"connected","message_id":0}"#, last] {
                    socket.send(Message::text(text)).await.unwrap();
                }
                open.push(socket);
            }
            std::future::pending::<()>().await;
        });

        let (send, mut receive) = tokio::sync::mpsc::channel(100);
        let (stop, stopped) = watch::channel(false);
        let listening = tokio::spawn(async move { listen(&stream, send, stopped).await });
        let mut seen = Vec::new();
        while seen.len() < 6 {
            let event = timeout(Duration::from_secs(20), receive.recv()).await;
            seen.push(match event.unwrap().unwrap().what {
                What::Open => "open",
                What::Lost(reason) if reason.contains("too many") => "refused",
                What::Lost(_) => "lost",
                What::Message(text) if text.contains("connected") => "connected",
                What::Message(_) => "data",
            });
        }
        let wanted = ["open", "connected", "refused", "open", "connected", "data"];
        assert_eq!(seen, wanted);

        stop.send(true).unwrap();
        let ended = timeout(Duration::from_secs(5), listening).await;
        ended.unwrap().unwrap().unwrap();
        assert!(receive.recv().await.is_none());
    }
}
