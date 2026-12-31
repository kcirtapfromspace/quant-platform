//! The connection to Coinbase. It hands over what arrives and when, and starts again after a gap.

use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::{mpsc::Sender, watch};
use tokio::time::{interval, sleep, timeout, Instant, MissedTickBehavior};
use tokio_tungstenite::{connect_async, tungstenite::Message};

use crate::{now, Event, Feed, What};

pub const STREAM: &str = "wss://advanced-trade-ws.coinbase.com";
const PRODUCTS: &str = "https://api.coinbase.com/api/v3/brokerage/market/products";
/// Coinbase sends a heartbeat every second, so this long without a message means a dead line.
const SILENCE: Duration = Duration::from_secs(10);
/// The book of a product changes many times a second. After this long, a new connection brings a
/// new book. The exchange closes for an hour a week, and then this does no harm.
const FROZEN: Duration = Duration::from_secs(300);
const LONGEST_PAUSE: Duration = Duration::from_secs(30);

type Stop = watch::Receiver<bool>;

/// Listens until the program stops, over as many connections as it takes.
pub async fn listen(feed: Feed, stream: &str, send: Sender<Event>, mut stop: Stop) -> Result<()> {
    tokio::select! {
        () = keep_listening(feed, stream, send) => Ok(()),
        _ = stop.wait_for(|stop| *stop) => Ok(()),
    }
}

/// Ends only when nobody records any more.
async fn keep_listening(feed: Feed, stream: &str, send: Sender<Event>) {
    let mut pause = Duration::from_secs(1);
    loop {
        let begun = Instant::now();
        let Err(reason) = connection(feed, stream, &send).await else {
            return;
        };
        let reason = format!("{reason:#}");
        tracing::warn!("{}: connection lost: {reason}", feed.name);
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

/// One connection. Ends well only when nobody records any more.
async fn connection(feed: Feed, stream: &str, send: &Sender<Event>) -> Result<()> {
    let (mut socket, _) = timeout(SILENCE, connect_async(stream))
        .await
        .context("no answer")??;
    for channel in ["heartbeats", "market_trades", "level2"] {
        let wish = serde_json::json!({
            "type": "subscribe", "product_ids": feed.products, "channel": channel,
        });
        socket.send(Message::text(wish.to_string())).await?;
    }
    if send
        .send(Event {
            at: now(),
            what: What::Open,
        })
        .await
        .is_err()
    {
        return Ok(());
    }
    let mut order = Order::default();
    let mut changed = vec![Instant::now(); feed.products.len()];
    loop {
        let message = timeout(SILENCE, socket.next()).await.context("silence")?;
        let at = now();
        match message.context("closed")?? {
            Message::Text(text) => {
                order.check(&text)?;
                let is_book = text.contains(r#""channel":"l2_data""#);
                for (product, changed) in feed.products.iter().zip(&mut changed) {
                    if is_book && text.contains(product) {
                        *changed = Instant::now();
                    }
                    ensure!(
                        changed.elapsed() < FROZEN,
                        "the book of {product} is frozen"
                    );
                }
                let what = What::Message(text.as_str().to_owned());
                if send.send(Event { at, what }).await.is_err() {
                    return Ok(());
                }
            }
            Message::Close(reason) => bail!("closed by Coinbase: {reason:?}"),
            // The library answers a ping by itself.
            _ => {}
        }
    }
}

/// Coinbase numbers the messages of a connection. A missing one makes the order book wrong.
#[derive(Debug, Default)]
struct Order(Option<u64>);

impl Order {
    fn check(&mut self, text: &str) -> Result<()> {
        #[derive(Deserialize)]
        struct Numbered {
            sequence_num: Option<u64>,
        }
        let message: Numbered = serde_json::from_str(text).context("not a message")?;
        let Some(number) = message.sequence_num else {
            bail!(
                "Coinbase says: {}",
                text.chars().take(300).collect::<String>()
            );
        };
        if let Some(last) = self.0 {
            ensure!(number == last + 1, "message {number} came after {last}");
        }
        self.0 = Some(number);
        Ok(())
    }
}

/// Asks once a minute for what the stream leaves out. A missed answer is only a missing line.
pub async fn ask_every_minute(feed: Feed, send: Sender<Event>, mut stop: Stop) -> Result<()> {
    tokio::select! {
        ended = keep_asking(feed, send) => ended,
        _ = stop.wait_for(|stop| *stop) => Ok(()),
    }
}

async fn keep_asking(feed: Feed, send: Sender<Event>) -> Result<()> {
    let patience = Duration::from_secs(20);
    let client = reqwest::Client::builder().timeout(patience).build()?;
    let mut minute = interval(Duration::from_secs(60));
    minute.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        minute.tick().await;
        for product in feed.products {
            match ask(&client, product).await {
                Ok(text) => {
                    let what = What::Product(text);
                    if send.send(Event { at: now(), what }).await.is_err() {
                        return Ok(());
                    }
                }
                Err(reason) => tracing::warn!("{product}: no funding rate: {reason:#}"),
            }
        }
    }
}

async fn ask(client: &reqwest::Client, product: &str) -> Result<String> {
    let answer = client.get(format!("{PRODUCTS}/{product}")).send().await?;
    Ok(answer.error_for_status()?.text().await?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_message_is_noticed() {
        let mut order = Order::default();
        assert!(order
            .check(r#"{"channel":"l2_data","sequence_num":0}"#)
            .is_ok());
        assert!(order
            .check(r#"{"channel":"heartbeats","sequence_num":1}"#)
            .is_ok());
        let gap = order.check(r#"{"channel":"l2_data","sequence_num":3}"#);
        assert_eq!(gap.unwrap_err().to_string(), "message 3 came after 1");
    }

    #[test]
    fn a_refusal_is_not_taken_for_data() {
        let refusal = r#"{"type":"error","message":"authentication failure"}"#;
        let answer = Order::default().check(refusal).unwrap_err().to_string();
        assert!(answer.contains("authentication failure"), "{answer}");
        assert!(Order::default().check("no JSON").is_err());
    }

    #[tokio::test]
    async fn after_a_gap_it_connects_again_and_it_ends_when_told() {
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stream = format!("ws://{}", server.local_addr().unwrap());
        // The first connection leaves out message 2, the second is sound.
        tokio::spawn(async move {
            let mut open = Vec::new();
            for numbers in [[0, 1, 3], [0, 1, 2]] {
                let (socket, _) = server.accept().await.unwrap();
                let mut socket = tokio_tungstenite::accept_async(socket).await.unwrap();
                for channel in ["heartbeats", "market_trades", "level2"] {
                    let wish = socket.next().await.unwrap().unwrap().into_text().unwrap();
                    assert!(wish.contains(channel) && wish.contains("BTC-USD"), "{wish}");
                }
                for number in numbers {
                    let text = format!(r#"{{"channel":"heartbeats","sequence_num":{number}}}"#);
                    socket.send(Message::text(text)).await.unwrap();
                }
                open.push(socket);
            }
            std::future::pending::<()>().await;
        });

        let (send, mut receive) = tokio::sync::mpsc::channel(100);
        let (stop, stopped) = watch::channel(false);
        let listening =
            tokio::spawn(async move { listen(crate::FEEDS[1], &stream, send, stopped).await });
        let mut seen = Vec::new();
        while seen.len() < 8 {
            let event = timeout(Duration::from_secs(20), receive.recv()).await;
            seen.push(match event.unwrap().unwrap().what {
                What::Open => "open".to_owned(),
                What::Lost(reason) => reason,
                What::Message(text) => text[text.len() - 2..text.len() - 1].to_owned(),
                What::Product(_) => unreachable!(),
            });
        }
        let gap = "message 3 came after 1";
        assert_eq!(seen, ["open", "0", "1", gap, "open", "0", "1", "2"]);

        stop.send(true).unwrap();
        let ended = timeout(Duration::from_secs(5), listening).await;
        ended.unwrap().unwrap().unwrap();
        assert!(receive.recv().await.is_none());
    }
}
