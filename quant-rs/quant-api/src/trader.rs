//! The line to `quant-wallet`, the program that trades the real wallet and has its key.
//!
//! This server only repeats what the trader reports, and passes on five wishes: everything to cash,
//! trade again, bet on falling prices or not, buy a breakout, and make a position on GMX smaller or
//! safer. Of a breakout it says only the coin and the hour, and of a position only its key, the kind
//! of change, and a price or a part. The trader checks all of it itself. This server could not send an address if it wanted to.

use std::{
    sync::{PoisonError, RwLock},
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use chrono::Utc;
use reqwest::{RequestBuilder, StatusCode};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::time::sleep;
use tracing::warn;

use crate::error::ApiError;

const PAUSE: Duration = Duration::from_secs(5);
/// In milliseconds. After this long without an answer the dashboard says so.
const PATIENCE: i64 = 60_000;
/// The trader fetches the prices of some months before it answers whether it buys a breakout, and
/// looks at GMX before it answers whether it changes a position.
const TIME_TO_LOOK: Duration = Duration::from_secs(45);

/// What the dashboard gets.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TraderView {
    /// Why nothing new is known, if so.
    pub silence: Option<String>,
    /// The trader's own report, as it sent it.
    pub report: Option<Value>,
}

pub struct Trader {
    http: reqwest::Client,
    address: String,
    token: String,
    heard: RwLock<(i64, Option<Value>)>,
}

impl Trader {
    pub fn new(address: String, token: String) -> Result<Self> {
        ensure!(!token.is_empty(), "the wallet's trader needs a token");
        // Internal control traffic carries the wallet token. Keep it in
        // the cluster and never follow a redirect or a system proxy.
        let url = reqwest::Url::parse(&address)
            .ok()
            .filter(|u| {
                u.scheme() == "http"
                    && u.username().is_empty()
                    && u.password().is_none()
                    && u.query().is_none()
                    && u.fragment().is_none()
                    && u.path() == "/"
                    && match u.host_str() {
                        Some("127.0.0.1") => u.port().is_some(),
                        Some(
                            "wallet-trader.quant-wallet"
                            | "wallet-trader.quant-wallet.svc"
                            | "wallet-trader.quant-wallet.svc.cluster.local",
                        ) => u.port() == Some(8081),
                        _ => false,
                    }
            })
            .context("wallet trader must use its internal service address")?;
        let address = url.as_str().trim_end_matches('/').to_owned();
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(10))
            .build()?;
        Ok(Self {
            http,
            address,
            token,
            heard: RwLock::new((Utc::now().timestamp_millis(), None)),
        })
    }

    pub fn view(&self) -> TraderView {
        let heard = self.heard.read().unwrap_or_else(PoisonError::into_inner);
        let late = Utc::now().timestamp_millis() - heard.0 > PATIENCE;
        TraderView {
            silence: late.then(|| "The program that trades the wallet does not answer".into()),
            report: heard.1.clone(),
        }
    }

    /// Asks for news, for as long as the server runs.
    pub async fn listen(&self) {
        let mut told = false;
        loop {
            match self.ask(self.http.get(self.page("status"))).await {
                Ok(_) => told = false,
                Err(error) if !told => {
                    warn!("no news from the wallet's trader: {}", error.reason());
                    told = true;
                }
                Err(_) => {}
            }
            sleep(PAUSE).await;
        }
    }

    pub async fn to_cash(&self) -> Result<(), ApiError> {
        self.ask(self.http.post(self.page("cash"))).await
    }

    pub async fn resume(&self) -> Result<(), ApiError> {
        self.ask(self.http.post(self.page("resume"))).await
    }

    /// Whether the wallet's rule may bet on falling prices. Without it, it closes its bets.
    pub async fn allow_bets(&self, allowed: bool) -> Result<(), ApiError> {
        let wish = json!({ "allowed": allowed });
        self.ask(self.http.post(self.page("bets")).json(&wish))
            .await
    }

    /// `hour` is the end of the one in which the price broke out, in milliseconds.
    pub async fn buy_moment(&self, symbol: &str, hour: i64) -> Result<(), ApiError> {
        let wish = json!({ "symbol": symbol, "hour": hour });
        let request = self.http.post(self.page("moment")).json(&wish);
        self.ask(request.timeout(TIME_TO_LOOK)).await
    }

    /// `amount` is a price in dollars, or the part of the position to close.
    pub async fn change_position(
        &self,
        key: &str,
        change: &str,
        amount: Option<f64>,
    ) -> Result<(), ApiError> {
        let wish = json!({ "position": key, "change": change, "amount": amount });
        let request = self.http.post(self.page("position")).json(&wish);
        self.ask(request.timeout(TIME_TO_LOOK)).await
    }

    fn page(&self, name: &str) -> String {
        format!("{}/{name}", self.address)
    }

    async fn ask(&self, request: RequestBuilder) -> Result<(), ApiError> {
        let silent = |_| {
            let text = "The program that trades the wallet does not answer. It may have heard you, so look at its state";
            ApiError::Unavailable(text.into())
        };
        let request = request.header("x-wallet-token", &self.token);
        let answer = request.send().await.map_err(silent)?;
        if answer.status() == StatusCode::CONFLICT {
            let reason = "The wallet still sells what it has. Try again in a moment";
            return Err(ApiError::Refused(reason.into()));
        }
        if answer.status() == StatusCode::UNPROCESSABLE_ENTITY {
            return Err(ApiError::Refused(answer.text().await.map_err(silent)?));
        }
        let answer = answer.error_for_status().map_err(silent)?;
        let report: Value = answer.json().await.map_err(silent)?;
        report.as_object().context("the trader sent no report")?;
        let mut heard = self.heard.write().unwrap_or_else(PoisonError::into_inner);
        *heard = (Utc::now().timestamp_millis(), Some(report));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_trader_token_inside_the_cluster() {
        let open = |url: &str| Trader::new(url.into(), "private".into());
        let trader = open("http://wallet-trader.quant-wallet.svc.cluster.local:8081/").unwrap();
        assert_eq!(
            trader.page("status"),
            "http://wallet-trader.quant-wallet.svc.cluster.local:8081/status"
        );
        for url in [
            "https://arb1.arbitrum.io",
            "http://wallet-trader.quant-wallet.evil.example:8081",
            "http://wallet-trader.quant-wallet:8081@evil.example:8081",
            "http://wallet-trader.quant-wallet:8080",
            "http://wallet-trader.quant-wallet:8081/?key=secret",
            "http://169.254.169.254:8081",
        ] {
            assert!(open(url).is_err());
        }
    }
}
