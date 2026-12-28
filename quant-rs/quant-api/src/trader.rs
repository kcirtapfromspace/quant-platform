//! The line to `quant-wallet`, the program that trades the real wallet and has its key.
//!
//! This server only repeats what the trader reports, and passes on two wishes: everything to cash,
//! and trade again. It could not send an amount or an address if it wanted to.

use std::{
    sync::{PoisonError, RwLock},
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use chrono::Utc;
use reqwest::{RequestBuilder, StatusCode};
use serde::Serialize;
use serde_json::Value;
use tokio::time::sleep;
use tracing::warn;

use crate::error::ApiError;

const PAUSE: Duration = Duration::from_secs(5);
/// In milliseconds. After this long without an answer the dashboard says so.
const PATIENCE: i64 = 60_000;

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
        let http = reqwest::Client::builder()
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
        let answer = answer.error_for_status().map_err(silent)?;
        let report: Value = answer.json().await.map_err(silent)?;
        report.as_object().context("the trader sent no report")?;
        let mut heard = self.heard.write().unwrap_or_else(PoisonError::into_inner);
        *heard = (Utc::now().timestamp_millis(), Some(report));
        Ok(())
    }
}
