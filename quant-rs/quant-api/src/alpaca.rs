//! Reads the Alpaca paper account and live prices.
//!
//! This can only ask: nothing here places, changes or cancels an order. The address is that of
//! the paper account, so a key for real money gets no answer.

use std::{collections::HashMap, time::Duration};

use anyhow::{ensure, Context};
use chrono::{DateTime, FixedOffset, NaiveDate, Utc};
use reqwest::header::{HeaderMap, HeaderValue};
use serde::{
    de::{DeserializeOwned, Error},
    Deserialize, Deserializer,
};

const TRADING: &str = "https://paper-api.alpaca.markets/v2";
const DATA: &str = "https://data.alpaca.markets/v2";
const TIMEOUT: Duration = Duration::from_secs(10);

pub struct Alpaca {
    http: reqwest::Client,
    trading: String,
    data: String,
}

impl Alpaca {
    /// Reads `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`. `None` without them.
    pub fn from_env() -> anyhow::Result<Option<Self>> {
        let read = |name| std::env::var(name).ok().filter(|value| !value.is_empty());
        match (read("APCA_API_KEY_ID"), read("APCA_API_SECRET_KEY")) {
            (Some(key), Some(secret)) => Self::new(&key, &secret, TRADING, DATA).map(Some),
            _ => Ok(None),
        }
    }

    pub fn new(key: &str, secret: &str, trading: &str, data: &str) -> anyhow::Result<Self> {
        let mut headers = HeaderMap::new();
        for (name, value) in [("apca-api-key-id", key), ("apca-api-secret-key", secret)] {
            let mut value = HeaderValue::from_str(value).context("invalid Alpaca key")?;
            value.set_sensitive(true);
            headers.insert(name, value);
        }
        Ok(Self {
            http: reqwest::Client::builder()
                .default_headers(headers)
                .timeout(TIMEOUT)
                .build()?,
            trading: trading.to_string(),
            data: data.to_string(),
        })
    }

    async fn get<T: DeserializeOwned>(&self, url: String) -> anyhow::Result<T> {
        let answer = self
            .http
            .get(url)
            .send()
            .await
            .map_err(reqwest::Error::without_url)
            .context("Alpaca could not be reached")?;
        let status = answer.status();
        ensure!(status.is_success(), "Alpaca answered with error {status}");
        answer
            .json()
            .await
            .map_err(reqwest::Error::without_url)
            .context("Alpaca sent an unexpected answer")
    }

    pub async fn clock(&self) -> anyhow::Result<Clock> {
        self.get(format!("{}/clock", self.trading)).await
    }

    pub async fn account(&self) -> anyhow::Result<Account> {
        self.get(format!("{}/account", self.trading)).await
    }

    pub async fn positions(&self) -> anyhow::Result<Vec<Position>> {
        self.get(format!("{}/positions", self.trading)).await
    }

    /// The newest 100 orders, in any state.
    pub async fn orders(&self) -> anyhow::Result<Vec<Order>> {
        self.get(format!(
            "{}/orders?status=all&direction=desc&limit=100",
            self.trading
        ))
        .await
    }

    /// The value of the account at the end of each day since it exists.
    pub async fn history(&self) -> anyhow::Result<History> {
        self.get(format!(
            "{}/account/portfolio/history?period=all&timeframe=1D",
            self.trading
        ))
        .await
    }

    /// The days on which the market opens, both ends included.
    pub async fn trading_days(
        &self,
        from: NaiveDate,
        to: NaiveDate,
    ) -> anyhow::Result<Vec<TradingDay>> {
        self.get(format!("{}/calendar?start={from}&end={to}", self.trading))
            .await
    }

    /// The last trade, quote and daily bar of each stock. The free plan knows the live trades of
    /// one exchange, IEX.
    pub async fn snapshots(&self, symbols: &[String]) -> anyhow::Result<HashMap<String, Snapshot>> {
        let answers: HashMap<String, Option<Snapshot>> = self
            .get(format!(
                "{}/stocks/snapshots?feed=iex&symbols={}",
                self.data,
                symbols.join(",")
            ))
            .await?;
        Ok(answers
            .into_iter()
            .filter_map(|(symbol, snapshot)| Some((symbol, snapshot?)))
            .collect())
    }
}

#[derive(Debug, Deserialize)]
pub struct Clock {
    /// The time in New York.
    pub timestamp: DateTime<FixedOffset>,
    pub is_open: bool,
    pub next_open: DateTime<FixedOffset>,
    pub next_close: DateTime<FixedOffset>,
}

#[derive(Debug, Deserialize)]
pub struct Account {
    pub status: String,
    #[serde(deserialize_with = "decimal")]
    pub equity: f64,
    /// The equity at the close of the trading day before.
    #[serde(deserialize_with = "decimal")]
    pub last_equity: f64,
    #[serde(deserialize_with = "decimal")]
    pub cash: f64,
    #[serde(deserialize_with = "decimal")]
    pub buying_power: f64,
    pub trading_blocked: bool,
    pub account_blocked: bool,
    pub trade_suspended_by_user: bool,
}

#[derive(Debug, Deserialize)]
pub struct Position {
    pub symbol: String,
    /// Negative for a short position.
    #[serde(deserialize_with = "decimal")]
    pub qty: f64,
    #[serde(deserialize_with = "decimal")]
    pub avg_entry_price: f64,
    #[serde(deserialize_with = "decimal")]
    pub current_price: f64,
    #[serde(deserialize_with = "decimal")]
    pub market_value: f64,
    #[serde(deserialize_with = "decimal")]
    pub unrealized_pl: f64,
    #[serde(deserialize_with = "decimal")]
    pub unrealized_intraday_pl: f64,
}

#[derive(Debug, Deserialize)]
pub struct Order {
    pub id: String,
    pub symbol: String,
    pub side: String,
    #[serde(rename = "type")]
    pub kind: String,
    /// Missing for an order over an amount of money.
    #[serde(deserialize_with = "optional_decimal")]
    pub qty: Option<f64>,
    #[serde(deserialize_with = "decimal")]
    pub filled_qty: f64,
    #[serde(deserialize_with = "optional_decimal")]
    pub filled_avg_price: Option<f64>,
    #[serde(deserialize_with = "optional_decimal")]
    pub limit_price: Option<f64>,
    pub status: String,
    pub created_at: DateTime<Utc>,
    pub filled_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Deserialize)]
pub struct History {
    /// Seconds. Each is in the evening of its day in New York.
    pub timestamp: Vec<i64>,
    pub equity: Vec<Option<f64>>,
}

#[derive(Debug, Deserialize)]
pub struct TradingDay {
    pub date: NaiveDate,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub latest_trade: Option<Trade>,
    pub latest_quote: Option<Quote>,
    pub daily_bar: Option<DailyBar>,
    pub prev_daily_bar: Option<DailyBar>,
}

#[derive(Debug, Deserialize)]
pub struct Trade {
    #[serde(rename = "p")]
    pub price: f64,
    #[serde(rename = "t")]
    pub time: DateTime<Utc>,
}

/// A side without an offer has the price 0.
#[derive(Debug, Deserialize)]
pub struct Quote {
    #[serde(rename = "bp")]
    pub bid: f64,
    #[serde(rename = "ap")]
    pub ask: f64,
}

/// A regular session, without the trades before it opens and after it closes.
#[derive(Debug, Deserialize)]
pub struct DailyBar {
    /// Midnight in New York, which is the same day in UTC.
    #[serde(rename = "t")]
    pub start: DateTime<Utc>,
    #[serde(rename = "o")]
    pub open: f64,
    #[serde(rename = "h")]
    pub high: f64,
    #[serde(rename = "l")]
    pub low: f64,
    #[serde(rename = "c")]
    pub close: f64,
}

/// Alpaca writes amounts as text.
fn decimal<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    parse(&String::deserialize(deserializer)?)
}

fn optional_decimal<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<f64>, D::Error> {
    Option::<String>::deserialize(deserializer)?
        .map(|text| parse(&text))
        .transpose()
}

fn parse<E: Error>(text: &str) -> Result<f64, E> {
    match text.parse::<f64>() {
        Ok(number) if number.is_finite() => Ok(number),
        _ => Err(E::custom(format!("“{text}” is not an amount"))),
    }
}
