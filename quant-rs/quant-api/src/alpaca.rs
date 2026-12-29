//! The Alpaca paper account and live prices.
//!
//! The address is that of the paper account, so a key for real money gets no answer. What changes
//! the account is at the end of `impl Alpaca`: it can only end things, not open a position.

use std::{collections::HashMap, time::Duration};

use anyhow::{ensure, Context};
use chrono::{DateTime, FixedOffset, NaiveDate, Utc};
use reqwest::{
    header::{HeaderMap, HeaderValue},
    RequestBuilder,
};
use serde::{
    de::{DeserializeOwned, Error},
    Deserialize, Deserializer,
};
use serde_json::json;

use crate::error::ApiError;

const TRADING: &str = "https://paper-api.alpaca.markets/v2";
const DATA: &str = "https://data.alpaca.markets/v2";
const TIMEOUT: Duration = Duration::from_secs(10);
/// Of prices for one question. Alpaca decides how much is on a page.
const MOST_PAGES: usize = 100;

#[derive(Clone)]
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

    /// Prices of the past, from all exchanges. The free plan has them after 15 minutes, so `until`
    /// has to be longer ago than that. A stock without prices is missing in the answer.
    pub async fn bars(
        &self,
        symbols: &[String],
        every: Every,
        prices: Prices,
        from: NaiveDate,
        until: DateTime<Utc>,
    ) -> anyhow::Result<HashMap<String, Vec<DailyBar>>> {
        let mut query = vec![
            ("feed", "sip".to_string()),
            ("symbols", symbols.join(",")),
            ("timeframe", every.name().to_string()),
            ("adjustment", prices.name().to_string()),
            ("start", from.to_string()),
            (
                "end",
                until.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            ),
            ("limit", "10000".to_string()),
        ];
        let first = query.len();
        let mut all: HashMap<String, Vec<DailyBar>> = HashMap::new();
        for _ in 0..MOST_PAGES {
            let address = format!("{}/stocks/bars", self.data);
            let page: BarPage = self
                .get(reqwest::Url::parse_with_params(&address, &query)?.into())
                .await?;
            for (symbol, bars) in page.bars.unwrap_or_default() {
                all.entry(symbol).or_default().extend(bars);
            }
            let Some(next) = page.next_page_token else {
                return Ok(all);
            };
            query.truncate(first);
            query.push(("page_token", next));
        }
        anyhow::bail!("Alpaca has too many prices for one question")
    }

    /// Orders that can still be filled, of one stock or of all.
    pub async fn open_orders(&self, symbol: Option<&str>) -> anyhow::Result<Vec<Order>> {
        let one = symbol.map(|symbol| format!("&symbols={symbol}"));
        self.get(format!(
            "{}/orders?status=open&limit=500{}",
            self.trading,
            one.unwrap_or_default()
        ))
        .await
    }

    /// Sends a change. The answer is only that Alpaca took it, not that it is done.
    async fn change(&self, request: RequestBuilder) -> Result<String, ApiError> {
        let lost = |problem: reqwest::Error| {
            tracing::warn!("a change got no answer: {}", problem.without_url());
            ApiError::Unavailable(
                "Alpaca did not answer, so it is not known whether this was done. It is safe to try again."
                    .into(),
            )
        };
        let answer = request.send().await.map_err(lost)?;
        let status = answer.status();
        let body = answer.text().await.map_err(lost)?;
        if status.is_success() {
            return Ok(body);
        }
        #[derive(Deserialize)]
        struct Reason {
            message: String,
        }
        let reason = serde_json::from_str(&body)
            .map_or_else(|_| format!("error {status}"), |Reason { message }| message);
        Err(if status.is_client_error() {
            ApiError::Refused(format!("Alpaca refused this: {reason}"))
        } else {
            ApiError::Unavailable(format!("Alpaca could not do this: {reason}"))
        })
    }

    /// Makes Alpaca refuse every new order for the account, whichever program sends it, or
    /// accept them again. It stays that way until it is changed.
    pub async fn suspend(&self, suspend: bool) -> Result<(), ApiError> {
        #[derive(Deserialize)]
        struct Settings {
            suspend_trade: bool,
        }
        let url = format!("{}/account/configurations", self.trading);
        let body = json!({ "suspend_trade": suspend });
        let answer = self.change(self.http.patch(url).json(&body)).await?;
        match serde_json::from_str::<Settings>(&answer) {
            Ok(now) if now.suspend_trade == suspend => Ok(()),
            _ => Err(ApiError::Unavailable(
                "Alpaca did not confirm the change. Try again.".into(),
            )),
        }
    }

    pub async fn cancel(&self, order: &str) -> Result<(), ApiError> {
        let url = format!("{}/orders/{order}", self.trading);
        self.change(self.http.delete(url)).await.map(drop)
    }

    /// Sends a market order over the whole position. Alpaca knows its size at that moment, so
    /// this cannot sell more than there is, however often it is sent.
    pub async fn close(&self, symbol: &str) -> Result<(), ApiError> {
        let url = format!("{}/positions/{symbol}", self.trading);
        self.change(self.http.delete(url)).await.map(drop)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Every {
    Day,
    Hour,
}

impl Every {
    fn name(self) -> &'static str {
        match self {
            Every::Day => "1Day",
            Every::Hour => "1Hour",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Prices {
    /// As they were paid.
    Paid,
    /// For the shares of today: a split since then is taken into account.
    ForSharesOfToday,
}

impl Prices {
    fn name(self) -> &'static str {
        match self {
            Prices::Paid => "raw",
            Prices::ForSharesOfToday => "split",
        }
    }
}

#[derive(Debug, Deserialize)]
struct BarPage {
    bars: Option<HashMap<String, Vec<DailyBar>>>,
    next_page_token: Option<String>,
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

impl Order {
    /// Whether it can still be filled. A state that is not known here counts as open.
    pub fn is_open(&self) -> bool {
        !matches!(
            self.status.as_str(),
            "filled" | "canceled" | "expired" | "rejected" | "replaced"
        )
    }

    /// Whether it is about to close the whole position.
    pub fn closes(&self, position: &Position) -> bool {
        let side = if position.qty > 0.0 { "sell" } else { "buy" };
        let left = self.qty.map_or(0.0, |qty| qty - self.filled_qty);
        self.is_open()
            && self.symbol == position.symbol
            && self.kind == "market"
            && self.side == side
            && left >= position.qty.abs()
    }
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

/// A regular session, without the trades before it opens and after it closes. [`Alpaca::bars`] has
/// hours in the same form, also those outside of a session.
#[derive(Debug, Deserialize)]
pub struct DailyBar {
    /// For a day midnight in New York, which is the same day in UTC.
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
