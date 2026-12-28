//! What dYdX tells everybody: prices, order books, trades, funding and fees.
//!
//! This only reads, and only public data. It knows no wallet, signs nothing, and has no way to send
//! an order.
//!
//! It asks dYdX directly, with a client of its own. Other crypto traffic of this server may go
//! through a gateway in another country, and HTTPS_PROXY then names it. dYdX's terms forbid a VPN as
//! a way around its rules on where people live, so these questions must not go there. A server that
//! dYdX does not answer has to live with that.

use std::{
    collections::BTreeMap,
    fmt,
    sync::atomic::{AtomicI64, Ordering},
    time::Duration,
};

use anyhow::{bail, ensure, Context, Result};
use chrono::{DateTime, Utc};
use reqwest::{header::HeaderMap, redirect::Policy, Client, StatusCode};
use serde::{de::DeserializeOwned, Deserialize, Deserializer, Serialize};

use super::now;

const INDEXER: &str = "https://indexer.dydx.trade/v4";
/// A public node of the chain. It knows the fees.
const NODE: &str = "https://dydx-ops-rest.kingnodes.com";
/// dYdX answers 100 questions in 10 seconds, for everybody at the same address together. The last
/// ones are left to others.
const LEFT_TO_OTHERS: i64 = 10;
const PAUSE: i64 = 10_000;
const LONGEST_PAUSE: i64 = 60_000;
/// dYdX sends at most this many candles or funding payments at once.
pub(super) const AT_ONCE: usize = 1_000;
/// The fee for taking orders from the book, if nobody can say what it is now.
const USUAL_FEE: f64 = 0.0005;

#[derive(Debug, PartialEq, Eq)]
pub struct Market {
    pub symbol: &'static str,
    ticker: &'static str,
}

pub const MARKETS: [Market; 3] = [
    Market {
        symbol: "BTC",
        ticker: "BTC-USD",
    },
    Market {
        symbol: "ETH",
        ticker: "ETH-USD",
    },
    Market {
        symbol: "SOL",
        ticker: "SOL-USD",
    },
];

pub fn market(symbol: &str) -> Option<&'static Market> {
    MARKETS.iter().find(|market| market.symbol == symbol)
}

/// dYdX refuses to answer a server at this place.
#[derive(Debug)]
pub struct Blocked;

impl fmt::Display for Blocked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("dYdX does not answer from here")
    }
}

impl std::error::Error for Blocked {}

// ── How dYdX writes things ────────────────────────────────────────────────────

fn parse<E: serde::de::Error>(text: &str) -> Result<f64, E> {
    let number = text.parse::<f64>().ok().filter(|n| n.is_finite());
    number.ok_or_else(|| E::custom(format!("{text:?} is no number")))
}

fn number<'de, D: Deserializer<'de>>(from: D) -> Result<f64, D::Error> {
    parse(&String::deserialize(from)?)
}

fn maybe<'de, D: Deserializer<'de>>(from: D) -> Result<Option<f64>, D::Error> {
    let text = Option::<String>::deserialize(from)?;
    text.map(|text| parse(&text)).transpose()
}

fn millis<'de, D: Deserializer<'de>>(from: D) -> Result<i64, D::Error> {
    Ok(DateTime::<Utc>::deserialize(from)?.timestamp_millis())
}

/// A market's state and its rules for margin.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarketData {
    status: String,
    #[serde(deserialize_with = "number")]
    clob_pair_id: f64,
    /// What stops, funding and forced closes go by.
    #[serde(rename = "oraclePrice", deserialize_with = "number")]
    pub oracle: f64,
    #[serde(rename = "priceChange24H", default, deserialize_with = "maybe")]
    change: Option<f64>,
    /// In dollars.
    #[serde(rename = "volume24H", deserialize_with = "number")]
    pub volume: f64,
    /// For the current hour, as far as it is known. Positive: longs pay shorts.
    #[serde(rename = "nextFundingRate", deserialize_with = "number")]
    pub funding: f64,
    #[serde(rename = "initialMarginFraction", deserialize_with = "number")]
    initial: f64,
    #[serde(rename = "maintenanceMarginFraction", deserialize_with = "number")]
    pub maintenance: f64,
    /// In coins.
    #[serde(deserialize_with = "number")]
    pub open_interest: f64,
    /// The margin for a new position grows while the open interest is between these, in dollars.
    #[serde(default, deserialize_with = "maybe")]
    open_interest_lower_cap: Option<f64>,
    #[serde(default, deserialize_with = "maybe")]
    open_interest_upper_cap: Option<f64>,
    /// The smallest part of a coin.
    #[serde(rename = "stepSize", deserialize_with = "number")]
    pub step: f64,
}

impl MarketData {
    fn check(self) -> Result<Self> {
        ensure!(self.oracle > 0.0, "the price is not above zero");
        ensure!(self.step > 0.0, "the smallest amount is not above zero");
        ensure!(
            0.0 < self.maintenance && self.maintenance <= self.initial && self.initial <= 1.0,
            "the rules for margin are impossible"
        );
        Ok(self)
    }

    pub fn is_open(&self) -> bool {
        self.status == "ACTIVE"
    }

    /// Change over 24 hours, as a fraction.
    pub fn day_change(&self) -> Option<f64> {
        let before = self.oracle - self.change?;
        (before > 0.0).then(|| self.oracle / before - 1.0)
    }

    pub fn most_leverage(&self) -> f64 {
        let open = self.open_interest * self.oracle;
        let grown = match (self.open_interest_lower_cap, self.open_interest_upper_cap) {
            (Some(lower), Some(upper)) if upper > lower => {
                ((open - lower) / (upper - lower)).clamp(0.0, 1.0)
            }
            _ => 0.0,
        };
        1.0 / (self.initial + (1.0 - self.initial) * grown)
    }
}

// ── The order book ────────────────────────────────────────────────────────────

/// Everything that is offered at one price.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Level {
    #[serde(deserialize_with = "number")]
    pub price: f64,
    /// In coins.
    #[serde(deserialize_with = "number")]
    pub size: f64,
}

impl Level {
    pub fn value(&self) -> f64 {
        self.price * self.size
    }
}

/// The best 100 prices of each side, best first.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct OrderBook {
    pub bids: Vec<Level>,
    pub asks: Vec<Level>,
}

impl OrderBook {
    fn check(mut self) -> Result<Self> {
        for side in [&mut self.bids, &mut self.asks] {
            // The size is zero for a moment after the last order at a price is gone.
            side.retain(|level| level.size > 0.0);
            ensure!(
                side.iter().all(|level| level.price > 0.0),
                "a price is not above zero"
            );
        }
        self.bids.sort_by(|a, b| b.price.total_cmp(&a.price));
        self.asks.sort_by(|a, b| a.price.total_cmp(&b.price));
        let (Some(bid), Some(ask)) = (self.bids.first(), self.asks.first()) else {
            bail!("one side of the order book is empty");
        };
        // Such orders would have traded with each other, so some of them are gone already.
        ensure!(
            bid.price < ask.price,
            "the order book is crossed: {} is bid and {} is asked",
            bid.price,
            ask.price
        );
        Ok(self)
    }

    pub fn middle(&self) -> f64 {
        (self.bids[0].price + self.asks[0].price) / 2.0
    }

    /// The average price of that many coins, taking one order after the other. None when there are
    /// not enough of them.
    pub fn fill(&self, buy: bool, coins: f64) -> Option<f64> {
        let side = if buy { &self.asks } else { &self.bids };
        let (mut left, mut paid) = (coins, 0.0);
        for level in side {
            let taken = left.min(level.size);
            paid += taken * level.price;
            left -= taken;
            // Coins come in small steps, and not in the last digits of a number.
            if left <= coins * 1e-9 {
                return Some(paid / coins);
            }
        }
        None
    }
}

// ── Candles, trades, funding ──────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Every {
    Hour,
    Day,
}

impl Every {
    /// In milliseconds.
    pub fn length(self) -> i64 {
        match self {
            Self::Hour => 3_600_000,
            Self::Day => 86_400_000,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Hour => "1HOUR",
            Self::Day => "1DAY",
        }
    }
}

/// An hour or a day.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Bar {
    /// When it began, in seconds.
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    /// In dollars.
    pub volume: f64,
    /// Between the best bid and the best ask at the end. Hours can pass without a trade.
    #[serde(skip)]
    pub middle: f64,
}

/// By when they began, in milliseconds.
pub type Bars = BTreeMap<i64, Bar>;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawCandle {
    #[serde(deserialize_with = "millis")]
    started_at: i64,
    #[serde(deserialize_with = "number")]
    open: f64,
    #[serde(deserialize_with = "number")]
    high: f64,
    #[serde(deserialize_with = "number")]
    low: f64,
    #[serde(deserialize_with = "number")]
    close: f64,
    #[serde(deserialize_with = "number")]
    usd_volume: f64,
    #[serde(default, deserialize_with = "maybe")]
    orderbook_mid_price_close: Option<f64>,
}

impl RawCandle {
    fn bar(self) -> Result<Bar> {
        let RawCandle {
            open,
            high,
            low,
            close,
            ..
        } = self;
        ensure!(
            0.0 < low
                && low <= open.min(close)
                && open.max(close) <= high
                && self.usd_volume >= 0.0,
            "a candle is impossible"
        );
        Ok(Bar {
            time: self.started_at / 1000,
            open,
            high,
            low,
            close,
            volume: self.usd_volume,
            middle: self
                .orderbook_mid_price_close
                .filter(|p| *p > 0.0)
                .unwrap_or(close),
        })
    }
}

/// Somebody traded.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all(deserialize = "camelCase"))]
pub struct Print {
    pub id: String,
    /// Whether the one who did not wait in the book bought.
    #[serde(rename(deserialize = "side"), deserialize_with = "is_buy")]
    pub bought: bool,
    #[serde(deserialize_with = "number")]
    pub price: f64,
    /// In coins.
    #[serde(deserialize_with = "number")]
    pub size: f64,
    /// Whether dYdX closed somebody's position with it.
    #[serde(rename(deserialize = "type"), deserialize_with = "is_forced")]
    pub forced: bool,
    #[serde(rename(deserialize = "createdAt"), deserialize_with = "millis")]
    pub at: i64,
}

fn is_buy<'de, D: Deserializer<'de>>(from: D) -> Result<bool, D::Error> {
    Ok(String::deserialize(from)? == "BUY")
}

fn is_forced<'de, D: Deserializer<'de>>(from: D) -> Result<bool, D::Error> {
    let kind = String::deserialize(from)?;
    Ok(kind == "LIQUIDATED" || kind == "DELEVERAGED")
}

/// What was paid at the end of an hour.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Funding {
    #[serde(rename = "effectiveAt", deserialize_with = "millis")]
    pub at: i64,
    /// Longs paid shorts this part of the position's value. Negative: they got it.
    #[serde(deserialize_with = "number")]
    pub rate: f64,
    #[serde(deserialize_with = "number")]
    pub price: f64,
}

// ── Fees ──────────────────────────────────────────────────────────────────────

/// What the chain takes from an order that does not wait in the book.
#[derive(Clone, Debug, PartialEq)]
pub struct Fees {
    /// For somebody who trades little.
    taker: f64,
    discounts: Vec<Discount>,
    /// Whether the chain said so, or it is what it usually is.
    pub known: bool,
}

/// A market is cheaper for some time.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
struct Discount {
    clob_pair_id: u32,
    start_time: DateTime<Utc>,
    end_time: DateTime<Utc>,
    /// The part of the fee that is still charged, in millionths.
    #[serde(default)]
    charge_ppm: u32,
}

impl Default for Fees {
    fn default() -> Self {
        Self {
            taker: USUAL_FEE,
            discounts: Vec::new(),
            known: false,
        }
    }
}

impl Fees {
    pub fn taker(&self, market: &MarketData, now: i64) -> f64 {
        let here = self.discounts.iter().find(|d| {
            f64::from(d.clob_pair_id) == market.clob_pair_id
                && (d.start_time.timestamp_millis()..d.end_time.timestamp_millis()).contains(&now)
        });
        self.taker * here.map_or(1.0, |d| f64::from(d.charge_ppm) / 1e6)
    }
}

// ── The questions ─────────────────────────────────────────────────────────────

pub struct Indexer {
    http: Client,
    address: String,
    node: String,
    /// dYdX has had enough questions until then.
    quiet_until: AtomicI64,
}

impl Indexer {
    /// Other addresses are for tests.
    pub fn new(address: Option<String>, node: Option<String>) -> Result<Self> {
        Ok(Self {
            http: Client::builder()
                // Never through a proxy, whatever the environment says. The reason is at the top.
                .no_proxy()
                // Only the two addresses above are asked, and none that an answer names.
                .redirect(Policy::none())
                .timeout(Duration::from_secs(10))
                .user_agent("price-reader")
                .build()?,
            address: address.unwrap_or_else(|| INDEXER.into()),
            node: node.unwrap_or_else(|| NODE.into()),
            quiet_until: AtomicI64::new(0),
        })
    }

    async fn ask<T: DeserializeOwned>(&self, question: String) -> Result<T> {
        ensure!(
            now() >= self.quiet_until.load(Ordering::Relaxed),
            "dYdX has had many questions and gets a pause"
        );
        let answer = self.http.get(format!("{}{question}", self.address));
        let answer = answer.send().await?;
        let status = answer.status();
        if let Some(until) = pause(status, answer.headers()) {
            self.quiet_until.store(until, Ordering::Relaxed);
        }
        if [
            StatusCode::FORBIDDEN,
            StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS,
        ]
        .contains(&status)
        {
            return Err(Blocked.into());
        }
        ensure!(
            !status.is_redirection(),
            "dYdX sends its readers somewhere else"
        );
        Ok(answer.error_for_status()?.json().await?)
    }

    /// When the newest block that dYdX's answers are made from was made.
    pub async fn block_time(&self) -> Result<i64> {
        #[derive(Deserialize)]
        struct Height {
            #[serde(deserialize_with = "millis")]
            time: i64,
        }
        Ok(self.ask::<Height>("/height".into()).await?.time)
    }

    pub async fn market(&self, market: &Market) -> Result<MarketData> {
        #[derive(Deserialize)]
        struct Answer {
            markets: BTreeMap<String, MarketData>,
        }
        let question = format!("/perpetualMarkets?ticker={}", market.ticker);
        let mut answer: Answer = self.ask(question).await?;
        let found = answer.markets.remove(market.ticker);
        found
            .with_context(|| format!("dYdX has no market for {}", market.symbol))?
            .check()
            .with_context(|| format!("the market for {}", market.symbol))
    }

    pub async fn book(&self, market: &Market) -> Result<OrderBook> {
        let question = format!("/orderbooks/perpetualMarket/{}", market.ticker);
        let book: OrderBook = self.ask(question).await?;
        book.check()
            .with_context(|| format!("the order book of {}", market.symbol))
    }

    /// The last ones, with the one that is not over yet.
    pub async fn bars(&self, market: &Market, every: Every, count: usize) -> Result<Bars> {
        #[derive(Deserialize)]
        struct Answer {
            candles: Vec<RawCandle>,
        }
        let question = format!(
            "/candles/perpetualMarkets/{}?resolution={}&limit={}",
            market.ticker,
            every.name(),
            count.min(AT_ONCE)
        );
        let answer: Answer = self.ask(question).await?;
        (answer.candles.into_iter())
            .map(|candle| Ok((candle.started_at, candle.bar()?)))
            .collect::<Result<_>>()
            .with_context(|| format!("the candles of {}", market.symbol))
    }

    /// Newest first.
    pub async fn prints(&self, market: &Market, count: usize) -> Result<Vec<Print>> {
        #[derive(Deserialize)]
        struct Answer {
            trades: Vec<Print>,
        }
        let question = format!("/trades/perpetualMarket/{}?limit={count}", market.ticker);
        Ok(self.ask::<Answer>(question).await?.trades)
    }

    /// Oldest first.
    pub async fn funding(&self, market: &Market, count: usize) -> Result<Vec<Funding>> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Answer {
            historical_funding: Vec<Funding>,
        }
        let count = count.min(AT_ONCE);
        let question = format!("/historicalFunding/{}?limit={count}", market.ticker);
        let mut payments = self.ask::<Answer>(question).await?.historical_funding;
        payments.sort_by_key(|payment| payment.at);
        Ok(payments)
    }

    pub async fn fees(&self) -> Result<Fees> {
        #[derive(Deserialize)]
        struct Answer<T> {
            params: T,
        }
        #[derive(Deserialize)]
        struct Tiers {
            tiers: Vec<Tier>,
        }
        #[derive(Deserialize)]
        struct Tier {
            taker_fee_ppm: u32,
        }
        let ask = |what: &str| {
            let page = format!("{}/dydxprotocol/v4/feetiers/{what}", self.node);
            async move { self.http.get(page).send().await?.error_for_status() }
        };
        let (tiers, discounts) = tokio::try_join!(
            ask("perpetual_fee_params"),
            ask("market_fee_discount_params")
        )?;
        let tiers: Answer<Tiers> = tiers.json().await?;
        let discounts: Answer<Vec<Discount>> = discounts.json().await?;
        // The first one is for everybody. The others need millions of dollars in a month.
        let first = tiers
            .params
            .tiers
            .first()
            .context("the chain names no fees")?;
        let taker = f64::from(first.taker_fee_ppm) / 1e6;
        ensure!(taker < 0.01, "a fee of {taker} is impossible");
        Ok(Fees {
            taker,
            discounts: discounts.params,
            known: true,
        })
    }
}

/// Until when to leave dYdX alone, if it had enough.
fn pause(status: StatusCode, headers: &HeaderMap) -> Option<i64> {
    let read = |name: &str| headers.get(name)?.to_str().ok()?.parse::<i64>().ok();
    let enough = read("ratelimit-remaining").is_some_and(|left| left < LEFT_TO_OTHERS);
    (enough || status == StatusCode::TOO_MANY_REQUESTS).then(|| {
        let until = read("ratelimit-reset").unwrap_or(now() + PAUSE);
        until.min(now() + LONGEST_PAUSE)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Recorded on 2026-12-28.
    const SOLANA: &str = include_str!("recorded/market-sol.json");
    const BITCOIN_BOOK: &str = include_str!("recorded/book-btc.json");

    fn solana() -> MarketData {
        let mut answer: serde_json::Value = serde_json::from_str(SOLANA).unwrap();
        serde_json::from_value(answer["markets"]["SOL-USD"].take()).unwrap()
    }

    fn book(bids: &[(f64, f64)], asks: &[(f64, f64)]) -> Result<OrderBook> {
        let side = |levels: &[(f64, f64)]| {
            let levels = levels.iter();
            levels.map(|&(price, size)| Level { price, size }).collect()
        };
        let (bids, asks) = (side(bids), side(asks));
        OrderBook { bids, asks }.check()
    }

    #[test]
    fn reads_a_market_as_dydx_sends_it() {
        let sol = solana().check().unwrap();
        assert!(sol.is_open());
        assert_eq!((sol.oracle, sol.maintenance), (58.99094999, 0.03));
        assert_eq!((sol.step, sol.clob_pair_id), (0.1, 5.0));
        // It fell by $1.05761649.
        let change = sol.day_change().unwrap();
        assert!((change + 0.017_612_6).abs() < 1e-6, "{change}");
        assert!((sol.most_leverage() - 20.0).abs() < 1e-9);
    }

    #[test]
    fn a_crowded_market_allows_less_leverage() {
        let with = |millions: f64| {
            let mut sol = solana();
            sol.open_interest = millions * 1e6 / sol.oracle;
            sol.most_leverage()
        };
        // The margin goes from 5% at $40 million to all of it at $100 million.
        for (millions, most) in [
            (40.0, 20.0),
            (70.0, 1.0 / 0.525),
            (100.0, 1.0),
            (500.0, 1.0),
        ] {
            assert!((with(millions) - most).abs() < 1e-9, "{millions}");
        }
    }

    #[test]
    fn impossible_markets_are_refused() {
        for (name, value) in [
            ("oraclePrice", "0"),
            ("stepSize", "0"),
            ("maintenanceMarginFraction", "0.2"),
        ] {
            let mut answer: serde_json::Value = serde_json::from_str(SOLANA).unwrap();
            answer["markets"]["SOL-USD"][name] = json!(value);
            let market = serde_json::from_value::<MarketData>(answer["markets"]["SOL-USD"].take());
            assert!(market.unwrap().check().is_err(), "{name}");
        }
        for value in ["NaN", "inf", "", "one"] {
            let level = json!({ "price": value, "size": "1" });
            assert!(serde_json::from_value::<Level>(level).is_err(), "{value}");
        }
    }

    #[test]
    fn a_real_book_with_thin_first_prices_costs_what_its_orders_say() {
        let book: OrderBook = serde_json::from_str(BITCOIN_BOOK).unwrap();
        let book = book.check().unwrap();
        assert_eq!(
            (book.bids[0].price, book.asks[0].price),
            (48_328.0, 48_374.0)
        );
        assert_eq!(book.middle(), 48_351.0);
        // $5 are for sale at the best price and $295 at the next, and then the price jumps.
        assert_eq!(book.fill(true, 0.0001), Some(48_374.0));
        let two = (0.0001 * 48_374.0 + 0.0061 * 48_396.0) / 0.0062;
        assert!((book.fill(true, 0.0062).unwrap() - two).abs() < 1e-6);
        let cost = |coins: f64, buy: bool| {
            (book.fill(buy, coins).unwrap() / book.middle() - 1.0).abs() * 1e4
        };
        assert!(
            (14.0..15.0).contains(&cost(0.0103, true)),
            "{}",
            cost(0.0103, true)
        );
        assert!(
            (4.0..5.0).contains(&cost(0.0103, false)),
            "{}",
            cost(0.0103, false)
        );
        // More than all 100 prices together.
        assert_eq!(book.fill(true, 1e6), None);
    }

    #[test]
    fn broken_books_are_refused() {
        assert!(book(&[(99.0, 1.0)], &[(101.0, 1.0)]).is_ok());
        assert!(book(&[(101.0, 1.0)], &[(101.0, 1.0)]).is_err());
        assert!(book(&[(99.0, 1.0), (102.0, 1.0)], &[(101.0, 1.0)]).is_err());
        assert!(book(&[], &[(101.0, 1.0)]).is_err());
        // Nothing is left of the order that would cross it.
        let book = book(&[(102.0, 0.0), (98.0, 1.0), (99.0, 1.0)], &[(101.0, 1.0)]);
        assert_eq!(book.unwrap().middle(), 100.0);
    }

    #[test]
    fn a_market_can_be_cheaper_for_some_time() {
        let day = |text: &str| text.parse::<DateTime<Utc>>().unwrap();
        let fees = Fees {
            taker: 0.0005,
            discounts: serde_json::from_value(json!([{ "clob_pair_id": 5,
                "start_time": "2026-05-01T00:00:00Z", "end_time": "2026-06-30T23:59:59Z",
                "charge_ppm": 250_000 }]))
            .unwrap(),
            known: true,
        };
        let sol = solana();
        let at = |text| fees.taker(&sol, day(text).timestamp_millis());
        assert_eq!(at("2026-06-01T00:00:00Z"), 0.000125);
        assert_eq!(at("2026-12-28T00:00:00Z"), 0.0005);
        let mut bitcoin = solana();
        bitcoin.clob_pair_id = 0.0;
        let june = day("2026-06-01T00:00:00Z").timestamp_millis();
        assert_eq!(fees.taker(&bitcoin, june), 0.0005);
    }

    #[test]
    fn leaves_dydx_alone_before_it_has_had_enough() {
        let until = now() + 4_000;
        let headers = |left: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("ratelimit-remaining", left.parse().unwrap());
            headers.insert("ratelimit-reset", until.to_string().parse().unwrap());
            headers
        };
        assert_eq!(pause(StatusCode::OK, &headers("50")), None);
        assert_eq!(pause(StatusCode::OK, &headers("3")), Some(until));
        assert_eq!(
            pause(StatusCode::TOO_MANY_REQUESTS, &headers("0")),
            Some(until)
        );
        let blind = pause(StatusCode::TOO_MANY_REQUESTS, &HeaderMap::new()).unwrap();
        assert!((now() + 1..=now() + PAUSE).contains(&blind));
    }
}
