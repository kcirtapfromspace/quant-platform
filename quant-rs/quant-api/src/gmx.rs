//! Reads GMX V2 on Arbitrum: prices and funding from its public API, and what a trade costs from
//! its own contracts.
//!
//! Every request here only reads. Of a wallet it knows the public address and never a key, and
//! there is nothing that sends a transaction.

use std::{collections::HashMap, time::Duration};

use anyhow::{anyhow, ensure, Context, Result};
use reqwest::Client;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};

use crate::node::{address, int, keccak, to_int, uint, Block, Node, Wallet, Word};

const API: &str = "https://arbitrum-api.gmxinfra.io";
const RPC: &str = "https://arb1.arbitrum.io/rpc";
/// GMX replaces this contract with some of its releases. The current one is in
/// `docs/arbitrum-deployments.md` of the repository gmx-io/gmx-synthetics.
const READER: &str = "470fbC46bcC0f16532691Df360A07d8Bf5ee0789";
/// A newer one, which also tells the orders of a wallet.
const ORDER_READER: &str = "Ada708aFf0f1D784D28cd8Ff4d6D977fF9599e5D";
const DATA_STORE: &str = "FD70de6b91282D8017aA4E741e9Ae325CAb992d8";

/// GMX counts dollars, factors and yearly rates in units of 10^-30.
const UNIT: f64 = 1e30;

/// A market whose collateral is the coin itself or USDC. The simulation always uses USDC.
#[derive(Debug, PartialEq)]
pub struct Market {
    pub symbol: &'static str,
    address: &'static str,
    index: &'static str,
    long: &'static str,
    short: &'static str,
    /// Decimals of the index token.
    decimals: i32,
}

pub const MARKETS: [Market; 3] = [
    Market {
        symbol: "BTC",
        address: "47c031236e19d024b42f8AE6780E44A573170703",
        index: "47904963fc8b2340414262125aF798B9655E58Cd",
        long: "2f2a2543B76A4166549F7aaB2e75Bef0aefC5B0f",
        short: "af88d065e77c8cC2239327C5EDb3A432268e5831",
        decimals: 8,
    },
    Market {
        symbol: "ETH",
        address: "70d95587d40A2caf56bd97485aB3Eec10Bee6336",
        index: "82aF49447D8a07e3bd95BD0d56f35241523fBab1",
        long: "82aF49447D8a07e3bd95BD0d56f35241523fBab1",
        short: "af88d065e77c8cC2239327C5EDb3A432268e5831",
        decimals: 18,
    },
    Market {
        symbol: "SOL",
        address: "09400D9DB990D5ed3f35D7be61DfAEB900Af03C9",
        index: "2bcC6D6CdBbDC0a4071e48bb3B969b06B3330c07",
        long: "2bcC6D6CdBbDC0a4071e48bb3B969b06B3330c07",
        short: "af88d065e77c8cC2239327C5EDb3A432268e5831",
        decimals: 9,
    },
];

pub fn market(symbol: &str) -> Option<&'static Market> {
    MARKETS.iter().find(|market| market.symbol == symbol)
}

/// GMX has a lower and a higher price at any time, and a trader gets the worse one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Price {
    pub min: f64,
    pub max: f64,
}

impl Price {
    pub fn middle(self) -> f64 {
        (self.min + self.max) / 2.0
    }
    pub fn to_open(self, long: bool) -> f64 {
        if long {
            self.max
        } else {
            self.min
        }
    }
    pub fn to_close(self, long: bool) -> f64 {
        self.to_open(!long)
    }
}

/// The newest prices of every token, as the contracts want them.
pub struct Prices(HashMap<String, Ticker>);

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Ticker {
    token_address: String,
    min_price: String,
    max_price: String,
    /// Seconds.
    timestamp: i64,
}

impl Prices {
    fn ticker(&self, token: &str) -> Result<&Ticker> {
        self.0
            .get(&token.to_lowercase())
            .ok_or_else(|| anyhow!("GMX has no price for the token 0x{token}"))
    }

    pub fn of(&self, market: &Market) -> Result<Price> {
        let ticker = self.ticker(market.index)?;
        let scale = 10f64.powi(30 - market.decimals);
        let price = Price {
            min: ticker.min_price.parse::<f64>()? / scale,
            max: ticker.max_price.parse::<f64>()? / scale,
        };
        ensure!(
            price.min > 0.0 && price.min <= price.max && price.max.is_finite(),
            "GMX sent an impossible price for {}",
            market.symbol
        );
        Ok(price)
    }

    /// When GMX measured the price, in seconds.
    pub fn time(&self, market: &Market) -> Result<i64> {
        Ok(self.ticker(market.index)?.timestamp)
    }

    /// When GMX measured the oldest price of those that are traded here, in milliseconds.
    pub fn measured_at(&self) -> Result<i64> {
        let times = MARKETS.iter().map(|market| self.time(market));
        let times = times.collect::<Result<Vec<_>>>()?;
        Ok(times.into_iter().min().unwrap_or(0) * 1000)
    }

    /// The price of any token GMX knows, in dollars.
    pub fn of_token(&self, token: &str, decimals: i32) -> Result<f64> {
        let ticker = self.ticker(token)?;
        let middle = (ticker.min_price.parse::<f64>()? + ticker.max_price.parse::<f64>()?) / 2.0;
        Ok(middle / 10f64.powi(30 - decimals))
    }

    fn words(&self, market: &Market) -> Result<Vec<Word>> {
        let mut words = Vec::with_capacity(6);
        for token in [market.index, market.long, market.short] {
            let ticker = self.ticker(token)?;
            words.push(uint(ticker.min_price.parse()?));
            words.push(uint(ticker.max_price.parse()?));
        }
        Ok(words)
    }
}

/// What holding a position costs per year, as a fraction of its size. Negative: it earns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    pub long: f64,
    pub short: f64,
    /// How much more can be opened, in dollars.
    pub room_long: f64,
    pub room_short: f64,
}

impl Rates {
    pub fn cost(self, long: bool) -> f64 {
        if long {
            self.long
        } else {
            self.short
        }
    }
    pub fn room(self, long: bool) -> f64 {
        if long {
            self.room_long
        } else {
            self.room_short
        }
    }
}

#[derive(Deserialize)]
struct MarketInfos {
    /// Read one by one: other markets may lack what those here have.
    markets: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MarketInfo {
    net_rate_long: String,
    net_rate_short: String,
    available_liquidity_long: String,
    available_liquidity_short: String,
}

/// Fees and limits of a market, as fractions of a position's size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rules {
    /// The fee when a trade brings longs and shorts closer together, and when it does not.
    pub fee_balancing: f64,
    pub fee: f64,
    /// Below this much collateral, GMX closes a position.
    pub min_collateral: f64,
    pub min_collateral_usd: f64,
    pub liquidation_fee: f64,
    /// The most that market impact counts against a position when GMX looks whether to close it.
    pub max_liquidation_impact: f64,
}

impl Rules {
    pub fn fee(&self, balancing: bool) -> f64 {
        if balancing {
            self.fee_balancing
        } else {
            self.fee
        }
    }
}

/// What the contracts answer for a trade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fill {
    /// The price with the trade's effect on the market.
    pub price: f64,
    /// Dollars gained or lost by that effect. For a close, with the part kept since the opening.
    pub impact: f64,
    /// The trade brings longs and shorts closer together, which has a lower fee.
    pub balancing: bool,
}

/// An open position, as far as the price of closing it depends on it.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub size: f64,
    pub tokens: f64,
    /// The opening's effect on the market in tokens. GMX settles it at the close.
    pub pending_impact: f64,
}

#[derive(Deserialize)]
struct Candles {
    candles: Vec<[f64; 5]>,
}

/// One day of prices, in UTC.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Candle {
    /// Seconds.
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

pub struct Gmx {
    http: Client,
    api: String,
    /// GMX's contracts are on Arbitrum.
    pub node: Node,
}

impl Gmx {
    pub fn new(api: Option<String>, rpc: Option<String>) -> Result<Self> {
        let api = api.unwrap_or_else(|| API.into());
        let rpc = rpc.unwrap_or_else(|| RPC.into());
        let http = quant_crypto_egress::client(&[&api, &rpc])?
            .timeout(Duration::from_secs(10))
            .build()?;
        let node = Node::with(http.clone(), "Arbitrum", rpc);
        Ok(Self { http, api, node })
    }

    async fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        let answer = self.http.get(format!("{}{path}", self.api)).send().await;
        // The address of a request can hold a key of the operator, so errors leave it out.
        let answer = answer.map_err(|error| error.without_url())?;
        let answer = answer.error_for_status().map_err(|e| e.without_url())?;
        Ok(answer.json().await.map_err(|error| error.without_url())?)
    }

    pub async fn prices(&self) -> Result<Prices> {
        let tickers: Vec<Ticker> = self.get("/prices/tickers").await?;
        Ok(Prices(
            tickers
                .into_iter()
                .map(|ticker| {
                    let token = ticker.token_address.trim_start_matches("0x");
                    (token.to_lowercase(), ticker)
                })
                .collect(),
        ))
    }

    /// How far each price has moved in 24 hours, as a fraction, by GMX's name for the token.
    pub async fn day_changes(&self) -> Result<HashMap<String, f64>> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Day {
            token_symbol: String,
            open: f64,
            close: f64,
        }
        let days: Vec<Day> = self.get("/prices/24h").await?;
        let known = days.into_iter().filter(|day| day.open > 0.0);
        Ok(known
            .map(|day| (day.token_symbol, day.close / day.open - 1.0))
            .collect())
    }

    /// Funding and borrowing together, by symbol. A positive rate in GMX's answer is a cost.
    pub async fn rates(&self) -> Result<HashMap<&'static str, Rates>> {
        let infos: MarketInfos = self.get("/markets/info").await?;
        let mut rates = HashMap::new();
        for market in &MARKETS {
            let info = infos.markets.iter().find(|info| {
                let address = info["marketToken"].as_str().unwrap_or_default();
                address
                    .trim_start_matches("0x")
                    .eq_ignore_ascii_case(market.address)
            });
            let info =
                info.with_context(|| format!("GMX no longer lists the {} market", market.symbol))?;
            let info = MarketInfo::deserialize(info)?;
            let number = |text: &str| text.parse::<f64>().map(|value| value / UNIT);
            rates.insert(
                market.symbol,
                Rates {
                    long: number(&info.net_rate_long)?,
                    short: number(&info.net_rate_short)?,
                    room_long: number(&info.available_liquidity_long)?,
                    room_short: number(&info.available_liquidity_short)?,
                },
            );
        }
        Ok(rates)
    }

    /// Daily prices, oldest first. The last one is today's so far.
    pub async fn days(&self, market: &Market) -> Result<Vec<Candle>> {
        let path = format!(
            "/prices/candles?tokenSymbol={}&period=1d&limit=5000",
            market.symbol
        );
        let mut days: Vec<Candle> = self
            .get::<Candles>(&path)
            .await?
            .candles
            .into_iter()
            .map(|[time, open, high, low, close]| Candle {
                time: time as i64,
                open,
                high,
                low,
                close,
            })
            .collect();
        days.sort_by_key(|day| day.time);
        Ok(days)
    }

    pub async fn rules(&self, market: &Market) -> Result<Rules> {
        let address = address(market.address);
        let of = |name: &'static str, more: Option<Word>| {
            let mut parts = vec![address];
            parts.extend(more);
            self.setting(name, parts)
        };
        let (fee_balancing, fee, min_collateral, min_collateral_usd, liquidation_fee, impact) = tokio::try_join!(
            of("POSITION_FEE_FACTOR", Some(uint(1))),
            of("POSITION_FEE_FACTOR", Some(uint(0))),
            of("MIN_COLLATERAL_FACTOR_FOR_LIQUIDATION", None),
            self.setting("MIN_COLLATERAL_USD", Vec::new()),
            of("LIQUIDATION_FEE_FACTOR", None),
            of("MAX_POSITION_IMPACT_FACTOR_FOR_LIQUIDATIONS", None),
        )?;
        // The store answers 0 for a name it does not know, so a renamed setting would look free.
        ensure!(
            fee_balancing > 0.0 && fee > 0.0 && min_collateral > 0.0 && min_collateral_usd > 0.0,
            "GMX's fees for {} are not where they were",
            market.symbol
        );
        Ok(Rules {
            fee_balancing,
            fee,
            min_collateral,
            min_collateral_usd,
            liquidation_fee,
            max_liquidation_impact: impact,
        })
    }

    /// Reads one number from GMX's settings.
    async fn setting(&self, name: &str, parts: Vec<Word>) -> Result<f64> {
        let mut key = keccak(&text(name));
        if !parts.is_empty() {
            key = keccak(&[vec![key], parts].concat().concat());
        }
        let words = self.call(DATA_STORE, "getUint(bytes32)", &[key]).await?;
        Ok(to_int(words.first().context("GMX sent an empty answer")?)? as f64 / UNIT)
    }

    /// What opening a position of this many dollars would get now.
    pub async fn open(
        &self,
        market: &Market,
        prices: &Prices,
        long: bool,
        size: f64,
    ) -> Result<Fill> {
        let nothing = Held {
            size: 0.0,
            tokens: 0.0,
            pending_impact: 0.0,
        };
        let words = self.execution(market, prices, long, nothing, size).await?;
        fill(market, &words, 0)
    }

    /// What closing `size` dollars of a position would get now.
    pub async fn close(
        &self,
        market: &Market,
        prices: &Prices,
        long: bool,
        held: Held,
        size: f64,
    ) -> Result<Fill> {
        let words = self.execution(market, prices, long, held, -size).await?;
        fill(market, &words, 4)
    }

    async fn execution(
        &self,
        market: &Market,
        prices: &Prices,
        long: bool,
        held: Held,
        change: f64,
    ) -> Result<Vec<Word>> {
        let mut words = vec![address(DATA_STORE), address(market.address)];
        words.extend(prices.words(market)?);
        words.extend([
            int(dollars(held.size)?),
            int(tokens(held.tokens, market)?),
            int(dollars(change)?),
            int(tokens(held.pending_impact, market)?),
            uint(long.into()),
        ]);
        let signature = "getExecutionPrice(address,address,((uint256,uint256),(uint256,uint256),\
                         (uint256,uint256)),uint256,uint256,int256,int256,bool)";
        self.call(READER, signature, &words).await
    }

    /// How much work an order is for the network, as GMX reckons it for the fee.
    pub async fn work_per_order(&self) -> Result<f64> {
        let (fixed, per_price, factor, order) = tokio::try_join!(
            self.setting("ESTIMATED_GAS_FEE_BASE_AMOUNT_V2_1", Vec::new()),
            self.setting("ESTIMATED_GAS_FEE_PER_ORACLE_PRICE", Vec::new()),
            self.setting("ESTIMATED_GAS_FEE_MULTIPLIER_FACTOR", Vec::new()),
            // Closing takes as much.
            self.setting("INCREASE_ORDER_GAS_LIMIT", Vec::new()),
        )?;
        ensure!(
            factor > 0.0 && order > 0.0,
            "GMX's network fee is not where it was"
        );
        // An order needs the prices of the coin and of both sorts of collateral.
        Ok((fixed + 3.0 * per_price + order * factor) * UNIT)
    }

    /// The network's price for one unit of work, in ether.
    pub async fn price_of_work(&self) -> Result<f64> {
        let price = self.node.ask("eth_gasPrice", json!([])).await?;
        Ok(u128::from_str_radix(price.trim_start_matches("0x"), 16)? as f64 / 1e18)
    }

    /// What a wallet has at GMX: its open positions in any market, and the money in its orders.
    pub async fn owned(&self, wallet: &Wallet, prices: &Prices, at: &Block) -> Result<AtGmx> {
        let words = [
            address(DATA_STORE),
            wallet.word(),
            uint(0),
            uint(MOST_POSITIONS),
        ];
        let positions = "getAccountPositions(address,address,uint256,uint256)";
        let orders = "getAccountOrders(address,address,uint256,uint256)";
        let (positions, orders) = tokio::try_join!(
            self.node.call(READER, positions, &words, at),
            self.node.call(ORDER_READER, orders, &words, at)
        )?;
        // Where the list starts, its length, and then every position.
        let count = to_int(positions.get(1).context("GMX sent a short answer")?)? as usize;
        let records = &positions[2..];
        ensure!(
            records.len() == count * POSITION_WORDS,
            "GMX's positions are not laid out as they were"
        );
        let orders = read_orders(&orders)?;
        if count == 0 && orders.is_empty() {
            return Ok(AtGmx::default());
        }
        let (markets, tokens) =
            tokio::try_join!(self.get::<Listed>("/markets"), self.get::<Known>("/tokens"))?;
        let positions = records
            .chunks(POSITION_WORDS)
            .map(|record| owned(record, &orders, prices, &markets, &tokens));
        let waiting = orders.iter().filter(|order| order.holds_money());
        let waiting = waiting.map(|order| {
            let token = tokens.token(&order.token)?;
            Ok(token.amount(&order.deposit)? * token.price(prices)?)
        });
        Ok(AtGmx {
            positions: positions.collect::<Result<_>>()?,
            waiting: waiting.sum::<Result<_>>()?,
        })
    }

    /// Asks a contract without changing anything (`eth_call`).
    async fn call(&self, contract: &str, signature: &str, words: &[Word]) -> Result<Vec<Word>> {
        let newest = Block::newest();
        self.node.call(contract, signature, words, &newest).await
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtGmx {
    pub positions: Vec<Owned>,
    /// Dollars that GMX keeps for orders that are not carried out yet.
    pub waiting: f64,
}

/// A real position of a wallet. Funding, borrowing and the fee of closing it are not in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Owned {
    /// Its market, its collateral and its direction, which name it at GMX too.
    pub id: String,
    pub symbol: String,
    pub long: bool,
    pub size: f64,
    pub entry_price: f64,
    pub price: f64,
    /// What secures the position: the amount, and the dollars for one of it.
    pub deposit: f64,
    pub deposit_price: f64,
    pub gain: f64,
    /// When it was opened, or added to for the last time, in milliseconds. GMX keeps no other.
    pub opened_at: i64,
    pub exits: Vec<Exit>,
}

/// An order that waits at GMX to close a position, or a part of it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Exit {
    pub kind: ExitKind,
    pub price: f64,
    /// Of the position.
    pub share: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ExitKind {
    Stop,
    Target,
}

const MOST_POSITIONS: u128 = 100;
const POSITION_WORDS: usize = 14;

#[derive(Deserialize)]
struct Listed {
    markets: Vec<ListedMarket>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ListedMarket {
    market_token: String,
    index_token: String,
}

#[derive(Deserialize)]
struct Known {
    tokens: Vec<Token>,
}

impl Known {
    fn token(&self, word: &Word) -> Result<&Token> {
        let token = self.tokens.iter().find(|token| is(&token.address, word));
        token.context("GMX does not name a token of a position")
    }
}

#[derive(Deserialize)]
struct Token {
    symbol: String,
    address: String,
    decimals: i32,
}

impl Token {
    fn amount(&self, word: &Word) -> Result<f64> {
        Ok(to_int(word)? as f64 / 10f64.powi(self.decimals))
    }

    fn price(&self, prices: &Prices) -> Result<f64> {
        prices.of_token(self.address.trim_start_matches("0x"), self.decimals)
    }
}

fn is(text: &str, word: &Word) -> bool {
    let hex = text.trim_start_matches("0x");
    hex.len() == 40 && address(hex) == *word
}

/// An order of a wallet, with GMX's numbers.
struct Waiting {
    market: Word,
    token: Word,
    kind: i128,
    size: Word,
    deposit: Word,
    price: Word,
    long: bool,
    /// GMX tried it and could not. It may never try again.
    frozen: bool,
}

impl Waiting {
    /// Swaps, and what opens a position or adds to one. GMX takes their money when they are made.
    fn holds_money(&self) -> bool {
        matches!(self.kind, 0..=3 | 8)
    }

    fn closes(&self) -> Option<ExitKind> {
        match self.kind {
            5 => Some(ExitKind::Target),
            6 => Some(ExitKind::Stop),
            _ => None,
        }
    }
}

/// A list of places, of which each leads to a key and to the place of an order. The order starts
/// with the place of its addresses.
fn read_orders(words: &[Word]) -> Result<Vec<Waiting>> {
    let at = |index: usize| words.get(index).context("GMX sent a short answer");
    let follow = |from: usize, index: usize| -> Result<usize> {
        let bytes = usize::try_from(to_int(at(index)?)?)?;
        ensure!(
            bytes.is_multiple_of(32),
            "GMX's orders are not laid out as they were"
        );
        Ok(from + bytes / 32)
    };
    let list = follow(0, 0)?;
    let count = usize::try_from(to_int(at(list)?)?)?;
    ensure!(count <= words.len(), "GMX sent a short answer");
    let places = list + 1;
    (places..places + count)
        .map(|place| {
            let info = follow(places, place)?;
            let order = follow(info, info + 1)?;
            let who = follow(order, order)?;
            let yes = |index: usize| Ok::<_, anyhow::Error>(to_int(at(order + index)?)? != 0);
            Ok(Waiting {
                market: *at(who + 5)?,
                token: *at(who + 6)?,
                kind: to_int(at(order + 1)?)?,
                size: *at(order + 3)?,
                deposit: *at(order + 4)?,
                price: *at(order + 5)?,
                long: yes(14)?,
                frozen: yes(16)?,
            })
        })
        .collect()
}

/// Reads one position. Its words: account, market, collateral token, dollars, tokens, collateral,
/// then amounts for costs, two times, and the direction.
fn owned(
    record: &[Word],
    orders: &[Waiting],
    prices: &Prices,
    markets: &Listed,
    tokens: &Known,
) -> Result<Owned> {
    let market = markets
        .markets
        .iter()
        .find(|m| is(&m.market_token, &record[1]));
    let market = market.context("GMX does not name the market of a position")?;
    let index = market.index_token.trim_start_matches("0x");
    ensure!(index.len() == 40, "GMX sent a wrong address");
    let coin = tokens.token(&address(index))?;
    let paid = tokens.token(&record[2])?;
    let size = to_int(&record[3])? as f64 / UNIT;
    let held = coin.amount(&record[4])?;
    ensure!(held > 0.0, "GMX sent a position without a size");
    let (long, price) = (to_int(&record[13])? != 0, coin.price(prices)?);
    let rise = held * price - size;
    let mut exits = Vec::new();
    for order in orders {
        let mine = order.market == record[1] && order.token == record[2] && order.long == long;
        let Some(kind) = order.closes().filter(|_| mine && !order.frozen) else {
            continue;
        };
        exits.push(Exit {
            kind,
            price: to_int(&order.price)? as f64 / 10f64.powi(30 - coin.decimals),
            share: share_of(&order.size, size),
        });
    }
    let direction = if long { "long" } else { "short" };
    Ok(Owned {
        id: format!("{}-{}-{direction}", market.market_token, paid.symbol),
        symbol: coin.symbol.clone(),
        long,
        size,
        entry_price: size / held,
        price,
        deposit: paid.amount(&record[5])?,
        deposit_price: paid.price(prices)?,
        gain: if long { rise } else { -rise },
        opened_at: i64::try_from(to_int(&record[11])?)? * 1000,
        exits,
    })
}

/// The part of a position that an order closes. An order for all of it has the largest number that
/// there is, which reads as -1.
fn share_of(ordered: &Word, size: f64) -> f64 {
    match to_int(ordered) {
        Ok(part @ 0..) => (part as f64 / UNIT / size).min(1.0),
        _ => 1.0,
    }
}

/// The answer of `getExecutionPrice`: impact, price, balancing, kept impact, whole impact, excess.
fn fill(market: &Market, words: &[Word], impact: usize) -> Result<Fill> {
    ensure!(words.len() >= 6, "GMX sent a short answer");
    let price = to_int(&words[1])? as f64 / 10f64.powi(30 - market.decimals);
    ensure!(price > 0.0, "GMX sent no price for this trade");
    Ok(Fill {
        price,
        impact: to_int(&words[impact])? as f64 / UNIT,
        balancing: to_int(&words[2])? != 0,
    })
}

/// Where the text starts, its length, and its letters filled up to a whole number of words.
fn text(name: &str) -> Vec<u8> {
    let mut bytes = [uint(32), uint(name.len() as u128)].concat();
    bytes.extend(name.as_bytes());
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes
}

/// Dollars in GMX's unit, exact to a millionth of a dollar.
fn dollars(value: f64) -> Result<i128> {
    ensure!(
        value.abs() <= 1e8,
        "GMX is not asked about more than $100 million"
    );
    Ok((value * 1e6).round() as i128 * 10i128.pow(24))
}

fn tokens(value: f64, market: &Market) -> Result<i128> {
    let raw = value * 10f64.powi(market.decimals);
    ensure!(raw.abs() < 1e30, "That is too much {}", market.symbol);
    Ok(raw.round() as i128)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_order_closes_a_part_or_all_of_a_position() {
        let dollars = |dollars: u128| uint(dollars * 10u128.pow(30));
        assert_eq!(share_of(&dollars(5), 20.0), 0.25);
        assert_eq!(share_of(&dollars(20), 20.0), 1.0);
        // The position became smaller after the order.
        assert_eq!(share_of(&dollars(30), 20.0), 1.0);
        assert_eq!(share_of(&[0xff; 32], 20.0), 1.0);
        let mut large = [0; 32];
        large[0] = 0x7f;
        assert_eq!(share_of(&large, 20.0), 1.0);
    }

    #[test]
    fn texts_fill_whole_words() {
        assert_eq!(text("MIN_COLLATERAL_USD").len(), 3 * 32);
        assert_eq!(text("MIN_COLLATERAL_FACTOR_FOR_LIQUIDATION").len(), 4 * 32);
    }

    #[test]
    fn a_trader_gets_the_worse_price() {
        let price = Price {
            min: 99.0,
            max: 101.0,
        };
        assert_eq!((price.to_open(true), price.to_close(true)), (101.0, 99.0));
        assert_eq!((price.to_open(false), price.to_close(false)), (99.0, 101.0));
    }
}
