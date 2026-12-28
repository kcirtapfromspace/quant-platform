//! A second paper account for leveraged crypto, with the prices and rules of dYdX.
//!
//! The trades exist only in a file of this server. Nothing here can send an order: dYdX's perpetuals
//! are not open to people in the United States, so there is no key, no wallet and no signature, and
//! there must not be one.
//!
//! dYdX has an order book, so an order is filled with the orders that wait there at that moment, one
//! after the other. A position needs a stop, and gets the size with which the stop loses what the
//! person wants to risk. Stops, funding and forced closes go by dYdX's oracle price, as they do
//! there. What is left out: the seconds between an order and its execution, and that orders in the
//! book can be withdrawn before they are reached.

mod account;
mod indexer;

use std::{
    collections::HashMap,
    fmt::Write as _,
    path::Path,
    sync::{Arc, OnceLock, PoisonError, RwLock},
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use chrono::Utc;
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use tokio::{sync::Mutex, time::sleep};
use tracing::{info, warn};

use crate::{
    balances::{Exposure, Past},
    crypto::{
        guards::{self, MOST_RISK},
        Aim, AimWish, CryptoAccount, Side,
    },
    error::ApiError,
    ws::WsEvent,
    AppState,
};
use account::{is_long, size, Account, NoSize, Order, Position};
pub use account::{ClosedBy, Trade};
use indexer::{
    market, Bars, Blocked, Every, Fees, Level, Market, MarketData, OrderBook, AT_ONCE, MARKETS,
};
pub use indexer::{Bar, Indexer, Print};

const PAUSE: Duration = Duration::from_secs(5);
// In milliseconds, like all times here.
const PRINTS_EVERY: i64 = 15_000;
const HOURS_EVERY: i64 = 30_000;
const DAYS_EVERY: i64 = 600_000;
const FEES_EVERY: i64 = 3_600_000;
const FUNDING_AGAIN: i64 = 30_000;
/// The payment of an hour is known a moment after the hour.
const AFTER_THE_HOUR: i64 = 20_000;
/// One failed request is no news. After this long without an answer the dashboard says so.
const PATIENCE: i64 = 60_000;
/// Nothing is traded at prices older than this.
const OLDEST: i64 = 30_000;
/// Several questions about a trade within this time share one answer.
const FRESH: i64 = 2_000;

const HOUR: i64 = 3_600_000;
/// The hours whose volume is the usual one.
const WEEK: i64 = 7 * 24;
/// A normal day is told after this many hours, and an hour counts half as much five days later. The
/// rules for breakouts do the same.
const NORMAL_FROM: usize = 20 * 24;
const NORMAL_HALF: f64 = 5.0 * 24.0;

/// A new position is not opened from a book that is this far from the oracle's price.
const FARTHEST_BOOK: f64 = 0.02;
const SMALLEST_PAYMENT: f64 = 10.0;

/// How far from the middle the orders are added up.
const DEPTHS: [f64; 5] = [0.001, 0.0025, 0.005, 0.01, 0.02];
/// Large orders are looked for this far from the middle, and are this many times the usual one.
const LARGE_WITHIN: f64 = 0.03;
const LARGE: f64 = 3.0;
const LARGE_SHOWN: usize = 4;
const PRINTS: usize = 20;

#[derive(Clone, Debug)]
pub struct Settings {
    /// Dollars in a new account.
    pub start: f64,
    pub max_leverage: f64,
}

// ── What the dashboard sends and gets ─────────────────────────────────────────

/// A trade to look at or to make.
#[derive(Clone, Debug, Deserialize)]
pub struct Wish {
    pub symbol: String,
    pub side: Side,
    /// The price that closes the position.
    pub stop: f64,
    /// Whether the stop follows the price.
    pub trailing: bool,
    /// What may be lost at the stop, as a part of the account.
    pub risk: f64,
    /// How many times larger than what is put in the position is.
    pub leverage: f64,
    pub target: Option<AimWish>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OpenRequest {
    /// Chosen by the sender. Sending a request twice opens one position.
    pub id: String,
    #[serde(flatten)]
    pub wish: Wish,
}

/// What a trade would get now. Amounts are in dollars.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Preview {
    pub coins: f64,
    pub size: f64,
    pub payment: f64,
    /// The average of the orders that it takes.
    pub price: f64,
    /// How much worse that is than the middle of the book.
    pub spread_cost: f64,
    pub fee: f64,
    /// At the rate of this hour. Negative: it earns.
    pub funding_per_day: f64,
    /// With both fees.
    pub loss_at_stop: f64,
    /// dYdX closes the position at this price.
    pub liquidation_price: Option<f64>,
}

/// Answer of `/api/v1/dydx`. Times are in milliseconds.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DydxView {
    /// Whether this server has a paper account for dYdX.
    pub active: bool,
    pub updated_at: Option<i64>,
    /// Why the values are old, if they are.
    pub problem: Option<String>,
    /// dYdX refuses to answer this server, so it does not ask any more.
    pub blocked: bool,
    pub most_risk: f64,
    /// Whether the chain itself told the fees. Otherwise they are what they usually are.
    pub fees_known: bool,
    pub markets: Vec<MarketView>,
    pub account: Option<CryptoAccount>,
    pub positions: Vec<PositionView>,
    /// Closed positions, newest first.
    pub trades: Vec<Trade>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MarketView {
    pub symbol: &'static str,
    /// Whether dYdX trades it at the moment.
    pub open: bool,
    /// The oracle's price.
    pub price: f64,
    /// Over 24 hours, as a fraction.
    pub day_change: Option<f64>,
    pub bid: f64,
    pub ask: f64,
    /// Longs pay shorts this part of the size in an hour. Negative: they get it.
    pub funding: f64,
    /// The fee for an order that does not wait in the book, as a part of its size.
    pub fee: f64,
    pub max_leverage: f64,
    /// How far the price goes on a normal day, as a fraction.
    pub normal_day: Option<f64>,
    /// Dollars that were traded in 24 hours.
    pub volume: f64,
    /// Dollars in open positions.
    pub open_interest: f64,
    pub hour: Option<HourView>,
    pub depth: Vec<Depth>,
    /// Best price first.
    pub large_bids: Vec<Waiting>,
    pub large_asks: Vec<Waiting>,
    /// Newest first.
    pub prints: Vec<Print>,
}

/// Dollars that were traded in an hour.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct HourView {
    pub began: i64,
    pub so_far: f64,
    /// In the hour before.
    pub last: f64,
    /// In the hour in the middle, when those of the last 7 days are sorted by it.
    pub usual: f64,
}

/// Dollars that wait up to a distance from the middle of the book. Missing when the book that dYdX
/// tells ends before that.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Depth {
    pub within: f64,
    pub bids: Option<f64>,
    pub asks: Option<f64>,
}

/// Orders at one price that are larger than the others.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Waiting {
    pub price: f64,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PositionView {
    pub id: String,
    pub symbol: String,
    pub side: Side,
    pub coins: f64,
    pub size: f64,
    /// What its coins cost now.
    pub in_market: f64,
    pub payment: f64,
    /// Size over what is left of the payment.
    pub leverage: Option<f64>,
    pub entry_price: f64,
    /// The oracle's price.
    pub price: f64,
    pub stop: f64,
    /// How much less it is worth there than now.
    pub lost_at_stop: f64,
    pub trailing: bool,
    pub target: Option<Aim>,
    /// The stop is reached, and the book has too few orders to close the position.
    pub stuck: bool,
    pub liquidation_price: Option<f64>,
    /// What closing would bring.
    pub value: f64,
    pub gain: f64,
    pub funding: f64,
    pub risk: f64,
    pub opened_at: i64,
}

// ── The desk: dYdX's newest answers and the account ───────────────────────────

/// A market as it was at one moment.
#[derive(Clone)]
struct Known {
    data: MarketData,
    book: OrderBook,
    at: i64,
}

#[derive(Default)]
struct Feed {
    markets: HashMap<&'static str, Known>,
    /// When the newest block that dYdX told about was made.
    block_at: i64,
    prints: HashMap<&'static str, Vec<Print>>,
    prints_at: i64,
    hours: HashMap<&'static str, Bars>,
    hours_at: i64,
    days: HashMap<&'static str, Bars>,
    days_at: i64,
    fees: Fees,
    fees_at: i64,
    funding_at: i64,
    updated_at: Option<i64>,
    blocked: bool,
}

/// All readers get their answers from here, so more of them ask dYdX nothing more.
pub struct Desk {
    indexer: Indexer,
    settings: Settings,
    feed: RwLock<Feed>,
    /// Held while somebody asks for a fresh price, so that others wait for the same answer.
    asking: Mutex<()>,
    /// Held while a trade is priced and booked, so two trades cannot spend the same money.
    account: Mutex<Account>,
    view: RwLock<DydxView>,
}

/// The dYdX account of this server, if it has one.
#[derive(Default)]
pub struct Dydx(OnceLock<Desk>);

/// Opens the account and keeps it up to date in the background.
pub fn start(
    state: Arc<AppState>,
    indexer: Indexer,
    path: &Path,
    settings: Settings,
) -> Result<()> {
    let desk = Desk {
        indexer,
        feed: RwLock::default(),
        asking: Mutex::default(),
        account: Mutex::new(Account::open(path, settings.start)?),
        view: RwLock::new(DydxView {
            active: true,
            most_risk: MOST_RISK,
            ..DydxView::default()
        }),
        settings,
    };
    ensure!(
        state.dydx.0.set(desk).is_ok(),
        "the dYdX account is already open"
    );
    info!("paper account at dYdX's prices in {}", path.display());
    tokio::spawn(async move {
        let started = now();
        let mut told = false;
        while let Some(desk) = state.dydx.0.get() {
            let answer = desk.refresh().await;
            let refused = matches!(&answer, Err(error) if error.is::<Blocked>());
            match answer {
                Ok(()) => told = false,
                Err(error) => {
                    if !told {
                        warn!("no prices from dYdX: {error:#}");
                        told = true;
                    }
                    desk.note_silence(started, refused);
                }
            }
            let _ = state.broadcast_tx.send(desk.event());
            if refused {
                // There is no way around this, and no use in asking on.
                return;
            }
            sleep(PAUSE).await;
        }
    });
    Ok(())
}

fn now() -> i64 {
    Utc::now().timestamp_millis()
}

fn silent(error: anyhow::Error) -> ApiError {
    warn!("a trade at dYdX's prices was not possible: {error:#}");
    let reason = if error.is::<Blocked>() {
        "dYdX does not answer from here, so nothing was traded."
    } else {
        "dYdX does not answer, so nothing was traded. Try again."
    };
    ApiError::Unavailable(reason.into())
}

fn refused(reason: impl Into<String>) -> ApiError {
    ApiError::Refused(reason.into())
}

/// A price for a person.
fn dollars(price: f64) -> String {
    format!("${price:.2}")
}

impl Dydx {
    pub fn view(&self) -> DydxView {
        self.0.get().map(Desk::view).unwrap_or_default()
    }

    pub fn desk(&self) -> Result<&Desk, ApiError> {
        let missing = || ApiError::NotFound("This server has no account at dYdX's prices".into());
        self.0.get().ok_or_else(missing)
    }

    /// For the cluster's monitoring. It needs no key, so it names no amounts and no coins.
    pub fn metrics(&self) -> String {
        let view = self.view();
        let mut text = String::new();
        if !view.active {
            return text;
        }
        let mut gauge = |name: &str, help: &str, value: Option<f64>| {
            let _ = writeln!(text, "# HELP {name} {help}\n# TYPE {name} gauge");
            if let Some(value) = value {
                let _ = writeln!(text, "{name} {value}");
            }
        };
        let seconds = |millis: Option<i64>| Some(millis.unwrap_or(0) as f64 / 1000.0);
        gauge(
            "quant_dydx_last_success_timestamp_seconds",
            "When all markets of dYdX last answered. 0 means never since the start.",
            seconds(view.updated_at),
        );
        gauge(
            "quant_dydx_blocked",
            "Whether dYdX refuses to answer this server. It then no longer asks until it is started again.",
            Some(f64::from(u8::from(view.blocked))),
        );
        let account = view.account.as_ref();
        gauge(
            "quant_dydx_drawdown_ratio",
            "How far the account at dYdX's prices is below its highest value, as a fraction.",
            account.map(|account| account.drawdown),
        );
        gauge(
            "quant_dydx_positions",
            "Open positions at dYdX's prices.",
            account.map(|_| view.positions.len() as f64),
        );
        gauge(
            "quant_dydx_stops_stuck",
            "Positions whose stop is reached while the order book is too thin to close them.",
            account.map(|_| view.positions.iter().filter(|p| p.stuck).count() as f64),
        );
        let distances = view.positions.iter();
        let distances =
            distances.filter_map(|p| Some((p.liquidation_price? / p.price - 1.0).abs()));
        gauge(
            "quant_dydx_forced_close_distance_ratio",
            "The smallest price move that makes dYdX close a position, as a fraction.",
            distances.reduce(f64::min),
        );
        let forced = view.trades.iter().filter(|t| t.closed_by == ClosedBy::Dydx);
        gauge(
            "quant_dydx_last_forced_close_timestamp_seconds",
            "When dYdX's rules last closed a position. 0 means never.",
            seconds(forced.map(|t| t.closed_at).max()),
        );
        text
    }
}

impl Desk {
    pub fn view(&self) -> DydxView {
        let view = self.view.read().unwrap_or_else(PoisonError::into_inner);
        view.clone()
    }

    pub fn event(&self) -> WsEvent {
        WsEvent::Dydx(Box::new(self.view()))
    }

    /// Daily prices, oldest first. The last day is not over.
    pub fn days(&self, symbol: &str) -> Option<Vec<Bar>> {
        self.read_feed(|feed| Some(feed.days.get(symbol)?.values().copied().collect()))
    }

    /// Hourly prices, oldest first. The last hour is not over.
    pub fn hours(&self, symbol: &str) -> Option<Vec<Bar>> {
        self.read_feed(|feed| Some(feed.hours.get(symbol)?.values().copied().collect()))
    }

    fn read_feed<T>(&self, read: impl FnOnce(&Feed) -> T) -> T {
        read(&self.feed.read().unwrap_or_else(PoisonError::into_inner))
    }

    fn change_feed(&self, change: impl FnOnce(&mut Feed)) {
        change(&mut self.feed.write().unwrap_or_else(PoisonError::into_inner));
    }

    // ── The questions ─────────────────────────────────────────────────────────

    async fn refresh(&self) -> Result<()> {
        self.look_at_the_block().await?;
        let mut trouble = Ok(());
        for answer in join_all(MARKETS.iter().map(|market| self.look_at(market))).await {
            // Trouble with one market is no reason to leave the positions in the others alone.
            trouble = trouble.and(answer.map(|_| ()));
        }
        if trouble.is_ok() {
            self.change_feed(|feed| feed.updated_at = Some(now()));
        }
        let mut account = self.account.lock().await;
        let funding = self.count_funding(&mut account).await;
        self.mind_positions(&mut account)?;
        drop(account);
        // The money that is out there came first. This is for looking at.
        let rest = self.look_at_the_rest().await;
        let mut account = self.account.lock().await;
        let shown = self.show(&mut account);
        trouble.and(funding).and(rest).and(shown)
    }

    async fn look_at_the_block(&self) -> Result<()> {
        let block_at = self.indexer.block_time().await?;
        self.change_feed(|feed| feed.block_at = block_at);
        self.check_block()
    }

    /// The order book does not say how old it is, but dYdX says how far behind the chain it is.
    fn check_block(&self) -> Result<()> {
        let age = now() - self.read_feed(|feed| feed.block_at);
        ensure!(
            age <= OLDEST,
            "dYdX's prices are {} seconds old",
            age / 1000
        );
        Ok(())
    }

    async fn look_at(&self, market: &'static Market) -> Result<Known> {
        let (data, book) =
            tokio::try_join!(self.indexer.market(market), self.indexer.book(market))?;
        let known = Known {
            data,
            book,
            at: now(),
        };
        self.change_feed(|feed| {
            feed.markets.insert(market.symbol, known.clone());
        });
        Ok(known)
    }

    async fn look_at_the_rest(&self) -> Result<()> {
        let is_due = |at: i64, every: i64| now() - at >= every;
        let (fees_at, prints_at, hours_at, days_at) =
            self.read_feed(|feed| (feed.fees_at, feed.prints_at, feed.hours_at, feed.days_at));
        if is_due(fees_at, FEES_EVERY) {
            let fees = self.indexer.fees().await;
            if let Err(error) = &fees {
                warn!("the chain does not tell its fees: {error:#}");
            }
            self.change_feed(|feed| {
                feed.fees_at = now();
                if let Ok(fees) = fees {
                    feed.fees = fees;
                }
            });
        }
        if is_due(prints_at, PRINTS_EVERY) {
            for market in &MARKETS {
                let prints = self.indexer.prints(market, PRINTS).await?;
                self.change_feed(|feed| {
                    feed.prints.insert(market.symbol, prints);
                });
            }
            self.change_feed(|feed| feed.prints_at = now());
        }
        if is_due(hours_at, HOURS_EVERY) {
            for market in &MARKETS {
                let known = self.read_feed(|feed| feed.hours.get(market.symbol).cloned());
                let hours = self.newer_bars(market, Every::Hour, known).await?;
                self.change_feed(|feed| {
                    feed.hours.insert(market.symbol, hours);
                });
            }
            self.change_feed(|feed| feed.hours_at = now());
        }
        if is_due(days_at, DAYS_EVERY) {
            for market in &MARKETS {
                let known = self.read_feed(|feed| feed.days.get(market.symbol).cloned());
                let days = self.newer_bars(market, Every::Day, known).await?;
                self.change_feed(|feed| {
                    feed.days.insert(market.symbol, days);
                });
            }
            self.change_feed(|feed| feed.days_at = now());
        }
        Ok(())
    }

    /// The same candles with the newer ones. The last one that was known is asked for again, because
    /// it was not over.
    async fn newer_bars(&self, market: &Market, every: Every, known: Option<Bars>) -> Result<Bars> {
        let mut bars = known.unwrap_or_default();
        let newest = bars.keys().next_back().copied().unwrap_or(0);
        let missing = usize::try_from((now() - newest) / every.length() + 2)?;
        if missing >= AT_ONCE {
            bars.clear();
        }
        bars.extend(self.indexer.bars(market, every, missing).await?);
        while bars.len() > AT_ONCE {
            bars.pop_first();
        }
        Ok(bars)
    }

    /// A market as it is now, for a trade.
    async fn fresh(&self, market: &'static Market) -> Result<Known, ApiError> {
        if self.read_feed(|feed| feed.blocked) {
            return Err(silent(Blocked.into()));
        }
        let _others_wait = self.asking.lock().await;
        self.check_block().map_err(silent)?;
        let known = self.read_feed(|feed| feed.markets.get(market.symbol).cloned());
        match known.filter(|known| now() - known.at <= FRESH) {
            Some(known) => Ok(known),
            None => self.look_at(market).await.map_err(silent),
        }
    }

    fn known(&self, symbol: &str) -> Result<Known> {
        let known = self.read_feed(|feed| feed.markets.get(symbol).cloned());
        known.with_context(|| format!("dYdX has not told a price for {symbol} yet"))
    }

    fn fee(&self, data: &MarketData) -> f64 {
        self.read_feed(|feed| feed.fees.taker(data, now()))
    }

    fn most_leverage(&self, data: &MarketData) -> f64 {
        self.settings
            .max_leverage
            .min(data.most_leverage())
            .max(1.0)
    }

    // ── Open positions ────────────────────────────────────────────────────────

    /// Counts what longs and shorts paid each other at the end of every hour.
    async fn count_funding(&self, account: &mut Account) -> Result<()> {
        let (now, asked_at) = (now(), self.read_feed(|feed| feed.funding_at));
        let hour = now / HOUR * HOUR;
        let open = account.positions.iter().map(|p| p.funded_until).min();
        let Some(since) = open.filter(|since| *since < hour) else {
            return Ok(());
        };
        if now < hour + AFTER_THE_HOUR || now - asked_at < FUNDING_AGAIN {
            return Ok(());
        }
        self.change_feed(|feed| feed.funding_at = now);
        let hours = usize::try_from((now - since) / HOUR + 2)?;
        for mut position in account.positions.clone() {
            let market = market(&position.symbol).context("a position in an unknown market")?;
            position.count_funding(&self.indexer.funding(market, hours).await?);
            account.keep(position)?;
        }
        Ok(())
    }

    /// Closes what reached its stop or has too little left, and moves the stops that follow.
    fn mind_positions(&self, account: &mut Account) -> Result<()> {
        let aims = account.aims()?;
        for mut position in account.positions.clone() {
            let Ok(known) = self.known(&position.symbol) else {
                continue;
            };
            if now() - known.at > OLDEST {
                continue;
            }
            let Known { data, book, .. } = known;
            let forced = position.must_close(data.oracle, data.maintenance);
            if !forced && !position.stop.is_hit(data.oracle) {
                let before = position.stop;
                if position.trailing {
                    position.stop.follow(data.oracle);
                }
                if position.stop != before {
                    account.keep(position.clone())?;
                }
                let aim = aims.get(&position.id);
                let aim = aim.filter(|aim| aim.reached_at.is_none());
                if aim.is_some_and(|aim| aim.is_reached(position.side, data.oracle)) {
                    let part = aim.map_or(0.0, |aim| aim.then.part());
                    self.close_at_target(account, &position, part, &data, &book)?;
                }
                continue;
            }
            let by = if forced {
                ClosedBy::Dydx
            } else {
                ClosedBy::Stop
            };
            let price = match book.fill(!is_long(position.side), position.coins) {
                Some(price) => price,
                // Nothing is left of it, whatever somebody would pay.
                None if position.worth(data.oracle) <= 0.0 => data.oracle,
                None => {
                    warn!("a position has to close, and the order book is too thin for it");
                    continue;
                }
            };
            let (trade, payout) = position.close(price, self.fee(&data), by, now());
            account.settle(&trade, payout)?;
            info!("closed a position at dYdX's prices by {by:?}");
        }
        Ok(())
    }

    /// Closes the part that the person chose. If the book is too thin for it, this is tried again.
    fn close_at_target(
        &self,
        account: &mut Account,
        position: &Position,
        part: f64,
        data: &MarketData,
        book: &OrderBook,
    ) -> Result<()> {
        if part == 0.0 {
            return account.note_reached(&position.id, now());
        }
        // An order is in whole steps. Half of a single step is all of it.
        let steps = (position.coins * part / data.step + 1e-9).floor();
        let part = match steps * data.step / position.coins {
            part if part > 0.0 => part.min(1.0),
            _ => 1.0,
        };
        let price = book.fill(!is_long(position.side), position.coins * part);
        let Some(price) = price else {
            warn!("a position is at its target, and the order book is too thin for it");
            return Ok(());
        };
        let (by, fee) = (ClosedBy::Target, self.fee(data));
        info!("closed a position at dYdX's prices by {by:?}");
        if part > 1.0 - 1e-9 {
            let (trade, payout) = position.close(price, fee, by, now());
            return account.settle(&trade, payout);
        }
        let mut closed = position.part(part);
        closed.id = format!("{}-{}", position.id, now());
        let (trade, payout) = closed.close(price, fee, by, now());
        account.settle_part(position.part(1.0 - part), &trade, payout)
    }

    fn position_view(&self, position: &Position, target: Option<Aim>) -> Result<PositionView> {
        let Known { data, book, .. } = self.known(&position.symbol)?;
        let exit = book.fill(!is_long(position.side), position.coins);
        let fee = self.fee(&data);
        let (value, _) = position.payout(exit.unwrap_or(data.oracle), fee);
        let (at_stop, _) = position.payout(position.stop.price, fee);
        let left = position.worth(data.oracle);
        Ok(PositionView {
            id: position.id.clone(),
            symbol: position.symbol.clone(),
            side: position.side,
            coins: position.coins,
            size: position.size(),
            in_market: position.coins * data.oracle,
            payment: position.payment,
            leverage: (left > 0.0).then(|| position.coins * data.oracle / left),
            entry_price: position.entry(),
            price: data.oracle,
            stop: position.stop.price,
            lost_at_stop: (value - at_stop).max(0.0),
            trailing: position.trailing,
            target,
            stuck: exit.is_none() && position.stop.is_hit(data.oracle),
            liquidation_price: position.liquidation_price(data.maintenance),
            value,
            gain: value - position.payment,
            funding: position.funding,
            risk: position.risk,
            opened_at: position.opened_at,
        })
    }

    /// What the books of the account say about its past.
    pub async fn past(&self) -> Result<Past> {
        self.account.lock().await.past()
    }

    /// The positions, and what they are worth together with the cash.
    fn valued(&self, account: &Account) -> Result<(Vec<PositionView>, f64)> {
        let aims = account.aims()?;
        let positions =
            (account.positions.iter()).map(|p| self.position_view(p, aims.get(&p.id).copied()));
        let positions = positions.collect::<Result<Vec<_>>>()?;
        let value = account.cash + positions.iter().map(|p| p.value).sum::<f64>();
        Ok((positions, value))
    }

    /// Makes the account and prices as they are now visible.
    fn show(&self, account: &mut Account) -> Result<()> {
        let (positions, value) = self.valued(account)?;
        account.note_value(value)?;
        let mut exposure = Exposure::default();
        for position in &positions {
            exposure.add(
                position.side,
                position.in_market,
                Some(position.lost_at_stop),
            );
        }
        let updated_at = self.read_feed(|feed| feed.updated_at);
        let markets = MARKETS.iter().map(|market| self.market_view(market.symbol));
        let blocked = self.read_feed(|feed| feed.blocked);
        let view = DydxView {
            active: true,
            updated_at,
            problem: blocked.then(|| Blocked.to_string()),
            blocked,
            most_risk: MOST_RISK,
            fees_known: self.read_feed(|feed| feed.fees.known),
            markets: markets.collect::<Result<_>>()?,
            account: Some(CryptoAccount {
                start: account.start,
                value,
                cash: account.cash,
                highest: account.highest,
                drawdown: 1.0 - value / account.highest,
                exposure,
                at: updated_at.unwrap_or(0),
            }),
            positions,
            trades: account.trades()?,
        };
        *self.view.write().unwrap_or_else(PoisonError::into_inner) = view;
        Ok(())
    }

    fn market_view(&self, symbol: &'static str) -> Result<MarketView> {
        let Known { data, book, .. } = self.known(symbol)?;
        let (hour, normal_day, prints) = self.read_feed(|feed| {
            let hours = feed.hours.get(symbol);
            (
                hours.and_then(|hours| volumes(hours, now())),
                hours.and_then(|hours| normal_day(hours, now())),
                feed.prints.get(symbol).cloned().unwrap_or_default(),
            )
        });
        Ok(MarketView {
            symbol,
            open: data.is_open(),
            price: data.oracle,
            day_change: data.day_change(),
            bid: book.bids[0].price,
            ask: book.asks[0].price,
            funding: data.funding,
            fee: self.fee(&data),
            max_leverage: self.most_leverage(&data),
            normal_day,
            volume: data.volume,
            open_interest: data.open_interest * data.oracle,
            hour,
            depth: DEPTHS.map(|within| depth(&book, within)).into(),
            large_bids: large(&book.bids, book.middle()),
            large_asks: large(&book.asks, book.middle()),
            prints,
        })
    }

    fn note_silence(&self, started: i64, refused: bool) {
        if refused {
            self.change_feed(|feed| feed.blocked = true);
        }
        let mut view = self.view.write().unwrap_or_else(PoisonError::into_inner);
        if refused {
            view.blocked = true;
            view.problem = Some(Blocked.to_string());
        } else if now() - view.updated_at.unwrap_or(started) > PATIENCE {
            view.problem = Some("dYdX does not answer".into());
        }
    }

    // ── What a person can do ──────────────────────────────────────────────────

    /// The position that a wish would get now, in an account that is worth `value`.
    async fn plan(
        &self,
        id: String,
        wish: &Wish,
        value: f64,
    ) -> Result<(Position, Known), ApiError> {
        let unknown = || ApiError::NotFound(format!("{} cannot be traded here", wish.symbol));
        let market = market(&wish.symbol).ok_or_else(unknown)?;
        if !(wish.risk > 0.0 && wish.risk <= MOST_RISK) {
            let most = MOST_RISK * 100.0;
            return Err(refused(format!(
                "Risk more than nothing and at most {most}% of the account"
            )));
        }
        if !(wish.stop.is_finite() && wish.stop > 0.0) {
            return Err(refused("A position needs a stop"));
        }
        let known = self.fresh(market).await?;
        let Known { data, book, .. } = &known;
        if !data.is_open() {
            return Err(refused(format!(
                "dYdX does not trade {} at the moment",
                wish.symbol
            )));
        }
        let most = self.most_leverage(data);
        if !(1.0..=most).contains(&wish.leverage) {
            return Err(refused(format!("Leverage goes from 1 to {most:.0}")));
        }
        let long = is_long(wish.side);
        let best = if long { &book.asks } else { &book.bids }[0].price;
        guards::check_stop(wish.side, wish.stop, [data.oracle, best])?;
        if let Some(target) = wish.target {
            Aim::new(target, wish.side, data.oracle)?;
        }
        if (book.middle() / data.oracle - 1.0).abs() > FARTHEST_BOOK {
            return Err(refused(
                "dYdX's order book is too far from its price. Try again",
            ));
        }
        let fee = self.fee(data);
        let size = size(
            book,
            wish.side,
            wish.stop,
            wish.risk * value,
            fee,
            data.step,
        );
        let size = size.map_err(|reason| {
            refused(match reason {
                NoSize::TooThin => "dYdX's order book has too few orders for this size",
                NoSize::TooSmall => "That is less than the smallest order on dYdX",
            })
        })?;
        let position = Position::open(
            Order {
                id,
                symbol: market.symbol,
                side: wish.side,
                size,
                stop: wish.stop,
                trailing: wish.trailing,
                leverage: wish.leverage,
                fee,
            },
            now(),
        );
        if position.payment < SMALLEST_PAYMENT {
            return Err(refused(format!(
                "You would put in {}. The least is {}",
                dollars(position.payment),
                dollars(SMALLEST_PAYMENT)
            )));
        }
        if position.stop_is_too_far(data.maintenance) {
            let price = position
                .liquidation_price(data.maintenance)
                .unwrap_or_default();
            return Err(refused(format!(
                "dYdX would close this position at {}, before your stop. Use less leverage or a closer stop",
                dollars(price)
            )));
        }
        Ok((position, known))
    }

    /// What a trade would get now. Changes nothing.
    pub async fn preview(&self, wish: &Wish) -> Result<Preview, ApiError> {
        let value = self.view().account.map(|account| account.value);
        let value = value.ok_or_else(|| silent(anyhow::anyhow!("the account has no value yet")))?;
        let (position, Known { data, book, .. }) = self.plan(String::new(), wish, value).await?;
        let direction = if is_long(wish.side) { 1.0 } else { -1.0 };
        Ok(Preview {
            coins: position.coins,
            size: position.size(),
            payment: position.payment,
            price: position.entry(),
            spread_cost: (position.entry() - book.middle()).abs() * position.coins,
            fee: position.fee,
            funding_per_day: direction * position.coins * data.oracle * data.funding * 24.0,
            loss_at_stop: position.risk,
            liquidation_price: position.liquidation_price(data.maintenance),
        })
    }

    pub async fn open(&self, request: OpenRequest) -> Result<DydxView, ApiError> {
        let OpenRequest { id, wish } = request;
        let proper = |c: char| c.is_ascii_alphanumeric() || c == '-';
        if !(8..=64).contains(&id.len()) || !id.chars().all(proper) {
            return Err(refused("The request has no proper id"));
        }
        let mut account = self.account.lock().await;
        if account.knows(&id)? {
            return Ok(self.view());
        }
        // dYdX itself has one position for each market.
        if account.positions.iter().any(|p| p.symbol == wish.symbol) {
            return Err(refused(format!(
                "You already have a position in {}. Close it first",
                wish.symbol
            )));
        }
        let (_, value) = self.valued(&account).map_err(silent)?;
        let (position, Known { data, .. }) = self.plan(id, &wish, value).await?;
        if position.payment > account.cash {
            return Err(refused(format!(
                "You would put in {} and have {} in cash. Use more leverage or risk less",
                dollars(position.payment),
                dollars(account.cash)
            )));
        }
        let aim = (wish.target).map(|target| Aim::new(target, wish.side, data.oracle));
        account.add(position, aim.transpose()?)?;
        self.show(&mut account)?;
        Ok(self.view())
    }

    pub async fn close(&self, id: &str) -> Result<DydxView, ApiError> {
        let mut account = self.account.lock().await;
        self.close_one(&mut account, id).await?;
        self.show(&mut account)?;
        Ok(self.view())
    }

    /// Sets the prices at which a person wants to get out with a gain, or forgets them.
    pub async fn set_target(&self, id: &str, wish: Option<AimWish>) -> Result<DydxView, ApiError> {
        let mut account = self.account.lock().await;
        let position = account.positions.iter().find(|p| p.id == id);
        let position = position.ok_or_else(|| {
            ApiError::NotFound("There is no such position. It may be closed already".into())
        })?;
        let (side, market) = (position.side, market(&position.symbol));
        let market = market.context("a position in an unknown market")?;
        let price = self.fresh(market).await?.data.oracle;
        let aim = wish.map(|wish| Aim::new(wish, side, price));
        account.set_aim(id, aim.transpose()?)?;
        self.show(&mut account)?;
        Ok(self.view())
    }

    /// Closes all positions of this account. The other paper accounts stay as they are.
    pub async fn everything_to_cash(&self) -> Result<DydxView, ApiError> {
        let mut account = self.account.lock().await;
        let ids: Vec<String> = account.positions.iter().map(|p| p.id.clone()).collect();
        let mut trouble = Ok(());
        for id in ids {
            // One that cannot be closed holds up no other.
            trouble = self.close_one(&mut account, &id).await.and(trouble);
        }
        self.show(&mut account)?;
        trouble.map(|()| self.view())
    }

    async fn close_one(&self, account: &mut Account, id: &str) -> Result<(), ApiError> {
        if !account.positions.iter().any(|p| p.id == id) {
            // Pressed twice, or the stop was faster. Either way it is closed.
            return if account.knows(id)? {
                Ok(())
            } else {
                Err(ApiError::NotFound("There is no such position".into()))
            };
        }
        // The last hour's payment, if it is not counted yet. Nobody has to wait for it to get out.
        if let Err(error) = self.count_funding(account).await {
            warn!("closes a position without its last funding: {error:#}");
        }
        let position = account.positions.iter().find(|p| p.id == id).cloned();
        let position = position.context("the position is gone")?;
        let market = market(&position.symbol).context("a position in an unknown market")?;
        let Known { data, book, .. } = self.fresh(market).await?;
        let price = book.fill(!is_long(position.side), position.coins);
        let price = price.ok_or_else(|| {
            refused("dYdX's order book has too few orders to close this position now. Try again")
        })?;
        let (trade, payout) = position.close(price, self.fee(&data), ClosedBy::Person, now());
        Ok(account.settle(&trade, payout)?)
    }
}

// ── What the order book and the hours say ─────────────────────────────────────

fn depth(book: &OrderBook, within: f64) -> Depth {
    let middle = book.middle();
    let sum = |side: &[Level]| {
        let is_near = |level: &&Level| (level.price / middle - 1.0).abs() <= within;
        // All that dYdX tells is nearer, so there can be more.
        let ends = side.last().is_none_or(|last| is_near(&last));
        let value = |sum: f64, level: &Level| sum + level.value();
        // Not `sum`: for no orders that is -0.
        (!ends).then(|| side.iter().filter(is_near).fold(0.0, value))
    };
    Depth {
        within,
        bids: sum(&book.bids),
        asks: sum(&book.asks),
    }
}

/// The largest orders of one side, if they are larger than usual.
fn large(side: &[Level], middle: f64) -> Vec<Waiting> {
    let near = side
        .iter()
        .filter(|level| (level.price / middle - 1.0).abs() <= LARGE_WITHIN);
    let mut near: Vec<Waiting> = near
        .map(|level| Waiting {
            price: level.price,
            value: level.value(),
        })
        .collect();
    let usual = median(near.iter().map(|order| order.value).collect());
    near.retain(|order| order.value >= LARGE * usual);
    near.sort_by(|a, b| b.value.total_cmp(&a.value));
    near.truncate(LARGE_SHOWN);
    near.sort_by(|a, b| {
        let distance = |order: &Waiting| (order.price - middle).abs();
        distance(a).total_cmp(&distance(b))
    });
    near
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    match values.len() {
        0 => 0.0,
        n if n % 2 == 1 => values[half],
        _ => (values[half - 1] + values[half]) / 2.0,
    }
}

/// Nothing before all seven days are known. dYdX leaves out the hours in which nobody traded.
fn volumes(hours: &Bars, now: i64) -> Option<HourView> {
    let began = now / HOUR * HOUR;
    let first = began - WEEK * HOUR;
    if *hours.keys().next()? > first {
        return None;
    }
    let volume = |time: i64| hours.get(&time).map_or(0.0, |bar| bar.volume);
    Some(HourView {
        began,
        so_far: volume(began),
        last: volume(began - HOUR),
        usual: median((1..=WEEK).map(|ago| volume(began - ago * HOUR)).collect()),
    })
}

/// How far the price goes on a normal day, as a fraction. It goes by the middle of the order book:
/// with so few trades, the last one can be old or at either side of it.
fn normal_day(hours: &Bars, now: i64) -> Option<f64> {
    let finished: Vec<f64> = (hours.range(..now / HOUR * HOUR))
        .map(|(_, bar)| bar.middle.ln())
        .collect();
    let keep = 0.5f64.powf(1.0 / NORMAL_HALF);
    let (mut sum, mut weight) = (0.0, 0.0);
    for pair in finished.windows(2) {
        sum = sum * keep + (pair[1] - pair[0]).powi(2);
        weight = weight * keep + 1.0;
    }
    (finished.len() > NORMAL_FROM && sum > 0.0).then(|| (sum / weight * 24.0).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use quant_strategy::hourly::{self, Hour};

    fn level(price: f64, size: f64) -> Level {
        Level { price, size }
    }

    fn bars(prices: impl Iterator<Item = (i64, f64, f64)>) -> Bars {
        let bar = |(hour, price, volume): (i64, f64, f64)| {
            let bar = Bar {
                time: hour * HOUR / 1000,
                open: price,
                high: price,
                low: price,
                close: price,
                volume,
                middle: price,
            };
            (hour * HOUR, bar)
        };
        prices.map(bar).collect()
    }

    #[test]
    fn adds_up_the_orders_near_the_price() {
        let book = OrderBook {
            bids: vec![level(99.95, 10.0), level(99.0, 20.0), level(97.0, 1.0)],
            asks: vec![level(100.05, 5.0), level(101.5, 5.0)],
        };
        let near = depth(&book, 0.001);
        assert_eq!((near.bids, near.asks), (Some(999.5), Some(500.25)));
        let far = depth(&book, 0.02);
        // The asks end within these 2%, so nobody knows what is behind them.
        assert_eq!((far.bids, far.asks), (Some(999.5 + 1_980.0), None));
        let nothing = depth(&book, 0.0001).bids.unwrap();
        assert!(nothing == 0.0 && nothing.is_sign_positive());
    }

    #[test]
    fn finds_the_orders_that_are_larger_than_the_others() {
        let mut side: Vec<Level> = (1..=20)
            .map(|n| level(100.0 - 0.1 * n as f64, 1.0))
            .collect();
        assert_eq!(large(&side, 100.0), []);
        side[4].size = 9.0;
        side[9].size = 50.0;
        side.push(level(90.0, 1_000.0));
        let found: Vec<f64> = large(&side, 100.0)
            .iter()
            .map(|order| order.price)
            .collect();
        // The one at 90 is too far away to matter now.
        assert_eq!(found, [99.5, 99.0]);
    }

    #[test]
    fn compares_an_hour_with_those_of_the_last_week() {
        let now = 1_000 * HOUR + 600_000;
        // 100 dollars in every second hour, and nothing in the others: dYdX leaves those out.
        let mut hours = bars((800..1_000).step_by(2).map(|hour| (hour, 1.0, 100.0)));
        hours.extend(bars([(999, 1.0, 100.0), (1_000, 1.0, 700.0)].into_iter()));
        let view = volumes(&hours, now).unwrap();
        assert_eq!(
            (view.began, view.so_far, view.last),
            (1_000 * HOUR, 700.0, 100.0)
        );
        assert_eq!(view.usual, 100.0);
        hours.remove(&(998 * HOUR));
        hours.remove(&(996 * HOUR));
        assert_eq!(volumes(&hours, now).unwrap().usual, 0.0);
        let short = hours.split_off(&(900 * HOUR));
        assert_eq!(volumes(&short, now), None);
    }

    #[test]
    fn a_normal_day_is_the_one_of_the_breakouts() {
        let price = |hour: i64| {
            let swing = if hour % 3 == 0 { 1.004 } else { 0.998 };
            let last = if hour == 799 { 1.05 } else { 1.0 };
            100.0 * 1.0002f64.powi(hour as i32) * swing * last
        };
        let hours = bars((0..800).map(|hour| (hour, price(hour), 1.0)));
        let found = normal_day(&hours, 800 * HOUR + 5).unwrap();
        let same: Vec<Hour> = (0..800)
            .map(|hour| Hour {
                high: price(hour),
                low: price(hour),
                close: price(hour),
                volume: if hour == 799 { 9.0 } else { 1.0 },
            })
            .collect();
        let breakout = hourly::breakouts(&same)[799].unwrap();
        assert!(
            (found - breakout.day).abs() < 1e-12,
            "{found} {}",
            breakout.day
        );
        // The hour that is not over does not count.
        let mut more = hours.clone();
        more.extend(bars([(800, 1.0, 1.0)].into_iter()));
        assert_eq!(normal_day(&more, 800 * HOUR + 5), Some(found));
        assert_eq!(
            normal_day(&bars((0..480).map(|h| (h, price(h), 1.0))), 480 * HOUR),
            None
        );
    }
}
