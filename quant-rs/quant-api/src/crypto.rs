//! A paper account for leveraged crypto, with the prices and rules of GMX.
//!
//! The trades exist only in a file of this server: nothing is sent to a blockchain. Prices, market
//! impact, fees, running costs and forced closes are those of GMX at that moment. The seconds
//! between an order and its execution are left out, and so is the network fee of the orders that a
//! person makes. The [`strategies`] pay it.

pub(crate) mod guards;
mod history;
mod hours;
mod moments;
mod strategies;

use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, OnceLock, PoisonError, RwLock},
    time::Duration,
};

use anyhow::{Context, Result};
use chrono::Utc;
use rusqlite::{params, Connection, Transaction};
use serde::{Deserialize, Serialize};
use tokio::{sync::Mutex, time::sleep};
use tracing::{info, warn};

use crate::{
    balances::{self, Exposure, Past},
    error::ApiError,
    gmx::{market, Candle, Fill, Gmx, Held, Market, Price, Prices, Rates, Rules, MARKETS},
    networks,
    node::Wallet,
    trader::{Trader, TraderView},
    wallet::{WalletView, Wallets},
    ws::WsEvent,
    AppState,
};
pub use guards::{Aim, AimWish, Then};
use guards::{Guard, StopWish};
use history::Earlier;
pub(crate) use history::COINBASE;
pub use hours::HourBar;
use hours::Hours;
pub use moments::{Group, MomentView, MomentsView, Offer, State, Taken};
use strategies::Runner;
pub use strategies::{
    Every, Order, Records, Stop, StopReason, StrategyView, Target, Until, WayOut,
};

const PAUSE: Duration = Duration::from_secs(5);
// In milliseconds, like all times here.
const RATES_EVERY: i64 = 60_000;
const DAYS_EVERY: i64 = 600_000;
const RULES_EVERY: i64 = 3_600_000;
/// One failed request is no news. After this long without an answer the dashboard says so.
const PATIENCE: i64 = 60_000;
/// Nothing is traded at a price older than this.
const OLDEST_PRICE: i64 = 60_000;

const YEAR: f64 = 365.0 * 24.0 * 3_600_000.0;
const SMALLEST_PAYMENT: f64 = 10.0;
const SHOWN_TRADES: usize = 100;

#[derive(Clone, Debug)]
pub struct Settings {
    /// Dollars in a new account.
    pub start: f64,
    pub max_leverage: f64,
    /// The real wallet that the trading program uses. It is shown next to the paper account.
    pub wallet: Option<Wallet>,
    /// Where wallets are looked at, next to Arbitrum.
    pub networks: Vec<networks::On>,
    /// Missing when no strategy should trade.
    pub strategies: Option<StrategySettings>,
}

#[derive(Clone, Debug)]
pub struct StrategySettings {
    /// Dollars of play money for each strategy.
    pub start: f64,
    /// A strategy sells everything and stops when it is this far below its highest value.
    pub loss_limit: f64,
    /// Where the prices from before GMX and those of every hour come from. The default is Coinbase.
    pub history: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Long,
    Short,
}

// ── What the dashboard sends and gets ─────────────────────────────────────────

/// A trade to look at or to make.
#[derive(Clone, Debug, Deserialize)]
pub struct Wish {
    pub symbol: String,
    pub side: Side,
    /// Dollars to put in.
    pub payment: f64,
    /// How many times larger than the payment the position is.
    pub leverage: f64,
}

/// A trade together with what a person sets for it. Neither a stop nor a target is needed.
#[derive(Clone, Debug, Deserialize)]
pub struct Plan {
    #[serde(flatten)]
    pub wish: Wish,
    /// The price that closes the position.
    pub stop: Option<f64>,
    /// Whether the stop follows the price.
    #[serde(default)]
    pub trailing: bool,
    pub target: Option<AimWish>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OpenRequest {
    /// Chosen by the sender. Sending a request twice opens one position.
    pub id: String,
    #[serde(flatten)]
    pub plan: Plan,
}

/// What a trade would get now. Amounts are in dollars.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Preview {
    pub size: f64,
    /// With the trade's effect on the market.
    pub price: f64,
    pub impact: f64,
    pub fee: f64,
    /// Cost of holding the position for a day at today's rate. Negative: it earns.
    pub cost_per_day: f64,
    /// GMX closes the position at this price.
    pub liquidation_price: Option<f64>,
    /// With both fees.
    pub loss_at_stop: Option<f64>,
}

/// Answer of `/api/v1/crypto`. Times are in milliseconds.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CryptoView {
    /// Whether this server has a paper account for crypto.
    pub active: bool,
    pub updated_at: Option<i64>,
    /// Why the values are old, if they are.
    pub problem: Option<String>,
    pub max_leverage: f64,
    pub coins: Vec<CoinView>,
    pub account: Option<CryptoAccount>,
    pub positions: Vec<PositionView>,
    /// Closed positions, newest first.
    pub trades: Vec<Trade>,
    /// The real wallet that the trading program uses, if the server has the address of one.
    pub wallet: Option<WalletView>,
    /// Real wallets that a person connected, only to look at them.
    pub wallets: Vec<WalletView>,
    /// The program that trades this wallet, if there is one.
    pub trader: Option<TraderView>,
    /// Strategies that trade on their own, each with its own play money.
    pub strategies: Vec<StrategyView>,
    pub loss_limit: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CoinView {
    pub symbol: &'static str,
    pub price: f64,
    /// Since midnight UTC, as a fraction.
    pub day_change: Option<f64>,
    /// Yearly cost of a position as a fraction of its size. Negative: it earns.
    pub cost_long: f64,
    pub cost_short: f64,
    /// Dollars that can still be opened on GMX.
    pub room_long: f64,
    pub room_short: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CryptoAccount {
    pub start: f64,
    /// Cash and what closing every position would bring.
    pub value: f64,
    pub cash: f64,
    pub highest: f64,
    /// How far the value is below the highest, as a fraction.
    pub drawdown: f64,
    pub exposure: Exposure,
    /// How old the prices are that all of this is worked out with.
    pub at: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PositionView {
    pub id: String,
    pub symbol: String,
    pub side: Side,
    pub size: f64,
    /// What its coins cost now.
    pub in_market: f64,
    pub payment: f64,
    /// Size over what closing would bring.
    pub leverage: Option<f64>,
    pub entry_price: f64,
    pub price: f64,
    pub liquidation_price: Option<f64>,
    pub value: f64,
    pub gain: f64,
    /// Funding and borrowing so far. Negative: it earned.
    pub costs: f64,
    /// The price that closes it, if there is one.
    pub stop: Option<f64>,
    /// How much less it is worth there than now.
    pub lost_at_stop: Option<f64>,
    /// Whether the stop follows the price.
    pub trailing: bool,
    /// Only a person sets one.
    pub target: Option<Aim>,
    /// Where the rule of a strategy gets out.
    pub way_out: Option<WayOut>,
    pub opened_at: i64,
}

/// What is known about the ways out of a position, apart from the position itself.
#[derive(Clone, Copy, Debug, Default)]
struct Exits {
    stop: Option<f64>,
    trailing: bool,
    target: Option<Aim>,
    way_out: Option<WayOut>,
}

/// A closed position.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Trade {
    pub id: String,
    pub symbol: String,
    pub side: Side,
    pub size: f64,
    pub payment: f64,
    pub entry_price: f64,
    pub exit_price: f64,
    pub gain: f64,
    pub fees: f64,
    pub costs: f64,
    pub closed_by: ClosedBy,
    pub opened_at: i64,
    pub closed_at: i64,
}

/// Why a position, or a part of it, was closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ClosedBy {
    Person,
    Stop,
    Target,
    /// The rule of a strategy.
    Rule,
    /// It had too little left for GMX's rules.
    Gmx,
}

impl ClosedBy {
    /// Those that the table of the trades has no place for.
    fn name(self) -> Option<&'static str> {
        match self {
            Self::Person => Some("person"),
            Self::Stop => Some("stop"),
            Self::Target => Some("target"),
            Self::Rule => Some("rule"),
            Self::Gmx => None,
        }
    }

    fn read(name: &str) -> Self {
        match name {
            "stop" => Self::Stop,
            "target" => Self::Target,
            "rule" => Self::Rule,
            _ => Self::Person,
        }
    }
}

// ── A position and GMX's rules for it ─────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
struct Position {
    id: String,
    symbol: String,
    side: Side,
    size: f64,
    tokens: f64,
    payment: f64,
    /// The payment without the fee for opening.
    collateral: f64,
    entry_price: f64,
    /// The opening's effect on the market, in tokens. GMX settles it at the close.
    pending_impact: f64,
    costs: f64,
    /// Until when the costs are counted.
    costs_at: i64,
    opened_at: i64,
}

impl Position {
    fn open(id: String, wish: &Wish, price: Price, fill: Fill, rules: &Rules, now: i64) -> Self {
        let size = wish.payment * wish.leverage;
        Self {
            id,
            symbol: wish.symbol.clone(),
            side: wish.side,
            size,
            // The effect on the market is kept apart, so the tokens are those of the plain price.
            tokens: size / price.to_open(wish.side == Side::Long),
            payment: wish.payment,
            collateral: wish.payment - size * rules.fee(fill.balancing),
            entry_price: fill.price,
            pending_impact: fill.impact
                / if fill.impact > 0.0 {
                    price.max
                } else {
                    price.min
                },
            costs: 0.0,
            costs_at: now,
            opened_at: now,
        }
    }

    fn long(&self) -> bool {
        self.side == Side::Long
    }

    fn held(&self) -> Held {
        Held {
            size: self.size,
            tokens: self.tokens,
            pending_impact: self.pending_impact,
        }
    }

    fn count_costs(&mut self, rates: Rates, now: i64) {
        let years = (now - self.costs_at).max(0) as f64 / YEAR;
        self.costs += self.size * rates.cost(self.long()) * years;
        self.costs_at = now;
    }

    fn price_gain(&self, price: Price) -> f64 {
        let worth = self.tokens * price.to_close(self.long());
        if self.long() {
            worth - self.size
        } else {
            self.size - worth
        }
    }

    fn kept_impact(&self, price: Price) -> f64 {
        let at = if self.pending_impact > 0.0 {
            price.min
        } else {
            price.max
        };
        self.pending_impact * at
    }

    /// About what closing would bring. Only the contract knows the close's own market impact.
    fn value(&self, price: Price, rules: &Rules) -> f64 {
        let value = self.collateral + self.price_gain(price) + self.kept_impact(price)
            - self.costs
            - self.size * rules.fee;
        value.max(0.0)
    }

    /// The most that the effect on the market counts against the position. A good one never counts.
    fn worst_impact(&self, rules: &Rules) -> f64 {
        -self.size * rules.max_liquidation_impact
    }

    /// Collateral that may be lost before GMX closes the position, apart from what depends on
    /// the price.
    fn cushion(&self, rules: &Rules) -> f64 {
        let needed = (self.size * rules.min_collateral).max(rules.min_collateral_usd);
        self.collateral - self.costs - self.size * rules.fee - needed
    }

    fn must_close(&self, price: Price, rules: &Rules) -> bool {
        let impact = self.kept_impact(price).clamp(self.worst_impact(rules), 0.0);
        self.cushion(rules) + impact + self.price_gain(price) < 0.0
    }

    /// Where [`Self::must_close`] begins. None when no price would do it.
    fn liquidation_price(&self, rules: &Rules) -> Option<f64> {
        let direction = if self.long() { 1.0 } else { -1.0 };
        let limit = |fixed: f64, tokens: f64| {
            let price = (self.size - direction * (self.cushion(rules) + fixed)) / tokens;
            (price > 0.0).then_some(price)
        };
        // The effect on the market is kept in tokens, so it is worth more at a higher price, until
        // it reaches the most that counts.
        let impact = self.pending_impact.min(0.0);
        let worst = self.worst_impact(rules);
        limit(0.0, self.tokens + direction * impact)
            .filter(|price| impact * price >= worst)
            .or_else(|| limit(worst, self.tokens))
    }

    /// The trade, and the dollars that come back.
    fn close(
        &self,
        price: Price,
        fill: Fill,
        rules: &Rules,
        by: ClosedBy,
        now: i64,
    ) -> (Trade, f64) {
        let mut fee = self.size * rules.fee(fill.balancing);
        if by == ClosedBy::Gmx {
            fee += self.size * rules.liquidation_fee;
        }
        let left = self.collateral + self.price_gain(price) + fill.impact - self.costs - fee;
        // Nobody owes GMX money: a position loses at most what was put in.
        let payout = left.max(0.0);
        let trade = Trade {
            id: self.id.clone(),
            symbol: self.symbol.clone(),
            side: self.side,
            size: self.size,
            payment: self.payment,
            entry_price: self.entry_price,
            exit_price: fill.price,
            gain: payout - self.payment,
            fees: self.payment - self.collateral + fee,
            costs: self.costs,
            closed_by: by,
            opened_at: self.opened_at,
            closed_at: now,
        };
        (trade, payout)
    }

    /// The same position with another position in the same direction added to it.
    fn with(self, more: Self) -> Self {
        let size = self.size + more.size;
        Self {
            size,
            tokens: self.tokens + more.tokens,
            payment: self.payment + more.payment,
            collateral: self.collateral + more.collateral,
            entry_price: size / (self.size / self.entry_price + more.size / more.entry_price),
            pending_impact: self.pending_impact + more.pending_impact,
            costs: self.costs + more.costs,
            ..self
        }
    }

    /// A part of the position, with the same part of everything that belongs to it.
    fn part(&self, part: f64) -> Self {
        Self {
            size: self.size * part,
            tokens: self.tokens * part,
            payment: self.payment * part,
            collateral: self.collateral * part,
            pending_impact: self.pending_impact * part,
            costs: self.costs * part,
            ..self.clone()
        }
    }

    /// What closing would bring if everybody traded at this price.
    fn value_at(&self, price: f64, rules: &Rules) -> f64 {
        let there = Price {
            min: price,
            max: price,
        };
        self.value(there, rules)
    }

    fn view(&self, price: Price, rules: &Rules, exits: Exits) -> PositionView {
        let value = self.value(price, rules);
        let lost_at = |stop| (value - self.value_at(stop, rules)).max(0.0);
        let Exits {
            stop,
            trailing,
            target,
            way_out,
        } = exits;
        PositionView {
            id: self.id.clone(),
            symbol: self.symbol.clone(),
            side: self.side,
            size: self.size,
            in_market: self.tokens * price.to_close(self.long()),
            payment: self.payment,
            leverage: (value > 0.0).then(|| self.size / value),
            entry_price: self.entry_price,
            price: price.to_close(self.long()),
            liquidation_price: self.liquidation_price(rules),
            value,
            gain: value - self.payment,
            costs: self.costs,
            stop,
            lost_at_stop: stop.map(lost_at),
            trailing,
            target,
            way_out,
            opened_at: self.opened_at,
        }
    }
}

// ── The file with the account ─────────────────────────────────────────────────

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS account (
    only_one INTEGER PRIMARY KEY CHECK (only_one = 1),
    start REAL NOT NULL, cash REAL NOT NULL, highest REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    id TEXT PRIMARY KEY, symbol TEXT NOT NULL, long INTEGER NOT NULL, size REAL NOT NULL,
    tokens REAL NOT NULL, payment REAL NOT NULL, collateral REAL NOT NULL,
    entry_price REAL NOT NULL, pending_impact REAL NOT NULL, costs REAL NOT NULL,
    costs_at INTEGER NOT NULL, opened_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS trades (
    id TEXT PRIMARY KEY, symbol TEXT NOT NULL, long INTEGER NOT NULL, size REAL NOT NULL,
    payment REAL NOT NULL, entry_price REAL NOT NULL, exit_price REAL NOT NULL,
    gain REAL NOT NULL, fees REAL NOT NULL, costs REAL NOT NULL, liquidated INTEGER NOT NULL,
    opened_at INTEGER NOT NULL, closed_at INTEGER NOT NULL
);";

struct Book {
    file: Connection,
    start: f64,
    cash: f64,
    highest: f64,
    positions: Vec<Position>,
}

fn side(long: bool) -> Side {
    if long {
        Side::Long
    } else {
        Side::Short
    }
}

impl Book {
    fn open(path: &Path, start: f64) -> Result<Self> {
        let file = Connection::open(path)
            .with_context(|| format!("cannot open the crypto account {}", path.display()))?;
        file.execute_batch(TABLES)?;
        file.execute_batch(guards::TABLES)?;
        file.execute_batch(guards::STOPS)?;
        file.execute(
            "INSERT OR IGNORE INTO account VALUES (1, ?1, ?1, ?1)",
            [start],
        )?;
        let (start, cash, highest) =
            file.query_row("SELECT start, cash, highest FROM account", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?;
        let positions = file
            .prepare("SELECT * FROM positions ORDER BY opened_at")?
            .query_map([], |row| {
                Ok(Position {
                    id: row.get(0)?,
                    symbol: row.get(1)?,
                    side: side(row.get(2)?),
                    size: row.get(3)?,
                    tokens: row.get(4)?,
                    payment: row.get(5)?,
                    collateral: row.get(6)?,
                    entry_price: row.get(7)?,
                    pending_impact: row.get(8)?,
                    costs: row.get(9)?,
                    costs_at: row.get(10)?,
                    opened_at: row.get(11)?,
                })
            })?
            .collect::<Result<_, _>>()?;
        Ok(Self {
            file,
            start,
            cash,
            highest,
            positions,
        })
    }

    /// Newest first. `usual` is why they were closed when nothing else is written down.
    fn trades(&self, most: usize, usual: ClosedBy) -> Result<Vec<Trade>> {
        let mut query = self.file.prepare(
            "SELECT trades.*, reason FROM trades LEFT JOIN exits ON trade = id
             ORDER BY closed_at DESC LIMIT ?1",
        )?;
        let trades = query.query_map([most as i64], |row| {
            let forced: bool = row.get(10)?;
            let reason: Option<String> = row.get(13)?;
            Ok(Trade {
                id: row.get(0)?,
                symbol: row.get(1)?,
                side: side(row.get(2)?),
                size: row.get(3)?,
                payment: row.get(4)?,
                entry_price: row.get(5)?,
                exit_price: row.get(6)?,
                gain: row.get(7)?,
                fees: row.get(8)?,
                costs: row.get(9)?,
                closed_by: match reason {
                    _ if forced => ClosedBy::Gmx,
                    Some(reason) => ClosedBy::read(&reason),
                    None => usual,
                },
                opened_at: row.get(11)?,
                closed_at: row.get(12)?,
            })
        })?;
        Ok(trades.collect::<Result<_, _>>()?)
    }

    fn held(&self, id: &str) -> Result<Position, ApiError> {
        let position = self.positions.iter().find(|p| p.id == id).cloned();
        position.ok_or_else(|| {
            ApiError::NotFound("There is no such position. It may be closed already".into())
        })
    }

    /// Whether a position with this name is or was open.
    fn knows(&self, id: &str) -> Result<bool> {
        Ok(self.file.query_row(
            "SELECT EXISTS (SELECT 1 FROM positions WHERE id = ?1)
                 OR EXISTS (SELECT 1 FROM trades WHERE id = ?1)",
            [id],
            |row| row.get(0),
        )?)
    }

    fn add(&mut self, position: Position, guard: Option<Guard>, target: Option<Aim>) -> Result<()> {
        let (id, payment) = (position.id.clone(), position.payment);
        self.change(&id, Some(position), None, -payment, |file| {
            if let Some(guard) = guard {
                guards::write_stop(file, &id, guard)?;
            }
            guards::write_aim(file, &id, target)
        })
    }

    fn settle(&mut self, trade: &Trade, payout: f64) -> Result<()> {
        self.change(&trade.id, None, Some(trade), payout, |_| Ok(()))
    }

    /// Writes down what an order did: the position as it is after it, what was closed, and the
    /// dollars that came in. All of it is kept, or nothing.
    fn change(
        &mut self,
        id: &str,
        after: Option<Position>,
        closed: Option<&Trade>,
        paid: f64,
        more: impl FnOnce(&Transaction) -> rusqlite::Result<()>,
    ) -> Result<()> {
        // The file changes first. If that fails, the account in memory is as before.
        let cash = self.cash + paid;
        let file = self.file.transaction()?;
        file.execute("DELETE FROM positions WHERE id = ?1", [id])?;
        if after.is_none() {
            file.execute("DELETE FROM stops WHERE position = ?1", [id])?;
            file.execute("DELETE FROM aims WHERE position = ?1", [id])?;
        }
        if let Some(position) = &after {
            file.execute(
                "INSERT INTO positions VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
                params![
                    position.id,
                    position.symbol,
                    position.long(),
                    position.size,
                    position.tokens,
                    position.payment,
                    position.collateral,
                    position.entry_price,
                    position.pending_impact,
                    position.costs,
                    position.costs_at,
                    position.opened_at
                ],
            )?;
        }
        if let Some(trade) = closed {
            file.execute(
                "INSERT INTO trades VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
                params![
                    trade.id,
                    trade.symbol,
                    trade.side == Side::Long,
                    trade.size,
                    trade.payment,
                    trade.entry_price,
                    trade.exit_price,
                    trade.gain,
                    trade.fees,
                    trade.costs,
                    trade.closed_by == ClosedBy::Gmx,
                    trade.opened_at,
                    trade.closed_at
                ],
            )?;
            if let Some(reason) = trade.closed_by.name() {
                guards::write_exit(&file, &trade.id, reason)?;
            }
        }
        file.execute("UPDATE account SET cash = ?1", [cash])?;
        more(&file)?;
        file.commit()?;
        self.cash = cash;
        self.positions.retain(|position| position.id != id);
        self.positions.extend(after);
        Ok(())
    }

    /// Writes down the running costs and the highest value, so a restart does not lose them.
    fn save_progress(&mut self) -> Result<()> {
        let change = self.file.transaction()?;
        for position in &self.positions {
            change.execute(
                "UPDATE positions SET costs = ?1, costs_at = ?2 WHERE id = ?3",
                params![position.costs, position.costs_at, position.id],
            )?;
        }
        change.execute("UPDATE account SET highest = ?1", [self.highest])?;
        Ok(change.commit()?)
    }
}

// ── The desk: GMX's newest answers and the account ────────────────────────────

#[derive(Default)]
struct Feed {
    prices: HashMap<&'static str, Price>,
    rates: HashMap<&'static str, Rates>,
    rates_at: i64,
    rules: HashMap<&'static str, Rules>,
    rules_at: i64,
    days: HashMap<&'static str, Vec<Candle>>,
    days_at: i64,
    /// What GMX's network fee for one order is made of, if there are strategies to pay it.
    work_per_order: f64,
    network_fee: Option<f64>,
    /// Daily prices from before GMX has any, once they are here.
    earlier: Option<Earlier>,
    /// How old the prices are, by GMX's own account.
    measured_at: i64,
    /// What Coinbase says about every hour, once it is here.
    hours: Option<Arc<Hours>>,
    updated_at: Option<i64>,
}

pub struct Desk {
    gmx: Gmx,
    settings: Settings,
    feed: RwLock<Feed>,
    /// Held while a trade is priced and booked, so two trades cannot spend the same money.
    book: Mutex<Book>,
    view: RwLock<CryptoView>,
    pub wallets: Wallets,
    trader: Option<Trader>,
    runners: Vec<Runner>,
    results: strategies::Remembered,
}

/// The crypto account of this server, if it has one.
#[derive(Default)]
pub struct Crypto(OnceLock<Desk>);

/// Opens the account and keeps it up to date in the background.
pub fn start(
    state: Arc<AppState>,
    gmx: Gmx,
    path: &Path,
    settings: Settings,
    trader: Option<Trader>,
) -> Result<()> {
    let runners = match &settings.strategies {
        Some(strategies) => strategies::open(path, strategies, settings.max_leverage)?,
        None => Vec::new(),
    };
    let desk = Desk {
        gmx,
        runners,
        results: Default::default(),
        feed: RwLock::default(),
        wallets: Wallets::open(
            &path.with_file_name("wallets.db"),
            settings.wallet.clone(),
            &settings.networks,
        )?,
        trader,
        book: Mutex::new(Book::open(path, settings.start)?),
        view: RwLock::new(CryptoView {
            active: true,
            max_leverage: settings.max_leverage,
            ..CryptoView::default()
        }),
        settings,
    };
    let earlier = desk.settings.strategies.clone().map(|s| s.history);
    anyhow::ensure!(
        state.crypto.0.set(desk).is_ok(),
        "the crypto account is already open"
    );
    info!("paper account for crypto in {}", path.display());
    // On its own, so trouble with the wallet cannot hold up the paper account.
    let watched = state.clone();
    tokio::spawn(async move {
        if let Some(desk) = watched.crypto.0.get() {
            desk.wallets.watch(&desk.gmx).await;
        }
    });
    let listening = state.clone();
    tokio::spawn(async move {
        if let Some(desk) = listening.crypto.0.get() {
            if let Some(trader) = &desk.trader {
                trader.listen().await;
            }
        }
    });
    if let Some(address) = earlier.clone() {
        let asking = state.clone();
        tokio::spawn(async move {
            let tell = |hours| {
                if let Some(desk) = asking.crypto.0.get() {
                    desk.change_feed(|feed| feed.hours = Some(hours));
                }
            };
            hours::follow(address, tell).await;
        });
    }
    if let Some(address) = earlier {
        let asking = state.clone();
        let path = path.to_owned();
        tokio::spawn(async move {
            let earlier = history::fetch(address, &path).await;
            if let Some(desk) = asking.crypto.0.get() {
                desk.change_feed(|feed| feed.earlier = Some(earlier));
            }
        });
    }
    tokio::spawn(async move {
        let started = now();
        let mut told = false;
        loop {
            if let Some(desk) = state.crypto.0.get() {
                match desk.refresh().await {
                    Ok(()) => told = false,
                    Err(error) => {
                        if !told {
                            warn!("no crypto prices: {error:#}");
                            told = true;
                        }
                        desk.note_silence(started);
                    }
                }
                let _ = state.broadcast_tx.send(desk.event());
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
    warn!("a crypto trade was not possible: {error:#}");
    ApiError::Unavailable("GMX does not answer, so nothing was traded. Try again.".into())
}

fn refused(reason: impl Into<String>) -> ApiError {
    ApiError::Refused(reason.into())
}

impl Crypto {
    pub fn view(&self) -> CryptoView {
        self.0.get().map(Desk::view).unwrap_or_default()
    }

    /// Whether a wallet with this id is on the list.
    pub fn has_wallet(&self, id: &str) -> bool {
        self.0.get().is_some_and(|desk| desk.wallets.has(id))
    }

    pub fn desk(&self) -> Result<&Desk, ApiError> {
        self.0
            .get()
            .ok_or_else(|| ApiError::NotFound("This server has no crypto account".into()))
    }
}

impl Desk {
    pub fn view(&self) -> CryptoView {
        let view = self.view.read().unwrap_or_else(PoisonError::into_inner);
        let trader = self.trader.as_ref().map(Trader::view);
        let (wallet, wallets) = self.wallets.views();
        CryptoView {
            wallet: wallet.map(|wallet| wallet.with_risk(trader.as_ref())),
            wallets: wallets.into_iter().map(|w| w.with_risk(None)).collect(),
            trader,
            strategies: self.runners.iter().map(Runner::view).collect(),
            loss_limit: self.settings.strategies.as_ref().map(|s| s.loss_limit),
            ..view.clone()
        }
    }

    pub fn trader(&self) -> Result<&Trader, ApiError> {
        let missing = || ApiError::NotFound("Nothing trades the wallet here".into());
        self.trader.as_ref().ok_or_else(missing)
    }

    pub fn event(&self) -> WsEvent {
        WsEvent::Crypto(Box::new(self.view()))
    }

    /// Daily prices, oldest first.
    pub fn days(&self, symbol: &str) -> Option<Vec<Candle>> {
        self.read_feed(|feed| feed.days.get(symbol).cloned())
    }

    /// Hourly prices of the last two weeks, oldest first.
    pub fn hour_bars(&self, symbol: &str) -> Option<Vec<HourBar>> {
        self.read_feed(|feed| feed.hours.clone())?.bars(symbol)
    }

    fn read_feed<T>(&self, read: impl FnOnce(&Feed) -> T) -> T {
        read(&self.feed.read().unwrap_or_else(PoisonError::into_inner))
    }

    fn change_feed(&self, change: impl FnOnce(&mut Feed)) {
        change(&mut self.feed.write().unwrap_or_else(PoisonError::into_inner));
    }

    async fn refresh(&self) -> Result<()> {
        let (rates_at, rules_at, days_at) =
            self.read_feed(|feed| (feed.rates_at, feed.rules_at, feed.days_at));
        if now() - rules_at >= RULES_EVERY {
            let mut rules = HashMap::new();
            for market in &MARKETS {
                rules.insert(market.symbol, self.gmx.rules(market).await?);
            }
            if !self.runners.is_empty() {
                let work = self.gmx.work_per_order().await?;
                self.change_feed(|feed| feed.work_per_order = work);
            }
            self.change_feed(|feed| (feed.rules, feed.rules_at) = (rules, now()));
        }
        let new_rates = now() - rates_at >= RATES_EVERY;
        if new_rates {
            let rates = self.gmx.rates().await?;
            self.change_feed(|feed| (feed.rates, feed.rates_at) = (rates, now()));
        }
        if now() - days_at >= DAYS_EVERY {
            let mut days = HashMap::new();
            for market in &MARKETS {
                days.insert(market.symbol, self.gmx.days(market).await?);
            }
            self.change_feed(|feed| (feed.days, feed.days_at) = (days, now()));
        }
        let prices = self.new_prices().await?;
        if new_rates && !self.runners.is_empty() {
            let price = self.gmx.price_of_work().await?;
            self.change_feed(|feed| {
                let ether = feed.prices.get("ETH").map(|price| price.middle());
                feed.network_fee = ether.map(|ether| feed.work_per_order * price * ether);
            });
        }

        let mut book = self.book.lock().await;
        self.close_what_must(&mut book, &prices).await?;
        let minded = self.mind_exits(&mut book, &prices).await;
        self.show(&mut book)?;
        if new_rates {
            book.save_progress()?;
        }
        drop(book);
        for runner in &self.runners {
            // Trouble with one of them is no reason to leave the others alone.
            runner.keep_going(self, &prices, new_rates).await;
        }
        minded
    }

    async fn new_prices(&self) -> Result<Prices> {
        let prices = self.gmx.prices().await?;
        let mut news = HashMap::new();
        for market in &MARKETS {
            news.insert(market.symbol, prices.of(market)?);
        }
        let measured_at = prices.measured_at()?.min(now());
        self.change_feed(|feed| {
            (feed.prices, feed.updated_at) = (news, Some(now()));
            feed.measured_at = measured_at;
        });
        Ok(prices)
    }

    /// Counts the running costs and closes positions with too little collateral, as GMX would.
    async fn close_what_must(&self, book: &mut Book, prices: &Prices) -> Result<()> {
        for position in book.positions.clone() {
            let (market, price, rates, rules) = self.known(&position.symbol)?;
            let mut position = position;
            position.count_costs(rates, now());
            if position.must_close(price, &rules) {
                let (held, long) = (position.held(), position.long());
                let fill = self
                    .gmx
                    .close(market, prices, long, held, held.size)
                    .await?;
                let (trade, payout) = position.close(price, fill, &rules, ClosedBy::Gmx, now());
                book.settle(&trade, payout)?;
                warn!("closed a crypto position that ran out of collateral");
            } else if let Some(kept) = book.positions.iter_mut().find(|p| p.id == position.id) {
                *kept = position;
            }
        }
        Ok(())
    }

    /// Closes what a person wanted closed at this price, and moves the stops that follow.
    async fn mind_exits(&self, book: &mut Book, prices: &Prices) -> Result<()> {
        let (stops, aims) = (guards::stops(book)?, guards::aims(&book.file)?);
        let mut trouble = Ok(());
        for position in book.positions.clone() {
            let (market, price, ..) = self.known(&position.symbol)?;
            if now() - prices.time(market)? * 1000 > OLDEST_PRICE {
                continue;
            }
            let (id, side) = (&position.id, position.side);
            let price = price.to_close(position.long());
            if let Some(mut guard) = stops.get(id).copied() {
                if guard.stop.is_hit(price) {
                    // Trouble with one of them is no reason to leave the others alone.
                    let closed = self.close_part(book, prices, &position, 1.0, ClosedBy::Stop);
                    trouble = closed.await.and(trouble);
                    continue;
                }
                let before = guard;
                if guard.trailing {
                    guard.stop.follow(price);
                }
                if guard != before {
                    guards::write_stop(&book.file, id, guard)?;
                }
            }
            let aim = aims.get(id).filter(|aim| aim.reached_at.is_none());
            if let Some(aim) = aim.filter(|aim| aim.is_reached(side, price)) {
                let part = aim.then.part();
                let closed = match part > 0.0 {
                    true => {
                        let closed =
                            self.close_part(book, prices, &position, part, ClosedBy::Target);
                        closed.await
                    }
                    false => guards::note_reached(&book.file, id, now()).map_err(Into::into),
                };
                trouble = closed.and(trouble);
            }
        }
        trouble
    }

    /// Closes a part of one of the person's positions. 1 is all of it.
    async fn close_part(
        &self,
        book: &mut Book,
        prices: &Prices,
        held: &Position,
        part: f64,
        by: ClosedBy,
    ) -> Result<()> {
        let (market, price, _, rules) = self.known(&held.symbol)?;
        let (all, at) = (part >= 1.0, now());
        let closed = match all {
            true => held.clone(),
            // A position can be closed in two parts, and each is a trade of its own.
            false => Position {
                id: format!("{}-{at}", held.id),
                ..held.part(part)
            },
        };
        let (long, size) = (held.long(), closed.size);
        let fill = self
            .gmx
            .close(market, prices, long, held.held(), size)
            .await?;
        let (trade, payout) = closed.close(price, fill, &rules, by, at);
        let rest = (!all).then(|| held.part(1.0 - part));
        book.change(&held.id, rest, Some(&trade), payout, |file| match by {
            ClosedBy::Target => guards::note_reached(file, &held.id, at),
            _ => Ok(()),
        })
    }

    fn known(&self, symbol: &str) -> Result<(&'static Market, Price, Rates, Rules)> {
        let market = market(symbol).with_context(|| format!("no market for {symbol}"))?;
        self.read_feed(|feed| {
            Some((
                market,
                *feed.prices.get(symbol)?,
                *feed.rates.get(symbol)?,
                *feed.rules.get(symbol)?,
            ))
        })
        .context("GMX has not answered yet")
    }

    /// The positions, and what they are worth together with the cash.
    fn valued(&self, book: &Book) -> Result<(Vec<PositionView>, f64)> {
        self.valued_with(book, |_| Exits::default())
    }

    fn valued_with(
        &self,
        book: &Book,
        exits: impl Fn(&Position) -> Exits,
    ) -> Result<(Vec<PositionView>, f64)> {
        let mut positions = Vec::new();
        for position in &book.positions {
            let (_, price, _, rules) = self.known(&position.symbol)?;
            positions.push(position.view(price, &rules, exits(position)));
        }
        let value = book.cash + positions.iter().map(|position| position.value).sum::<f64>();
        Ok((positions, value))
    }

    /// `value` is what the account is worth with these positions.
    fn account_view(&self, book: &Book, positions: &[PositionView], value: f64) -> CryptoAccount {
        let mut exposure = Exposure::default();
        for position in positions {
            exposure.add(position.side, position.in_market, position.lost_at_stop);
        }
        CryptoAccount {
            start: book.start,
            value,
            cash: book.cash,
            highest: book.highest,
            drawdown: 1.0 - value / book.highest,
            exposure,
            at: self.read_feed(|feed| feed.measured_at),
        }
    }

    /// What the books of an account say about its past. None if there is no such account here.
    pub async fn past(&self, account: &str) -> Result<Option<Past>> {
        if account == balances::GMX {
            let book = self.book.lock().await;
            return Past::read(&book.file, book.start, book.cash, false).map(Some);
        }
        match self.runners.iter().find(|runner| runner.key == account) {
            Some(runner) => runner.past().await.map(Some),
            None => Ok(None),
        }
    }

    /// Makes the account and prices as they are now visible.
    fn show(&self, book: &mut Book) -> Result<()> {
        let (stops, aims) = (guards::stops(book)?, guards::aims(&book.file)?);
        let (positions, value) = self.valued_with(book, |position| {
            let guard = stops.get(&position.id);
            Exits {
                stop: guard.map(|guard| guard.stop.price),
                trailing: guard.is_some_and(|guard| guard.trailing),
                target: aims.get(&position.id).copied(),
                way_out: None,
            }
        })?;
        book.highest = book.highest.max(value);
        let mut coins = Vec::new();
        for market in &MARKETS {
            let (_, price, rates, _) = self.known(market.symbol)?;
            let day = self.read_feed(|feed| feed.days.get(market.symbol)?.last().copied());
            coins.push(CoinView {
                symbol: market.symbol,
                price: price.middle(),
                day_change: day.map(|day| price.middle() / day.open - 1.0),
                cost_long: rates.long,
                cost_short: rates.short,
                room_long: rates.room_long,
                room_short: rates.room_short,
            });
        }
        let view = CryptoView {
            active: true,
            updated_at: self.read_feed(|feed| feed.updated_at),
            problem: None,
            max_leverage: self.settings.max_leverage,
            coins,
            account: Some(self.account_view(book, &positions, value)),
            positions,
            trades: book.trades(SHOWN_TRADES, ClosedBy::Person)?,
            ..CryptoView::default()
        };
        *self.view.write().unwrap_or_else(PoisonError::into_inner) = view;
        Ok(())
    }

    fn note_silence(&self, started: i64) {
        // Prices alone are not enough: a position that has to close needs the contracts too.
        let mut view = self.view.write().unwrap_or_else(PoisonError::into_inner);
        if now() - view.updated_at.unwrap_or(started) > PATIENCE {
            view.problem = Some("GMX does not answer".into());
        }
    }

    /// What a trade would get now. Changes nothing.
    pub async fn preview(&self, plan: &Plan) -> Result<Preview, ApiError> {
        let wish = &plan.wish;
        let market = self.check(wish)?;
        let (price, fill, rates, rules) = self.price(market, wish).await?;
        let position = Position::open(String::new(), wish, price, fill, &rules, now());
        let value = self.view().account.map_or(0.0, |account| account.value);
        check_plan(plan, &position, price, &rules, value)?;
        let lost_at = |stop| position.payment - position.value_at(stop, &rules);
        Ok(Preview {
            size: position.size,
            price: fill.price,
            impact: fill.impact,
            fee: wish.payment - position.collateral,
            cost_per_day: position.size * rates.cost(position.long()) / 365.0,
            liquidation_price: position.liquidation_price(&rules),
            loss_at_stop: plan.stop.map(lost_at),
        })
    }

    pub async fn open(&self, request: OpenRequest) -> Result<CryptoView, ApiError> {
        let OpenRequest { id, plan } = request;
        let wish = &plan.wish;
        let proper = |c: char| c.is_ascii_alphanumeric() || c == '-';
        if !(8..=64).contains(&id.len()) || !id.chars().all(proper) {
            return Err(refused("The request has no proper id"));
        }
        let market = self.check(wish)?;
        let mut book = self.book.lock().await;
        if book.knows(&id)? {
            return Ok(self.view());
        }
        if wish.payment > book.cash {
            return Err(refused(format!("You have only ${:.2} in cash", book.cash)));
        }
        let same = |p: &Position| p.symbol == wish.symbol && p.side == wish.side;
        if book.positions.iter().any(same) {
            return Err(refused(
                "You already have a position in this direction. Close it first",
            ));
        }
        let (price, fill, _, rules) = self.price(market, wish).await?;
        let position = Position::open(id, wish, price, fill, &rules, now());
        if position.must_close(price, &rules) {
            return Err(refused("GMX would close this position at once"));
        }
        let (_, value) = self.valued(&book)?;
        let (guard, target) = check_plan(&plan, &position, price, &rules, value)?;
        book.add(position, guard, target)?;
        self.show(&mut book)?;
        Ok(self.view())
    }

    pub async fn close(&self, id: &str) -> Result<CryptoView, ApiError> {
        let mut book = self.book.lock().await;
        let Some(mut position) = book.positions.iter().find(|p| p.id == id).cloned() else {
            // Pressed twice, or GMX's rules were faster. Either way it is closed.
            return if book.knows(id)? {
                Ok(self.view())
            } else {
                Err(ApiError::NotFound("There is no such position".into()))
            };
        };
        let prices = self.new_prices().await.map_err(silent)?;
        let (market, _, rates, _) = self.known(&position.symbol).map_err(silent)?;
        self.check_age(market, &prices)?;
        position.count_costs(rates, now());
        let closed = self.close_part(&mut book, &prices, &position, 1.0, ClosedBy::Person);
        closed.await.map_err(silent)?;
        self.show(&mut book)?;
        Ok(self.view())
    }

    /// Gives an open position a stop, or moves its stop closer. It is never moved away or taken off,
    /// because that is how a small loss becomes a large one.
    pub async fn set_stop(&self, id: &str, wish: StopWish) -> Result<CryptoView, ApiError> {
        let mut book = self.book.lock().await;
        let position = book.held(id)?;
        let (price, rules) = self.price_of(&position).await?;
        let before = guards::stops(&book)?.get(id).copied();
        let mut guard = Guard::new(wish, position.side, price.to_close(position.long()));
        if let Some(before) = before {
            let closer = match position.side {
                Side::Long => wish.stop - before.stop.price,
                Side::Short => before.stop.price - wish.stop,
            };
            if closer < 0.0 {
                return Err(refused(format!(
                    "A stop can only be moved closer. Now it is at ${:.2}",
                    before.stop.price
                )));
            }
            if closer == 0.0 {
                // Only whether it follows is new.
                guard.stop = before.stop;
            }
        }
        check_guard(&position, wish.stop, price, &rules)?;
        guards::write_stop(&book.file, id, guard)?;
        self.show(&mut book)?;
        Ok(self.view())
    }

    /// Sets the prices at which a person wants to get out with a gain, or forgets them.
    pub async fn set_target(
        &self,
        id: &str,
        wish: Option<AimWish>,
    ) -> Result<CryptoView, ApiError> {
        let mut book = self.book.lock().await;
        let position = book.held(id)?;
        let (price, _) = self.price_of(&position).await?;
        let price = price.to_close(position.long());
        let aim = wish.map(|wish| Aim::new(wish, position.side, price));
        guards::write_aim(&book.file, id, aim.transpose()?)?;
        self.show(&mut book)?;
        Ok(self.view())
    }

    /// Asked for just now.
    async fn price_of(&self, position: &Position) -> Result<(Price, Rules), ApiError> {
        let prices = self.new_prices().await.map_err(silent)?;
        let (market, price, _, rules) = self.known(&position.symbol).map_err(silent)?;
        self.check_age(market, &prices)?;
        Ok((price, rules))
    }

    fn check(&self, wish: &Wish) -> Result<&'static Market, ApiError> {
        let market = market(&wish.symbol)
            .ok_or_else(|| ApiError::NotFound(format!("{} cannot be traded here", wish.symbol)))?;
        if !(wish.payment.is_finite() && wish.payment >= SMALLEST_PAYMENT) {
            return Err(refused(format!("Put in at least ${SMALLEST_PAYMENT}")));
        }
        let most = self.settings.max_leverage;
        if !(1.0..=most).contains(&wish.leverage) {
            return Err(refused(format!("Leverage goes from 1 to {most}")));
        }
        Ok(market)
    }

    fn check_age(&self, market: &Market, prices: &Prices) -> Result<(), ApiError> {
        let time = prices.time(market).map_err(silent)? * 1000;
        if now() - time > OLDEST_PRICE {
            return Err(refused("GMX's price is too old to trade at. Try again"));
        }
        Ok(())
    }

    async fn price(
        &self,
        market: &Market,
        wish: &Wish,
    ) -> Result<(Price, Fill, Rates, Rules), ApiError> {
        let prices = self.new_prices().await.map_err(silent)?;
        self.check_age(market, &prices)?;
        let (_, price, rates, rules) = self.known(market.symbol).map_err(silent)?;
        let (size, long) = (wish.payment * wish.leverage, wish.side == Side::Long);
        if size > rates.room(long) {
            return Err(refused("GMX has no room for a position of this size"));
        }
        let fill = self.gmx.open(market, &prices, long, size).await;
        Ok((price, fill.map_err(silent)?, rates, rules))
    }
}

/// The rules for a stop: those of the account at dYdX's prices.
fn check_guard(
    position: &Position,
    stop: f64,
    price: Price,
    rules: &Rules,
) -> Result<(), ApiError> {
    let (long, side) = (position.long(), position.side);
    guards::check_stop(side, stop, [price.to_close(long), price.to_open(long)])?;
    let forced = position.liquidation_price(rules).unwrap_or(match side {
        Side::Long => 0.0,
        Side::Short => f64::INFINITY,
    });
    let is_first = match side {
        Side::Long => stop > forced,
        Side::Short => stop < forced,
    };
    if !is_first {
        return Err(refused(format!(
            "GMX would close this position at ${forced:.2}, before your stop. Use less leverage or a closer stop"
        )));
    }
    Ok(())
}

/// The stop and the target of a new position in an account that is worth `value`.
fn check_plan(
    plan: &Plan,
    position: &Position,
    price: Price,
    rules: &Rules,
    value: f64,
) -> Result<(Option<Guard>, Option<Aim>), ApiError> {
    let now = price.to_close(position.long());
    let guard = match plan.stop {
        None => None,
        Some(stop) => {
            check_guard(position, stop, price, rules)?;
            let loss = position.payment - position.value_at(stop, rules);
            if loss > guards::MOST_RISK * value {
                return Err(refused(format!(
                    "At this stop you would lose ${loss:.2}. The most is {}% of the account, ${:.2}. Put in less or use a closer stop",
                    guards::MOST_RISK * 100.0,
                    guards::MOST_RISK * value
                )));
            }
            let trailing = plan.trailing;
            let wish = StopWish { stop, trailing };
            Some(Guard::new(wish, position.side, position.entry_price))
        }
    };
    let aim = (plan.target).map(|wish| Aim::new(wish, position.side, now));
    Ok((guard, aim.transpose()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULES: Rules = Rules {
        fee_balancing: 0.0004,
        fee: 0.0006,
        min_collateral: 0.005,
        min_collateral_usd: 1.0,
        liquidation_fee: 0.002,
        max_liquidation_impact: 0.0,
    };

    fn at(price: f64) -> Price {
        Price {
            min: price,
            max: price,
        }
    }

    fn fill(price: f64, impact: f64) -> Fill {
        Fill {
            price,
            impact,
            balancing: false,
        }
    }

    /// $1,000 three times over, so $3,000 at $100 a coin.
    fn opened(side: Side, impact: f64) -> Position {
        let wish = Wish {
            symbol: "BTC".into(),
            side,
            payment: 1_000.0,
            leverage: 3.0,
        };
        Position::open(
            "one".into(),
            &wish,
            at(100.0),
            fill(100.0, impact),
            &RULES,
            0,
        )
    }

    fn near(left: f64, right: f64) {
        assert!((left - right).abs() < 1e-6, "{left} is not {right}");
    }

    #[test]
    fn a_rise_pays_a_long_and_costs_a_short() {
        for (side, gain) in [(Side::Long, 300.0), (Side::Short, -300.0)] {
            let (trade, payout) =
                opened(side, 0.0).close(at(110.0), fill(110.0, 0.0), &RULES, ClosedBy::Person, 9);
            // Both fees are 0.06% of $3,000.
            near(trade.fees, 3.6);
            near(trade.gain, gain - 3.6);
            near(payout, 1_000.0 + trade.gain);
        }
    }

    #[test]
    fn the_effect_on_the_market_is_settled_once_at_the_close() {
        let position = opened(Side::Long, -30.0);
        near(position.tokens, 30.0);
        near(position.collateral, 1_000.0 - 1.8);
        near(position.value(at(100.0), &RULES), 1_000.0 - 3.6 - 30.0);
        // The contract's answer for a close holds the part from the opening, here with 5 more.
        let (trade, _) = position.close(at(100.0), fill(100.0, -35.0), &RULES, ClosedBy::Person, 9);
        near(trade.gain, -3.6 - 35.0);
    }

    #[test]
    fn a_position_in_parts_is_worth_what_it_was_in_one() {
        let mut whole = opened(Side::Short, -3.0);
        whole.costs = 7.0;
        let rest = whole.part(0.75);
        let closed = whole.part(0.25);
        let at_90 = |position: &Position| {
            position.close(at(90.0), fill(90.0, 0.0), &RULES, ClosedBy::Person, 9)
        };
        let (one, two, all) = (at_90(&closed), at_90(&rest), at_90(&whole));
        near(one.1 + two.1, all.1);
        near(one.0.gain + two.0.gain, all.0.gain);
        near(one.0.fees + two.0.fees, all.0.fees);
        let again = rest.with(closed);
        near(again.size, whole.size);
        near(again.entry_price, whole.entry_price);
        near(at_90(&again).1, all.1);
    }

    #[test]
    fn adding_at_another_price_averages_the_entry() {
        let mut later = opened(Side::Long, 0.0);
        // $3,000 more at $200 are 15 coins, after 30 coins at $100.
        (later.tokens, later.entry_price) = (15.0, 200.0);
        let both = opened(Side::Long, 0.0).with(later);
        near(both.tokens, 45.0);
        near(both.entry_price, 6_000.0 / 45.0);
        near(both.price_gain(at(both.entry_price)), 0.0);
    }

    #[test]
    fn running_costs_grow_with_time_and_can_be_earnings() {
        let rates = Rates {
            long: 0.1,
            short: -0.05,
            room_long: 0.0,
            room_short: 0.0,
        };
        for (side, year) in [(Side::Long, 300.0), (Side::Short, -150.0)] {
            let mut position = opened(side, 0.0);
            position.count_costs(rates, YEAR as i64 / 2);
            near(position.costs, year / 2.0);
            position.count_costs(rates, YEAR as i64);
            near(position.costs, year);
            // A clock that was set back must not give anything back.
            position.count_costs(rates, 0);
            near(position.costs, year);
        }
    }

    #[test]
    fn closes_at_the_price_it_names() {
        for max_liquidation_impact in [0.0, 0.002, 0.1] {
            let rules = Rules {
                max_liquidation_impact,
                ..RULES
            };
            for (side, worse) in [(Side::Long, -0.01), (Side::Short, 0.01)] {
                for impact in [0.0, -30.0, 30.0] {
                    let position = opened(side, impact);
                    let limit = position.liquidation_price(&rules).unwrap();
                    let case = format!("{side:?} {impact} {max_liquidation_impact}");
                    assert!(!position.must_close(at(limit - worse), &rules), "{case}");
                    assert!(position.must_close(at(limit + worse), &rules), "{case}");
                }
            }
        }
        // Three times the money is lost after about a third of the price.
        let limit = opened(Side::Long, 0.0).liquidation_price(&RULES);
        assert!((67.0..68.0).contains(&limit.unwrap()));
    }

    #[test]
    fn a_position_loses_at_most_what_was_put_in() {
        let (trade, payout) =
            opened(Side::Long, 0.0).close(at(20.0), fill(20.0, 0.0), &RULES, ClosedBy::Gmx, 9);
        assert_eq!((payout, trade.gain), (0.0, -1_000.0));
        assert_eq!(trade.closed_by, ClosedBy::Gmx);
    }

    #[test]
    fn without_leverage_a_long_has_no_price_that_closes_it_soon() {
        let wish = Wish {
            symbol: "ETH".into(),
            side: Side::Long,
            payment: 1_000.0,
            leverage: 1.0,
        };
        let position = Position::open("one".into(), &wish, at(100.0), fill(100.0, 0.0), &RULES, 0);
        assert!(position.liquidation_price(&RULES).unwrap() < 1.0);
    }

    #[test]
    fn the_account_survives_a_restart() {
        let folder = tempfile::TempDir::new().unwrap();
        let path = folder.path().join("crypto.db");
        let mut book = Book::open(&path, 25_000.0).unwrap();
        let mut position = opened(Side::Short, -3.0);
        book.add(position.clone(), None, None).unwrap();
        position.costs = 7.5;
        position.costs_at = 1_234;
        book.positions[0] = position.clone();
        book.highest = 26_000.0;
        book.save_progress().unwrap();
        drop(book);

        // Another starting amount is for a new account only.
        let mut book = Book::open(&path, 99.0).unwrap();
        assert_eq!(
            (book.start, book.cash, book.highest),
            (25_000.0, 24_000.0, 26_000.0)
        );
        assert_eq!(book.positions, [position.clone()]);

        let (trade, payout) =
            position.close(at(90.0), fill(90.0, 0.0), &RULES, ClosedBy::Person, 9);
        book.settle(&trade, payout).unwrap();
        // The same position cannot be paid out twice.
        assert!(book.settle(&trade, payout).is_err());
        drop(book);

        let book = Book::open(&path, 25_000.0).unwrap();
        near(book.cash, 25_000.0 + trade.gain);
        assert!(book.positions.is_empty());
        assert_eq!(book.trades(9, ClosedBy::Person).unwrap(), [trade]);
        assert!(book.knows("one").unwrap() && !book.knows("two").unwrap());
    }

    #[test]
    fn says_when_it_has_prices_but_cannot_value_the_account() {
        let folder = tempfile::TempDir::new().unwrap();
        let desk = Desk {
            gmx: Gmx::new(None, None).unwrap(),
            settings: Settings {
                start: 1_000.0,
                max_leverage: 3.0,
                wallet: None,
                networks: Vec::new(),
                strategies: None,
            },
            wallets: Wallets::open(&folder.path().join("wallets.db"), None, &[]).unwrap(),
            trader: None,
            runners: Vec::new(),
            results: Default::default(),
            feed: RwLock::default(),
            book: Mutex::new(Book::open(&folder.path().join("a.db"), 1_000.0).unwrap()),
            view: RwLock::default(),
        };
        desk.change_feed(|feed| feed.updated_at = Some(now()));
        for (valued_at, told) in [(now(), false), (now() - PATIENCE - 1, true)] {
            desk.view.write().unwrap().updated_at = Some(valued_at);
            desk.note_silence(now());
            assert_eq!(desk.view().problem.is_some(), told);
        }
    }
}
