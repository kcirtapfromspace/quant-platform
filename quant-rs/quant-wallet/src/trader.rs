//! Looks at the wallet, decides every hour, and makes at most one transaction at a time.
//!
//! Every step starts from what the chain says, not from what the last step wanted. So a step that
//! was cut off, or done twice, ends in the same place.
//!
//! The same wallet can hold breakouts that the owner asked for. Their coins stay apart from those of
//! the rule: see [`moments`].
//!
//! The owner also has positions on GMX. The program makes them smaller or safer when the owner says
//! so: see [`positions`]. If the owner allows it, the rule has positions of its own there, for
//! falling prices and for more than the wallet has: see [`bets`] and [`leverage`].

mod bets;
pub mod leverage;
pub mod moments;
pub mod positions;

use std::{
    sync::{Mutex, MutexGuard, PoisonError, RwLock},
    time::{Duration, Instant},
};

use anyhow::{ensure, Context, Result};
use chrono::{DateTime, DurationRound, TimeDelta, Utc};
use k256::ecdsa::SigningKey;
use quant_strategy::{
    coins::COINS,
    hourly::{self, wallet_shares},
};
use serde::Serialize;
use tokio::{sync::Notify, time::timeout};
use tracing::{info, warn};

use crate::{
    book::{Book, End, Fill, Instead, Order, Sent, State, Stop, StopReason, Target, Trade},
    chain::{address_of, Action, Address, Node, Receipt, Transaction, ARBITRUM},
    gmx,
    prices::Coinbase,
    uniswap::{unwrap, wrap, Swap, Token, OLD_USDC, ROUTER, USDC, WBTC, WETH},
};
use bets::{Bets, Paid};
use leverage::Wanted;
use moments::{coin_of, MomentLimits, MomentView, Open};
use positions::{ChangeView, Known, PositionView};

/// The token of each of [`COINS`].
const TOKENS: [&Token; COINS.len()] = [&WBTC, &WETH];
const ETHER: usize = 1;
/// Tokens that are made come from here, and those that are ended go here.
const NOBODY: Address = Address::new("0000000000000000000000000000000000000000");

const LATER: Duration = Duration::from_secs(60);
const SOON: Duration = Duration::from_secs(3);
/// The candle of an hour needs a moment to be there.
const AFTER_THE_HOUR: TimeDelta = TimeDelta::minutes(1);

/// In dollars. Less than this is not worth a transaction.
const SMALLEST: f64 = 1.0;
/// Ether that stays ether, for network fees. Below the lower mark it is filled up.
const KEEP_ETHER: u128 = 1_200_000_000_000_000;
const LOW_ETHER: u128 = 400_000_000_000_000;
/// In dollars. More than this for one transaction means that something is wrong with the network.
const DEAREST_FEE: f64 = 0.50;
/// On the way out of everything. Networks are expensive when prices fall.
const DEAREST_FEE_OUT: f64 = 2.0;

/// How far below Coinbase's price a swap may be, with Uniswap's fee.
const WORST_PRICE: f64 = 0.008;
/// The same on the way out of everything: in a crash the two prices drift apart, and out is better
/// than exact.
const WORST_PRICE_OUT: f64 = 0.02;
/// How far below Uniswap's own quote, a moment earlier.
const WORST_SLIP: f64 = 0.003;
/// In seconds. After this a swap that is still on its way changes nothing.
const DEADLINE: i64 = 300;
/// In milliseconds. So long it waits for a transaction before it takes it back. The chain normally has it
/// within a second or two.
const LASTS: i64 = 20_000;
/// So long it tries to send one to a node that is busy.
const TRIES_FOR: i64 = 6_000;
/// After this it is a problem that a transaction still waits.
const PATIENCE: i64 = (DEADLINE + 60) * 1000;
/// If its number is used, it is most likely in the chain, and the node needs longer to find it.
const PATIENCE_IF_USED: i64 = 3_600_000;
/// Finding something out in the chain holds up nothing for longer.
const NOTES_FOR: Duration = Duration::from_secs(10);
/// Some ten minutes. By then a node that answers knows of everything that happened.
const SOME_BLOCKS: u64 = 2_500;
/// So long it asks again what a bet brought, before it counts all that is missing as a loss.
const ASKS_FOR: Duration = Duration::from_secs(600);
/// A little less than Arbitrum makes. Public nodes search so many at once.
const DAY_OF_BLOCKS: u64 = 250_000;

/// After this many failed transactions within this time it waits. Not for long on the way out.
const MOST_FAILURES: u32 = 3;
const FAILURES_WITHIN: i64 = 6 * 3_600_000;
const FAILURES_WITHIN_OUT: i64 = 5 * 60_000;
/// What did not even arrive says less about what it was for. But taking it back costs a fee.
pub const TAKEN_BACK_WITHIN: i64 = 30 * 60_000;
const DAY: i64 = 24 * 3_600_000;

/// So long a purchase counts. It can happen some minutes after it was written down.
const DAY_OF_BUYS: i64 = DAY + PATIENCE;
/// A single wrong price must not sell everything, so a loss has to be seen this often in a row.
const LOSS_SEEN: u32 = 3;
/// The pause between these looks, and while a moment is open, instead of [`LATER`].
const LOOK_AGAIN: Duration = Duration::from_secs(10);
/// Two looks at the prices are only two if they are this far apart.
const APART: Duration = Duration::from_secs(5);
const SHOWN_ORDERS: usize = 50;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// It sells everything and stops when the wallet is this far below its highest value.
    pub loss: f64,
    /// Dollars that may go into a coin at once, and in 24 hours. Selling has no such limit.
    pub buy: f64,
    pub buys_a_day: f64,
}

/// What the dashboard shows. Times are in milliseconds.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct View {
    /// Without this it only watches, and signs nothing.
    pub live: bool,
    pub updated_at: Option<i64>,
    /// Why it cannot do what it should.
    pub problem: Option<String>,
    /// The first value, with what the owner has put in or taken out since.
    pub start: f64,
    pub started_at: Option<i64>,
    pub value: f64,
    pub highest: f64,
    /// How far the value is below the highest, as a fraction.
    pub drawdown: f64,
    pub loss_limit: f64,
    /// Dollars that may go into coins within 24 hours.
    pub buys_a_day: f64,
    pub stopped: Option<Stop>,
    /// The end of the last hour that it decided with.
    pub decided: Option<DateTime<Utc>>,
    pub targets: Vec<Target>,
    /// Whether the owner lets the rule bet on falling prices.
    pub may_bet: bool,
    /// How many times as large as the wallet the owner lets its positions be together.
    pub leverage: f64,
    /// Shares of the wallet's value. Negative for a bet on a falling price.
    pub held: Vec<Target>,
    /// The newest first.
    pub orders: Vec<Order>,
    /// Of the network, all together.
    pub fees: f64,
    /// Whether a transaction is on its way.
    pub busy: bool,
    /// Stopped, and everything that can be sold is sold.
    pub in_cash: bool,
    /// The breakouts that the owner asked for, newest first.
    pub moments: Vec<MomentView>,
    pub moment_limits: MomentLimits,
    /// What the wallet has on GMX. Missing before the first look there.
    pub positions: Option<Vec<PositionView>>,
    /// How many more there are, in markets that only GMX's page can change.
    pub other_positions: usize,
    /// Why it cannot see or change them.
    pub positions_problem: Option<String>,
    /// In dollars: what one order for them costs at most.
    pub order_fee: Option<f64>,
    /// What the owner wanted of them, newest first.
    pub changes: Vec<ChangeView>,
    /// Dollars that are free, and the price of each coin, at the last look.
    #[serde(skip)]
    cash: f64,
    #[serde(skip)]
    prices: AllPrices,
}

/// What the wallet has, in the smallest units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Balances {
    ether: u128,
    coins: [u128; COINS.len()],
    cash: u128,
    old_cash: u128,
}

impl Balances {
    /// What a transaction from here made of them. So whatever else changes is the owner's doing,
    /// also in the seconds that a transaction takes.
    fn after(self, receipt: &Receipt, me: Address) -> Result<Self> {
        let new = |units: u128, token: &Token| -> Result<u128> {
            let units = units.saturating_add(receipt.received(token.address, me)?);
            Ok(units.saturating_sub(receipt.sent(token.address, me)?))
        };
        let wrapped = receipt.moved(WETH.address, Some(NOBODY), Some(me))?;
        let unwrapped = receipt.moved(WETH.address, Some(me), Some(NOBODY))?;
        let ether = self.ether.saturating_add(unwrapped);
        Ok(Self {
            ether: ether.saturating_sub(wrapped.saturating_add(receipt.fee)),
            coins: [new(self.coins[0], &WBTC)?, new(self.coins[1], &WETH)?],
            cash: new(self.cash, &USDC)?,
            old_cash: new(self.old_cash, &OLD_USDC)?,
        })
    }

    fn write(&self) -> String {
        let [bitcoin, weth] = self.coins;
        let all = [self.ether, bitcoin, weth, self.cash, self.old_cash];
        all.map(|units| units.to_string()).join(" ")
    }

    fn read(text: &str) -> Option<Self> {
        let all: Option<Vec<u128>> = text.split(' ').map(|units| units.parse().ok()).collect();
        let [ether, bitcoin, weth, cash, old_cash] = all?[..] else {
            return None;
        };
        Some(Self {
            ether,
            coins: [bitcoin, weth],
            cash,
            old_cash,
        })
    }
}

/// What the wallet has, and the prices at that time.
#[derive(Clone, Copy, Debug)]
struct Seen {
    has: Balances,
    prices: AllPrices,
    /// The open moment of each coin.
    moments: [Option<Open>; COINS.len()],
    /// What belongs to the program on GMX.
    bets: Bets,
}

impl Seen {
    fn new(has: Balances, prices: AllPrices) -> Self {
        Self {
            has,
            prices,
            moments: [None; COINS.len()],
            bets: Bets::default(),
        }
    }

    /// Dollars in a coin. Ether counts in both of its forms.
    fn in_coin(&self, coin: usize) -> f64 {
        let ether = if coin == ETHER { self.has.ether } else { 0 };
        TOKENS[coin].amount(self.has.coins[coin] + ether) * self.prices[coin]
    }

    /// The coins of the rule: those that belong to no moment.
    fn of_the_rule(&self, coin: usize) -> u128 {
        let apart = self.moments[coin].map_or(0, |moment| moment.units);
        self.has.coins[coin].saturating_sub(apart)
    }

    /// Dollars that the rule has in a coin.
    fn in_coin_by_the_rule(&self, coin: usize) -> f64 {
        let apart = self.has.coins[coin] - self.of_the_rule(coin);
        self.in_coin(coin) - TOKENS[coin].amount(apart) * self.prices[coin]
    }

    fn value(&self) -> f64 {
        let coins: f64 = (0..COINS.len()).map(|coin| self.in_coin(coin)).sum();
        let cash = USDC.amount(self.has.cash) + OLD_USDC.amount(self.has.old_cash);
        coins + cash + self.bets.value(&self.prices)
    }

    /// The same, if each price was that of these two that is worse for the wallet.
    fn value_at_the_worse(&self, before: AllPrices) -> f64 {
        let prices = std::array::from_fn(|coin| {
            let ether = if coin == ETHER { self.has.ether } else { 0 };
            let coins = TOKENS[coin].amount(self.has.coins[coin] + ether);
            let (one, other) = (before[coin], self.prices[coin]);
            if coins + self.bets.per_dollar(coin) >= 0.0 {
                one.min(other)
            } else {
                one.max(other)
            }
        });
        Self { prices, ..*self }.value()
    }

    /// Units of a coin that the rule has too many of.
    fn surplus(&self, coin: usize, wanted: Wanted) -> u128 {
        let price = self.prices[coin];
        let (has, held) = (self.of_the_rule(coin), self.in_coin_by_the_rule(coin));
        let off = held - wanted.coin;
        if off < SMALLEST || !wanted.coin_is_off {
            return 0;
        }
        let units = if wanted.coin == 0.0 {
            has
        } else {
            TOKENS[coin].units(off / price).min(has)
        };
        if TOKENS[coin].amount(units) * price >= SMALLEST {
            units
        } else {
            0
        }
    }
}

/// The next transaction, and why.
struct Step {
    why: String,
    trade: Option<Trade>,
    /// The number of the moment that it is for, or of the change of a position.
    moment: Option<i64>,
    change: Option<i64>,
    action: Action,
}

/// The price of each coin, in dollars.
pub type AllPrices = [f64; COINS.len()];

/// What it has to remember from one look to the next, to believe no single price.
#[derive(Default)]
struct Doubt {
    /// Looks in a row that saw too large a loss.
    losses: u32,
    last: Option<(Instant, AllPrices)>,
    /// Since when nobody can say what a bet brought that is over.
    unsure: Option<Instant>,
}

impl Doubt {
    /// Whether the last look saw no loss that is too large. One that did can be wrong. But until others
    /// say the same or not, nothing is opened or bought.
    fn is_calm(&self) -> bool {
        self.losses == 0
    }

    /// Fails while it is worth asking again what the bets brought that are over. Until then the wallet
    /// buys nothing, and its loss is watched as if GMX could not be seen.
    fn about(&mut self, paid: &Result<Paid>) -> Result<()> {
        let Err(error) = paid else {
            self.unsure = None;
            return Ok(());
        };
        let since = self.unsure.get_or_insert_with(Instant::now);
        ensure!(
            since.elapsed() > ASKS_FOR,
            "it does not know yet what its bets brought: {error:#}"
        );
        // It counts now. The next bet that ends gets as much time.
        self.unsure = None;
        Ok(())
    }

    /// The prices of the look before this one. Without them, this one proves nothing.
    fn before(&mut self, prices: AllPrices) -> Option<AllPrices> {
        match self.last {
            Some((at, _)) if at.elapsed() < APART => None,
            last => {
                self.last = Some((Instant::now(), prices));
                last.map(|(_, before)| before)
            }
        }
    }
}

/// One of the things that turn the wallet into dollars.
enum WayOut {
    /// Ether has to change its form before it can be sold.
    Prepare(Step),
    Sell(Deal),
    /// The older kind of dollars.
    Exchange(u128),
}

pub struct Trader {
    pub node: Node,
    pub coinbase: Coinbase,
    key: SigningKey,
    pub me: Address,
    limits: Limits,
    live: bool,
    book: Mutex<Book>,
    view: RwLock<View>,
    hurry: Notify,
    /// What it knows of GMX and does not ask at every look.
    known: Mutex<Known>,
}

fn now() -> i64 {
    Utc::now().timestamp_millis()
}

impl Trader {
    pub fn new(
        node: Node,
        coinbase: Coinbase,
        key: SigningKey,
        limits: Limits,
        live: bool,
        book: Book,
    ) -> Self {
        let view = View {
            live,
            loss_limit: limits.loss,
            buys_a_day: limits.buys_a_day,
            ..View::default()
        };
        Self {
            me: address_of(&key),
            node,
            coinbase,
            key,
            limits,
            live,
            book: Mutex::new(book),
            view: RwLock::new(view),
            hurry: Notify::new(),
            known: Mutex::default(),
        }
    }

    pub fn view(&self) -> View {
        let view = self.view.read().unwrap_or_else(PoisonError::into_inner);
        view.clone()
    }

    fn book(&self) -> MutexGuard<'_, Book> {
        self.book.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change_view(&self, change: impl FnOnce(&mut View)) {
        change(&mut self.view.write().unwrap_or_else(PoisonError::into_inner));
    }

    // ── What a person can do ──────────────────────────────────────────────────

    /// Sells every coin, and buys nothing until [`Trader::resume`].
    pub fn to_cash(&self) -> Result<()> {
        self.book().stop(now(), StopReason::Person)?;
        // The next look says so again, if there is nothing to sell.
        self.change_view(|view| view.in_cash = false);
        info!("a person asked for cash");
        self.show_book()?;
        self.hurry.notify_one();
        Ok(())
    }

    /// Whether it trades again. It does not while it still sells.
    pub fn resume(&self) -> Result<bool> {
        let view = self.view();
        if view.stopped.is_none() {
            return Ok(true);
        }
        if !view.in_cash {
            return Ok(false);
        }
        self.book().resume(view.value)?;
        self.change_view(|view| view.in_cash = false);
        info!("a person let it trade again");
        self.show_book()?;
        self.hurry.notify_one();
        Ok(true)
    }

    // ── The loop ──────────────────────────────────────────────────────────────

    pub async fn run(&self) {
        let mut doubt = Doubt::default();
        loop {
            let step = self.step(&mut doubt).await;
            let shown = self.show_book();
            let pause = match step.and_then(|pause| shown.map(|()| pause)) {
                Ok(pause) => {
                    self.change_view(|view| view.problem = None);
                    pause
                }
                Err(error) => {
                    let problem = format!("{error:#}");
                    if self.view().problem.as_ref() != Some(&problem) {
                        warn!("{problem}");
                    }
                    self.change_view(|view| view.problem = Some(problem));
                    LATER
                }
            };
            let view = self.view();
            let watches = view.moments.iter().any(|m| m.state == State::Open)
                || view.changes.iter().any(ChangeView::is_on_its_way)
                || (view.positions.iter().flatten()).any(PositionView::is_changing);
            let pause = if watches || (1..LOSS_SEEN).contains(&doubt.losses) {
                pause.min(LOOK_AGAIN)
            } else {
                pause
            };
            let _ = timeout(pause, self.hurry.notified()).await;
        }
    }

    async fn step(&self, doubt: &mut Doubt) -> Result<Duration> {
        let waiting = self.book().waiting()?;
        if let Some(sent) = waiting {
            self.settle(&sent).await?;
            return Ok(SOON);
        }
        let block = self.node.block().await?;
        let last: Option<u64> = self.book().fact("block")?;
        if last.is_some_and(|last| block < last) {
            // This machine of the node is behind, and does not know the last transaction yet.
            return Ok(SOON);
        }
        let mut seen = self.look(block).await?;

        // From here on an older block is no news. In it, a bet that is there would be missing.
        self.book().note("block", block)?;
        let before = doubt.before(seen.prices);
        let look = gmx::look(&self.node, self.me, &seen.prices, block).await;
        let counted = self.count(&mut seen, &look, before, block, doubt).await?;
        self.set_apart(&mut seen)?;
        // Before anything is sent, or a stop that was hit in two looks would be forgotten.
        let stop = self.book().stopped()?;
        let stopped = stop.is_some();
        let hit = if stopped {
            [0; COINS.len()]
        } else {
            self.stops(&seen, before)?
        };

        let knows = counted.is_ok() && doubt.is_calm();
        let sent = self.tend_positions(&mut seen, block, look, knows).await;
        // What has just been opened needs its stop before anything else is done or asked for.
        if sent || std::mem::take(&mut self.known().has_opened) {
            return Ok(SOON);
        }

        let ways = if stopped {
            self.drop_asked()?;
            self.ways_out(&seen)?
        } else {
            self.sales(&seen, hit, 0.0)?
        };
        let no_bets = counted.is_ok() && seen.bets.is_empty();
        self.change_view(|view| view.in_cash = stopped && ways.is_empty() && no_bets);
        // A moment at its stop is as urgent as the way out of everything.
        let leaving = stopped || !ways.is_empty();
        let within = if leaving {
            FAILURES_WITHIN_OUT
        } else {
            FAILURES_WITHIN
        };
        // Its bets follow the decision of the hour, also while nothing else can be traded.
        if !leaving && !no_bets && self.decide().await? {
            return Ok(SOON);
        }
        // What failed before it had to leave says nothing about its sales.
        let since = match stop {
            Some(stop) => stop.at,
            None if leaving => self.book().first_hit()?.unwrap_or(0),
            None => 0,
        };
        let failures = (self.book()).failed_since((now() - within).max(since), leaving)?;
        ensure!(
            failures < MOST_FAILURES,
            "{failures} transactions failed within {} minutes, so it waits",
            within / 60_000
        );
        if leaving {
            return self.sell_all(&seen, ways).await;
        }
        // Without them nobody knows what a share of the wallet is.
        counted?;
        if !doubt.is_calm() {
            return Ok(LOOK_AGAIN);
        }
        match self.next(&seen).await? {
            Some(step) => self.act(step, &seen, false).await,
            None if seen.has.ether < LOW_ETHER => {
                // Its bets need orders to end, and each of those needs ether.
                let step = if seen.bets.is_empty() {
                    None
                } else {
                    self.fetch_ether(&seen, LOW_ETHER).await?
                };
                let step = step.context("the wallet has little ether left for network fees")?;
                self.act(step, &seen, false).await
            }
            None => Ok(LATER),
        }
    }

    /// `leaving` is a step on the way out, of everything or of a moment.
    async fn act(&self, step: Step, seen: &Seen, leaving: bool) -> Result<Duration> {
        if !self.live {
            info!("only watching. It would now {}", step.why);
            return Ok(LATER);
        }
        self.send(step, seen, leaving).await?;
        Ok(SOON)
    }

    /// Does the first of these that is possible, so a coin that cannot be sold holds up no other.
    async fn sell_all(&self, seen: &Seen, ways: Vec<WayOut>) -> Result<Duration> {
        let mut trouble = None;
        for way in ways {
            let step = match way {
                WayOut::Prepare(step) => Ok(step),
                WayOut::Sell(deal) => deal.make(self, WORST_PRICE_OUT).await,
                WayOut::Exchange(units) => self.exchange(units, WORST_PRICE_OUT).await,
            };
            let done = match step {
                Ok(step) => self.act(step, seen, true).await,
                Err(error) => Err(error),
            };
            match done {
                Ok(pause) => return Ok(pause),
                Err(error) => trouble.get_or_insert(error),
            };
        }
        trouble.map_or(Ok(LATER), Err)
    }

    async fn look(&self, block: u64) -> Result<Seen> {
        let (node, me) = (&self.node, self.me);
        let (ether, bitcoin, weth, cash, old_cash, prices) = tokio::try_join!(
            node.ether(me, block),
            WBTC.balance(node, me, block),
            WETH.balance(node, me, block),
            USDC.balance(node, me, block),
            OLD_USDC.balance(node, me, block),
            self.coinbase.now(),
        )?;
        let has = Balances {
            ether,
            coins: [bitcoin, weth],
            cash,
            old_cash,
        };
        Ok(Seen::new(has, prices))
    }

    /// Follows the value, and stops when too much is lost. `before` are the prices of the last look.
    /// `paid` is for the bets that are over since then.
    fn account_for(
        &self,
        seen: &Seen,
        before: Option<AllPrices>,
        paid: Option<&Paid>,
        block: u64,
        losses: &mut u32,
    ) -> Result<()> {
        let at_risk = match paid {
            Some(_) => None,
            None => Some(self.at_risk(seen)?),
        };
        let (mut book, value) = (self.book(), seen.value());
        let mut start: f64 = book.fact("start")?.unwrap_or(value);
        let mut highest: f64 = book.fact("highest")?.unwrap_or(value);
        if book.fact::<i64>("started_at")?.is_none() {
            book.note("started_at", now())?;
        }
        // Balances that change without a transaction from here: the owner put money in or took some
        // out. That is no gain and no loss, so the wallet stays as far below its highest value as
        // it was.
        let known: Option<String> = book.fact("balances")?;
        let known = known.and_then(|text| Balances::read(&text));
        let mut bets = match book.fact::<String>("bets")? {
            // A text that nobody can read says nothing. The bets of now are the best guess then.
            Some(text) => Bets::read(&text).unwrap_or(seen.bets),
            None => Bets::default(),
        };
        // A bet that is the owner's now went to them with all that was in it.
        let has = known.unwrap_or(seen.has);
        let ended = paid.and_then(|paid| bets.take_ended(paid));
        let whole = Seen { has, bets, ..*seen }.value() + ended.unwrap_or(0.0);
        let taken = bets.give_away(&seen.bets, &seen.prices);
        if taken != 0.0 && whole >= SMALLEST {
            info!("a bet of ${taken:.2} is the owner's now");
            start -= taken;
            highest *= (1.0 - taken / whole).max(0.0);
        }
        // What a bet brought in the end is a gain or a loss. All else that came or went is not.
        let costs = seen.bets.costs_since(&bets, &seen.prices);
        let costs = costs.or(ended.map(|_| bets::COSTS));
        let costs = at_risk.map(|lost| lost + bets::COSTS).or(costs);
        if let Some(has) = known.filter(|has| costs.is_some() || *has != seen.has) {
            let before = Seen { has, bets, ..*seen }.value() + ended.unwrap_or(0.0);
            // An order of the program turned dollars into a bet or back.
            if costs.is_some_and(|costs| (value - before).abs() <= costs) {
                info!(
                    "an order of its bets changed the wallet by ${:.2}",
                    value - before
                );
            } else {
                info!("the owner moved money: ${:.2}", value - before);
                start += value - before;
                highest = if before < SMALLEST {
                    value
                } else {
                    highest * value / before
                };
            }
        }
        // A single wrong price must not become the highest value, or any later one would be a loss.
        if let Some(before) = before {
            highest = highest.max(seen.value_at_the_worse(before));
        }
        let sent = book.last_sent()?;
        book.note_together(&[
            ("balances", seen.has.write()),
            ("bets", seen.bets.write()),
            ("start", start.to_string()),
            ("highest", highest.to_string()),
            ("counted_at", block.to_string()),
            ("counted_sent", sent.to_string()),
            ("taken", String::new()),
        ])?;

        self.stop_if_lost(&book, value, highest, losses)?;
        let held = (0..COINS.len()).map(|coin| Target {
            symbol: COINS[coin].into(),
            share: {
                let bet = seen.bets.per_dollar(coin) * seen.prices[coin];
                (seen.in_coin(coin) + bet) / value.max(f64::MIN_POSITIVE)
            },
            done: true,
        });
        let held = held.collect();
        let highest = highest.max(value);
        self.change_view(|view| {
            (view.start, view.value, view.highest) = (start, value, highest);
            view.drawdown = 1.0 - value / highest.max(f64::MIN_POSITIVE);
            view.held = held;
            (view.cash, view.prices) = (USDC.amount(seen.has.cash), seen.prices);
            view.updated_at = Some(now());
        });
        Ok(())
    }

    fn stop_if_lost(&self, book: &Book, value: f64, highest: f64, losses: &mut u32) -> Result<()> {
        let lost = highest >= SMALLEST && value <= highest * (1.0 - self.limits.loss);
        *losses = if lost { *losses + 1 } else { 0 };
        if *losses >= LOSS_SEEN && book.stopped()?.is_none() {
            warn!("the wallet lost too much: ${value:.2} after ${highest:.2}. It sells everything");
            book.stop(now(), StopReason::Loss)?;
        }
        Ok(())
    }

    /// Counts all that the wallet has. If that cannot be done now, it only watches for a loss, and what
    /// comes back says why.
    async fn count(
        &self,
        seen: &mut Seen,
        look: &Result<gmx::Look>,
        before: Option<AllPrices>,
        block: u64,
        doubt: &mut Doubt,
    ) -> Result<Result<()>> {
        let smaller = self.who_made_smaller(look, block).await;
        let counted = self.count_bets(seen, look, &smaller, block);
        let paid = self.paid_for_ended(seen, counted.is_ok(), block).await;
        let counted = counted.and_then(|()| doubt.about(&paid));
        if counted.is_ok() {
            if let Err(error) = &paid {
                warn!("nobody says what its bets brought: {error:#}");
            }
            self.account_for(seen, before, paid.as_ref().ok(), block, &mut doubt.losses)?;
        } else {
            self.watch_blindly(seen, paid, &mut doubt.losses)?;
        }
        Ok(counted)
    }

    /// While its bets cannot be seen: all that the wallet had at the last look, at the prices of now.
    /// What came or went since then is money that the owner moves or that is on its way to GMX or
    /// back. Neither is a loss. A bet that GMX has `paid` for no longer moves with the price.
    fn watch_blindly(&self, seen: &Seen, paid: Result<Paid>, losses: &mut u32) -> Result<()> {
        let book = self.book();
        let (has, bets): (Option<String>, Option<String>) =
            (book.fact("balances")?, book.fact("bets")?);
        let has = has.and_then(|text| Balances::read(&text));
        let bets = bets.and_then(|text| Bets::read(&text));
        let highest: Option<f64> = book.fact("highest")?;
        let (Some(has), Some(mut bets), Some(highest)) = (has, bets, highest) else {
            return Ok(());
        };
        let ended = match paid {
            Ok(paid) => bets.take_ended(&paid).unwrap_or(0.0),
            // Nobody can say whether what came is from a bet that is over, in dollars or in ether.
            Err(_) => {
                let without = |has| {
                    let bets = Bets::default();
                    Seen { has, bets, ..*seen }.value()
                };
                let came = (without(seen.has) - without(has)).max(0.0);
                bets.at_best(came, &seen.bets, &seen.prices) - bets.value(&seen.prices)
            }
        };
        let value = Seen { has, bets, ..*seen }.value() + ended;
        self.stop_if_lost(&book, value, highest, losses)
    }

    fn show_book(&self) -> Result<()> {
        let View {
            value,
            cash,
            prices,
            ..
        } = self.view();
        let limits = self.limits_of_moments(value, cash)?;
        let book = self.book();
        let moments = self.show_moments(&book, &prices)?;
        let changes = self.show_changes(&book)?;
        let (stopped, decided, targets) = (book.stopped()?, book.decided()?, book.targets()?);
        let (orders, fees) = (book.orders(SHOWN_ORDERS)?, book.fees()?);
        let (busy, started_at) = (book.waiting()?.is_some(), book.fact("started_at")?);
        let (may_bet, leverage) = (book.may_bet()?, book.leverage()?.number());
        self.change_view(|view| {
            (view.may_bet, view.leverage) = (may_bet, leverage);
            (view.stopped, view.decided, view.targets) = (stopped, decided, targets);
            (view.orders, view.fees, view.busy) = (orders, fees, busy);
            view.started_at = started_at;
            (view.moments, view.moment_limits) = (moments, limits);
            view.changes = changes;
        });
        Ok(())
    }

    // ── What to do next ───────────────────────────────────────────────────────

    /// Ether pays the fees in one form and is traded in the other. That of a moment is not used.
    fn prepare(&self, seen: &Seen) -> Option<Step> {
        let has = &seen.has;
        if has.ether < LOW_ETHER && seen.of_the_rule(ETHER) >= KEEP_ETHER {
            return Some(Step {
                why: "fill up the ether for network fees".into(),
                trade: None,
                moment: None,
                change: None,
                action: unwrap(KEEP_ETHER - has.ether),
            });
        }
        // An order on GMX may need more, and what was made ready for it is not taken away again. The
        // owner's positions count too: each change of theirs is such an order.
        let changes = self.book().asked_changes();
        let has_any = (self.view().positions).is_some_and(|positions| !positions.is_empty());
        let needs_none =
            !has_any && seen.bets.is_empty() && changes.is_ok_and(|asked| asked.is_empty());
        let keeps = if needs_none {
            KEEP_ETHER
        } else {
            3 * KEEP_ETHER
        };
        let spare = has.ether.saturating_sub(keeps);
        (WETH.amount(spare) * seen.prices[ETHER] >= SMALLEST).then(|| Step {
            why: "make its ether ready to trade".into(),
            trade: None,
            moment: None,
            change: None,
            action: wrap(spare),
        })
    }

    /// The sales of this many units of each coin, in the order to try them. Each one also ends the
    /// moment of its coin. What is worth less than `least` dollars stays.
    fn sales(&self, seen: &Seen, units: [u128; COINS.len()], least: f64) -> Result<Vec<WayOut>> {
        let mut sales = Vec::new();
        for (coin, token) in TOKENS.into_iter().enumerate() {
            let (units, price) = (units[coin], seen.prices[coin]);
            if units > 0 && token.amount(units) * price >= least {
                let failed = self.book().failed_with(token.symbol, now() - DAY)?;
                let deal = Deal {
                    coin,
                    price,
                    bought: false,
                    units,
                    moment: seen.moments[coin].map(|moment| moment.id),
                };
                sales.push((failed, -seen.in_coin(coin), deal));
            }
        }
        // The largest first, but what failed before goes last.
        sales.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let sales = sales.into_iter().map(|(_, _, deal)| WayOut::Sell(deal));
        Ok(sales.collect())
    }

    /// Everything that is not in dollars yet, in the order to try it.
    fn ways_out(&self, seen: &Seen) -> Result<Vec<WayOut>> {
        let mut ways = self.sales(seen, seen.has.coins, SMALLEST)?;
        if let Some(step) = self.prepare(seen) {
            // What did not work before holds up no sale. But without ether for fees there is none.
            let can_wait = seen.has.ether >= LOW_ETHER;
            let failed = self.book().failed_with(&step.why, now() - DAY)? > 0;
            let at = if failed && can_wait { ways.len() } else { 0 };
            ways.insert(at, WayOut::Prepare(step));
        }
        if OLD_USDC.amount(seen.has.old_cash) >= SMALLEST {
            ways.push(WayOut::Exchange(seen.has.old_cash));
        }
        Ok(ways)
    }

    async fn next(&self, seen: &Seen) -> Result<Option<Step>> {
        if let Some(step) = self.prepare(seen) {
            return Ok(Some(step));
        }
        if let Some(step) = self.towards_moments(seen).await? {
            return Ok(Some(step));
        }
        if OLD_USDC.amount(seen.has.old_cash) >= SMALLEST {
            return (self.exchange(seen.has.old_cash, WORST_PRICE).await).map(Some);
        }
        if self.decide().await? {
            // That took a while. The next look has the prices and balances of then.
            self.hurry.notify_one();
            return Ok(None);
        }
        self.towards_targets(seen).await
    }

    async fn exchange(&self, units: u128, worst: f64) -> Result<Step> {
        let swap = Swap {
            from: &OLD_USDC,
            to: &USDC,
            units,
        };
        self.swap(swap, 1.0, worst, None).await
    }

    /// Dollars that may still go into a coin now.
    fn room(&self) -> Result<f64> {
        let today = self.book().bought_since(now() - DAY_OF_BUYS)?;
        let Limits {
            buy, buys_a_day, ..
        } = self.limits;
        Ok(buy.min(buys_a_day - today))
    }

    /// Whether there is a new decision.
    async fn decide(&self) -> Result<bool> {
        let hour = last_hour()?;
        if self.book().decided()?.is_some_and(|last| last >= hour) {
            return Ok(false);
        }
        let mut closes = Vec::with_capacity(COINS.len());
        for symbol in COINS {
            let hours = self.coinbase.hours(symbol, hour.timestamp_millis()).await?;
            closes.push(hours.into_iter().map(|hour| hour.close).collect());
        }
        let mut book = self.book();
        let may_bet = book.may_bet()?;
        let least = if may_bet { -1.0 } else { 0.0 };
        let mut shares = Vec::with_capacity(COINS.len());
        for (symbol, share) in COINS.into_iter().zip(wallet_shares(&closes, may_bet)) {
            // The rule cannot say this. If it does, it must not trade.
            ensure!(
                (least..=1.0).contains(&share),
                "a target of {share} for {symbol}"
            );
            shares.push((symbol, share));
        }
        info!("decided with the prices up to {hour}: {shares:?}");
        book.decide(hour, &shares)?;
        Ok(true)
    }

    async fn towards_targets(&self, seen: &Seen) -> Result<Option<Step>> {
        let room = self.room()?;
        let (targets, wants) = {
            let book = self.book();
            (book.targets()?, seen.wants(&book)?)
        };
        // Sales come first, because they pay for what is bought.
        let mut open = Vec::new();
        for target in targets {
            let coin = coin_of(&target.symbol)?;
            if !target.done {
                let has = seen.in_coin_by_the_rule(coin);
                let wanted = wants[coin].coin;
                // Less than it has is sold, but more than all together may be is not bought.
                let wanted = wanted.min(wants[coin].most_coins.max(has));
                let off = wanted - has;
                open.push((off, coin, wants[coin]));
            }
        }
        open.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut trouble = None;
        // Dollars that are in a bet, or meant for one, buy no coin.
        let bets_first = seen.bets.is_busy() || seen.bets.is_off.contains(&true);
        let stays = if seen.bets.is_empty() {
            0
        } else {
            USDC.units(bets::FREE)
        };
        for (off, coin, wanted) in open {
            if off > 0.0 && (trouble.is_some() || bets_first) {
                break;
            }
            let price = seen.prices[coin];
            let far = wanted.coin_is_off && off.abs() >= SMALLEST;
            let deal = if off < 0.0 {
                let units = seen.surplus(coin, wanted);
                (units > 0).then_some(Deal {
                    coin,
                    price,
                    bought: false,
                    units,
                    moment: None,
                })
            } else if !far {
                None
            } else {
                if room < SMALLEST {
                    // The rest has to wait until the limits allow it.
                    continue;
                }
                let units = USDC
                    .units(off.min(room))
                    .min(seen.has.cash.saturating_sub(stays));
                (USDC.amount(units) >= SMALLEST).then_some(Deal {
                    coin,
                    price,
                    bought: true,
                    units,
                    moment: None,
                })
            };
            match deal {
                Some(deal) => match deal.make(self, WORST_PRICE).await {
                    Ok(step) => return Ok(Some(step)),
                    // A coin that cannot be sold now holds up no other sale, but every purchase.
                    Err(error) => trouble.get_or_insert(error),
                },
                None => {
                    if !seen.bets.is_off[coin] {
                        self.book().note_done(COINS[coin])?;
                    }
                    continue;
                }
            };
        }
        trouble.map_or(Ok(None), Err)
    }

    /// `price` is what one of `from` should bring, in `to`, and `worst` how far below is too far.
    async fn swap(
        &self,
        swap: Swap<'_>,
        price: f64,
        worst: f64,
        trade: Option<Trade>,
    ) -> Result<Step> {
        let Swap { from, to, units } = swap;
        let what = format!(
            "change {} {} to {}",
            from.amount(units),
            from.symbol,
            to.symbol
        );
        let quote = swap.quote(&self.node).await?;
        let fair = from.amount(units) * price;
        ensure!(
            quote >= to.units(fair * (1.0 - worst)),
            "it wants to {what}, but Uniswap pays {:.1}% less than Coinbase's price",
            (1.0 - to.amount(quote) / fair) * 100.0
        );
        if from.allowance(&self.node, self.me, ROUTER).await? < units {
            return Ok(Step {
                why: format!("let Uniswap take the {} of the next swap", from.symbol),
                trade: None,
                moment: None,
                change: None,
                // The next step counts again, at a price that may have moved a little.
                action: from.allow(ROUTER, units + units / 20),
            });
        }
        let least = to.units(to.amount(quote) * (1.0 - WORST_SLIP));
        let least = least.max(to.units(fair * (1.0 - worst)));
        let deadline = Utc::now().timestamp() + DEADLINE;
        Ok(Step {
            why: what,
            trade,
            moment: None,
            change: None,
            action: swap.action(self.me, least, deadline.try_into()?),
        })
    }

    // ── Transactions ──────────────────────────────────────────────────────────

    /// The only place that signs.
    async fn send(&self, step: Step, seen: &Seen, leaving: bool) -> Result<()> {
        ensure!(self.live, "it only watches, so it does not {}", step.why);
        let Step {
            why,
            trade,
            moment,
            change,
            action,
        } = step;
        let ((gas, max_fee), nonce) =
            tokio::try_join!(self.fee_for(&action), self.node.count(self.me))
                .with_context(|| format!("could not {why}"))?;
        ensure!(
            nonce >= self.book().next_nonce()?,
            "this machine of the Arbitrum node is behind"
        );
        let most = u128::from(gas).saturating_mul(max_fee);
        let dollars = WETH.amount(most) * seen.prices[ETHER];
        let dearest = if leaving {
            DEAREST_FEE_OUT
        } else {
            DEAREST_FEE
        };
        ensure!(
            dollars <= dearest,
            "the network fee would be up to ${dollars:.2}, so it waits"
        );
        ensure!(
            seen.has.ether >= most.saturating_add(action.value),
            "the wallet has too little ether for the network fee"
        );
        let transaction = Transaction {
            nonce,
            gas,
            max_fee,
            action,
        };
        let signed = transaction.sign(&self.key)?;
        let sent = Sent {
            id: 0,
            at: now(),
            why,
            trade,
            moment,
            change,
            nonce,
            hash: signed.hash,
            raw: signed.raw,
            instead: Vec::new(),
        };
        self.write_down(&sent, leaving)?;
        info!("sends {}: {}", sent.hash, sent.why);
        // Whether it arrived shows in the chain. Public nodes are busy at times.
        for pause in [1, 3, 0] {
            let Err(error) = self.node.send(&sent.raw).await else {
                break;
            };
            warn!("sending {} did not work: {error:#}", sent.hash);
            tokio::time::sleep(Duration::from_secs(pause)).await;
            // A node can take long to say no.
            if now() - sent.at > TRIES_FOR || !self.book().may_send(&sent)? {
                break;
            }
        }
        Ok(())
    }

    /// The last moment before a transaction exists. A person who asked for cash while it was made
    /// is heard here: either the stop comes first, or the transaction does and is sold again.
    fn write_down(&self, sent: &Sent, leaving: bool) -> Result<()> {
        let book = self.book();
        ensure!(
            leaving || book.stopped()?.is_none(),
            "it was stopped in the meantime, so it does not {}",
            sent.why
        );
        ensure!(
            book.may_send(sent)?,
            "what it may do has changed, so it does not {}",
            sent.why
        );
        book.note_sent(sent)
    }

    /// Finds out what became of the transaction that waits. Nothing is sent again: later the prices, the
    /// limits and what the owner wants can be others. So one that does not arrive is taken back, and the
    /// next look decides anew.
    async fn settle(&self, sent: &Sent) -> Result<()> {
        let mut trouble = None;
        // All with its number, whatever the node says about the others.
        let others = sent.instead.iter().map(|other| &other.hash);
        for hash in std::iter::once(&sent.hash).chain(others) {
            match self.node.receipt(hash).await {
                Ok(Some(receipt)) if self.says_all(sent, hash, &receipt) => {
                    return self.note_receipt(sent, hash, &receipt).await;
                }
                Ok(_) => {}
                Err(error) => {
                    trouble.get_or_insert(error);
                }
            }
        }
        let (used, block) = tokio::try_join!(self.node.count(self.me), self.node.block())?;
        if used <= sent.nonce {
            let age = now() - sent.at;
            // After a crash nobody knows whether it ever got out. So while it only watches, this could be
            // the first time.
            let is_over = age > LASTS || !sent.instead.is_empty();
            if self.live && (is_over || !self.book().may_send(sent)?) {
                self.take_back(sent, block).await?;
            }
            ensure!(
                age <= PATIENCE,
                "{} waits, and nothing takes it back. Until then nothing else can be done",
                sent.hash
            );
            return Ok(());
        }
        // One of them is in the chain already, but the node has lost the answer.
        let waited = now() - self.used_since(sent.id);
        if waited > LASTS {
            let found = self.find(sent, block).await;
            match found {
                Ok(Some((end, at))) => return self.book().settle(sent, end, 0.0, at, None),
                Ok(None) => {}
                Err(error) => {
                    trouble.get_or_insert(error);
                }
            }
        }
        if waited <= PATIENCE_IF_USED {
            trouble.map_or(Ok(()), Err)?;
            ensure!(
                waited <= PATIENCE,
                "the Arbitrum node has no receipt for {} yet",
                sent.hash
            );
            return Ok(());
        }
        // Nothing holds up everything else for ever.
        warn!("nobody knows what became of {}: {}", sent.hash, sent.why);
        self.book().settle(sent, End::Lost, 0.0, block, None)
    }

    /// What became of a transaction without a receipt whose number is used, if the chain says so.
    async fn find(&self, sent: &Sent, block: u64) -> Result<Option<(End, u64)>> {
        // It was sent right after the last look, so it is not far from there.
        let from = self.book().fact("block")?.unwrap_or(block).min(block);
        let search = self.node.sent_by(self.me, sent.nonce, (from, block));
        let found = timeout(NOTES_FOR, search).await;
        let found = found.context("the node takes too long to find a transaction");
        let found = found.and_then(|found| found);
        if let Ok(Some((hash, at))) = &found {
            // The owner can have sent one at the same moment.
            if !hash.eq_ignore_ascii_case(&sent.hash) {
                info!("{hash} has the number of {}: {}", sent.hash, sent.why);
                return Ok(Some((End::TakenBack, *at)));
            }
        }
        if sent.change.is_some() {
            let blocks = (from, block.min(from + DAY_OF_BLOCKS));
            let order = gmx::order_from(&self.node, self.me, &sent.hash, blocks).await?;
            if let Some((order, at)) = order {
                return Ok(Some((End::Changed(order), at)));
            }
        }
        found.map(|_| None)
    }

    /// Since when it knows that the number of this transaction is used.
    fn used_since(&self, id: i64) -> i64 {
        let mut known = self.known();
        let first = known.used.filter(|(used, _)| *used == id);
        known.used.insert(first.unwrap_or((id, now()))).1
    }

    /// Whether a receipt has all that is needed of it. What a node left out can still come.
    fn says_all(&self, sent: &Sent, hash: &str, receipt: &Receipt) -> bool {
        // What is left has to be known after all of them.
        if Balances::default().after(receipt, self.me).is_err() {
            return false;
        }
        if !receipt.worked || hash != sent.hash {
            return true;
        }
        match &sent.trade {
            Some(trade) => self.fill_of(trade, receipt).is_ok(),
            None if sent.change.is_some() => gmx::order_in(receipt, self.me).is_some(),
            None => !receipt.logs().is_empty(),
        }
    }

    /// Sends another transaction with the same number, which does nothing. The chain takes only one of
    /// the two, and until it has, nobody can know which. So nothing is ever given up that can still come.
    async fn take_back(&self, sent: &Sent, block: u64) -> Result<()> {
        let action = Action {
            to: self.me,
            value: 0,
            data: Vec::new(),
        };
        let ((gas, max_fee), ether) =
            tokio::try_join!(self.fee_for(&action), self.node.ether(self.me, block))?;
        // The last one does as long as the network asks for no more than it offers, and the wallet has
        // what it offers.
        let last = sent.instead.last().filter(|last| {
            gas / 4 * 3 <= last.gas
                && max_fee / 2 <= last.max_fee
                && u128::from(last.gas).saturating_mul(last.max_fee) <= ether
        });
        let raw = match last {
            Some(last) => last.raw.clone(),
            None => {
                let has = ether / u128::from(gas);
                ensure!(
                    has >= max_fee / 2,
                    "the wallet has too little ether to take back {}",
                    sent.hash
                );
                let max_fee = max_fee.min(has);
                let price = self.coinbase.now().await?[ETHER];
                let dollars = WETH.amount(u128::from(gas).saturating_mul(max_fee)) * price;
                ensure!(
                    dollars <= DEAREST_FEE_OUT,
                    "the network fee would be up to ${dollars:.2}, so it waits to take back {}",
                    sent.hash
                );
                let transaction = Transaction {
                    nonce: sent.nonce,
                    gas,
                    max_fee,
                    action,
                };
                let signed = transaction.sign(&self.key)?;
                info!(
                    "takes back {} with {}: {}",
                    sent.hash, signed.hash, sent.why
                );
                let instead = Instead {
                    hash: signed.hash,
                    raw: signed.raw.clone(),
                    gas,
                    max_fee,
                };
                self.book().note_instead(sent, instead)?;
                signed.raw
            }
        };
        // The node may know it already, and says so with an error.
        if let Err(error) = self.node.send(&raw).await {
            tracing::debug!("taking back {}: {error:#}", sent.hash);
        }
        Ok(())
    }

    /// The gas for an action, and the most that it may cost for each. There is room for the network to
    /// get busier between now and then. Only what is used is paid.
    async fn fee_for(&self, action: &Action) -> Result<(u64, u128)> {
        let (work, base_fee) =
            tokio::try_join!(self.node.work(self.me, action), self.node.base_fee())?;
        Ok((work + work / 3, base_fee * 2))
    }

    /// What a transaction took, in dollars, and what the wallet has after it, if that is known.
    async fn costs(&self, receipt: &Receipt, moves_more: bool) -> Result<(f64, Option<String>)> {
        let fee = WETH.amount(receipt.fee) * self.coinbase.now().await?[ETHER];
        if moves_more {
            return Ok((fee, None));
        }
        let known: Option<String> = self.book().fact("balances")?;
        let after = known.and_then(|text| Balances::read(&text));
        let after = after.map(|has| has.after(receipt, self.me)).transpose()?;
        Ok((fee, after.map(|has| has.write())))
    }

    async fn note_receipt(&self, sent: &Sent, hash: &str, receipt: &Receipt) -> Result<()> {
        if hash != sent.hash {
            info!("{} never comes any more: {}", sent.hash, sent.why);
            let (fee, after) = self.costs(receipt, false).await?;
            let mut book = self.book();
            return book.settle(sent, End::TakenBack, fee, receipt.block, after);
        }
        // What a change of a position takes, and what GMX pays later, is money that the owner moves,
        // or that goes into a bet and comes back. The next look has to see both sides of it at once.
        // One that failed took its fee and nothing else.
        let touches_gmx = sent.change.is_some() || gmx::is_in(receipt);
        let (fee, after) = self.costs(receipt, receipt.worked && touches_gmx).await?;
        if !receipt.worked {
            warn!("{} failed: {}", sent.hash, sent.why);
            let mut book = self.book();
            return book.settle(sent, End::Failed, fee, receipt.block, after);
        }
        let end = match &sent.trade {
            Some(trade) => End::Worked(Some(self.fill_of(trade, receipt)?)),
            // One that names no order did nothing.
            None if sent.change.is_some() => {
                gmx::order_in(receipt, self.me).map_or(End::Failed, End::Changed)
            }
            None => End::Worked(None),
        };
        info!("{} worked, for a fee of ${fee:.4}: {}", sent.hash, sent.why);
        let mut book = self.book();
        book.settle(sent, end, fee, receipt.block, after)
    }

    /// What a trade really did, from what left the wallet and what arrived.
    fn fill_of(&self, trade: &Trade, receipt: &Receipt) -> Result<Fill> {
        let token = TOKENS[coin_of(&trade.symbol)?];
        // The dollars that it bought for are in the note of the trade.
        let (units, dollars) = if trade.bought {
            let paid = USDC.amount(receipt.sent(USDC.address, self.me)?);
            ensure!(
                paid > trade.value * 0.99,
                "the receipt does not say what was paid"
            );
            (receipt.received(token.address, self.me)?, trade.value)
        } else {
            let dollars = USDC.amount(receipt.received(USDC.address, self.me)?);
            (receipt.sent(token.address, self.me)?, dollars)
        };
        ensure!(
            units > 0 && dollars > 0.0,
            "the receipt does not say what was traded"
        );
        let price = dollars / token.amount(units);
        Ok(Fill { price, units })
    }
}

/// The hour whose prices the last decision has to know.
fn last_hour() -> Result<DateTime<Utc>> {
    Ok((Utc::now() - AFTER_THE_HOUR).duration_trunc(TimeDelta::hours(1))?)
}

/// A trade that is worth its fee.
struct Deal {
    coin: usize,
    price: f64,
    bought: bool,
    /// Of what is given away.
    units: u128,
    /// The number of the moment that it opens or closes.
    moment: Option<i64>,
}

impl Deal {
    async fn make(self, trader: &Trader, worst: f64) -> Result<Step> {
        let Self {
            coin,
            price,
            bought,
            units,
            moment,
        } = self;
        let token = TOKENS[coin];
        let value = if bought {
            USDC.amount(units)
        } else {
            token.amount(units) * price
        };
        if bought {
            let room = trader.room()?;
            ensure!(
                value <= room + 0.01,
                "it wants to buy {} for ${value:.2}, and its limits leave ${room:.2}",
                token.symbol
            );
        }
        let trade = Trade {
            symbol: COINS[coin].into(),
            bought,
            value,
        };
        let (from, to, price) = if bought {
            (&USDC, token, 1.0 / price)
        } else {
            (token, &USDC, price)
        };
        let swap = Swap { from, to, units };
        let step = trader.swap(swap, price, worst, Some(trade)).await?;
        Ok(Step { moment, ..step })
    }
}

/// Fails unless the node is one of Arbitrum.
pub async fn check_chain(node: &Node) -> Result<()> {
    let chain = node.chain().await?;
    ensure!(
        chain == u128::from(ARBITRUM),
        "the node belongs to chain {chain} and not to Arbitrum"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: [u8; 32] = [7; 32];

    fn trader(folder: &tempfile::TempDir) -> Trader {
        trader_at(folder, "http://127.0.0.1:1", true)
    }

    /// `address` is that of a node and of a Coinbase.
    pub(super) fn trader_at(folder: &tempfile::TempDir, address: &str, live: bool) -> Trader {
        let limits = Limits {
            loss: 0.25,
            buy: 60.0,
            buys_a_day: 100.0,
        };
        Trader::new(
            Node::new(address.into()).unwrap(),
            Coinbase::new(address.into()).unwrap(),
            SigningKey::from_slice(&KEY).unwrap(),
            limits,
            live,
            Book::open(&folder.path().join("wallet.db")).unwrap(),
        )
    }

    /// Half in ether, half in dollars.
    fn seen(ether_price: f64, cash: u128) -> Seen {
        let has = Balances {
            ether: 0,
            coins: [0, 25_000_000_000_000_000],
            cash,
            old_cash: 0,
        };
        Seen::new(has, [50_000.0, ether_price])
    }

    fn look(trader: &Trader, seen: Seen, losses: &mut u32) -> Option<StopReason> {
        let paid = Paid::default();
        trader
            .account_for(&seen, None, Some(&paid), 9, losses)
            .unwrap();
        trader.book().stopped().unwrap().map(|stop| stop.by)
    }

    #[test]
    fn a_loss_stops_it_only_when_it_is_seen_three_times_in_a_row() {
        let folder = tempfile::TempDir::new().unwrap();
        let (trader, mut losses) = (trader(&folder), 0);
        let mut at = |price: f64| look(&trader, seen(price, 10_000_000), &mut losses);
        // $50, then $36, which is more than a quarter below.
        assert_eq!([1_600.0, 1_040.0, 1_040.0].map(&mut at), [None; 3]);
        assert_eq!([1_600.0, 1_040.0, 1_040.0].map(&mut at), [None; 3]);
        assert_eq!(at(1_040.0), Some(StopReason::Loss));
        assert!((trader.view().drawdown - 0.28).abs() < 1e-9);
    }

    #[test]
    fn a_wrong_high_price_does_not_make_the_right_one_a_loss() {
        let folder = tempfile::TempDir::new().unwrap();
        let (trader, mut losses, mut doubt) = (trader(&folder), 0, Doubt::default());
        let mut look = |price: f64| {
            let seen = seen(price, 10_000_000);
            if let Some((at, _)) = &mut doubt.last {
                *at = at.checked_sub(APART).unwrap();
            }
            let before = doubt.before(seen.prices);
            let paid = Paid::default();
            (trader.account_for(&seen, before, Some(&paid), 9, &mut losses)).unwrap();
            let highest: f64 = trader.book().fact("highest").unwrap().unwrap();
            assert_eq!(trader.book().stopped().unwrap(), None);
            highest.round()
        };
        let prices = [1_600.0, 9_600.0, 1_600.0, 1_600.0, 1_600.0, 1_600.0];
        assert_eq!(prices.map(&mut look), [50.0; 6]);
        // What was seen twice is true.
        assert_eq!(
            [2_000.0, 1_800.0, 1_600.0].map(&mut look),
            [50.0, 55.0, 55.0]
        );
    }

    #[test]
    fn money_that_the_owner_moves_is_no_gain_and_no_loss() {
        let folder = tempfile::TempDir::new().unwrap();
        let (trader, mut losses) = (trader(&folder), 0);
        look(&trader, seen(1_600.0, 60_000_000), &mut losses);
        // Ether falls: $100 become $80. The owner adds money and takes nearly all of it out.
        for (cash, start) in [(60_000_000, 100.0), (960_000_000, 1_000.0), (0, 40.0)] {
            for _ in 0..4 {
                assert_eq!(look(&trader, seen(800.0, cash), &mut losses), None);
            }
            let view = trader.view();
            assert!((view.start - start).abs() < 1e-9, "{view:?}");
            assert!((view.drawdown - 0.2).abs() < 1e-9, "{view:?}");
        }
        // The rest falls by another tenth, which makes 28% for a dollar that was there all the time.
        let fall = [720.0; 3].map(|price| look(&trader, seen(price, 0), &mut losses));
        assert_eq!(fall, [None, None, Some(StopReason::Loss)]);
    }

    #[test]
    fn an_empty_wallet_has_lost_nothing() {
        let folder = tempfile::TempDir::new().unwrap();
        let (trader, mut losses) = (trader(&folder), 0);
        let has = Balances::read("0 0 0 0 0").unwrap();
        let nothing = Seen::new(has, [50_000.0, 1_600.0]);
        for _ in 0..4 {
            assert_eq!(look(&trader, nothing, &mut losses), None);
        }
        assert_eq!(look(&trader, seen(1_600.0, 0), &mut losses), None);
        assert_eq!((trader.view().start, trader.view().highest), (40.0, 40.0));
        for _ in 0..4 {
            assert_eq!(look(&trader, nothing, &mut losses), None);
        }
    }

    #[test]
    fn a_receipt_says_what_a_transaction_made_of_the_balances() {
        let me = Address::new("1111111111111111111111111111111111111111");
        let pool = Address::new("2222222222222222222222222222222222222222");
        let log = |token: &Token, from: Address, to: Address, units: u128| {
            let transfer = crate::chain::keccak(b"Transfer(address,address,uint256)");
            let topics = [transfer, from.word(), to.word()].map(|word| crate::chain::hex(&word));
            let data = crate::chain::hex(&crate::chain::uint(units));
            serde_json::json!({ "address": token.address.to_string(), "topics": topics, "data": data })
        };
        let receipt = |logs: Vec<serde_json::Value>| {
            let answer = serde_json::json!({
                "status": "0x1", "gasUsed": "0x2", "effectiveGasPrice": "0x5",
                "blockNumber": "0x9", "logs": logs,
            });
            Receipt::read(&answer).unwrap()
        };
        let before = Balances::read("1000 1 100 50 7").unwrap();
        for (logs, after) in [
            (vec![], "990 1 100 50 7"),
            (vec![log(&WETH, NOBODY, me, 300)], "690 1 400 50 7"),
            (vec![log(&WETH, me, NOBODY, 60)], "1050 1 40 50 7"),
            (
                vec![log(&WETH, me, pool, 60), log(&USDC, pool, me, 9)],
                "990 1 40 59 7",
            ),
            (
                vec![
                    log(&USDC, me, pool, 20),
                    log(&WBTC, pool, me, 3),
                    log(&WETH, pool, pool, 5),
                ],
                "990 4 100 30 7",
            ),
        ] {
            assert_eq!(before.after(&receipt(logs), me).unwrap().write(), after);
        }

        // One that leaves out a part of it is not the last word.
        let folder = tempfile::TempDir::new().unwrap();
        let trader = trader(&folder);
        let me = trader.me;
        let arrived = log(&WBTC, pool, me, 3);
        let mut left = log(&USDC, me, pool, 1_000_000);
        let says_all = |left: &serde_json::Value| {
            let receipt = receipt(vec![arrived.clone(), left.clone()]);
            trader.says_all(&bought(1.0), "", &receipt)
        };
        assert!(says_all(&left));
        left["data"] = "0x".into();
        assert!(!says_all(&left));
        assert!(!says_all(&log(&USDC, pool, pool, 1_000_000)));
        // Nor is one that says what was paid, but not what came for it.
        let paid = log(&USDC, me, pool, 1_000_000);
        let trades = |logs: Vec<serde_json::Value>, bought_it: bool| {
            let mut sent = bought(1.0);
            sent.trade.as_mut().unwrap().bought = bought_it;
            trader.says_all(&sent, "", &receipt(logs))
        };
        assert!(!trades(vec![paid.clone()], true));
        assert!(!trades(vec![log(&WBTC, me, pool, 3)], false));
        assert!(trades(
            vec![log(&WBTC, me, pool, 3), log(&USDC, pool, me, 9)],
            false
        ));
        // And one that is no trade has to be readable too.
        let mut allows = bought(1.0);
        allows.trade = None;
        assert!(trader.says_all(&allows, "", &receipt(vec![paid.clone()])));
        assert!(!trader.says_all(&allows, "", &receipt(vec![paid, left.clone()])));
    }

    #[test]
    fn it_trades_again_only_after_everything_is_sold() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = trader(&folder);
        look(&trader, seen(1_600.0, 0), &mut 0);
        trader.change_view(|view| view.in_cash = true);
        trader.to_cash().unwrap();
        assert!(!trader.resume().unwrap());
        trader.change_view(|view| view.in_cash = true);
        assert!(trader.resume().unwrap());
        assert_eq!(
            (trader.view().stopped, trader.view().in_cash),
            (None, false)
        );
    }

    fn bought(value: f64) -> Sent {
        Sent {
            id: 0,
            at: now(),
            why: "change USDC to WBTC".into(),
            trade: Some(Trade {
                symbol: "BTC".into(),
                bought: true,
                value,
            }),
            moment: None,
            change: None,
            nonce: 7,
            hash: String::new(),
            raw: String::new(),
            instead: Vec::new(),
        }
    }

    #[test]
    fn what_failed_before_is_sold_last() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = trader(&folder);
        let mut seen = seen(1_600.0, 0);
        (seen.has.coins[0], seen.has.old_cash) = (100_000, 5_000_000);
        let order = || {
            let ways = trader.ways_out(&seen).unwrap();
            let name = |way: WayOut| match way {
                WayOut::Prepare(_) => "prepare",
                WayOut::Sell(deal) => COINS[deal.coin],
                WayOut::Exchange(_) => "dollars",
            };
            ways.into_iter().map(name).collect::<Vec<_>>()
        };
        assert_eq!(order(), ["prepare", "BTC", "ETH", "dollars"]);
        trader.book().note_sent(&bought(1.0)).unwrap();
        let sent = trader.book().waiting().unwrap().unwrap();
        (trader.book().settle(&sent, End::Failed, 0.0, 9, None)).unwrap();
        assert_eq!(order(), ["prepare", "ETH", "BTC", "dollars"]);
        assert_eq!(trader.book().next_nonce().unwrap(), 8);
    }

    #[test]
    fn what_cannot_be_made_ready_holds_up_no_sale_but_fees_come_first() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = trader(&folder);
        let mut seen = seen(1_600.0, 0);
        for (nonce, ether, is_first) in [(8, 0, true), (9, 2 * KEEP_ETHER, false)] {
            seen.has.ether = ether;
            let is_ready_first = || {
                let ways = trader.ways_out(&seen).unwrap();
                assert_eq!(ways.len(), 2);
                matches!(ways[0], WayOut::Prepare(_))
            };
            assert!(is_ready_first());
            let mut prepares = bought(1.0);
            (prepares.trade, prepares.nonce) = (None, nonce);
            prepares.why = trader.prepare(&seen).unwrap().why;
            trader.book().note_sent(&prepares).unwrap();
            let sent = trader.book().waiting().unwrap().unwrap();
            (trader.book().settle(&sent, End::TakenBack, 0.0, 9, None)).unwrap();
            assert_eq!(is_ready_first(), is_first);
        }
        // What GMX needs for an order is not taken away again.
        assert!(trader.prepare(&seen).is_some());
        seen.bets = bets::Bets::read("0 0 0 0 1 false 1 30 1600 -0.01875").unwrap();
        assert!(trader.prepare(&seen).is_none());
        seen.has.ether = 4 * KEEP_ETHER;
        assert!(trader.prepare(&seen).is_some());
    }

    #[test]
    fn a_stop_in_the_last_moment_is_heard() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = trader(&folder);
        trader.to_cash().unwrap();
        let late = trader.write_down(&bought(5.0), false).unwrap_err();
        assert!(late.to_string().contains("stopped in the meantime"));
        assert_eq!(trader.book().waiting().unwrap(), None);
        // It still sells, but buys nothing on the way out either.
        assert!(trader.write_down(&bought(5.0), true).is_err());
        let mut sale = bought(5.0);
        sale.trade.as_mut().unwrap().bought = false;
        trader.write_down(&sale, true).unwrap();
        assert!(trader.book().waiting().unwrap().is_some());
    }

    #[tokio::test]
    async fn nothing_is_bought_beyond_the_limits() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = trader(&folder);
        let buy = |dollars: f64| Deal {
            coin: ETHER,
            price: 1_600.0,
            bought: true,
            units: USDC.units(dollars),
            moment: None,
        };
        let problem = |step: Result<Step>| format!("{:#}", step.err().unwrap());
        let too_much = problem(buy(61.0).make(&trader, WORST_PRICE).await);
        assert!(too_much.contains("its limits leave $60.00"), "{too_much}");
        // Within the limits it goes on to ask the node, which is not there.
        let allowed = problem(buy(60.0).make(&trader, WORST_PRICE).await);
        assert!(allowed.contains("does not answer"), "{allowed}");
        trader.book().note_sent(&bought(99.5)).unwrap();
        assert!((trader.room().unwrap() - 0.5).abs() < 1e-9);

        // Then a larger wish waits, without being done and without an error.
        let hour = "2026-12-27T05:00:00Z".parse().unwrap();
        trader.book().decide(hour, &[("ETH", 1.0)]).unwrap();
        let next = trader.towards_targets(&seen(1_600.0, 900_000_000)).await;
        assert!(next.unwrap().is_none());
        assert!(!trader.book().targets().unwrap()[0].done);
    }
}
