//! The wallet's positions on GMX V2, and the orders for them.
//!
//! What the owner may ask for only makes a position smaller or safer: such an order is made from a
//! [`Position`], and a [`Position`] only comes from what the chain says that the wallet has.
//!
//! The rule of the wallet can also open one, if the owner has allowed it: see [`Opening`]. It puts
//! in as many dollars as the position is large, so nothing is borrowed.
//!
//! What GMX pays goes to the wallet, and nobody else is named in an order.
//!
//! The formats are those of github.com/gmx-io/gmx-synthetics at its deployment of 2026-10-23, and for
//! changes of orders those of github.com/gmx-io/gmx-interface. Both were tried on a copy of the chain.

use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use serde::Serialize;
use serde_json::Value;

use crate::{
    chain::{call_data, hex, keccak, number, uint, Action, Address, Answer, Node, Receipt, Word},
    trader::AllPrices,
    uniswap::{Token, USDC, WBTC, WETH},
};

/// GMX replaces these with some of its releases. The current ones are in
/// `sdk/src/configs/contracts.ts` of its interface. An old router loses its rights, which
/// [`Terms::read`] notices.
const ROUTER: Address = Address::new("6776c2b52179BC737193DE3bc75262681006AA27");
/// GMX's `OrderChangeRouter`. It moves and removes orders that wait, and can make none. What it is
/// asked for happens some seconds later, and until then the order works as it was.
const CHANGER: Address = Address::new("2b5aE23eD0C1f8900BfeB7FB18eCD2cBcC9bA25b");
/// GMX's `OrderChangeHandler`, which knows what will happen.
const CHANGES: Address = Address::new("b671c007F8f982457707dDD93861C5027ad0DB0b");
const READER: Address = Address::new("Ada708aFf0f1D784D28cd8Ff4d6D977fF9599e5D");

const SETTINGS: Address = Address::new("FD70de6b91282D8017aA4E741e9Ae325CAb992d8");
const ROLES: Address = Address::new("3c3d99FD298f679DBC2CEcd132b4eC4d0F5e6e72");
const EVENTS: Address = Address::new("C8ee91A54287DB53897056e12D9819156D3822Fb");
/// GMX's `Router`. It takes the dollars of an opening from the wallet, when [`ROUTER`] says so, and
/// needs to be allowed to. [`Terms::read`] asks whether it is still the one.
pub const TAKER: Address = Address::new("7452c558d45f8afC8c83dAe62C3f8A5BE19c71f6");
/// Holds the fee of an order until a keeper has executed it, and the dollars of an opening.
const ORDER_VAULT: Address = Address::new("31eF83a530Fde1B38EE9A18093A333D8Bbbc40D5");
const REFERRALS: Address = Address::new("e6fab3F0c7199b0d34d7FbE83394fc0e0D06e99d");
const NOBODY: Address = Address([0; 20]);

/// GMX counts dollars in units of 10^-30.
const DOLLAR: f64 = 1e30;
/// More than any position has: GMX then takes all of it, also what was added in the meantime.
const ALL: Word = [0xff; 32];
/// How much worse than expected a close or a take-profit may be. GMX's own page allows as much.
const WORST_PRICE: f64 = 0.01;
/// The same for an opening. That can wait for an hour with a calmer price.
pub const WORST_PRICE_TO_OPEN: f64 = 0.005;
/// GMX's number for an order that opens a position, or adds to one, at the price of now.
const OPENS: u128 = 2;
/// A keeper's fee is this many times what it costs now. GMX gives back what is left of it. An order
/// can wait for weeks, and networks are expensive when prices fall. Without enough, GMX may leave
/// the order alone.
const SPARE_FEE: u128 = 3;
/// More work than any of the changes is for the network.
pub const MOST_WORK: u128 = 3_500_000;
/// In seconds. After five minutes GMX lets the owner cancel a close. A little more, because a keeper
/// may be at it.
const CLOSE_EXPIRES: u128 = 330;
/// The most that is read at once. The wallet of one person has a few.
const MOST: u128 = 100;
/// After trouble with one position it goes on with the others for this long. The wallet's own stops
/// wait meanwhile.
const GOES_ON_FOR: Duration = Duration::from_secs(10);
const POSITION_WORDS: usize = 19;

/// A market whose prices are known here.
#[derive(Debug, PartialEq)]
struct Market {
    address: Address,
    /// Which one of [`quant_strategy::coins::COINS`].
    coin: usize,
    /// What the winners are paid in: those of a rising price, and those of a falling one.
    long: &'static Token,
    short: &'static Token,
}

const MARKETS: [Market; 4] = [
    Market {
        address: Address::new("47c031236e19d024b42f8AE6780E44A573170703"),
        coin: 0,
        long: &WBTC,
        short: &USDC,
    },
    Market {
        address: Address::new("70d95587d40A2caf56bd97485aB3Eec10Bee6336"),
        coin: 1,
        long: &WETH,
        short: &USDC,
    },
    Market {
        address: Address::new("7C11F78Ce78768518D743E81Fdfa2F860C6b9A77"),
        coin: 0,
        long: &WBTC,
        short: &WBTC,
    },
    Market {
        address: Address::new("450bb6774Dd8a756274E0ab4107953259d2ac541"),
        coin: 1,
        long: &WETH,
        short: &WETH,
    },
];

/// The orders that make a position smaller, with GMX's numbers. The one that opens a position is not
/// among them: only an [`Opening`] can ask for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Close = 4,
    TakeProfit = 5,
    Stop = 6,
}

/// What a person or the rule can want of a position. Prices are in dollars.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Change {
    /// Opens it with these dollars behind it, or adds them to it, and makes it larger by this size.
    /// Only for the rule, see [`Change::is_for_people`].
    Open {
        dollars: f64,
        size: f64,
    },
    /// Sets the stop, or moves the one that is there. Afterwards there is one, for all of it.
    Stop(f64),
    TakeProfit(f64),
    /// This part of it, up to 1.
    Close(f64),
    RemoveStop,
    RemoveTakeProfit,
}

impl Change {
    /// How it is written down and asked for: its name, and its price or its part.
    pub fn name(self) -> (&'static str, Option<f64>) {
        match self {
            Self::Open { dollars, .. } => ("open", Some(dollars)),
            Self::Stop(price) => ("stop", Some(price)),
            Self::TakeProfit(price) => ("take_profit", Some(price)),
            Self::Close(share) => ("close", Some(share)),
            Self::RemoveStop => ("remove_stop", None),
            Self::RemoveTakeProfit => ("remove_take_profit", None),
        }
    }

    /// Whether somebody may ask for it from outside of this program.
    pub fn is_for_people(self) -> bool {
        !matches!(self, Self::Open { .. })
    }

    /// Whether it makes an order that waits for a price. All others are over within a minute.
    pub fn waits(self) -> bool {
        matches!(self, Self::Stop(_) | Self::TakeProfit(_))
    }

    /// With nothing borrowed.
    pub fn open(dollars: f64) -> Self {
        Self::Open {
            dollars,
            size: dollars,
        }
    }

    /// Missing for a name that is not known, and for one with an amount too many or too few.
    pub fn named(name: &str, amount: Option<f64>) -> Option<Self> {
        match (name, amount) {
            ("open", Some(dollars)) => Some(Self::open(dollars)),
            ("stop", Some(price)) => Some(Self::Stop(price)),
            ("take_profit", Some(price)) => Some(Self::TakeProfit(price)),
            ("close", Some(share)) => Some(Self::Close(share)),
            ("remove_stop", None) => Some(Self::RemoveStop),
            ("remove_take_profit", None) => Some(Self::RemoveTakeProfit),
            _ => None,
        }
    }
}

/// An order that waits at GMX to make a position smaller.
#[derive(Clone, Debug, PartialEq)]
pub struct Order {
    pub key: Word,
    pub kind: Kind,
    /// In dollars.
    pub price: f64,
    /// Of the position.
    pub share: f64,
    /// GMX tried it, and could not. It may not try again.
    pub frozen: bool,
    /// What the owner has changed, and GMX has not done yet.
    pub pending: Option<Pending>,
    fee: u128,
    ends_with_position: bool,
    /// GMX's keepers let a close lie, and will not do it any more.
    pub expired: bool,
    /// It pays this wallet, and names nobody else.
    plain: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pending {
    /// It gets this price.
    Move(f64),
    Remove,
    Other,
}

/// A position that the wallet has now. There is no way to make one up.
#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    pub key: Word,
    pub coin: usize,
    pub long: bool,
    /// When it was opened, or added to for the last time, in seconds. GMX keeps no other.
    pub entered_at: i64,
    /// In dollars, as all that follows.
    pub size: f64,
    pub price: f64,
    /// What it pays when all of it is closed now, after all costs.
    pub brings: f64,
    /// What closing it costs: GMX's fee, and what it has cost to hold since it last changed.
    pub costs: f64,
    /// Coins that it stands for.
    pub tokens: f64,
    /// How much more it brings when the price is a dollar higher.
    pub per_dollar: f64,
    /// Where GMX closes it, because too little of the collateral is left. Missing if that is not
    /// on the side where it loses.
    pub liquidation: Option<f64>,
    pub orders: Vec<Order>,
    /// All of its orders could be read.
    whole: bool,
    owner: Address,
    market: &'static Market,
    collateral: &'static Token,
    /// The size in GMX's units.
    pub units: u128,
    /// The collateral, in its smallest unit. Only an order changes it.
    pub deposit: u128,
}

/// An order at GMX, also one without a position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waiting {
    pub key: Word,
    /// That wait there with an order that opens something. Missing if nobody could read it.
    pub dollars: Option<f64>,
    /// It should have been done at once, but GMX's keepers let it lie, and will not do it any more.
    pub expired: bool,
}

pub struct Look {
    pub positions: Vec<Position>,
    /// How many more there are: in markets that this program does not know, or not readable now.
    pub others: usize,
    /// All orders that the wallet has at GMX, whatever they are for.
    pub orders: Vec<Waiting>,
    /// What could not be read. All the rest is right.
    pub trouble: Option<String>,
}

impl Look {
    /// Whether GMX still has this order.
    pub fn waits(&self, order: &Word) -> bool {
        self.orders.iter().any(|known| known.key == *order)
    }

    /// Whether GMX still has it, but will not do it any more.
    pub fn is_expired(&self, order: &Word) -> bool {
        let mut orders = self.orders.iter();
        orders.any(|known| known.key == *order && known.expired)
    }

    fn misses(&mut self, what: &str, error: &anyhow::Error) {
        let trouble = || format!("could not read {what}: {error:#}");
        self.trouble.get_or_insert_with(trouble);
    }
}

/// What GMX asks for an order now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Terms {
    /// The network's work of a keeper, as GMX reckons it, for an order that makes a position
    /// smaller, and for one that opens it.
    work: u128,
    work_to_open: u128,
    /// Who takes changes of orders that wait.
    changer: Address,
}

/// What orders cost now, in the smallest unit of ether.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    /// For an order that opens a position, for its stop and for its end, with what the network takes
    /// for all three.
    pub purse: u128,
    /// For its stop or its end, with the network's part.
    pub one: u128,
    /// The keepers' part of that.
    pub keepers: u128,
}

impl Terms {
    /// Fails when GMX has replaced the router. The orders that are there are still executed then.
    pub async fn read(node: &Node) -> Result<Self> {
        let of = |name: &'static str| async move {
            let ask = call_data("getUint(bytes32)", &[keccak(&text(name))]);
            node.read(SETTINGS, &ask, None).await
        };
        let has_rights = |router: Address| async move {
            let role = keccak(&text("CONTROLLER"));
            let ask = call_data("hasRole(address,bytes32)", &[router.word(), role]);
            node.read(ROLES, &ask, None).await
        };
        let taker = call_data("router()", &[]);
        let (fixed, per_price, order, opening, swap, factor, delay, router, changer, taker) = tokio::try_join!(
            of("ESTIMATED_GAS_FEE_BASE_AMOUNT_V2_1"),
            of("ESTIMATED_GAS_FEE_PER_ORACLE_PRICE"),
            of("DECREASE_ORDER_GAS_LIMIT"),
            of("INCREASE_ORDER_GAS_LIMIT"),
            of("SINGLE_SWAP_GAS_LIMIT"),
            of("ESTIMATED_GAS_FEE_MULTIPLIER_FACTOR"),
            of("ORDER_CHANGE_DELAY"),
            has_rights(ROUTER),
            has_rights(CHANGER),
            node.call(ROUTER, &taker, None),
        )?;
        ensure!(
            router == 1 && (delay == 0 || changer == 1) && Answer(&taker).address(0)? == TAKER,
            "GMX has replaced a contract that this program knows, so it can change nothing there \
             until it is updated. The stops that are there still work, and GMX's own page works too"
        );
        // The settings answer 0 for a name that they do not know.
        ensure!(
            order > 0 && opening > 0 && factor > 0,
            "GMX's fee for its keepers is not where it was"
        );
        // Three prices, of the coin and of both sorts of collateral.
        let work = |order: u128| {
            let order = order as f64 * (factor as f64 / DOLLAR);
            fixed + 3 * per_price + order as u128
        };
        // Without a delay GMX goes back to its first way, by its own rule.
        let changer = if delay == 0 { ROUTER } else { CHANGER };
        Ok(Self {
            // With a swap of the gain.
            work: work(order + swap),
            work_to_open: work(opening),
            changer,
        })
    }

    /// The fee for an order that makes a position smaller, in the smallest unit of ether.
    pub fn fee(self, base_fee: u128) -> u128 {
        self.work * base_fee * SPARE_FEE
    }

    pub fn costs(self, base_fee: u128) -> Costs {
        let (keepers, network) = (self.fee(base_fee), MOST_WORK * base_fee * 2);
        let one = keepers + network;
        Costs {
            purse: self.fee_to_open(base_fee) + network + 2 * one,
            one,
            keepers,
        }
    }

    fn fee_to_open(self, base_fee: u128) -> u128 {
        self.work_to_open * base_fee * SPARE_FEE
    }
}

// ── Reading ───────────────────────────────────────────────────────────────────

/// The positions of a wallet at a block, with their orders. One that cannot be read hides no other.
pub async fn look(node: &Node, me: Address, prices: &AllPrices, at: u64) -> Result<Look> {
    let of_me = |what: &str| {
        let words = [SETTINGS.word(), me.word(), uint(0), uint(MOST)];
        call_data(&format!("{what}(address,address,uint256,uint256)"), &words)
    };
    let ask = of_me("getAccountPositions");
    let answer = node.call(READER, &ask, Some(at)).await?;
    let list = Answer(&answer).follow(0)?;
    let count = usize::try_from(list.number(0)?)?;
    ensure!(
        list.0.len() == 32 * (1 + count * POSITION_WORDS),
        "GMX's positions are not laid out as they were"
    );
    let ask = of_me("getAccountOrders");
    let (orders, time) = tokio::try_join!(node.call(READER, &ask, Some(at)), node.time(at))?;
    let orders = Answer(&orders).follow(0)?.items()?;
    let waiting = orders.iter().map(|info| {
        // Those that are done at once, or never: to open and to close at the price of the market.
        let read = || {
            let order = info.follow(1)?;
            let (kind, me) = (order.number(1)?, order.follow(0)?);
            let dollars = if kind == OPENS && me.address(6)? == USDC.address {
                USDC.amount(order.number(4)?)
            } else {
                0.0
            };
            let at_once = [OPENS, Kind::Close as u128].contains(&kind);
            anyhow::Ok((dollars, at_once && order.number(11)? + CLOSE_EXPIRES < time))
        };
        let read = read().ok();
        anyhow::Ok(Waiting {
            key: info.word(0)?,
            dollars: read.map(|(dollars, _)| dollars),
            expired: read.is_some_and(|(_, expired)| expired),
        })
    });
    let mut look = Look {
        positions: Vec::new(),
        others: 0,
        orders: waiting.collect::<Result<_>>()?,
        trouble: None,
    };
    let began = Instant::now();
    for record in list.0[32..].chunks(32 * POSITION_WORDS) {
        if look.trouble.is_some() && began.elapsed() > GOES_ON_FOR {
            look.others += 1;
            continue;
        }
        let mut position = match read_position(node, me, Answer(record), prices, at).await {
            Ok(Some(position)) => position,
            Ok(None) => {
                look.others += 1;
                continue;
            }
            Err(error) => {
                look.others += 1;
                look.misses("one of the positions", &error);
                continue;
            }
        };
        for order in &orders {
            let mut order = match read_order(&position, *order, time) {
                Ok(Some(order)) => order,
                Ok(None) => continue,
                Err(error) => {
                    position.whole = false;
                    look.misses("one of the orders", &error);
                    continue;
                }
            };
            if order.kind != Kind::Close {
                // After the first that fails, the others are not asked for: it takes long.
                order.pending = if position.whole {
                    let pending = pending(node, &position, order.key, at).await;
                    pending.unwrap_or_else(|error| {
                        position.whole = false;
                        look.misses("whether one of the orders changes", &error);
                        Some(Pending::Other)
                    })
                } else {
                    Some(Pending::Other)
                };
            }
            position.orders.push(order);
        }
        look.positions.push(position);
    }
    Ok(look)
}

/// Missing if it is in a market that is not known here.
async fn read_position(
    node: &Node,
    me: Address,
    record: Answer<'_>,
    prices: &AllPrices,
    at: u64,
) -> Result<Option<Position>> {
    ensure!(
        record.address(0)? == me,
        "GMX sent the position of another wallet"
    );
    let (market, token) = (record.address(1)?, record.address(2)?);
    let Some(market) = MARKETS.iter().find(|known| known.address == market) else {
        return Ok(None);
    };
    let mut sorts = [market.long, market.short].into_iter();
    let collateral = sorts
        .find(|known| known.address == token)
        .context("GMX sent a position with a collateral that its market does not have")?;
    let (units, long) = (record.number(3)?, record.yes(18)?);
    let price = prices[market.coin];
    let coin = [&WBTC, &WETH][market.coin];
    let (size, tokens) = (units as f64 / DOLLAR, coin.amount(record.number(4)?));
    let deposit = record.number(5)?;
    let key = key_of(me, market, collateral, long);

    // GMX's own rule says what would be left of the collateral at this price, and what has to be.
    let price_of = |token: &Token| if token == &USDC { 1.0 } else { price };
    let mut words = vec![
        SETTINGS.word(),
        REFERRALS.word(),
        key,
        market.address.word(),
    ];
    words.extend(
        [
            index(market.coin),
            market.long.address,
            market.short.address,
        ]
        .map(Address::word),
    );
    for (dollars, decimals) in [
        (price, coin.decimals),
        (price_of(market.long), market.long.decimals),
        (price_of(market.short), market.short.decimals),
    ] {
        words.extend([uint(units_of_price(dollars, decimals)); 2]);
    }
    words.extend([uint(1), uint(1)]);
    let ask = call_data(
        "isPositionLiquidatable(address,address,bytes32,(address,address,address,address),\
         ((uint256,uint256),(uint256,uint256),(uint256,uint256)),bool,bool)",
        &words,
    );
    let answer = node.call(READER, &ask, Some(at)).await?;
    let answer = Answer(&answer);
    let dollars = |at: usize| -> Result<f64> { Ok(signed(&answer.word(at)?)? / DOLLAR) };
    let (brings, needed) = (dollars(2)?, dollars(3)?.max(dollars(4)?));

    let up = if long { tokens } else { -tokens };
    let in_it = collateral.amount(deposit);
    let before_costs = in_it * price_of(collateral) + up * price - up.signum() * size;
    let per_dollar = up + if collateral == &USDC { 0.0 } else { in_it };
    let liquidation = price - (brings - needed) / per_dollar;
    let losing = if long {
        liquidation > 0.0 && liquidation < price
    } else {
        liquidation > price
    };
    Ok(Some(Position {
        key,
        coin: market.coin,
        long,
        entered_at: record.number(14)?.try_into()?,
        size,
        price,
        brings,
        costs: before_costs - brings,
        tokens,
        per_dollar,
        liquidation: Some(liquidation).filter(|price| losing && price.is_finite()),
        orders: Vec::new(),
        whole: true,
        owner: me,
        market,
        collateral,
        units,
        deposit,
    }))
}

/// GMX's name for a position. A wallet has one for each market, collateral and direction, and what
/// it adds later goes into the same.
fn key_of(owner: Address, market: &Market, collateral: &Token, long: bool) -> Word {
    let words = [owner, market.address, collateral.address].map(Address::word);
    keccak(&[&words[..], &[uint(long.into())]].concat().concat())
}

/// Missing if it is for something else, or if it does not make the position smaller.
/// `time` is that of the chain, in seconds.
fn read_order(position: &Position, info: Answer, time: u128) -> Result<Option<Order>> {
    let order = info.follow(1)?;
    let who = order.follow(0)?;
    // After the place of the addresses come 13 numbers, and then whether it is for a long one.
    let kind = match order.number(1)? {
        4 => Kind::Close,
        5 => Kind::TakeProfit,
        6 => Kind::Stop,
        _ => return Ok(None),
    };
    if who.address(0)? != position.owner
        || who.address(5)? != position.market.address
        || who.address(6)? != position.collateral.address
        || order.yes(14)? != position.long
    {
        return Ok(None);
    }
    let units = number(&order.word(3)?).unwrap_or(u128::MAX);
    let me = position.owner;
    Ok(Some(Order {
        key: info.word(0)?,
        kind,
        price: position.dollars(&order.word(5)?),
        share: (units as f64 / position.units as f64).min(1.0),
        frozen: order.yes(16)?,
        pending: None,
        ends_with_position: order.yes(17)?,
        fee: order.number(7)?,
        expired: kind == Kind::Close && order.number(11)? + CLOSE_EXPIRES < time,
        plain: who.address(1)? == me
            && [NOBODY, me].contains(&who.address(2)?)
            && who.address(3)? == NOBODY
            && who.address(4)? == NOBODY,
    }))
}

/// Whether GMX is changing an order, or taking it back. Both take it some seconds.
pub async fn is_changing(node: &Node, order: Word) -> Result<bool> {
    let ask = call_data("getPendingOrderChange(bytes32)", &[order]);
    Ok(node.read(CHANGES, &ask, None).await? != 0)
}

async fn pending(
    node: &Node,
    position: &Position,
    order: Word,
    at: u64,
) -> Result<Option<Pending>> {
    let ask = call_data("getPendingOrderChange(bytes32)", &[order]);
    let answer = node.call(CHANGES, &ask, Some(at)).await?;
    let answer = Answer(&answer);
    Ok(match answer.number(0)? {
        0 => None,
        1 => Some(Pending::Remove),
        2 => Some(Pending::Move(position.dollars(&answer.word(4)?))),
        _ => Some(Pending::Other),
    })
}

/// GMX's name for the coin of a market. That of Bitcoin is not a token.
fn index(coin: usize) -> Address {
    [
        Address::new("47904963fc8b2340414262125aF798B9655E58Cd"),
        WETH.address,
    ][coin]
}

/// To a hundredth of a cent, so that a round price stays round.
fn units_of_price(dollars: f64, decimals: i32) -> u128 {
    (dollars * 1e4).round().max(0.0) as u128 * 10u128.pow((26 - decimals) as u32)
}

fn signed(word: &Word) -> Result<f64> {
    if word[0] < 0x80 {
        return Ok(number(word)? as f64);
    }
    // The other way round and one more is the same number without its sign.
    Ok(-(number(&word.map(|byte| !byte))? as f64 + 1.0))
}

/// A text as contracts pack it before they hash it.
fn text(name: &str) -> Vec<u8> {
    let mut packed = [uint(32), uint(name.len() as u128)].concat();
    packed.extend(name.as_bytes());
    packed.resize(packed.len().next_multiple_of(32), 0);
    packed
}

// ── Opening ───────────────────────────────────────────────────────────────────

/// A bet of the rule on a rising or a falling price, in the market of its coin that takes dollars.
///
/// It loses at most the dollars behind it. If they are as many as it is large, GMX closes one on a
/// falling price only when the price has nearly doubled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opening {
    pub owner: Address,
    pub coin: usize,
    pub long: bool,
    /// Behind it.
    pub dollars: f64,
    /// In dollars too.
    pub size: f64,
    /// Of the coin, now.
    pub price: f64,
}

impl Opening {
    fn market(&self) -> &'static Market {
        // The first ones are those that take dollars.
        &MARKETS[self.coin]
    }

    /// The position that it opens, or adds to.
    pub fn key(&self) -> Word {
        key_of(self.owner, self.market(), &USDC, self.long)
    }

    /// Whether GMX may take the dollars from the wallet already.
    pub async fn is_allowed(&self, node: &Node) -> Result<bool> {
        let allowed = USDC.allowance(node, self.owner, TAKER).await?;
        Ok(allowed >= USDC.units(self.dollars))
    }

    /// Lets GMX take the dollars, and a little more, because the amount is counted again later.
    pub fn allow(&self) -> Action {
        USDC.allow(TAKER, USDC.units(self.dollars * 1.05))
    }

    /// The transaction for it. If GMX does not do it, the dollars come back to the wallet.
    pub fn action(&self, terms: Terms, base_fee: u128) -> Action {
        let (dollars, fee) = (USDC.units(self.dollars), terms.fee_to_open(base_fee));
        let up = if self.long { 1.0 } else { -1.0 };
        let worst = self.price * (1.0 + up * WORST_PRICE_TO_OPEN);
        let pays = [USDC.address.word(), ORDER_VAULT.word(), uint(dollars)];
        let form = Form {
            owner: self.owner,
            market: self.market(),
            collateral: &USDC,
            long: self.long,
            kind: OPENS,
            size: uint(units_of_size(self.size)),
            // GMX counts what it was sent.
            takes_out: 0,
            trigger: uint(0),
            acceptable: uint(units_of_price(worst, [&WBTC, &WETH][self.coin].decimals)),
            fee,
            swaps_gain: 0,
            ends_with_position: false,
        };
        let calls = vec![
            call_data("sendTokens(address,address,uint256)", &pays),
            form.call(),
        ];
        router_call(ROUTER, fee, calls)
    }
}

// ── Changing ──────────────────────────────────────────────────────────────────

impl Position {
    fn token(&self) -> &'static Token {
        [&WBTC, &WETH][self.coin]
    }

    /// A price that GMX sent.
    fn dollars(&self, price: &Word) -> f64 {
        number(price).unwrap_or(u128::MAX) as f64 / 10f64.powi(30 - self.token().decimals)
    }

    pub fn entry(&self) -> f64 {
        self.size / self.tokens
    }

    /// What it has gained, after all costs.
    pub fn gain(&self) -> f64 {
        let up = if self.long { 1.0 } else { -1.0 };
        up * (self.tokens * self.price - self.size) - self.costs
    }

    /// Whether the position loses when the price goes from here to there.
    /// Whether it loses when the price goes from one to the other.
    pub fn loses(&self, from: f64, to: f64) -> bool {
        if self.long {
            to < from
        } else {
            to > from
        }
    }

    /// Whether the price has not reached this one yet, on the side where it loses.
    pub fn is_before(&self, stop: f64) -> bool {
        self.loses(self.price, stop)
    }

    /// Whether it has no stop for all of it that comes at this price or earlier, as far as anybody
    /// can say now. While one is being changed, nobody can.
    pub fn needs_a_stop(&self, limit: f64) -> bool {
        let mut stops = self.orders_of(Kind::Stop);
        self.whole
            && !stops.any(|order| {
                let is_near = self.is_near_enough(limit, order.price);
                order.pending.is_some() || (order.share == 1.0 && !order.frozen && is_near)
            })
    }

    /// Whether nothing that is at GMX now closes all of it at this price or earlier. A stop that is taken
    /// back does not count, nor one that GMX has frozen.
    pub fn is_bare(&self, limit: f64) -> bool {
        let is_near = |price: f64| self.is_near_enough(limit, price);
        let holds = |order: &Order| {
            let is_right = match order.pending {
                None => is_near(order.price),
                Some(Pending::Move(to)) => is_near(order.price) || is_near(to),
                Some(Pending::Remove | Pending::Other) => false,
            };
            is_right && order.share == 1.0 && !order.frozen
        };
        self.whole && !self.orders_of(Kind::Stop).any(holds)
    }

    /// Whether a stop at this price comes before the limit, or as good as there.
    fn is_near_enough(&self, limit: f64, price: f64) -> bool {
        // A tenth of the way to a near one is as little as a hundredth of the price to a far one.
        let little = ((limit / self.entry() - 1.0).abs() / 10.0).min(0.01);
        !self.loses(limit, price) || (price / limit - 1.0).abs() < little
    }

    /// A stop that is a normal day away from the entry, or from the price if that is already past
    /// it. If GMX would close the position before that, half of the way to there. `day` is how far
    /// the price goes on a normal day, as a fraction.
    pub fn sensible_stop(&self, day: f64) -> f64 {
        let up = if self.long { 1.0 } else { -1.0 };
        let mut stop = self.entry() * (1.0 - up * day);
        if !self.loses(self.price, stop) {
            stop = self.price * (1.0 - up * day);
        }
        match self.liquidation {
            Some(end) if !self.loses(stop, end) => (self.price + end) / 2.0,
            _ => stop,
        }
    }

    fn orders_of(&self, kind: Kind) -> impl Iterator<Item = &Order> + Clone {
        self.orders.iter().filter(move |order| order.kind == kind)
    }

    /// Fails while one of its orders is not readable, because then nobody can say what is there
    /// already. Closing needs none of them.
    pub fn known_for(&self, change: Change) -> Result<(), String> {
        if self.whole || matches!(change, Change::Close(_) | Change::Open { .. }) {
            return Ok(());
        }
        Err(
            "One of its orders at GMX cannot be read now. Try again in a minute. Closing works"
                .into(),
        )
    }

    /// Whether it is already as somebody wants it, or will be in a moment.
    pub fn has(&self, change: Change) -> bool {
        let stays = |kind: Kind| {
            let orders = self.orders_of(kind);
            orders.filter(|order| order.pending != Some(Pending::Remove))
        };
        let one = |kind: Kind, wanted: f64| {
            let mut orders = stays(kind);
            let first = orders.next().filter(|order| {
                let price = match order.pending {
                    Some(Pending::Move(price)) => price,
                    _ => order.price,
                };
                let same = (price - wanted).abs() < 1e-3;
                same && order.share == 1.0 && order.plain && !order.frozen
            });
            first.is_some() && orders.next().is_none()
        };
        match change {
            Change::Stop(price) => one(Kind::Stop, price),
            Change::TakeProfit(price) => one(Kind::TakeProfit, price),
            Change::Open { .. } | Change::Close(_) => false,
            Change::RemoveStop => stays(Kind::Stop).next().is_none(),
            Change::RemoveTakeProfit => stays(Kind::TakeProfit).next().is_none(),
        }
    }

    /// Fails with the reason for the person who asked. `now` is in seconds.
    pub fn check(&self, change: Change) -> Result<(), String> {
        let (worse, better) = if self.long {
            ("below", "above")
        } else {
            ("above", "below")
        };
        // GMX takes one change of an order at a time.
        let kind = match change {
            Change::Stop(_) | Change::RemoveStop => Some(Kind::Stop),
            Change::TakeProfit(_) | Change::RemoveTakeProfit => Some(Kind::TakeProfit),
            Change::Close(_) | Change::Open { .. } => None,
        };
        let mut orders = kind.into_iter().flat_map(|kind| self.orders_of(kind));
        if orders.any(|order| order.pending.is_some()) {
            return Err("GMX is still doing your last change of it. Wait some seconds".into());
        }
        // Such an order can neither be made to pay the wallet nor be replaced in one step.
        let mut orders = kind.into_iter().flat_map(|kind| self.orders_of(kind));
        let removes = matches!(change, Change::RemoveStop | Change::RemoveTakeProfit);
        if !removes && orders.clone().next().is_some() && !orders.any(|order| order.plain) {
            let why = "The order that is there pays somebody else, or tells another program. \
                       Remove it first, and then set your own";
            return Err(why.into());
        }
        let known = |price: f64| {
            let sane =
                price.is_finite() && price > self.price / 100.0 && price < self.price * 100.0;
            sane.then_some(())
                .ok_or("That is not a price for this coin".to_string())
        };
        match change {
            Change::Stop(price) => {
                known(price)?;
                if !self.loses(self.price, price) {
                    return Err(format!(
                        "A stop has to be {worse} the price, which is {:.2} now",
                        self.price
                    ));
                }
                match self.liquidation {
                    Some(end) if !self.loses(price, end) => Err(format!(
                        "GMX closes this position at about {end:.2}, so a stop there comes too late"
                    )),
                    _ => Ok(()),
                }
            }
            Change::TakeProfit(price) => {
                known(price)?;
                if self.loses(price, self.price) {
                    return Ok(());
                }
                Err(format!(
                    "A take-profit has to be {better} the price, which is {:.2} now",
                    self.price
                ))
            }
            Change::Open { dollars, .. } if !(dollars.is_finite() && dollars >= 1.0) => {
                Err("GMX takes no position of less than a dollar".into())
            }
            Change::Open { .. } if self.collateral != &USDC => {
                Err("This position has coins behind it, and only dollars can be added".into())
            }
            Change::Close(share) if !(share > 0.0 && share <= 1.0) => {
                Err("A part of a position is more than nothing and at most all of it".into())
            }
            Change::Close(_) | Change::Open { .. } => {
                if self.orders_of(Kind::Close).any(|order| !order.expired) {
                    return Err(
                        "GMX is already closing a part of it. Wait until that is done".into(),
                    );
                }
                Ok(())
            }
            Change::RemoveStop | Change::RemoveTakeProfit => Ok(()),
        }
    }

    /// The transaction for a change that [`Position::check`] allows. All of it happens or nothing
    /// does. A stop that moves is never away: GMX keeps the old price until the new one counts.
    pub fn action(&self, change: Change, terms: Terms, base_fee: u128) -> Action {
        let fee = terms.fee(base_fee);
        let remove = |kind: Kind| {
            let orders = self.orders_of(kind).map(Order::cancel);
            router_call(terms.changer, 0, orders.collect())
        };
        match change {
            Change::Open { dollars, size } => {
                let opening = Opening {
                    owner: self.owner,
                    coin: self.coin,
                    long: self.long,
                    dollars,
                    size,
                    price: self.price,
                };
                opening.action(terms, base_fee)
            }
            Change::Stop(price) => self.set(Kind::Stop, price, fee, terms),
            Change::TakeProfit(price) => self.set(Kind::TakeProfit, price, fee, terms),
            Change::Close(share) => self.close(share, 0, fee),
            Change::RemoveStop => remove(Kind::Stop),
            Change::RemoveTakeProfit => remove(Kind::TakeProfit),
        }
    }

    /// The dollars behind it, without what it has gained or cost since.
    pub fn behind(&self) -> f64 {
        let price = if self.collateral == &USDC {
            1.0
        } else {
            self.price
        };
        self.collateral.amount(self.deposit) * price
    }

    /// Closes a part, and takes its dollars out, so that `stays` of them are behind the rest. For a
    /// person the collateral stays in.
    pub fn close_with_its_dollars(
        &self,
        share: f64,
        stays: f64,
        terms: Terms,
        base_fee: u128,
    ) -> Action {
        let takes_out = if share < 1.0 {
            // GMX takes the loss of the part out of the collateral too, at the worst price that the
            // order allows, and all that the position has cost so far.
            let up = if self.long { 1.0 } else { -1.0 };
            let worst = self.price * (1.0 - up * WORST_PRICE);
            let loss = (up * (self.size - self.tokens * worst) * share).max(0.0);
            let deposit = self.collateral.amount(self.deposit);
            let spare = deposit - loss - self.costs.max(0.0) - stays;
            self.collateral.units(spare.clamp(0.0, deposit * share))
        } else {
            // With all of it, GMX gives back everything anyway.
            0
        };
        self.close(share, takes_out, terms.fee(base_fee))
    }

    fn close(&self, share: f64, takes_out: u128, fee: u128) -> Action {
        let mut calls = vec![self.create(Kind::Close, self.price, share, takes_out, fee)];
        // GMX no longer executes these, and keeps their fee until somebody cancels them.
        let old = self.orders_of(Kind::Close);
        calls.extend(old.filter(|order| order.expired).map(Order::cancel));
        router_call(ROUTER, fee, calls)
    }

    /// Changes one order of a kind and cancels the others. Without one it makes one.
    fn set(&self, kind: Kind, price: f64, fee: u128, terms: Terms) -> Action {
        let Some(order) = self.orders_of(kind).find(|order| order.plain) else {
            return router_call(ROUTER, fee, vec![self.create(kind, price, 1.0, 0, fee)]);
        };
        let words = [
            order.key,
            ALL,
            self.acceptable(kind, price),
            self.units(price),
            uint(0),
            uint(0),
            uint(self.swaps_gain()),
            uint(order.ends_with_position.into()),
        ];
        let change = "updateOrder(bytes32,uint256,uint256,uint256,uint256,uint256,uint8,bool)";
        let mut calls = vec![call_data(change, &words)];
        let others = self.orders_of(kind).filter(|other| other.key != order.key);
        calls.extend(others.map(Order::cancel));
        // Its fee was paid when it was made. The network may be more expensive now.
        router_call(terms.changer, fee.saturating_sub(order.fee), calls)
    }

    fn units(&self, price: f64) -> Word {
        uint(units_of_price(price, self.token().decimals))
    }

    /// The worst price to accept. A stop takes any, as on GMX's own page: one that waits for a
    /// better price while the market falls is none. The price is that of GMX's oracles and not of
    /// a pool, so nobody can push it for a moment.
    fn acceptable(&self, kind: Kind, price: f64) -> Word {
        match (kind, self.long) {
            (Kind::Stop, true) => uint(0),
            (Kind::Stop, false) => ALL,
            (_, true) => self.units(price * (1.0 - WORST_PRICE)),
            (_, false) => self.units(price * (1.0 + WORST_PRICE)),
        }
    }

    /// Whether GMX should pay the gain in dollars too, when the collateral is dollars.
    fn swaps_gain(&self) -> u128 {
        (self.collateral == &USDC && self.long).into()
    }

    fn create(&self, kind: Kind, price: f64, share: f64, takes_out: u128, fee: u128) -> Vec<u8> {
        let size = if share == 1.0 {
            ALL
        } else {
            uint(part(self.units, share))
        };
        let waits = kind != Kind::Close;
        let form = Form {
            owner: self.owner,
            market: self.market,
            collateral: self.collateral,
            long: self.long,
            kind: kind as u128,
            size,
            takes_out,
            trigger: if waits { self.units(price) } else { uint(0) },
            acceptable: self.acceptable(kind, price),
            fee,
            swaps_gain: self.swaps_gain(),
            ends_with_position: waits,
        };
        form.call()
    }
}

/// An order as GMX wants to have it. All that it pays, and what is left of its fee, goes to the
/// owner.
struct Form {
    owner: Address,
    market: &'static Market,
    collateral: &'static Token,
    long: bool,
    kind: u128,
    size: Word,
    /// Of the collateral, in its smallest unit.
    takes_out: u128,
    trigger: Word,
    acceptable: Word,
    fee: u128,
    swaps_gain: u128,
    ends_with_position: bool,
}

impl Form {
    /// The only place that makes an order.
    fn call(&self) -> Vec<u8> {
        let me = self.owner.word();
        let words = [
            uint(32),
            // Where the addresses are, counted from here.
            uint(16 * 32),
            self.size,
            uint(self.takes_out),
            self.trigger,
            self.acceptable,
            uint(self.fee),
            uint(0),
            uint(0),
            uint(0),
            uint(self.kind),
            uint(self.swaps_gain),
            uint(self.long.into()),
            uint(0),
            uint(self.ends_with_position.into()),
            // Nobody's referral, and no other data.
            uint(0),
            uint(24 * 32),
            // Who gets what it pays, and who gets the rest of the fee.
            me,
            me,
            // Whom to call, and who gets a fee for his page.
            NOBODY.word(),
            NOBODY.word(),
            self.market.address.word(),
            self.collateral.address.word(),
            // No swaps in other markets.
            uint(7 * 32),
            uint(0),
            // The length of the other data.
            uint(0),
        ];
        call_data(CREATE, &words)
    }
}

const CREATE: &str = "createOrder(((address,address,address,address,address,address,address[]),\
                      (uint256,uint256,uint256,uint256,uint256,uint256,uint256,uint256),\
                      uint8,uint8,bool,bool,bool,bytes32,bytes32[]))";

impl Order {
    fn cancel(&self) -> Vec<u8> {
        call_data("cancelOrder(bytes32)", &[self.key])
    }
}

/// The transaction that takes back the order for a change. What waits there with it comes back to the
/// wallet. GMX takes back one that waits for a price in another contract.
pub fn take_back(order: Word, change: Change, terms: Terms) -> Action {
    let cancel = call_data("cancelOrder(bytes32)", &[order]);
    let router = if change.waits() {
        terms.changer
    } else {
        ROUTER
    };
    router_call(router, 0, vec![cancel])
}

/// The size of a part of a position, in GMX's units.
pub fn part(units: u128, share: f64) -> u128 {
    if share < 1.0 {
        (units as f64 * share) as u128
    } else {
        units
    }
}

/// A size in dollars in GMX's units.
pub fn units_of_size(dollars: f64) -> u128 {
    USDC.units(dollars) * 10u128.pow(24)
}

/// Several calls of a router in one transaction, with ether for GMX's keepers.
fn router_call(to: Address, value: u128, mut calls: Vec<Vec<u8>>) -> Action {
    if value > 0 {
        let words = [ORDER_VAULT.word(), uint(value)];
        calls.insert(0, call_data("sendWnt(address,uint256)", &words));
    }
    let mut places = Vec::new();
    let mut packed = Vec::new();
    for call in &calls {
        places.push(uint((calls.len() * 32 + packed.len()) as u128));
        packed.extend(uint(call.len() as u128));
        packed.extend(call);
        packed.resize(packed.len().next_multiple_of(32), 0);
    }
    let mut data = call_data("multicall(bytes[])", &[uint(32), uint(calls.len() as u128)]);
    data.extend(places.concat());
    data.extend(packed);
    Action { to, value, data }
}

// ── What became of an order ───────────────────────────────────────────────────

/// How an order left GMX's list.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// In the transaction with this number.
    Executed(String),
    /// The owner took it back, or the position ended before it was needed.
    Withdrawn(&'static str),
    /// GMX did not do it, for this reason.
    Refused(String),
}

const NEWS: [&str; 5] = [
    "OrderCreated",
    "OrderUpdateRequested",
    "OrderCancelRequested",
    // Without the delay.
    "OrderUpdated",
    "OrderCancelled",
];

fn is(note: &Value, topic: usize, word: Word) -> bool {
    let topic = note["topics"][topic].as_str();
    topic.is_some_and(|topic| topic.eq_ignore_ascii_case(&hex(&word)))
}

fn named(note: &Value, name: &str) -> bool {
    is(note, 1, keccak(name.as_bytes()))
}

fn is_by_gmx(note: &Value) -> bool {
    let at = note["address"].as_str().map(str::to_lowercase);
    at == Some(EVENTS.to_string())
}

/// Whether GMX took part in a transaction, so that dollars can have gone there or come back.
pub fn is_in(receipt: &Receipt) -> bool {
    receipt.logs().iter().any(is_by_gmx)
}

/// The order that a transaction of the wallet made, or wants to have changed or removed.
pub fn order_in(receipt: &Receipt, me: Address) -> Option<Word> {
    let mut notes = receipt.logs().iter();
    let note = notes.find(|note| {
        is_by_gmx(note) && NEWS.iter().any(|name| named(note, name)) && is(note, 3, me.word())
    })?;
    let key = crate::chain::from_hex(note["topics"][2].as_str()?).ok()?;
    key.try_into().ok()
}

/// Like [`order_in`], for a transaction without a receipt. With the block in which it was.
pub async fn order_from(
    node: &Node,
    me: Address,
    hash: &str,
    blocks: (u64, u64),
) -> Result<Option<(Word, u64)>> {
    for name in NEWS {
        let topics = [None, Some(keccak(name.as_bytes())), None, Some(me.word())];
        let notes = node.notes(EVENTS, &topics, blocks).await?;
        let is_it = |note: &&Value| {
            let by = note["transactionHash"].as_str();
            by.is_some_and(|by| by.eq_ignore_ascii_case(hash))
        };
        if let Some(note) = notes.iter().find(is_it) {
            let key = note["topics"][2].as_str().unwrap_or_default();
            let key = crate::chain::from_hex(key)?.try_into();
            let key = key.map_err(|_| anyhow::anyhow!("GMX's note names no order"))?;
            let block = crate::chain::quantity(&note["blockNumber"])?;
            return Ok(Some((key, block.try_into()?)));
        }
    }
    Ok(None)
}

/// What a transaction brought to the wallet, in dollars.
pub fn brought(receipt: &Receipt, me: Address, prices: &AllPrices) -> Result<f64> {
    let mut brought = USDC.amount(receipt.received(USDC.address, me)?);
    for (token, price) in [&WBTC, &WETH].into_iter().zip(prices) {
        brought += token.amount(receipt.received(token.address, me)?) * price;
    }
    Ok(brought)
}

/// A number that GMX's note gives by name. Before the name are its length and, before that, the number.
fn number_in(data: &[u8], name: &str) -> Option<Word> {
    let words: Vec<&[u8]> = data.chunks_exact(32).collect();
    let mut wanted = [0; 32];
    wanted[..name.len()].copy_from_slice(name.as_bytes());
    let named = |three: &&[&[u8]]| three[2] == wanted && three[1] == uint(name.len() as u128);
    let found = words.windows(3).find(named)?;
    found[0].try_into().ok()
}

/// What GMX paid for a position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Payout {
    pub dollars: f64,
    /// Whether that was its end.
    pub is_over: bool,
    /// Of the coin, when GMX did it. Missing if its note does not say so.
    pub price: Option<f64>,
}

/// What GMX paid for a position between two blocks. Missing if it did nothing with it. Whatever has
/// the same name after its end is another one.
pub async fn paid(
    node: &Node,
    me: Address,
    (coin, position): (usize, Word),
    prices: &AllPrices,
    blocks: (u64, u64),
) -> Result<Option<Payout>> {
    let topics = [None, Some(keccak(b"PositionDecrease")), Some(me.word())];
    let mut paid = None;
    for note in node.notes(EVENTS, &topics, blocks).await? {
        let data = crate::chain::from_hex(note["data"].as_str().unwrap_or_default())?;
        if !data.chunks(32).any(|word| word == position) {
            continue;
        }
        let left = number_in(&data, "sizeInUsd").context("GMX does not say what is left")?;
        let hash = note["transactionHash"].as_str();
        let hash = hash.context("the node sent a note without its transaction")?;
        let receipt = self::receipt(node, hash).await?;
        let payout = paid.get_or_insert(Payout {
            dollars: 0.0,
            is_over: false,
            price: None,
        });
        payout.dollars += brought(&receipt, me, prices)?;
        payout.is_over = left == uint(0);
        let price = number_in(&data, "executionPrice").and_then(|price| number(&price).ok());
        let decimals = [&WBTC, &WETH][coin].decimals;
        payout.price = price.map(|price| price as f64 / 10f64.powi(30 - decimals));
        if payout.is_over {
            break;
        }
    }
    Ok(paid)
}

/// So many blocks are searched at once.
const AT_ONCE: u64 = 250_000;

/// Whether nobody but GMX itself and these orders made a position smaller between two blocks. Missing
/// if its notes show nothing of it.
///
/// For what it does by itself, when a market has too much to pay, GMX makes an order and carries it
/// out in one transaction. An order of a person is always there before.
pub async fn was_by_gmx(
    node: &Node,
    me: Address,
    position: Word,
    own: &[Word],
    (from, to): (u64, u64),
) -> Result<Option<bool>> {
    let topics = [None, Some(keccak(b"PositionDecrease")), Some(me.word())];
    let mut is_by_gmx = None;

    for from in (from..=to).step_by(AT_ONCE as usize) {
        let blocks = (from, to.min(from + AT_ONCE - 1));
        for note in node.notes(EVENTS, &topics, blocks).await? {
            let data = crate::chain::from_hex(note["data"].as_str().unwrap_or_default())?;
            if !data.chunks(32).any(|word| word == position) {
                continue;
            }
            let number = |name| number_in(&data, name).with_context(|| format!("no {name}"));
            if number("sizeInUsd")? == [0; 32] {
                // It was over then, and somebody has opened another one in its place.
                return Ok(Some(false));
            }
            is_by_gmx = Some(true);
            let order = number("orderKey")?;
            if own.contains(&order) {
                continue;
            }
            let hash = note["transactionHash"].as_str();
            let hash = hash.context("the node sent a note without its transaction")?;
            let receipt = receipt(node, hash).await?;
            let makes_it = |note: &Value| {
                self::is_by_gmx(note) && named(note, "OrderCreated") && is(note, 2, order)
            };
            if !receipt.logs().iter().any(makes_it) {
                return Ok(Some(false));
            }
        }
    }
    Ok(is_by_gmx)
}

async fn receipt(node: &Node, hash: &str) -> Result<Receipt> {
    let receipt = node.receipt(hash).await?;
    let receipt = receipt.filter(|receipt| !receipt.logs().is_empty());
    receipt.context("the node has no receipt for what GMX did")
}

/// What happened to an order between two blocks. Missing if nothing did. A public node refuses to
/// search some millions of blocks at once, which are a week.
pub async fn outcome(node: &Node, order: Word, blocks: (u64, u64)) -> Result<Option<Outcome>> {
    // One value for each topic: with a choice of them, public nodes search fewer blocks.
    let notes = node
        .notes(EVENTS, &[None, None, Some(order)], blocks)
        .await?;
    if let Some(note) = notes.iter().find(|note| named(note, "OrderExecuted")) {
        let hash = note["transactionHash"].as_str();
        let hash = hash.context("the node sent a note without its transaction")?;
        return Ok(Some(Outcome::Executed(hash.into())));
    }
    let Some(note) = notes.iter().find(|note| named(note, "OrderCancelled")) else {
        return Ok(None);
    };
    let data = crate::chain::from_hex(note["data"].as_str().unwrap_or_default())?;
    Ok(Some(reason(&data).unwrap_or(Outcome::Refused(
        "It gave a reason that is not known here".into(),
    ))))
}

/// The reason in a note: who sent it, its name, and then lists of named values, one list for each
/// sort of value. The sixth has bytes in it and the seventh has texts.
fn reason(data: &[u8]) -> Result<Outcome> {
    let lists = Answer(data).follow(2)?;
    let value = |sort: usize, name: &str| -> Result<Vec<u8>> {
        for item in lists.follow(sort)?.follow(0)?.items()? {
            if item.follow(0)?.bytes()? == name.as_bytes() {
                return Ok(item.follow(1)?.bytes()?.to_vec());
            }
        }
        Ok(Vec::new())
    };
    let (told, error) = (value(6, "reason")?, value(5, "reasonBytes")?);
    Ok(match &told[..] {
        b"USER_INITIATED_CANCEL" => Outcome::Withdrawn("You removed it"),
        b"AUTO_CANCEL" => Outcome::Withdrawn("The position was closed before it was needed"),
        _ => {
            let known = REASONS.iter().find(|(name, _)| {
                error.starts_with(&keccak(name.as_bytes())[..4]) && !error.is_empty()
            });
            Outcome::Refused(match known {
                Some((_, why)) => (*why).into(),
                None if told.is_empty() => {
                    format!("GMX's error {}", hex(&error[..error.len().min(4)]))
                }
                None => String::from_utf8_lossy(&told).into_owned(),
            })
        }
    })
}

/// The errors of GMX that a close can run into.
const REASONS: [(&str, &str); 5] = [
    (
        "OrderNotFulfillableAtAcceptablePrice(uint256,uint256)",
        "The price moved more than 1% away before GMX could do it",
    ),
    ("EmptyPosition()", "The position was already closed"),
    (
        "InsufficientFundsToPayForCosts(uint256,string)",
        "Too little of the collateral is left to pay the costs",
    ),
    (
        "LiquidatablePosition(string,int256,int256,int256)",
        "What is left of the position would be too small for its size. Close all of it",
    ),
    (
        "DisabledFeature(bytes32)",
        "GMX has switched this off for the moment",
    ),
];

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const ME: Address = Address([7; 20]);
    const TERMS: Terms = Terms {
        work: 5_000_000,
        work_to_open: 6_000_000,
        changer: CHANGER,
    };
    const BASE_FEE: u128 = 20_000_000;
    const FEE: u128 = 5_000_000 * BASE_FEE * SPARE_FEE;

    /// $100 of ether at an entry of 2,000, and a price of 2,000 now.
    pub(crate) fn position(long: bool, collateral: &'static Token) -> Position {
        let market = MARKETS
            .iter()
            .find(|market| market.coin == 1 && [market.long, market.short].contains(&collateral));
        Position {
            key: [9; 32],
            coin: 1,
            long,
            entered_at: 90,
            size: 100.0,
            price: 2_000.0,
            brings: 49.9,
            costs: 0.1,
            tokens: 0.05,
            per_dollar: if long { 0.05 } else { -0.05 },
            liquidation: Some(if long { 1_020.0 } else { 2_980.0 }),
            orders: Vec::new(),
            whole: true,
            owner: ME,
            market: market.unwrap(),
            collateral,
            units: 100 * 10u128.pow(30),
            deposit: if collateral == &USDC {
                50_000_000
            } else {
                25_000_000_000_000_000
            },
        }
    }

    pub(crate) fn order(kind: Kind, price: f64) -> Order {
        Order {
            key: [kind as u8; 32],
            kind,
            price,
            share: 1.0,
            frozen: false,
            pending: None,
            fee: FEE,
            ends_with_position: true,
            expired: false,
            plain: true,
        }
    }

    fn every_position() -> Vec<Position> {
        let sorts: [&'static Token; 2] = [&USDC, &WETH];
        let sides = [true, false].into_iter();
        sides
            .flat_map(|long| sorts.map(|token| position(long, token)))
            .collect()
    }

    fn changes(position: &Position) -> [Change; 6] {
        let (stop, profit) = if position.long {
            (1_900.0, 2_100.0)
        } else {
            (2_100.0, 1_900.0)
        };
        [
            Change::Stop(stop),
            Change::TakeProfit(profit),
            Change::Close(0.5),
            Change::Close(1.0),
            Change::RemoveStop,
            Change::RemoveTakeProfit,
        ]
    }

    /// The calls in a transaction: each one's first four bytes, and its words.
    fn calls(action: &Action) -> Vec<(Vec<u8>, Vec<Word>)> {
        let start = call_data("multicall(bytes[])", &[]);
        assert_eq!(action.data[..4], start);
        let list = Answer(&action.data[4..]).follow(0).unwrap();
        let one = |item: Answer| {
            let call = item.bytes().unwrap();
            let words = call[4..].chunks(32).map(|word| word.try_into().unwrap());
            (call[..4].to_vec(), words.collect())
        };
        list.items().unwrap().into_iter().map(one).collect()
    }

    fn named(signature: &str) -> Vec<u8> {
        call_data(signature, &[])
    }

    #[test]
    fn whatever_is_wanted_every_transaction_only_makes_a_position_smaller_and_pays_the_wallet() {
        let update = "updateOrder(bytes32,uint256,uint256,uint256,uint256,uint256,uint8,bool)";
        let mut seen = [0; 4];
        for mut position in every_position() {
            for orders in [
                vec![],
                vec![
                    order(Kind::Stop, 1_800.0),
                    order(Kind::TakeProfit, 2_200.0),
                    order(Kind::Stop, 1_700.0),
                ],
            ] {
                position.orders = orders;
                for change in changes(&position) {
                    let action = position.action(change, TERMS, BASE_FEE);
                    assert!([ROUTER, CHANGER].contains(&action.to));
                    let mut sent = 0;
                    for (name, words) in calls(&action) {
                        if name == named("sendWnt(address,uint256)") {
                            seen[0] += 1;
                            assert_eq!(words[0], ORDER_VAULT.word());
                            sent += number(&words[1]).unwrap();
                        } else if name == named(update) {
                            seen[1] += 1;
                            assert_eq!(action.to, CHANGER);
                            assert!(position.orders.iter().any(|order| order.key == words[0]));
                        } else if name == named("cancelOrder(bytes32)") {
                            seen[2] += 1;
                            assert!(position.orders.iter().any(|order| order.key == words[0]));
                        } else {
                            assert_eq!(name, named(CREATE), "{change:?}");
                            seen[3] += 1;
                            assert_eq!(action.to, ROUTER);
                            is_harmless(&position, &words);
                        }
                    }
                    assert_eq!(sent, action.value, "all the ether is for the keepers");
                    assert!(action.value <= FEE);
                }
            }
        }
        assert!(seen.iter().all(|count| *count > 0), "{seen:?}");
    }

    /// GMX's own layout of an order, read independently of how it is written here.
    fn is_harmless(position: &Position, words: &[Word]) {
        let numbers = &words[1..];
        let kind = number(&numbers[9]).unwrap();
        assert!((4..=6).contains(&kind), "it opens or adds");
        assert_eq!(numbers[2], uint(0), "it takes collateral out");
        assert_eq!(numbers[11], uint(position.long.into()));
        let who = &words[1 + number(&words[1]).unwrap() as usize / 32..];
        assert_eq!(who[0], ME.word(), "who is paid");
        assert_eq!(who[1], ME.word(), "who gets the rest of the fee");
        assert_eq!(who[2], uint(0), "whom to call");
        assert_eq!(who[3], uint(0), "who gets a fee for his page");
        assert_eq!(who[4], position.market.address.word());
        assert_eq!(who[5], position.collateral.address.word());
        assert_eq!(who[7], uint(0), "swaps in other markets");
        assert_eq!(numbers[14], uint(0), "somebody's referral");
        assert_eq!(words.last(), Some(&uint(0)), "other data");
    }

    #[test]
    fn an_opening_has_all_its_dollars_behind_it_and_pays_nobody_else() {
        for (coin, long) in [(0, true), (0, false), (1, true), (1, false)] {
            let price = [50_000.0, 2_000.0][coin];
            let opening = Opening {
                owner: ME,
                coin,
                long,
                dollars: 27.31,
                size: 27.31,
                price,
            };
            let action = opening.action(TERMS, BASE_FEE);
            assert_eq!(action.to, ROUTER);
            let calls = calls(&action);
            let [(ether, fee), (dollars, sent), (create, words)] = &calls[..] else {
                panic!("{} calls", calls.len());
            };
            assert_eq!(*ether, named("sendWnt(address,uint256)"));
            assert_eq!(fee[..], [ORDER_VAULT.word(), uint(action.value)]);
            assert_eq!(action.value, 6_000_000 * BASE_FEE * SPARE_FEE);
            assert_eq!(*dollars, named("sendTokens(address,address,uint256)"));
            let pays = [USDC.address.word(), ORDER_VAULT.word(), uint(27_310_000)];
            assert_eq!(sent[..], pays);

            assert_eq!(*create, named(CREATE));
            let numbers = &words[1..];
            assert_eq!(numbers[1], uint(27_310_000 * 10u128.pow(24)), "its size");
            assert_eq!(numbers[9], uint(2), "a market order that adds");
            assert_eq!(numbers[11], uint(long.into()));
            let decimals = [8, 18][coin];
            let worst = number(&numbers[4]).unwrap() as f64 / 10f64.powi(30 - decimals);
            let up = if long { 1.0 } else { -1.0 };
            assert!((worst / price - 1.0 - up * 0.005).abs() < 1e-6, "{worst}");
            let who = &words[1 + number(&words[1]).unwrap() as usize / 32..];
            assert_eq!(who[..2], [ME.word(); 2], "who gets what comes back");
            assert_eq!(who[2..4], [uint(0); 2], "somebody else is named");
            assert_eq!(who[4], MARKETS[coin].address.word());
            assert_eq!(who[5], USDC.address.word());
            assert_eq!((who[7], numbers[14]), (uint(0), uint(0)));

            // GMX's name for it, worked out by hand.
            let mut name = [[0; 32]; 4];
            name[0][12..].copy_from_slice(&ME.0);
            name[1][12..].copy_from_slice(&MARKETS[coin].address.0);
            name[2][12..].copy_from_slice(&USDC.address.0);
            name[3][31] = long.into();
            assert_eq!(opening.key(), keccak(&name.concat()));

            let allow = opening.allow();
            assert_eq!((allow.to, allow.value), (USDC.address, 0));
            assert_eq!(allow.data[4..36], TAKER.word());
            let most = number(&allow.data[36..68]).unwrap();
            assert!((27_310_000..29_000_000).contains(&most), "{most}");
        }
    }

    #[test]
    fn a_part_of_a_bet_is_closed_with_its_dollars_and_that_of_a_person_without() {
        let position = position(false, &USDC);
        let takes = |action: Action| {
            let calls = calls(&action);
            let words = &calls.last().unwrap().1;
            assert_eq!(words[10], uint(4), "a market order that closes");
            words[3]
        };
        // $100 with $50 behind it has none to spare.
        let bet = |share: f64| {
            takes(position.close_with_its_dollars(share, 100.0 * (1.0 - share), TERMS, BASE_FEE))
        };
        assert_eq!((bet(0.4), bet(1.0)), (uint(0), uint(0)));
        // With $100 behind it, what is left never has less behind it than it is large.
        for gain in [20.0, 0.0, -10.0, -30.0] {
            let mut bet = position.clone();
            (bet.deposit, bet.tokens, bet.long) = (100_000_000, 0.05 * (1.0 - gain / 100.0), false);
            for share in [0.1, 0.5, 0.75, 0.9] {
                let takes = number(&takes(bet.close_with_its_dollars(
                    share,
                    100.0 * (1.0 - share),
                    TERMS,
                    BASE_FEE,
                )));
                let takes = takes.unwrap() as f64 / 1e6;
                let worst = 2_000.0 * (1.0 + WORST_PRICE);
                let loss = (bet.tokens * worst - 100.0) * share;
                let left = 100.0 - takes - loss.max(0.0) - bet.costs;
                assert!(
                    left > 100.0 * (1.0 - share) - 1e-6,
                    "{gain} {share} {takes}"
                );
                assert!(takes <= 100.0 * share);
                assert!(gain < 0.0 || takes > 95.0 * share, "{gain} {share} {takes}");
            }
        }
        let person = position.action(Change::Close(0.4), TERMS, BASE_FEE);
        assert_eq!(takes(person), uint(0));
    }

    #[test]
    fn a_stop_is_for_all_of_it_and_has_no_limit_for_the_price() {
        for (long, trigger, worst) in [(true, 1_900.0, uint(0)), (false, 2_100.0, ALL)] {
            let position = position(long, &USDC);
            let action = position.action(Change::Stop(trigger), TERMS, BASE_FEE);
            assert_eq!((action.to, action.value), (ROUTER, FEE));
            let words = &calls(&action)[1].1;
            assert_eq!(words[2], ALL);
            assert_eq!(words[4], uint(trigger as u128 * 10u128.pow(12)));
            assert_eq!(words[5], worst);
            assert_eq!(words[6], uint(FEE));
            assert_eq!(words[14], uint(1), "it ends with the position");
        }
    }

    #[test]
    fn a_position_is_bare_without_a_stop_that_works() {
        let mut position = position(true, &USDC);
        assert!(position.is_bare(1_600.0) && position.needs_a_stop(1_600.0));
        let stop = order(Kind::Stop, 1_600.0);
        let with = |change: fn(&mut Order)| {
            let mut stop = order(Kind::Stop, 1_600.0);
            change(&mut stop);
            stop
        };
        for (stop, is_bare, needs_one) in [
            (stop, false, false),
            (with(|stop| stop.price = 1_500.0), true, true),
            (with(|stop| stop.frozen = true), true, true),
            (with(|stop| stop.share = 0.9), true, true),
            // While GMX changes it, no other one is sent. But it protects only as long as it stays.
            (
                with(|stop| stop.pending = Some(Pending::Remove)),
                true,
                false,
            ),
            (
                with(|stop| stop.pending = Some(Pending::Other)),
                true,
                false,
            ),
            (
                with(|stop| stop.pending = Some(Pending::Move(1_200.0))),
                false,
                false,
            ),
            (
                with(|stop| (stop.price, stop.pending) = (1_500.0, Some(Pending::Move(1_600.0)))),
                false,
                false,
            ),
        ] {
            position.orders = vec![stop];
            assert_eq!(position.is_bare(1_600.0), is_bare, "{:?}", position.orders);
            assert_eq!(position.needs_a_stop(1_600.0), needs_one);
        }
    }

    #[test]
    fn a_close_takes_its_part_at_most_one_percent_below_the_price() {
        let position = position(true, &USDC);
        let words = |share| {
            calls(&position.action(Change::Close(share), TERMS, BASE_FEE))[1]
                .1
                .clone()
        };
        let quarter = number(&words(0.25)[2]).unwrap() as f64 / DOLLAR;
        assert!((quarter - 25.0).abs() < 1e-9);
        assert_eq!(words(1.0)[2], ALL);
        assert_eq!(words(1.0)[4], uint(0), "it waits for no price");
        assert_eq!(words(1.0)[5], uint(1_980 * 10u128.pow(12)));
        let short = self::position(false, &USDC);
        let action = short.action(Change::Close(1.0), TERMS, BASE_FEE);
        assert_eq!(calls(&action)[1].1[5], uint(2_020 * 10u128.pow(12)));
    }

    #[test]
    fn a_stop_that_is_there_is_moved_in_one_transaction_and_only_its_fee_is_filled_up() {
        let mut position = position(true, &USDC);
        let old = Order {
            fee: FEE / 3,
            ends_with_position: false,
            ..order(Kind::Stop, 1_800.0)
        };
        let second = Order {
            key: [1; 32],
            ..order(Kind::Stop, 1_700.0)
        };
        position.orders = vec![
            old.clone(),
            second.clone(),
            order(Kind::TakeProfit, 2_500.0),
        ];
        let action = position.action(Change::Stop(1_900.0), TERMS, BASE_FEE);
        assert_eq!((action.to, action.value), (CHANGER, FEE - FEE / 3));
        let calls = calls(&action);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[1].1[0], old.key);
        assert_eq!(calls[1].1[3], uint(1_900 * 10u128.pow(12)));
        // GMX refuses a move that changes this.
        assert_eq!(calls[1].1[7], uint(0));
        assert_eq!(calls[2].1, [second.key]);
        // Without a delay GMX takes no changes at the other place.
        let at_once = Terms {
            changer: ROUTER,
            ..TERMS
        };
        let action = position.action(Change::RemoveStop, at_once, BASE_FEE);
        assert_eq!((action.to, action.value), (ROUTER, 0));
    }

    #[test]
    fn closing_again_takes_back_a_close_that_nobody_did() {
        let mut position = position(true, &USDC);
        position.orders = vec![order(Kind::Close, 0.0)];
        let why = position.check(Change::Close(1.0)).unwrap_err();
        assert!(why.contains("already closing"));
        position.orders[0].expired = true;
        assert_eq!(position.check(Change::Close(1.0)), Ok(()));
        let calls = calls(&position.action(Change::Close(1.0), TERMS, BASE_FEE));
        assert_eq!(calls[2].0, named("cancelOrder(bytes32)"));
    }

    #[test]
    fn an_order_is_taken_back_where_gmx_takes_such_a_one_back() {
        for (change, router) in [
            (Change::open(20.0), ROUTER),
            (Change::Close(1.0), ROUTER),
            (Change::Stop(1_900.0), CHANGER),
            (Change::TakeProfit(1_900.0), CHANGER),
        ] {
            assert_eq!(take_back([5; 32], change, TERMS).to, router, "{change:?}");
        }
    }

    #[test]
    fn a_price_on_the_wrong_side_or_behind_the_liquidation_is_refused() {
        for long in [true, false] {
            let position = position(long, &USDC);
            for change in changes(&position) {
                assert_eq!(position.check(change), Ok(()), "{change:?}");
            }
            // The mirror of a price, as seen from the price now.
            let at = |price: f64| if long { price } else { 4_000.0 - price };
            for (change, why) in [
                (Change::Stop(at(2_000.0)), "A stop has to be"),
                (Change::Stop(at(2_001.0)), "A stop has to be"),
                (Change::Stop(at(1_020.0)), "comes too late"),
                (Change::Stop(at(900.0)), "comes too late"),
                (Change::TakeProfit(at(2_000.0)), "A take-profit has to be"),
                (Change::TakeProfit(at(1_999.0)), "A take-profit has to be"),
                (Change::Stop(-1.0), "not a price"),
                (Change::Stop(0.0), "not a price"),
                (Change::Stop(f64::NAN), "not a price"),
                (Change::TakeProfit(f64::INFINITY), "not a price"),
                (Change::TakeProfit(1e9), "not a price"),
                (Change::Close(0.0), "more than nothing"),
                (Change::Close(-0.5), "more than nothing"),
                (Change::Close(1.001), "more than nothing"),
                (Change::Close(f64::NAN), "more than nothing"),
            ] {
                let answer = position.check(change).unwrap_err();
                assert!(answer.contains(why), "{change:?}: {answer}");
            }
        }
    }

    #[test]
    fn an_order_that_gmx_is_changing_or_that_pays_somebody_else_is_not_moved() {
        let mut position = position(true, &USDC);
        position.orders = vec![Order {
            pending: Some(Pending::Move(1_850.0)),
            ..order(Kind::Stop, 1_800.0)
        }];
        assert!(position.has(Change::Stop(1_850.0)));
        assert!(!position.has(Change::Stop(1_800.0)));
        for change in [Change::Stop(1_800.0), Change::RemoveStop] {
            assert!(position.check(change).unwrap_err().contains("still doing"));
        }
        assert_eq!(position.check(Change::TakeProfit(2_100.0)), Ok(()));
        assert_eq!(position.check(Change::Close(1.0)), Ok(()));

        position.orders = vec![Order {
            plain: false,
            ..order(Kind::Stop, 1_800.0)
        }];
        assert!(!position.has(Change::Stop(1_800.0)));
        let why = position.check(Change::Stop(1_800.0)).unwrap_err();
        assert!(why.contains("pays somebody else"));
        assert_eq!(position.check(Change::RemoveStop), Ok(()));
    }

    #[test]
    fn knows_what_is_already_as_wanted() {
        let mut position = position(true, &USDC);
        assert!(position.has(Change::RemoveStop));
        assert!(!position.has(Change::Stop(1_800.0)));
        let stop = order(Kind::Stop, 1_800.0);
        position.orders = vec![stop.clone()];
        assert!(position.has(Change::Stop(1_800.0)));
        assert!(!position.has(Change::Stop(1_801.0)));
        assert!(!position.has(Change::RemoveStop));
        assert!(!position.has(Change::Close(1.0)), "it can be closed again");
        for other in [
            Order {
                share: 0.5,
                ..stop.clone()
            },
            Order {
                frozen: true,
                ..stop.clone()
            },
            Order {
                pending: Some(Pending::Remove),
                ..stop.clone()
            },
        ] {
            position.orders = vec![other];
            assert!(!position.has(Change::Stop(1_800.0)));
        }
        assert!(position.has(Change::RemoveStop), "it leaves already");
        position.orders = vec![stop.clone(), stop];
        assert!(!position.has(Change::Stop(1_800.0)), "there should be one");
    }

    #[test]
    fn suggests_a_stop_a_normal_day_from_the_entry_and_before_the_liquidation() {
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} is not {b}");
        let mut position = position(true, &USDC);
        near(position.sensible_stop(0.03), 1_940.0);
        position.price = 1_930.0;
        near(position.sensible_stop(0.03), 1_930.0 * 0.97);
        // GMX would close it before a stop that far away.
        near(position.sensible_stop(0.6), (1_930.0 + 1_020.0) / 2.0);
        let short = self::position(false, &USDC);
        near(short.sensible_stop(0.03), 2_060.0);
        near(short.gain(), -0.1);
        for position in every_position() {
            for day in [0.001, 0.03, 0.4, 0.9] {
                let stop = Change::Stop(position.sensible_stop(day));
                assert_eq!(position.check(stop), Ok(()), "{day}");
            }
        }
    }

    #[test]
    fn every_change_can_be_written_down_and_nothing_else_is_known() {
        for change in changes(&position(true, &USDC)) {
            let (name, amount) = change.name();
            assert_eq!(Change::named(name, amount), Some(change));
            assert!(change.is_for_people());
        }
        let open = Change::named("open", Some(20.0)).unwrap();
        assert_eq!(open, Change::open(20.0));
        assert!(!open.is_for_people());
        for (name, amount) in [
            ("stop", None),
            ("close", None),
            ("remove_stop", Some(1.0)),
            ("open", None),
            ("increase", Some(1.0)),
            ("deposit", Some(1.0)),
            ("", None),
        ] {
            assert_eq!(Change::named(name, amount), None, "{name}");
        }
    }

    #[test]
    fn reads_numbers_with_a_sign() {
        assert_eq!(signed(&uint(5)).unwrap(), 5.0);
        assert_eq!(signed(&[0xff; 32]).unwrap(), -1.0);
        let mut word = [0xff; 32];
        word[31] = 0xfb;
        assert_eq!(signed(&word).unwrap(), -5.0);
    }

    /// A note of GMX as the chain has it: a sender, a name, and lists of named values.
    pub(crate) fn note(sort: usize, name: &str, value: &[u8]) -> Vec<u8> {
        let long = |bytes: &[u8]| {
            let mut packed = [uint(bytes.len() as u128).to_vec(), bytes.to_vec()].concat();
            packed.resize(packed.len().next_multiple_of(32), 0);
            packed
        };
        let words = |numbers: &[usize]| -> Vec<u8> {
            numbers.iter().flat_map(|n| uint(*n as u128)).collect()
        };
        // Each list has a part for single values and one for lists of values, here empty.
        let empty = words(&[64, 96, 0, 0]);
        let pair = [
            words(&[64, 64 + long(name.as_bytes()).len()]),
            long(name.as_bytes()),
            long(value),
        ];
        let pair = pair.concat();
        let full = [words(&[64, 128 + pair.len(), 1, 32]), pair, words(&[0])].concat();
        let (mut places, mut lists) = (Vec::new(), Vec::new());
        for at in 0..7 {
            places.push(7 * 32 + lists.len());
            lists.extend(if at == sort {
                full.clone()
            } else {
                empty.clone()
            });
        }
        let start = words(&[1, 96, 96 + long(b"OrderCancelled").len()]);
        [start, long(b"OrderCancelled"), words(&places), lists].concat()
    }

    #[test]
    fn says_why_gmx_did_not_do_it() {
        let told = |name: &[u8]| reason(&note(6, "reason", name)).unwrap();
        assert_eq!(
            told(b"USER_INITIATED_CANCEL"),
            Outcome::Withdrawn("You removed it")
        );
        assert!(matches!(told(b"AUTO_CANCEL"), Outcome::Withdrawn(_)));
        assert_eq!(told(b"SOMETHING"), Outcome::Refused("SOMETHING".into()));
        let error = |bytes: &[u8]| match reason(&note(5, "reasonBytes", bytes)).unwrap() {
            Outcome::Refused(why) => why,
            other => panic!("{other:?}"),
        };
        for (signature, why) in REASONS {
            assert_eq!(error(&call_data(signature, &[uint(1)])), why);
        }
        assert!(error(&[1, 2, 3, 4, 5]).contains("0x01020304"));
        assert!(reason(&[0; 10]).is_err());
    }
}
