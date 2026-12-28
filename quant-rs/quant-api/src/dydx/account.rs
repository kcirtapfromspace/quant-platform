//! A position of play money by dYdX's rules, and the file that keeps the account.

use std::path::Path;

use anyhow::{Context, Result};
use quant_strategy::hourly::{Breakout, Stop};
use rusqlite::{params, Connection, Row};
use serde::Serialize;

use super::indexer::{Funding, OrderBook};
use crate::{
    balances::Past,
    crypto::{guards, Aim, Side},
};
use std::collections::HashMap;

/// The most that dYdX takes from a position that it has to close, as a part of its size.
const PENALTY: f64 = 0.015;
const SHOWN_TRADES: usize = 100;

pub(super) fn is_long(side: Side) -> bool {
    side == Side::Long
}

fn sign(side: Side) -> f64 {
    if is_long(side) {
        1.0
    } else {
        -1.0
    }
}

/// How many coins to trade, so that the stop loses what may be lost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Size {
    pub coins: f64,
    /// The average price in the order book.
    pub entry: f64,
}

/// Why there is no size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NoSize {
    TooThin,
    TooSmall,
}

/// `risk` is in dollars and covers both fees. `step` is the smallest part of a coin.
pub(super) fn size(
    book: &OrderBook,
    side: Side,
    stop: f64,
    risk: f64,
    fee: f64,
    step: f64,
) -> Result<Size, NoSize> {
    let long = is_long(side);
    let best = if long { &book.asks } else { &book.bids }[0].price;
    let (mut entry, mut coins) = (best, 0.0);
    // A larger order gets a worse price, and a worse price allows a smaller order. This settles
    // within a few rounds.
    for _ in 0..8 {
        let lost = (entry - stop) * sign(side) + fee * (entry + stop);
        coins = (risk / lost / step + 1e-9).floor() * step;
        if coins <= 0.0 {
            return Err(NoSize::TooSmall);
        }
        entry = book.fill(long, coins).ok_or(NoSize::TooThin)?;
    }
    Ok(Size { coins, entry })
}

/// Who closed a position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ClosedBy {
    Person,
    Stop,
    Target,
    /// It had too little left for dYdX's rules.
    Dydx,
}

impl ClosedBy {
    /// For the table of the trades. It has no word for a target, so that is written down next to it.
    fn name(self) -> &'static str {
        match self {
            Self::Person | Self::Target => "person",
            Self::Stop => "stop",
            Self::Dydx => "dydx",
        }
    }

    fn read(name: &str) -> Self {
        match name {
            "person" => Self::Person,
            "stop" => Self::Stop,
            "target" => Self::Target,
            _ => Self::Dydx,
        }
    }
}

/// Each position has its own money, as with isolated margin on dYdX. So it can lose what was put
/// in, and nothing else.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Position {
    pub id: String,
    pub symbol: String,
    pub side: Side,
    pub coins: f64,
    pub payment: f64,
    /// For opening. It is taken from the payment.
    pub fee: f64,
    pub stop: Stop,
    /// Whether the stop follows the price.
    pub trailing: bool,
    /// Dollars that are lost at the first stop, with both fees.
    pub risk: f64,
    /// What it has paid to the other side so far. Negative: it was paid.
    pub funding: f64,
    /// The last payment that is counted.
    pub funded_until: i64,
    pub opened_at: i64,
}

/// What a person asked for, with the size that it gets.
pub(super) struct Order<'a> {
    pub id: String,
    pub symbol: &'a str,
    pub side: Side,
    pub size: Size,
    pub stop: f64,
    pub trailing: bool,
    pub leverage: f64,
    /// As a part of the size.
    pub fee: f64,
}

impl Position {
    pub fn open(order: Order, now: i64) -> Self {
        let Size { coins, entry } = order.size;
        let distance = ((entry - order.stop) / entry).abs();
        let breakout = Breakout {
            long: is_long(order.side),
            day: distance,
        };
        let fees = order.fee * coins * (entry + order.stop);
        Self {
            id: order.id,
            symbol: order.symbol.into(),
            side: order.side,
            coins,
            payment: coins * entry / order.leverage,
            fee: order.fee * coins * entry,
            stop: Stop {
                price: order.stop,
                ..Stop::new(breakout, entry)
            },
            trailing: order.trailing,
            risk: coins * entry * distance + fees,
            funding: 0.0,
            funded_until: now,
            opened_at: now,
        }
    }

    /// A part of the position, with the same part of everything that belongs to it.
    pub fn part(&self, part: f64) -> Self {
        Self {
            coins: self.coins * part,
            payment: self.payment * part,
            fee: self.fee * part,
            risk: self.risk * part,
            funding: self.funding * part,
            ..self.clone()
        }
    }

    pub fn entry(&self) -> f64 {
        self.stop.entry
    }

    pub fn size(&self) -> f64 {
        self.coins * self.entry()
    }

    pub fn count_funding(&mut self, payments: &[Funding]) {
        for payment in payments
            .iter()
            .filter(|payment| payment.at > self.funded_until)
        {
            self.funding += sign(self.side) * self.coins * payment.price * payment.rate;
        }
        let last = payments.iter().map(|payment| payment.at).max();
        self.funded_until = self.funded_until.max(last.unwrap_or(i64::MIN));
    }

    /// What is left of the payment, apart from what the price does.
    fn margin(&self) -> f64 {
        self.payment - self.fee - self.funding
    }

    pub fn worth(&self, price: f64) -> f64 {
        self.margin() + sign(self.side) * self.coins * (price - self.entry())
    }

    /// Whether dYdX closes it at this price, given the part of its size that has to be left.
    pub fn must_close(&self, oracle: f64, maintenance: f64) -> bool {
        self.worth(oracle) < maintenance * self.coins * oracle
    }

    /// Where [`Self::must_close`] begins. None when no price would do it.
    pub fn liquidation_price(&self, maintenance: f64) -> Option<f64> {
        let sign = sign(self.side);
        let price = (sign * self.size() - self.margin()) / (self.coins * (sign - maintenance));
        (price > 0.0).then_some(price)
    }

    /// Whether dYdX would close it before its stop does.
    pub fn stop_is_too_far(&self, maintenance: f64) -> bool {
        self.liquidation_price(maintenance)
            .is_some_and(|price| (self.stop.price - price) * sign(self.side) <= 0.0)
    }

    /// What closing at this price brings, and the fee. It is never less than nothing: what is
    /// missing comes from dYdX's insurance.
    pub fn payout(&self, price: f64, fee: f64) -> (f64, f64) {
        let fee = fee * self.coins * price;
        ((self.worth(price) - fee).max(0.0), fee)
    }

    /// The trade, and the dollars that come back.
    pub fn close(&self, price: f64, fee: f64, by: ClosedBy, now: i64) -> (Trade, f64) {
        let (mut payout, mut fee) = self.payout(price, fee);
        if by == ClosedBy::Dydx {
            let penalty = (PENALTY * self.coins * price).min(payout);
            payout -= penalty;
            fee += penalty;
        }
        let trade = Trade {
            id: self.id.clone(),
            symbol: self.symbol.clone(),
            side: self.side,
            size: self.size(),
            payment: self.payment,
            entry_price: self.entry(),
            exit_price: price,
            gain: payout - self.payment,
            fees: self.fee + fee,
            funding: self.funding,
            risk: self.risk,
            closed_by: by,
            opened_at: self.opened_at,
            closed_at: now,
        };
        (trade, payout)
    }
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
    pub funding: f64,
    /// What it would have lost at its first stop.
    pub risk: f64,
    pub closed_by: ClosedBy,
    pub opened_at: i64,
    pub closed_at: i64,
}

// ── The file ──────────────────────────────────────────────────────────────────

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS account (
    only_one INTEGER PRIMARY KEY CHECK (only_one = 1),
    start REAL NOT NULL, cash REAL NOT NULL, highest REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    id TEXT PRIMARY KEY, symbol TEXT NOT NULL UNIQUE, long INTEGER NOT NULL, coins REAL NOT NULL,
    payment REAL NOT NULL, fee REAL NOT NULL, entry REAL NOT NULL, distance REAL NOT NULL,
    stop REAL NOT NULL, best REAL NOT NULL, trailing INTEGER NOT NULL, risk REAL NOT NULL,
    funding REAL NOT NULL, funded_until INTEGER NOT NULL, opened_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS trades (
    id TEXT PRIMARY KEY, symbol TEXT NOT NULL, long INTEGER NOT NULL, size REAL NOT NULL,
    payment REAL NOT NULL, entry_price REAL NOT NULL, exit_price REAL NOT NULL,
    gain REAL NOT NULL, fees REAL NOT NULL, funding REAL NOT NULL, risk REAL NOT NULL,
    closed_by TEXT NOT NULL CHECK (closed_by IN ('person', 'stop', 'dydx')),
    opened_at INTEGER NOT NULL, closed_at INTEGER NOT NULL
);";

pub(super) struct Account {
    file: Connection,
    pub start: f64,
    pub cash: f64,
    pub highest: f64,
    pub positions: Vec<Position>,
}

fn side(long: bool) -> Side {
    if long {
        Side::Long
    } else {
        Side::Short
    }
}

fn read_position(row: &Row) -> rusqlite::Result<Position> {
    let breakout = Breakout {
        long: row.get("long")?,
        day: row.get("distance")?,
    };
    Ok(Position {
        id: row.get("id")?,
        symbol: row.get("symbol")?,
        side: side(breakout.long),
        coins: row.get("coins")?,
        payment: row.get("payment")?,
        fee: row.get("fee")?,
        stop: Stop {
            breakout,
            entry: row.get("entry")?,
            price: row.get("stop")?,
            best: row.get("best")?,
        },
        trailing: row.get("trailing")?,
        risk: row.get("risk")?,
        funding: row.get("funding")?,
        funded_until: row.get("funded_until")?,
        opened_at: row.get("opened_at")?,
    })
}

impl Account {
    pub fn open(path: &Path, start: f64) -> Result<Self> {
        let file = Connection::open(path)
            .with_context(|| format!("cannot open the dYdX account {}", path.display()))?;
        file.execute_batch(TABLES)?;
        file.execute_batch(guards::TABLES)?;
        let new = "INSERT OR IGNORE INTO account VALUES (1, ?1, ?1, ?1)";
        file.execute(new, [start])?;
        let (start, cash, highest) =
            file.query_row("SELECT start, cash, highest FROM account", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?;
        let positions = file
            .prepare("SELECT * FROM positions ORDER BY opened_at")?
            .query_map([], read_position)?
            .collect::<Result<_, _>>()?;
        Ok(Self {
            file,
            start,
            cash,
            highest,
            positions,
        })
    }

    /// Newest first.
    pub fn trades(&self) -> Result<Vec<Trade>> {
        let mut query = self.file.prepare(
            "SELECT trades.*, reason FROM trades LEFT JOIN exits ON trade = id
             ORDER BY closed_at DESC LIMIT ?1",
        )?;
        let trades = query.query_map([SHOWN_TRADES as i64], |row| {
            let reason: Option<String> = row.get("reason")?;
            let reason = reason.map_or_else(|| row.get("closed_by"), Ok)?;
            Ok(Trade {
                id: row.get("id")?,
                symbol: row.get("symbol")?,
                side: side(row.get("long")?),
                size: row.get("size")?,
                payment: row.get("payment")?,
                entry_price: row.get("entry_price")?,
                exit_price: row.get("exit_price")?,
                gain: row.get("gain")?,
                fees: row.get("fees")?,
                funding: row.get("funding")?,
                risk: row.get("risk")?,
                closed_by: ClosedBy::read(&reason),
                opened_at: row.get("opened_at")?,
                closed_at: row.get("closed_at")?,
            })
        })?;
        Ok(trades.collect::<Result<_, _>>()?)
    }

    pub fn past(&self) -> Result<Past> {
        Past::read(&self.file, self.start, self.cash, false)
    }

    /// Whether a position with this name is or was open.
    pub fn knows(&self, id: &str) -> Result<bool> {
        Ok(self.file.query_row(
            "SELECT EXISTS (SELECT 1 FROM positions WHERE id = ?1)
                 OR EXISTS (SELECT 1 FROM trades WHERE id = ?1)",
            [id],
            |row| row.get(0),
        )?)
    }

    /// By position.
    pub fn aims(&self) -> Result<HashMap<String, Aim>> {
        Ok(guards::aims(&self.file)?)
    }

    pub fn set_aim(&self, position: &str, aim: Option<Aim>) -> Result<()> {
        Ok(guards::write_aim(&self.file, position, aim)?)
    }

    pub fn note_reached(&self, position: &str, at: i64) -> Result<()> {
        Ok(guards::note_reached(&self.file, position, at)?)
    }

    // In each of these the file changes first. If that fails, the account in memory is as before.

    pub fn add(&mut self, position: Position, aim: Option<Aim>) -> Result<()> {
        let cash = self.cash - position.payment;
        let Stop {
            breakout,
            entry,
            price,
            best,
        } = position.stop;
        let file = self.file.transaction()?;
        file.execute(
            "INSERT INTO positions VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
            params![
                position.id,
                position.symbol,
                breakout.long,
                position.coins,
                position.payment,
                position.fee,
                entry,
                breakout.day,
                price,
                best,
                position.trailing,
                position.risk,
                position.funding,
                position.funded_until,
                position.opened_at
            ],
        )?;
        guards::write_aim(&file, &position.id, aim)?;
        file.execute("UPDATE account SET cash = ?1", [cash])?;
        file.commit()?;
        self.cash = cash;
        self.positions.push(position);
        Ok(())
    }

    pub fn settle(&mut self, trade: &Trade, payout: f64) -> Result<()> {
        self.close(&trade.id, None, trade, payout)
    }

    /// Books the part that was closed at the target, and keeps the rest.
    pub fn settle_part(&mut self, rest: Position, trade: &Trade, payout: f64) -> Result<()> {
        let id = rest.id.clone();
        self.close(&id, Some(rest), trade, payout)
    }

    fn close(
        &mut self,
        id: &str,
        rest: Option<Position>,
        trade: &Trade,
        payout: f64,
    ) -> Result<()> {
        let cash = self.cash + payout;
        let file = self.file.transaction()?;
        match &rest {
            Some(rest) => {
                file.execute(
                    "UPDATE positions SET coins = ?2, payment = ?3, fee = ?4, risk = ?5,
                         funding = ?6
                     WHERE id = ?1",
                    params![
                        id,
                        rest.coins,
                        rest.payment,
                        rest.fee,
                        rest.risk,
                        rest.funding
                    ],
                )?;
                guards::note_reached(&file, id, trade.closed_at)?;
            }
            None => {
                file.execute("DELETE FROM positions WHERE id = ?1", [id])?;
                guards::write_aim(&file, id, None)?;
            }
        }
        if trade.closed_by == ClosedBy::Target {
            guards::write_exit(&file, &trade.id, "target")?;
        }
        file.execute(
            "INSERT INTO trades VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            params![
                trade.id,
                trade.symbol,
                is_long(trade.side),
                trade.size,
                trade.payment,
                trade.entry_price,
                trade.exit_price,
                trade.gain,
                trade.fees,
                trade.funding,
                trade.risk,
                trade.closed_by.name(),
                trade.opened_at,
                trade.closed_at
            ],
        )?;
        file.execute("UPDATE account SET cash = ?1", [cash])?;
        file.commit()?;
        self.cash = cash;
        self.positions.retain(|position| position.id != id);
        self.positions.extend(rest);
        Ok(())
    }

    /// Writes down what changes while a position is open: its stop and its funding.
    pub fn keep(&mut self, position: Position) -> Result<()> {
        self.file.execute(
            "UPDATE positions SET stop = ?2, best = ?3, funding = ?4, funded_until = ?5
             WHERE id = ?1",
            params![
                position.id,
                position.stop.price,
                position.stop.best,
                position.funding,
                position.funded_until
            ],
        )?;
        if let Some(kept) = self.positions.iter_mut().find(|p| p.id == position.id) {
            *kept = position;
        }
        Ok(())
    }

    pub fn note_value(&mut self, value: f64) -> Result<()> {
        if value > self.highest {
            self.file
                .execute("UPDATE account SET highest = ?1", [value])?;
            self.highest = value;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{super::indexer::Level, *};

    const FEE: f64 = 0.0005;
    const MAINTENANCE: f64 = 0.012;

    fn near(left: f64, right: f64) {
        assert!((left - right).abs() < 1e-6, "{left} is not {right}");
    }

    /// 10 coins at $101 and 90 at $102, and the same below $100.
    fn book() -> OrderBook {
        let level = |price, size| Level { price, size };
        OrderBook {
            bids: vec![level(99.0, 10.0), level(98.0, 90.0)],
            asks: vec![level(101.0, 10.0), level(102.0, 90.0)],
        }
    }

    /// 10 coins at $100 with $200 behind them, and the stop $5 away.
    fn opened(side: Side, trailing: bool) -> Position {
        let order = Order {
            id: "one".into(),
            symbol: "ETH",
            side,
            size: Size {
                coins: 10.0,
                entry: 100.0,
            },
            stop: 100.0 - 5.0 * sign(side),
            trailing,
            leverage: 5.0,
            fee: FEE,
        };
        Position::open(order, 0)
    }

    #[test]
    fn the_stop_loses_what_may_be_lost_with_both_fees() {
        for (side, stop) in [(Side::Long, 95.0), (Side::Short, 105.0)] {
            let found = size(&book(), side, stop, 200.0, FEE, 0.001).unwrap();
            // It needs more than the first ten coins, so the price is between the two.
            assert!(found.coins > 10.0);
            near(
                found.entry,
                book().fill(is_long(side), found.coins).unwrap(),
            );
            let order = Order {
                id: String::new(),
                symbol: "ETH",
                side,
                size: found,
                stop,
                trailing: false,
                leverage: 1.0,
                fee: FEE,
            };
            let position = Position::open(order, 0);
            let (trade, _) = position.close(stop, FEE, ClosedBy::Stop, 9);
            near(-trade.gain, position.risk);
            // A step is worth less than a cent here.
            assert!(
                (199.98..=200.0).contains(&position.risk),
                "{}",
                position.risk
            );
        }
    }

    #[test]
    fn a_book_that_is_too_thin_gives_no_size() {
        let ask = |risk, step| size(&book(), Side::Long, 95.0, risk, FEE, step);
        assert_eq!(ask(5_000.0, 0.001), Err(NoSize::TooThin));
        assert_eq!(ask(0.5, 1.0), Err(NoSize::TooSmall));
        // Rounded down to whole coins.
        assert_eq!(ask(20.0, 1.0).unwrap().coins, 3.0);
    }

    #[test]
    fn a_rise_pays_a_long_and_costs_a_short() {
        for (side, gain) in [(Side::Long, 40.0), (Side::Short, -40.0)] {
            let position = opened(side, false);
            near(position.payment, 200.0);
            near(
                position.risk,
                50.0 + FEE * 10.0 * (100.0 + position.stop.price),
            );
            let (trade, payout) = position.close(104.0, FEE, ClosedBy::Person, 9);
            near(trade.fees, 0.5 + 0.52);
            near(trade.gain, gain - 1.02);
            near(payout, 200.0 + trade.gain);
        }
    }

    #[test]
    fn dydx_closes_at_the_price_that_it_names() {
        for (side, worse) in [(Side::Long, -0.001), (Side::Short, 0.001)] {
            let mut position = opened(side, false);
            position.funding = 3.0;
            let limit = position.liquidation_price(MAINTENANCE).unwrap();
            assert!(!position.must_close(limit - worse, MAINTENANCE));
            assert!(position.must_close(limit + worse, MAINTENANCE));
            assert!(!position.stop_is_too_far(MAINTENANCE));
            position.stop.price = limit + worse;
            assert!(position.stop_is_too_far(MAINTENANCE));
        }
        // The example in dYdX's documentation: $1,000 and 3 coins short at $3,000, with 5%.
        let mut position = opened(Side::Short, false);
        (position.coins, position.stop.entry) = (3.0, 3_000.0);
        (position.payment, position.fee) = (1_000.0, 0.0);
        near(position.liquidation_price(0.05).unwrap(), 10_000.0 / 3.15);
        // With all of the money behind it, a long is never closed.
        let mut position = opened(Side::Long, false);
        (position.payment, position.fee) = (1_000.0, 0.0);
        assert_eq!(position.liquidation_price(MAINTENANCE), None);
        assert!(!position.stop_is_too_far(MAINTENANCE));
    }

    #[test]
    fn a_forced_close_takes_a_penalty_and_never_more_than_is_there() {
        let position = opened(Side::Long, false);
        let limit = position.liquidation_price(MAINTENANCE).unwrap();
        let (trade, payout) = position.close(limit, FEE, ClosedBy::Dydx, 9);
        // 1.2% are left there, and the penalty is up to 1.5%.
        assert_eq!((payout, trade.gain), (0.0, -200.0));
        let (trade, payout) = position.close(98.0, FEE, ClosedBy::Dydx, 9);
        near(payout, 200.0 - 0.5 - 20.0 - 0.49 - 0.015 * 980.0);
        near(trade.fees, 0.5 + 0.49 + 14.7);
        let (_, payout) = position.close(20.0, FEE, ClosedBy::Dydx, 9);
        assert_eq!(payout, 0.0);
    }

    #[test]
    fn each_funding_payment_counts_once() {
        let payments: Vec<Funding> = [(1_000, 0.0001), (2_000, 0.0002), (3_000, -0.0004)]
            .map(|(at, rate)| Funding {
                at,
                rate,
                price: 100.0,
            })
            .into();
        for (side, sign) in [(Side::Long, 1.0), (Side::Short, -1.0)] {
            let mut position = opened(side, false);
            // The first one was before it was open.
            position.funded_until = 1_500;
            position.count_funding(&payments[..2]);
            near(position.funding, sign * 0.2);
            position.count_funding(&payments);
            position.count_funding(&payments);
            position.count_funding(&[]);
            near(position.funding, sign * -0.2);
            assert_eq!(position.funded_until, 3_000);
            near(position.worth(100.0), 199.5 + sign * 0.2);
        }
    }

    #[test]
    fn the_account_survives_a_restart() {
        let folder = tempfile::TempDir::new().unwrap();
        let path = folder.path().join("dydx.db");
        let mut account = Account::open(&path, 5_000.0).unwrap();
        let mut position = opened(Side::Short, true);
        account.add(position.clone(), None).unwrap();
        position.stop.follow(70.0);
        (position.funding, position.funded_until) = (1.5, 99);
        account.keep(position.clone()).unwrap();
        account.note_value(5_300.0).unwrap();
        account.note_value(5_100.0).unwrap();
        drop(account);

        // Another starting amount is for a new account only.
        let mut account = Account::open(&path, 99.0).unwrap();
        assert_eq!(
            (account.start, account.cash, account.highest),
            (5_000.0, 4_800.0, 5_300.0)
        );
        assert_eq!(account.positions, [position.clone()]);
        // It followed to four times the first distance behind the best price.
        near(account.positions[0].stop.price, 90.0);

        let (trade, payout) = position.close(90.0, FEE, ClosedBy::Stop, 9);
        account.settle(&trade, payout).unwrap();
        // The same position cannot be paid out twice.
        assert!(account.settle(&trade, payout).is_err());
        drop(account);

        let account = Account::open(&path, 5_000.0).unwrap();
        near(account.cash, 5_000.0 + trade.gain);
        assert!(account.positions.is_empty());
        assert_eq!(account.trades().unwrap(), [trade]);
        assert!(account.knows("one").unwrap() && !account.knows("two").unwrap());
    }
}
