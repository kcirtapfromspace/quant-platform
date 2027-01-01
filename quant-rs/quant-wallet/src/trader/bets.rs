//! The bets of the rule: positions on GMX that belong to the program.
//!
//! There are none until the owner allows them. Those on falling prices need [`Trader::allow_bets`].
//! Those on rising prices are only for what is larger than the wallet, see [`super::leverage`]:
//! plain coins cost less. Without leverage a bet has as many dollars behind it as it is large.
//!
//! What belongs to the program is written down before there is an order for it. Everything else on
//! GMX is the owner's. A bet that is not as the orders of the program left it is the owner's from
//! then on too, and the rule leaves it alone.

use super::*;
use crate::{
    book::{Asked, OwnBet, Progress},
    chain::{hex, Word},
    gmx::{Change, Look, Opening, Payout, Position},
    trader::leverage::{Leverage, Wanted},
};

/// The stop of a bet waits at GMX, this far from the entry, for a time when this program is down.
/// From 2020 to 2026 no hour came closer than 14% before the rule itself had left.
const STOP: f64 = 0.2;
/// Or this far on the way from the entry to where GMX closes it, if that is nearer.
const STOP_BEFORE_THE_END: f64 = 0.6;

/// The size, in dollars. For less the fees of GMX's keepers are too large a part.
pub(super) const SMALLEST_BET: f64 = 5.0;
/// In dollars. This much stays free, to buy ether for the orders that end a bet.
pub(super) const FREE: f64 = 3.0;
/// What the wallet can lose or gain while an order is done. More is money that the owner moves.
/// First in dollars, for the fees. Then of the size that an order moves, because the price moves too.
pub(super) const COSTS: f64 = 2.0;
const MOVES: f64 = 0.05;
/// A bet brings at least this part of what it was worth at the price at which GMX ended it. If the
/// notes say less, GMX paid in a way that they do not show, such as ether instead of dollars.
const BRINGS_AT_LEAST: f64 = 0.5;
/// Of its size. GMX takes this for closing a bet that has too little behind it.
const LIQUIDATION_FEE: f64 = 0.005;

/// A position of the program, as the last look saw it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Bet {
    /// GMX's name for it. The owner can have another one that looks the same.
    key: Word,
    long: bool,
    /// Its size in GMX's units.
    units: u128,
    /// Dollars that it brings when it is closed now, after all costs.
    brings: f64,
    price: f64,
    /// Where it was opened, as far as a look at GMX said so. What was written down does not know it.
    entry: Option<f64>,
    /// How much more it brings when the price is a dollar higher.
    per_dollar: f64,
}

impl Bet {
    fn of(position: &Position) -> Self {
        Self {
            key: position.key,
            long: position.long,
            units: position.units,
            brings: position.brings,
            price: position.price,
            entry: Some(position.entry()),
            per_dollar: position.per_dollar,
        }
    }

    /// What it brings at this price. More than what is behind it nobody can lose.
    fn at(&self, price: f64) -> f64 {
        (self.brings + (price - self.price) * self.per_dollar).max(0.0)
    }

    fn size(&self, price: f64) -> f64 {
        self.per_dollar.abs() * price
    }
}

/// All that the program has on GMX.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Bets {
    held: [Option<Bet>; COINS.len()],
    /// Dollars that wait at GMX to become a bet on each coin, or a larger one.
    waits: [f64; COINS.len()],
    /// Orders of the program that GMX has, whatever they are for, and all that it ever had. GMX can
    /// refuse one before the next look.
    orders: usize,
    ever: usize,
    /// An order for the bet on this coin is over within a minute. Until then nothing is bought.
    busy: [bool; COINS.len()],
    /// The bet on this coin is the owner's, and the last count still had it.
    taken: [bool; COINS.len()],
    /// The rule wants something else of the bet on this coin than there is.
    pub is_off: [bool; COINS.len()],
    /// GMX can have got an order for more, and nobody could say so for a long time. So nothing else is
    /// opened for a day.
    unsure: bool,
}

impl Bets {
    pub fn value(&self, prices: &AllPrices) -> f64 {
        let held = self.held.iter().zip(prices);
        let held: f64 = held
            .filter_map(|(bet, price)| Some((*bet)?.at(*price)))
            .sum();
        held + self.waits.iter().sum::<f64>()
    }

    /// How much more the bet on a coin brings when its price is a dollar higher.
    pub fn per_dollar(&self, coin: usize) -> f64 {
        self.held[coin].map_or(0.0, |bet| bet.per_dollar)
    }

    pub fn is_empty(&self) -> bool {
        self.held == [None; COINS.len()] && self.waits == [0.0; COINS.len()] && !self.is_busy()
    }

    /// Whether this look has seen the position, and it is one of the program.
    pub fn has(&self, key: &Word) -> bool {
        self.held.iter().flatten().any(|bet| bet.key == *key)
    }

    pub fn is_busy(&self) -> bool {
        self.busy.contains(&true)
    }

    /// By how many dollars the orders of the program can have changed the wallet since `before`.
    /// Missing if there were none. A new price is none.
    pub fn costs_since(&self, before: &Self, prices: &AllPrices) -> Option<f64> {
        let mut moved = 0.0;
        let mut same = (self.orders, self.ever) == (before.orders, before.ever);
        for (coin, price) in prices.iter().enumerate() {
            let (old, new) = (before.held[coin], self.held[coin]);
            if old.map(|bet| (bet.long, bet.units)) == new.map(|bet| (bet.long, bet.units)) {
                continue;
            }
            same = false;
            // GMX did this part at any price since then, and not at the one of now.
            let since = old.map(|old| old.price);
            if let (Some(new), Some(since)) = (new, since.or(new.and_then(|new| new.entry))) {
                let part = new.per_dollar - old.map_or(0.0, |old| old.per_dollar);
                moved += part.abs() * (price - since).abs();
            }
            let worth =
                |bet: Option<Bet>| bet.map_or(0.0, |bet| bet.at(*price).max(bet.size(*price)));
            moved += MOVES * worth(old).max(worth(new));
        }
        for (now, before) in self.waits.into_iter().zip(before.waits) {
            if now != before {
                same = false;
                moved += MOVES * now.max(before);
            }
        }
        (!same).then_some(moved.max(COSTS))
    }

    /// Leaves out the bets that `now` says are the owner's, and says what they were worth.
    pub fn give_away(&mut self, now: &Self, prices: &AllPrices) -> f64 {
        let mut worth = 0.0;
        for (coin, price) in prices.iter().enumerate() {
            if let Some(bet) = self.held[coin].take_if(|_| now.taken[coin]) {
                worth += bet.at(*price);
            }
        }
        worth
    }

    /// Leaves out the bets that are over, and says what they brought. Missing if none is.
    pub fn take_ended(&mut self, paid: &Paid) -> Option<f64> {
        let mut all = None;
        for (coin, ended) in paid.iter().enumerate() {
            let Some(ended) = ended else { continue };
            self.held[coin] = None;
            if ended.with_waits {
                self.waits[coin] = 0.0;
            }
            *all.get_or_insert(0.0) += ended.brought;
        }
        all
    }

    /// Dollars in the bets that are not there `now`, and that nobody took over. All of them can be lost.
    pub fn at_risk(&self, now: &Self) -> f64 {
        let is_gone = |coin: &usize| now.held[*coin].is_none() && !now.taken[*coin];
        let gone = (0..COINS.len()).filter(is_gone).map(|coin| {
            let bet = self.held[coin].map_or(0.0, |bet| bet.brings.max(0.0));
            bet + (self.waits[coin] - now.waits[coin]).max(0.0)
        });
        gone.sum()
    }

    /// What the bets and `came` are worth at best, if nobody knows which of them are over. One that
    /// can be seen `now` is not. The dollars that came can be from the others. Anybody can send some
    /// to the wallet, so more than a bet can bring counts for nothing.
    pub fn at_best(&self, came: f64, now: &Self, prices: &AllPrices) -> f64 {
        let without = |over: usize| {
            let (mut left, mut brought) = (*self, 0.0);
            for (coin, bet) in left.held.iter_mut().enumerate() {
                if let Some(bet) =
                    bet.take_if(|_| over >> coin & 1 == 1 && now.held[coin].is_none())
                {
                    brought += bet.brings.max(0.0) + bet.size(bet.price) / 2.0;
                }
            }
            left.value(prices) + came.min(brought)
        };
        (0..1 << COINS.len()).map(without).fold(f64::MIN, f64::max)
    }

    pub fn write(&self) -> String {
        let mut parts: Vec<_> = self.waits.iter().map(f64::to_string).collect();
        parts.extend([self.orders, self.ever].map(|count| count.to_string()));
        for (coin, bet) in self.held.iter().enumerate() {
            if let Some(bet) = bet {
                parts.extend([
                    coin.to_string(),
                    bet.long.to_string(),
                    bet.units.to_string(),
                ]);
                let numbers = [bet.brings, bet.price, bet.per_dollar];
                parts.extend(numbers.map(|number| number.to_string()));
            }
        }
        parts.join(" ")
    }

    /// Without the names of the positions: this is only to compare what they are worth.
    pub fn read(text: &str) -> Option<Self> {
        let parts: Vec<&str> = text.split(' ').collect();
        let (waits, others) = parts.split_at_checked(COINS.len())?;
        let (first, held) = others.split_at_checked(2)?;
        let mut bets = Self {
            orders: first[0].parse().ok()?,
            ever: first[1].parse().ok()?,
            ..Self::default()
        };
        for (dollars, text) in bets.waits.iter_mut().zip(waits) {
            *dollars = text.parse().ok()?;
        }
        for bet in held.chunks(6) {
            let [coin, long, units, brings, price, per_dollar] = bet else {
                return None;
            };
            *bets.held.get_mut(coin.parse::<usize>().ok()?)? = Some(Bet {
                key: [0; 32],
                long: long.parse().ok()?,
                units: units.parse().ok()?,
                brings: brings.parse().ok()?,
                price: price.parse().ok()?,
                entry: None,
                per_dollar: per_dollar.parse().ok()?,
            });
        }
        Some(bets)
    }
}

/// The end of a bet since the last count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Ended {
    /// What GMX paid for it, without the dollars that orders added after that count.
    brought: f64,
    /// Whether the dollars that waited at that count were in it.
    with_waits: bool,
}

/// The end of the bet on each coin. Missing if it is not over.
pub(super) type Paid = [Option<Ended>; COINS.len()];

/// An opening of this size, or as much of it as the dollars in `room` can carry.
fn worth_a_bet(size: f64, room: f64, leverage: Leverage) -> Option<Change> {
    let size = size.min(leverage.size_for(room));
    (size >= SMALLEST_BET).then(|| Change::Open {
        dollars: leverage.behind(size),
        size,
    })
}

/// Whether a position is as the orders of the program left it. Whoever adds to one, or opens it
/// again, gives it a new time. Whoever takes out dollars leaves less behind it.
fn is_as_left(position: &Position, bet: &OwnBet) -> bool {
    (bet.entered_at.is_none_or(|at| at == position.entered_at))
        && (bet
            .deposit
            .is_none_or(|deposit| deposit == position.deposit))
        && bet.sizes.contains(&position.units)
}

/// Whether some of a position is gone since the program left it, and nothing was added to it.
fn is_smaller(position: &Position, bet: &OwnBet) -> bool {
    (bet.entered_at.is_none_or(|at| at == position.entered_at))
        && bet.sizes.iter().any(|size| position.units < *size)
}

/// To a cent, as a person would set it.
fn stop_of(position: &Position) -> f64 {
    let (up, entry) = (if position.long { 1.0 } else { -1.0 }, position.entry());
    let end = position.liquidation.map(|end| up * (1.0 - end / entry));
    // Where it costs more to hold than it has behind it, GMX can close it even at a gain.
    let far = end.map_or(STOP, |end| STOP.min(end * STOP_BEFORE_THE_END).max(0.0));
    (entry * (1.0 - up * far) * 100.0).round() / 100.0
}

/// Whether it has to be closed at once, because its stop was reached or none can save it any more.
fn is_at_its_stop(position: &Position) -> bool {
    let stop = stop_of(position);
    let is_too_late = match position.liquidation {
        Some(end) => !position.loses(stop, end),
        // GMX can close it right now. Only a long with as much behind it as it is large has no price
        // at which it does.
        None => {
            !position.long || Leverage::of(None).is_too_little(position.behind(), position.size)
        }
    };
    !position.is_before(stop) || is_too_late
}

/// Something that the rule wants of a bet.
struct Wish {
    coin: usize,
    key: String,
    long: bool,
    change: Change,
}

impl Wish {
    fn opens(&self) -> bool {
        matches!(self.change, Change::Open { .. })
    }
}

impl Trader {
    // ── What a person can do ──────────────────────────────────────────────────

    /// Whether the rule may bet on falling prices. Without it, it closes the bets that it has.
    pub fn allow_bets(&self, yes: bool) -> Result<()> {
        {
            let mut book = self.book();
            if book.may_bet()? == yes {
                return Ok(());
            }
            book.allow_bets(yes)?;
        }
        info!("a person lets it bet on falling prices: {yes}");
        self.show_book()?;
        self.hurry.notify_one();
        Ok(())
    }

    // ── Counting ──────────────────────────────────────────────────────────────

    /// Tells the positions of the program from those of the owner. Fails while one of them cannot be
    /// seen: then nobody knows what the wallet is worth. Those that can be seen are counted anyway,
    /// so that they can still be made safer.
    pub(super) fn count_bets(
        &self,
        seen: &mut Seen,
        look: &Result<Look>,
        smaller: &[(String, Result<bool>)],
        block: u64,
    ) -> Result<()> {
        let book = self.book();
        let (known, asked) = (book.bets()?, book.asked_changes()?);
        let placed: Vec<Asked> = (book.placed_changes()?.into_iter())
            .filter(|order| order.by_rule)
            .collect();
        let mut bets = Bets {
            ever: book.orders_of_the_rule()?,
            ..Bets::default()
        };
        for order in placed.iter().filter(|order| !order.change.waits()) {
            bets.busy[coin_of(&order.symbol)?] = true;
        }

        let unsure = book.unsure_since(now() - DAY_OF_BUYS)?;
        bets.unsure = !unsure.is_empty();
        let taken: String = book.fact("taken")?.unwrap_or_default();
        for symbol in taken.split_whitespace() {
            bets.taken[coin_of(symbol)?] = true;
        }
        seen.bets = bets;
        if known.is_empty() && placed.is_empty() {
            return Ok(());
        }
        let look = match look {
            Ok(look) => look,
            Err(error) => anyhow::bail!("it cannot see its bets on GMX: {error:#}"),
        };
        let mut trouble = None;
        for bet in known {
            let (key, symbol) = (&bet.position, &bet.symbol);
            let coin = coin_of(symbol)?;
            let is_for_it = |order: &Asked| order.position == *key;
            let mut orders = placed.iter().filter(|order| is_for_it(order));
            let on_its_way = orders.any(|order| !order.change.waits());
            let can_grow = unsure.contains(key);
            let mut positions = look.positions.iter();
            let Some(position) = positions.find(|position| hex(&position.key) == *key) else {
                if let Some(why) = &look.trouble {
                    trouble = Some(anyhow::anyhow!("it cannot see its bets on GMX: {why}"));
                    continue;
                }
                if !on_its_way && !can_grow && !asked.iter().any(is_for_it) {
                    info!("the bet on {symbol} is over");
                    book.forget_bet(key)?;
                }
                continue;
            };
            if !on_its_way {
                if !is_as_left(position, &bet) {
                    match smaller.iter().find(|(position, _)| position == key) {
                        Some((_, Ok(true))) => info!("GMX made the bet on {symbol} smaller"),
                        Some((_, Err(error))) => {
                            // Until then it can be made safer and closed, like one that is its own.
                            let why = "it cannot tell who made its bet smaller";
                            trouble = Some(anyhow::anyhow!("{why}: {error:#}"));
                            bets.held[coin] = Some(Bet::of(position));
                            continue;
                        }
                        _ => {
                            warn!("the position in {symbol} is not as the program left it, so it is the owner's");
                            book.give_bet_away(key, symbol)?;
                            bets.taken[coin] = true;
                            continue;
                        }
                    }
                }
                // While it can still grow, it can have either size at the next look.
                if !can_grow || !is_smaller(position, &bet) {
                    let how = (position.entered_at, position.deposit);
                    book.count_bet(key, position.units, how, block)?;
                }
            }
            bets.held[coin] = Some(Bet::of(position));
        }
        for waiting in &look.orders {
            let Some(order) = placed.iter().find(|order| order.order == Some(waiting.key)) else {
                continue;
            };
            bets.orders += 1;
            if let Change::Open { .. } = order.change {
                match waiting.dollars {
                    Some(dollars) => bets.waits[coin_of(&order.symbol)?] += dollars,
                    None => {
                        let why = "GMX has dollars of the wallet, but does not say how many";
                        trouble = Some(anyhow::anyhow!(why));
                    }
                }
            }
        }
        seen.bets = bets;
        trouble.map_or(Ok(()), Err)
    }

    /// For each position of the program that is smaller than it left it: whether GMX did that by itself
    /// or for one of its orders. Otherwise it was the owner. After a day of errors it is left to them too.
    pub(super) async fn who_made_smaller(
        &self,
        look: &Result<Look>,
        block: u64,
    ) -> Vec<(String, Result<bool>)> {
        let (Ok(look), Ok(bets)) = (look, self.book().bets()) else {
            return Vec::new();
        };
        let mut smaller = Vec::new();
        for bet in bets {
            let mut positions = look.positions.iter();
            let position = positions.find(|position| hex(&position.key) == bet.position);
            let position = position.filter(|now| !is_as_left(now, &bet) && is_smaller(now, &bet));
            let name = format!("unclear {}", bet.position);
            let unclear: Option<u64> = self.book().fact(&name).ok().flatten();
            let by_gmx = match position {
                Some(position) => {
                    let since = unclear.unwrap_or(block);
                    Some(self.was_by_gmx(position.key, &bet, block, since).await)
                }
                None => None,
            };
            let noted = match (unclear, &by_gmx) {
                (None, Some(Err(_))) => self.book().note(&name, block),
                (Some(_), None | Some(Ok(_))) => self.book().forget(&name),
                _ => Ok(()),
            };
            if let Err(error) = noted {
                warn!("{error:#}");
            }
            smaller.extend(by_gmx.map(|by_gmx| (bet.position, by_gmx)));
        }
        smaller
    }

    /// `since` is the block in which this was first asked without an answer.
    async fn was_by_gmx(&self, key: Word, bet: &OwnBet, block: u64, since: u64) -> Result<bool> {
        let (own, counted) = {
            let book = self.book();
            (book.orders_for(&bet.position)?, book.fact("counted_at")?)
        };
        let last = bet.block.or(counted);
        let last = last.unwrap_or(block.saturating_sub(DAY_OF_BLOCKS));
        let blocks = ((last + 1).min(block), block);
        let search = gmx::was_by_gmx(&self.node, self.me, key, &own, blocks);
        let found = timeout(NOTES_FOR, search).await;
        let found = found.context("the node takes too long to find out");
        // One that the program has never seen can also be the owner's, in the place of its own.
        let is_new = bet.entered_at.is_none();
        let asked_for = block.saturating_sub(since);
        match found.flatten() {
            Ok(Some(by_gmx)) => Ok(by_gmx),
            Ok(None) if is_new && asked_for > SOME_BLOCKS => Ok(false),
            _ if asked_for > DAY_OF_BLOCKS => Ok(false),
            Ok(None) => anyhow::bail!("GMX's notes do not show it yet"),
            Err(error) => Err(error),
        }
    }

    /// What the bets brought that are over since the last count, by GMX's own notes. While GMX does
    /// not say what the wallet has there, all of them can be.
    pub(super) async fn paid_for_ended(
        &self,
        seen: &Seen,
        counted: bool,
        block: u64,
    ) -> Result<Paid> {
        let mut paid = Paid::default();
        let (bets, from, sent) = {
            let book = self.book();
            let bets = book.fact::<String>("bets")?;
            let Some(bets) = bets.and_then(|text| Bets::read(&text)) else {
                return Ok(paid);
            };
            let sent = book.fact("counted_sent")?.unwrap_or(i64::MAX);
            (bets, book.fact::<u64>("counted_at")?, sent)
        };
        for (coin, ended) in paid.iter_mut().enumerate() {
            let (bet, waited) = (bets.held[coin], bets.waits[coin]);
            let ((added, unknown), went_in, (last_was_long, borrows)) = {
                let book = self.book();
                let went_in = book.went_in(sent, COINS[coin])?;
                let last = book.last_bet(COINS[coin])?;
                let added = book.added_after(sent, COINS[coin])?;
                (added, went_in, last)
            };
            if bet.is_none() && waited + added + unknown == 0.0 {
                continue;
            }
            let still_waits = seen.bets.waits[coin] > 0.0;
            let is_there = seen.bets.held[coin].is_some() || (bet.is_none() && still_waits);
            if counted && is_there {
                continue;
            }
            // An order that still waits at GMX is not in the bet.
            let added = (unknown == 0.0 || still_waits).then_some(added);
            let with_waits = match went_in {
                _ if waited == 0.0 => Some(false),
                // There was nothing else that it could be made of.
                _ if bet.is_none() && added == Some(0.0) => Some(true),
                None if still_waits => Some(false),
                went_in => went_in,
            };
            let from = from.context("nobody wrote down when the bets were counted")? + 1;
            ensure!(
                block.saturating_sub(from) <= DAY_OF_BLOCKS,
                "the last count of the bets is too long ago to search for their end"
            );
            let long = bet.map_or(last_was_long, |bet| bet.long);
            let key = self.opening(coin, long, (0.0, 0.0), seen).key();
            let search = gmx::paid(
                &self.node,
                self.me,
                (coin, key),
                &seen.prices,
                (from, block),
            );
            let found = if from <= block {
                let found = timeout(NOTES_FOR, search).await;
                found.context("the node takes too long to find their end")??
            } else {
                None
            };
            let Some(Payout {
                dollars,
                is_over: true,
                price,
            }) = found
            else {
                // The owner has it as it is, or it cannot be seen whether it is there.
                if counted && seen.bets.taken[coin] || !counted && found.is_none() {
                    continue;
                }
                ensure!(
                    found.is_none(),
                    "GMX made a position smaller, and did not end it"
                );
                // GMX can have refused the order. Then its dollars are back, and nothing has ended.
                let was_refused = bet.is_none()
                    && added == Some(0.0)
                    && (waited == 0.0 || went_in == Some(false));
                ensure!(
                    was_refused,
                    "GMX's notes do not show yet what became of a bet"
                );
                continue;
            };
            let known = added.zip(with_waits);
            let (added, with_waits) =
                known.context("nobody says yet whether an order added to it")?;
            let waited = if with_waits { waited } else { 0.0 };
            let price = price.unwrap_or(seen.prices[coin]);
            let had = bet.map_or(0.0, |bet| bet.at(price) - bet.size(price) * LIQUIDATION_FEE);
            // With borrowed money all that came later can be lost within a minute, and it takes what
            // was there before with it.
            let came_later = waited + added > 0.0;
            let is_enough = dollars >= (had + waited + added) * BRINGS_AT_LEAST;
            ensure!(
                is_enough || (borrows && came_later),
                "GMX's notes do not show all that it paid"
            );
            *ended = Some(Ended {
                brought: dollars - added,
                with_waits,
            });
        }
        Ok(paid)
    }

    /// The most that can be lost of what is not there any more, if nobody says what became of it.
    pub(super) fn at_risk(&self, seen: &Seen) -> Result<f64> {
        let book = self.book();
        let bets = book.fact::<String>("bets")?;
        let bets = bets.and_then(|text| Bets::read(&text)).unwrap_or_default();
        let sent = book.fact("counted_sent")?.unwrap_or(i64::MAX);
        let mut dollars = bets.at_risk(&seen.bets);
        for (symbol, bet) in COINS.iter().zip(seen.bets.held) {
            if bet.is_none() {
                let (added, unknown) = book.added_after(sent, symbol)?;
                dollars += added + unknown;
            }
        }
        Ok(dollars)
    }

    // ── What the rule wants ───────────────────────────────────────────────────

    /// Writes down what the rule wants of its bets now, so that it is done like a wish of the owner.
    /// If they could not all be `counted`, only what makes one safer.
    pub(super) fn wish_for_bets(&self, look: &Look, seen: &mut Seen, counted: bool) -> Result<()> {
        // Dollars that may go into a bet now, to a cent, so that it is written down as it is sent.
        let room = (self.room()?).min(USDC.amount(seen.has.cash) - FREE);
        let room = (room * 100.0).floor() / 100.0;
        let mut book = self.book();
        let leverage = book.leverage()?;
        let may_bet = book.may_bet_on(true)? || book.may_bet_on(false)?;
        if !self.live || (!may_bet && seen.bets.is_empty()) {
            return Ok(());
        }
        let (mut asked, placed) = (book.asked_changes()?, book.placed_changes()?);
        let is_stopped = book.stopped()?.is_some();
        for position in &look.positions {
            // An order for more does not hold up what makes it safer, and its stop not its end.
            let key = hex(&position.key);
            let ends = is_stopped || is_at_its_stop(position);
            let is_urgent = ends || position.needs_a_stop(stop_of(position));
            let gives_way = |order: &Asked| {
                let gives_way = match order.change {
                    Change::Open { .. } => is_urgent,
                    Change::Stop(_) => ends,
                    _ => false,
                };
                order.by_rule && order.position == key && gives_way
            };
            if let Some(at) = asked.iter().position(gives_way) {
                let why = Some("What is there has to be made safer first");
                book.end_change(asked.remove(at).id, Progress::Failed, why, None, now())?;
            }
        }
        let targets = book.targets()?;
        let wants = seen.wants(&book)?;
        let own = book.bets()?;
        // After a night without the program its last decision is an old one.
        let hour = last_hour()?;
        let is_new = book.decided()?.is_some_and(|decided| decided >= hour);
        let room = if is_new { room } else { 0.0 };
        let mut wishes = Vec::new();
        for (coin, symbol) in COINS.into_iter().enumerate() {
            let is_asked = |order: &Asked| order.by_rule && order.symbol == symbol;
            if seen.bets.busy[coin] || asked.iter().any(is_asked) {
                seen.bets.is_off[coin] = true;
                continue;
            }
            let target = targets.iter().find(|target| target.symbol == symbol);
            let (share, done) = match (target, seen.bets.held[coin]) {
                (Some(target), _) => (target.share, target.done),
                // The owner has just changed what it may do, and it has not decided anew yet.
                (None, Some(bet)) => (if bet.long { 1.0 } else { -1.0 }, true),
                (None, None) => (0.0, true),
            };
            let may_open = !is_stopped && book.may_bet_on(share > 0.0)?;
            let share = if may_open { share } else { 0.0 };
            let (wanted, done) = (wants[coin], done || !wants[coin].bet_is_off);
            // What an order costs makes the next part smaller. That may not go on and on.
            let closes_parts = !book.has_closed_a_part(symbol)?;
            let wish = match seen.bets.held[coin] {
                Some(bet) => {
                    let mut positions = look.positions.iter();
                    let position = positions.find(|position| position.key == bet.key);
                    let position = position.context("a bet without its position")?;
                    let key = hex(&position.key);
                    let borrowed = own.iter().any(|own| own.position == key && own.borrowed);
                    let how = (leverage, borrowed, room);
                    self.for_a_bet(position, share, wanted, done || !counted, how)
                        .filter(|change| {
                            closes_parts || !matches!(change, Change::Close(part) if *part < 1.0)
                        })
                        .map(|change| (position.key, position.long, change))
                }
                None if share * wanted.bet > 0.0 && !done && counted => {
                    let size = wanted.may_become(share.signum());
                    worth_a_bet(size, room, leverage).and_then(|change| {
                        self.for_a_new_bet(coin, share > 0.0, change, look, seen)
                    })
                }
                None => None,
            };
            if let Some((key, long, change)) = wish {
                seen.bets.is_off[coin] = true;
                wishes.push(Wish {
                    coin,
                    key: hex(&key),
                    long,
                    change,
                });
            }
        }
        // What makes the wallet safer comes first.
        wishes.sort_by_key(Wish::opens);
        // One that opens is for the money that everything else brings, also the sales of coins.
        let mut may_open = !seen.bets.is_busy()
            && !seen.bets.unsure
            && !asked.iter().any(|order| order.by_rule)
            && !self.sells(&targets, &wants, seen);
        let mut trouble = None;
        for wish in wishes {
            // The owner is changing something there. That goes first, but what it changes of a stop
            // holds up no end of everything.
            let ends = wish.change == Change::Close(1.0);
            let moves =
                |order: &Asked| matches!(order.change, Change::Close(_) | Change::Open { .. });
            let is_there = |order: &Asked| order.position == wish.key && (!ends || moves(order));
            let waits = |order: &Asked| {
                let at_gmx = order.order.is_some_and(|order| look.waits(&order));
                at_gmx && !order.change.waits()
            };
            let is_changed = asked.iter().any(is_there)
                || placed.iter().any(|order| is_there(order) && waits(order));
            if is_changed || (wish.opens() && !may_open) {
                continue;
            }
            may_open = false;

            let within = if wish.opens() {
                FAILURES_WITHIN
            } else {
                FAILURES_WITHIN_OUT
            };
            let failures = book.failed_by_rule(COINS[wish.coin], wish.change, now() - within)?;
            if failures >= MOST_FAILURES {
                // A stop that cannot be set holds up no close.
                trouble = Some(anyhow::anyhow!(
                    "{failures} orders for its bets failed within {} minutes, so it waits",
                    within / 60_000
                ));
                continue;
            }
            if let Some(other) = asked.iter().find(|order| order.position == wish.key) {
                // Only one can be asked for at a time, and there is nothing left to change then.
                let why = Some("All of the position is closed instead");
                book.end_change(other.id, Progress::Failed, why, None, now())?;
            }
            let of = (wish.key.as_str(), COINS[wish.coin], wish.long);
            book.ask_by_rule(of, wish.change, now())?;
        }
        trouble.map_or(Ok(()), Err)
    }

    /// Why an opening is not sent, if so. Between the wish and this moment the stop can have been
    /// reached, or the hour can have changed.
    pub(super) fn is_no_longer_right(
        &self,
        asked: &Asked,
        (dollars, size): (f64, f64),
        position: Option<&Position>,
        seen: &Seen,
    ) -> Result<Option<&'static str>> {
        let book = self.book();
        let bets = book.bets()?;
        let Some(bet) = bets.iter().find(|bet| bet.position == asked.position) else {
            return Ok(Some("The position there is the owner's now"));
        };
        match position {
            None if !bet.sizes.contains(&0) => {
                return Ok(Some("The position that it adds to is over"));
            }
            Some(position) if is_at_its_stop(position) => {
                return Ok(Some("The price has reached the stop"));
            }
            Some(position) if position.orders.iter().any(|order| order.pending.is_some()) => {
                return Ok(Some("An order for what is there is changing"));
            }
            _ => {}
        }
        let leverage = book.leverage()?;
        let wanted = seen.wants(&book)?[coin_of(&asked.symbol)?];
        let goal = (wanted.bet * if asked.long { 1.0 } else { -1.0 }).max(0.0);
        let becomes = size + position.map_or(0.0, |position| position.tokens * position.price);
        let is_too_large = becomes > goal * 1.02 + 1.0 || becomes > wanted.most;
        if is_too_large || leverage.is_too_little(dollars, size) {
            return Ok(Some("The rule wants less by now"));
        }
        // This one counts already. Others, or the owner, can have come first.
        let bought = book.bought_since(now() - DAY_OF_BUYS)?;
        let (buy, buys_a_day) = (self.limits.buy, self.limits.buys_a_day);
        if dollars > buy + 0.01 || bought > buys_a_day + 0.01 {
            return Ok(Some("It would buy for more than it may"));
        }
        if USDC.units(dollars) > seen.has.cash {
            return Ok(Some("The wallet does not have the dollars any more"));
        }
        Ok(None)
    }

    /// Whether the rule still wants what one of its orders opens.
    pub(super) fn still_wants(&self, asked: &Asked) -> Result<bool> {
        let book = self.book();
        let targets = book.targets()?;
        let target = targets.iter().find(|target| target.symbol == asked.symbol);
        let up = if asked.long { 1.0 } else { -1.0 };
        Ok(book.may_bet_on(asked.long)?
            && book.stopped()?.is_none()
            && target.is_some_and(|target| target.share * up > 0.0))
    }

    /// What there is to do for a bet. `share` is what the rule wants of the coin, negative for a
    /// falling price, and `wanted` is the size of its bet on it.
    fn for_a_bet(
        &self,
        position: &Position,
        share: f64,
        wanted: Wanted,
        done: bool,
        (leverage, borrowed, room): (Leverage, bool, f64),
    ) -> Option<Change> {
        let up = if position.long { 1.0 } else { -1.0 };
        if share * up <= 0.0 {
            return Some(Change::Close(1.0));
        }
        let stop = stop_of(position);
        if is_at_its_stop(position) || !leverage.lets_stay(position, borrowed) {
            return Some(Change::Close(1.0));
        }
        // After it was added to, the old stop can be too far from the new entry.
        if position.needs_a_stop(stop) {
            return Some(Change::Stop(stop));
        }
        if done {
            return None;
        }
        let (may_become, size) = (wanted.may_become(up), position.tokens * position.price);
        let wanted = (wanted.bet * up).max(0.0);
        if wanted >= size {
            return worth_a_bet(may_become - size, room, leverage);
        }
        // Too little would be behind what stays.
        let part = if leverage.borrows() && wanted < SMALLEST_BET {
            1.0
        } else {
            1.0 - wanted / size
        };
        (part == 1.0 || part * size >= SMALLEST).then_some(Change::Close(part))
    }

    fn for_a_new_bet(
        &self,
        coin: usize,
        long: bool,
        change: Change,
        look: &Look,
        seen: &Seen,
    ) -> Option<(Word, bool, Change)> {
        let key = self.opening(coin, long, (0.0, 0.0), seen).key();
        if look.positions.iter().any(|position| position.key == key) {
            // What the owner has there would become one with it.
            return None;
        }
        Some((key, long, change))
    }

    pub(super) fn opening(
        &self,
        coin: usize,
        long: bool,
        (dollars, size): (f64, f64),
        seen: &Seen,
    ) -> Opening {
        Opening {
            owner: self.me,
            coin,
            long,
            dollars,
            size,
            price: seen.prices[coin],
        }
    }

    /// Whether coins have to be sold for the last decision.
    fn sells(&self, targets: &[Target], wants: &[Wanted], seen: &Seen) -> bool {
        targets.iter().any(|target| {
            let coin = coin_of(&target.symbol);
            !target.done && coin.is_ok_and(|coin| seen.surplus(coin, wants[coin]) > 0)
        })
    }

    /// An order of the rule that no keeper did. The dollars of an opening wait there until somebody
    /// takes it back. A close or a stop whose position is over would wait for the next one. GMX removes
    /// the stop itself, but not if it came only after the end.
    pub(super) fn forgotten_orders(&self, look: &Look) -> Result<Vec<(Word, Change)>> {
        let placed = self.book().placed_changes()?;
        let forgotten = placed.into_iter().filter_map(|placed| {
            let has_position = || {
                let mut positions = look.positions.iter();
                positions.any(|position| hex(&position.key) == placed.position)
            };
            // Closing again takes the old order back, if there is still something to close.
            let order = placed.order.filter(|_| placed.by_rule)?;
            let is_over = || look.trouble.is_none() && !has_position();
            let is_forgotten = match placed.change {
                Change::Open { .. } => look.is_expired(&order),
                Change::Close(_) => look.is_expired(&order) && is_over(),
                Change::Stop(_) | Change::TakeProfit(_) => look.waits(&order) && is_over(),
                _ => false,
            };
            is_forgotten.then_some((order, placed.change))
        });
        Ok(forgotten.collect())
    }

    /// The next step to have enough ether for an order of the program, from the wallet's dollars.
    /// Missing if there is as much as it `needs`, and about as much as it ever keeps.
    pub(super) async fn fetch_ether(&self, seen: &Seen, needs: u128) -> Result<Option<Step>> {
        let price = seen.prices[ETHER];
        let mut missing = KEEP_ETHER.max(needs).saturating_sub(seen.has.ether);
        if WETH.amount(missing) * price < SMALLEST {
            if seen.has.ether >= needs {
                return Ok(None);
            }
            // Less than this is not worth its own fee.
            missing = WETH.units(SMALLEST * 1.05 / price);
        }
        let ready = seen.of_the_rule(ETHER);
        // Bought for a round number of dollars, it can be a little less than what was wanted.
        if ready >= missing / 100 * 97 {
            return Ok(Some(Step {
                why: "get ether ready for an order on GMX".into(),
                trade: None,
                moment: None,
                change: None,
                action: unwrap(missing.min(ready)),
            }));
        }
        let units = USDC.units(WETH.amount(missing) * price * 1.01);
        ensure!(
            units <= seen.has.cash,
            "the wallet has too little ether for an order on GMX, and no dollars to buy some"
        );
        let swap = Swap {
            from: &USDC,
            to: &WETH,
            units,
        };
        (self.swap(swap, 1.0 / price, WORST_PRICE, None).await).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::positions::tests::{gmx_note, pretend, Pretend, ORDER},
        *,
    };
    use crate::{
        book::{End, Progress},
        chain::{from_hex, uint},
    };

    /// What GMX writes about a position that got smaller, with the dollars that are left of it. As in
    /// the chain, each number comes before its name.
    fn gmx_position(key: &[u8], left: u128) -> Vec<u8> {
        let named = |name: &str, value: Word| {
            let mut text = name.as_bytes().to_vec();
            text.resize(32, 0);
            [
                uint(64).to_vec(),
                value.to_vec(),
                uint(name.len() as u128).to_vec(),
                text,
            ]
            .concat()
        };
        let left = uint(left * 10u128.pow(30));
        let key: Word = key.try_into().unwrap();
        [
            named("orderKey", [8; 32]),
            named("sizeInUsd", left),
            named("sizeDeltaUsd", uint(7)),
            named("positionKey", key),
        ]
        .concat()
    }

    /// What a bet brought that nothing was added to.
    fn brought(dollars: f64) -> Option<Ended> {
        Some(Ended {
            brought: dollars,
            with_waits: false,
        })
    }

    impl Pretend {
        /// The wallet of the tests without the owner's position: $20 of ether and $50.
        async fn for_bets(may_bet: bool, ether: f64) -> Self {
            let wallet = pretend(true).await;
            wallet.chain().positions = 0;
            wallet.trader.allow_bets(may_bet).unwrap();
            wallet.wants(ether);
            wallet
        }

        /// As if the rule had decided this in a new hour.
        fn wants(&self, ether: f64) {
            let mut book = self.trader.book();
            let last = book.decided().unwrap();
            let hour = last.unwrap_or(last_hour().unwrap()) + TimeDelta::hours(1);
            book.decide(hour, &[("BTC", 0.0), ("ETH", ether)]).unwrap();
        }

        /// The transaction that waits gets into the chain. If it is for a change, GMX has its order.
        fn mined(&self) -> String {
            let mut book = self.trader.book();
            let sent = book.waiting().unwrap().expect("a transaction");
            let end = match sent.change {
                Some(_) => End::Changed(ORDER),
                None => End::Worked(None),
            };
            book.settle(&sent, end, 0.0, 5, None).unwrap();
            sent.why
        }

        /// A keeper executes the order.
        fn executed(&self) {
            let mut chain = self.chain();
            chain.block += 1;
            let mut note = gmx_note("OrderExecuted", &[]);
            note["blockNumber"] = format!("{:#x}", chain.block).into();
            chain.notes = vec![note];
        }

        /// GMX does not do the order, and gives the dollars back.
        fn refused(&self) {
            let mut chain = self.chain();
            chain.block += 1;
            let mut note = gmx_note("OrderCancelled", &[]);
            note["blockNumber"] = format!("{:#x}", chain.block).into();
            chain.notes = vec![note];
        }

        /// A wallet that has a bet of this many dollars, and a stop for it.
        async fn with_a_bet(dollars: u128) -> Self {
            let wallet = Self::for_bets(true, -(dollars as f64) / 70.0).await;
            assert!(wallet.tend().await);
            wallet.mined();
            wallet.executed();
            {
                let mut chain = wallet.chain();
                (chain.bet, chain.cash) = (Some(dollars), chain.cash - dollars * 1_000_000);
                chain.stop = 2_400;
            }
            assert!(!wallet.tend().await);
            assert_eq!(wallet.last().state, Progress::Done, "{}", wallet.problem());
            wallet
        }

        /// The same, after its stop has got to GMX.
        async fn with_a_bet_and_its_stop(dollars: u128) -> Self {
            let wallet = Self::with_a_bet(dollars).await;
            assert!(wallet.tend().await, "{}", wallet.problem());
            assert_eq!(wallet.last().change, Change::Stop(2_400.0));
            wallet.mined();
            wallet.chain().orders = vec![(ORDER, true)];
            wallet.trader.book().note_done("ETH").unwrap();
            wallet
        }

        /// GMX closes the bet and pays this many dollars, whoever wanted it.
        async fn ended(&self, dollars: u128) {
            let key = from_hex(&self.bet_key().await).unwrap();
            let mut chain = self.chain();
            chain.block += 1;
            let mut note = gmx_note("PositionDecrease", &gmx_position(&key, 0));
            note["blockNumber"] = format!("{:#x}", chain.block).into();
            // One of the owner's ended in the same block. Each transaction pays the same.
            let mut other = note.clone();
            other["data"] = hex(&gmx_position(&[7; 32], 0)).into();
            chain.notes.extend([other, note]);
            (chain.bet, chain.orders, chain.paid) = (None, Vec::new(), dollars);
            chain.cash += dollars * 1_000_000;
        }

        fn bets(&self) -> Vec<OwnBet> {
            self.trader.book().bets().unwrap()
        }

        /// The key of a short of the program.
        async fn bet_key(&self) -> String {
            let seen = self.trader.look(9).await.unwrap();
            hex(&self.trader.opening(ETHER, false, (35.0, 35.0), &seen).key())
        }

        fn asks(&self, key: &str, change: Change) {
            let mut book = self.trader.book();
            book.ask_by_rule((key, "ETH", false), change, now())
                .unwrap();
        }
    }

    #[test]
    fn bets_are_written_down_and_read_again() {
        let mut bets = Bets {
            waits: [0.0, 12.5],
            orders: 2,
            ever: 7,
            ..Bets::default()
        };
        bets.held[1] = Some(Bet {
            key: [0; 32],
            long: false,
            units: u128::MAX,
            brings: 34.9,
            price: 2_000.0,
            entry: None,
            per_dollar: -0.0175,
        });
        assert_eq!(Bets::read(&bets.write()), Some(bets));
        assert_eq!(Bets::read(&Bets::default().write()), Some(Bets::default()));
        // What the version before wrote, with one number for all that waits.
        for old in ["0 0 0", "12.5 2 7 1 false 100 34.9 2000 -0.0175"] {
            assert_eq!(Bets::read(old), None);
        }
        // $100 higher, a short brings less.
        assert!((bets.value(&[0.0, 2_100.0]) - (12.5 + 34.9 - 1.75)).abs() < 1e-9);
    }

    #[test]
    fn an_order_explains_no_more_than_it_can_cost() {
        let prices = [0.0, 2_000.0];
        let mut bets = Bets::default();
        bets.held[1] = Some(Bet {
            key: [0; 32],
            long: false,
            units: 100,
            brings: 100.0,
            price: 2_000.0,
            entry: None,
            per_dollar: -0.05,
        });
        // A new price is no order.
        let mut later = bets;
        (later.held[1].as_mut().unwrap().price, later.busy) = (2_100.0, [true; 2]);
        assert_eq!(later.costs_since(&bets, &prices), None);
        // A stop costs its fee, also if the bet behind it is large.
        (later.orders, later.ever) = (1, 1);
        assert_eq!(later.costs_since(&bets, &prices), Some(COSTS));
        // One that was refused before the next look is only in the second count.
        later.orders = 0;
        assert_eq!(later.costs_since(&bets, &prices), Some(COSTS));
        // The price moves while a bet of $100 becomes another.
        later.held[1].as_mut().unwrap().units = 50;
        let costs = later.costs_since(&bets, &prices).unwrap();
        assert!((5.0..6.0).contains(&costs), "{costs}");
        later.held[1] = None;
        assert_eq!(later.costs_since(&bets, &prices), Some(5.0));
        // If nobody knows what became of it, all of it can be lost, with what waited to get into it.
        (bets.waits, later.waits) = ([30.0, 12.0], [20.0, 0.0]);
        assert_eq!(bets.at_risk(&later), 122.0);
        later.taken[1] = true;
        assert_eq!(bets.at_risk(&later), 10.0);
        later.held[1] = bets.held[1];
        later.taken[1] = false;
        assert_eq!(bets.at_risk(&later), 10.0);
        let waits = Bets {
            waits: [100.0, 0.0],
            ever: 1,
            ..Bets::default()
        };
        assert_eq!(waits.costs_since(&Bets::default(), &prices), Some(5.0));
    }

    #[tokio::test]
    async fn what_adds_to_a_bet_is_nothing_without_it() {
        // The stop is reached before the order is sent.
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        wallet.wants(-1.0);
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::open(12.0));
        let sent = wallet.chain().sent.len();
        wallet.ended(35).await;
        assert!(!wallet.tend().await);
        assert!(wallet.chain().sent.len() == sent && wallet.last().state == Progress::Failed);
        // The hour is over for the rule, too.
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty() && wallet.chain().sent.len() == sent);

        // Or after it. Then it is a new bet, as large as the order.
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        wallet.wants(-1.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::open(12.0));
        wallet.mined();
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.bet_at) = (Some(12), 80);
            (chain.orders, chain.cash) = (Vec::new(), 38_000_000);
        }
        wallet.executed();
        assert!(!wallet.tend().await);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
        let bet = &wallet.bets()[0];
        assert_eq!(
            (&bet.sizes[..], bet.entered_at),
            (&[gmx::units_of_size(12.0)][..], Some(80))
        );
    }

    #[tokio::test]
    async fn nothing_is_opened_twice_after_a_look_that_failed() {
        let wallet = Pretend::with_a_bet_and_its_stop(25).await;
        wallet.wants(-0.36);
        let changes = wallet.trader.book().changes(9).unwrap().len();
        let mut seen = wallet.trader.look(9).await.unwrap();
        let mut look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, 9)
            .await
            .unwrap();
        look.positions.clear();
        look.trouble = Some("the node does not answer".into());
        let look = Ok(look);
        assert!((wallet.trader)
            .count_bets(&mut seen, &look, &[], 9)
            .is_err());
        assert!(
            !wallet
                .trader
                .tend_positions(&mut seen, 9, look, false)
                .await
        );
        assert_eq!(wallet.trader.book().changes(9).unwrap().len(), changes);
        // An old wish does not make it larger than the rule wants.
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::open(18.0));
        assert!(!wallet.tend().await);
        let last = wallet.last();
        assert_eq!(last.state, Progress::Failed);
        assert!(last.why.unwrap().contains("wants less"));
    }

    #[tokio::test]
    async fn one_that_cannot_be_seen_leaves_no_other_without_its_stop() {
        let wallet = Pretend::with_a_bet(35).await;
        {
            // Another bet, in a coin that GMX does not show now.
            let mut book = wallet.trader.book();
            (book.ask_by_rule(("0xbb", "BTC", false), Change::open(9.0), now())).unwrap();
            let id = book.changes(1).unwrap()[0].id;
            (book.end_change(id, Progress::Failed, None, None, now())).unwrap();
            book.count_bet("0xbb", 9, (60, 9), 9).unwrap();
        }
        let look = async || {
            let mut seen = wallet.trader.look(9).await.unwrap();
            let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, 9).await;
            let mut look = look.unwrap();
            look.trouble = Some("the node does not answer".into());
            let look = Ok(look);
            let counted = wallet.trader.count_bets(&mut seen, &look, &[], 9).is_ok();
            assert!(!counted);
            (wallet.trader)
                .tend_positions(&mut seen, 9, look, counted)
                .await
        };
        assert!(look().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
        wallet.mined();
        wallet.chain().orders = vec![(ORDER, true)];
        // Nothing is made larger or smaller for a share of a value that nobody knows.
        wallet.wants(-0.1);
        assert!(!look().await);
        wallet.trader.to_cash().unwrap();
        assert!(look().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));

        // But a wish to close it is not for the one that the owner has put in its place.
        let sent = wallet.chain().sent.len();
        let id = wallet.last().id;
        {
            let book = wallet.trader.book();
            let waits = book.waiting().unwrap().unwrap();
            drop(book);
            (wallet.trader.book())
                .settle(&waits, End::Failed, 0.0, 9, None)
                .unwrap();
        }
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::Close(1.0));
        wallet.chain().bet_at = 75;
        assert!(!look().await);
        assert!(wallet.last().id > id && wallet.last().state == Progress::Failed);
        assert_eq!(wallet.chain().sent.len(), sent);
    }

    #[tokio::test]
    async fn what_gmx_refused_makes_nothing_of_the_owner_its_own() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.mined();
        wallet.executed();
        {
            // At the same moment the owner opens one that is as large.
            let mut chain = wallet.chain();
            chain.notes[0]["topics"][1] = hex(&crate::chain::keccak(b"OrderCancelled")).into();
            chain.bet = Some(35);
        }
        for _ in 0..3 {
            assert!(!wallet.tend().await, "{:?}", wallet.last());
        }
        assert_eq!(wallet.last().state, Progress::Failed);
        assert!(wallet.bets().is_empty());
        assert!(!wallet.trader.view().positions.unwrap()[0].by_rule);
        // Its dollars came back, so they count for no limit.
        assert_eq!(wallet.trader.book().bought_since(0).unwrap(), 0.0);
    }

    #[tokio::test]
    async fn dollars_that_no_keeper_took_count_for_no_limit() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.mined();
        (wallet.chain().opening, wallet.chain().cash) = (Some(35), 15_000_000);
        assert!(!wallet.tend().await);
        assert_eq!(wallet.trader.book().bought_since(0).unwrap(), 35.0);
        wallet.chain().time = 1_000;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "take back an order that GMX did not do");
        (wallet.chain().opening, wallet.chain().cash) = (None, 50_000_000);
        wallet.executed();
        {
            let mut chain = wallet.chain();
            let data = crate::gmx::tests::note(6, "reason", b"USER_INITIATED_CANCEL");
            let mut note = gmx_note("OrderCancelled", &data);
            note["blockNumber"] = chain.notes[0]["blockNumber"].clone();
            chain.notes = vec![note];
        }
        assert!(!wallet.tend().await);
        let last = wallet.last();
        assert_eq!(last.state, Progress::Failed, "{last:?}");
        assert!(last.why.unwrap().contains("in time"));
        assert_eq!(wallet.trader.book().bought_since(0).unwrap(), 0.0);
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty());
    }

    #[tokio::test]
    async fn a_node_that_forgets_what_happened_leaves_no_bet_without_its_stop() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.mined();
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.cash) = (Some(35), 15_000_000);
            (chain.block, chain.is_busy) = (chain.block + 1, true);
        }
        // Its size says what became of it, so its stop waits for no note.
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Done);
        assert!(wallet.problem().contains("could not find out"));
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
        assert_eq!(wallet.bets()[0].sizes, [gmx::units_of_size(35.0)]);

        // While the node answers, its notes say who opened what is there. So the search goes on.
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.mined();
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.cash) = (Some(35), 15_000_000);
            chain.block += 9 * DAY_OF_BLOCKS;
        }
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Placed);

        // One of another size says nothing, and nobody asks for ever.
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.mined();
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.cash) = (Some(20), 15_000_000);
            (chain.block, chain.is_busy) = (chain.block + 1, true);
        }
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Placed);
        wallet.asked_for_long();
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Ended);
    }

    #[tokio::test]
    async fn at_its_stop_a_bet_is_closed_and_neither_grows_nor_comes_back() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        wallet.wants(-1.0);
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::open(12.0));
        // Opened at $1,600, so its stop at $1,920 is behind.
        wallet.chain().entry = 1_600;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
        let before = wallet.trader.book().changes(2).unwrap().remove(1);
        assert_eq!(before.state, Progress::Failed);
        assert!(before.why.unwrap().contains("made safer first"));
        wallet.mined();
        {
            let mut chain = wallet.chain();
            chain.orders = Vec::new();
        }
        wallet.executed();
        wallet.ended(27).await;
        // The decision of this hour still wants one.
        for _ in 0..3 {
            assert!(!wallet.tend().await, "{:?}", wallet.last());
        }
        assert!(wallet.bets().is_empty());
        wallet.wants(-1.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
    }

    #[tokio::test]
    async fn a_stop_that_the_owner_removed_is_set_again() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        let key = wallet.bet_key().await;
        let removes = Change::RemoveStop;
        assert!(wallet.trader.change_position(&key, removes).await.is_ok());
        assert!(wallet.tend().await, "{}", wallet.problem());
        wallet.mined();
        {
            // GMX has done it, but the node does not say so.
            let mut chain = wallet.chain();
            (chain.block, chain.is_busy, chain.orders) = (chain.block + 1, true, Vec::new());
        }
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
    }

    #[tokio::test]
    async fn nothing_is_opened_while_a_stop_would_be_too_dear() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        // Enough ether for all of it, but the network is busy.
        (wallet.chain().ether, wallet.chain().base_fee) = (50_000_000_000_000_000, 90_000_000);
        assert!(!wallet.tend().await);
        assert!(wallet.problem().contains("busy"), "{}", wallet.problem());
        assert_eq!(wallet.last().state, Progress::Asked);
    }

    #[tokio::test]
    async fn an_old_decision_opens_nothing() {
        let wallet = Pretend::for_bets(true, 0.0).await;
        let hour = last_hour().unwrap();
        for (hours, opens) in [(1, false), (0, true)] {
            {
                let mut book = wallet.trader.book();
                (book.decide(
                    hour - TimeDelta::hours(hours),
                    &[("BTC", 0.0), ("ETH", -0.5)],
                ))
                .unwrap();
            }
            assert_eq!(wallet.tend().await, opens, "{}", wallet.problem());
        }
    }

    #[tokio::test]
    async fn a_little_missing_ether_holds_up_no_close() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        {
            // Less than a dollar below what it keeps, while the network is dear.
            let mut chain = wallet.chain();
            (chain.ether, chain.base_fee) = (900_000_000_000_000, 50_000_000);
        }
        wallet.wants(0.0);
        assert!(!wallet.tend().await);
        // Uniswap is not there in these tests, so it says that it wanted to ask it.
        assert!(wallet.problem().contains("change"), "{}", wallet.problem());
        assert_eq!(wallet.last().state, Progress::Asked);
    }

    #[tokio::test]
    async fn an_opening_is_over_also_without_its_receipt() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.mined();
        wallet.executed();
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.cash, chain.mines) = (Some(35), 15_000_000, false);
        }
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Done);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
    }

    #[tokio::test]
    async fn an_opening_without_a_receipt_is_found_in_gmxs_notes() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.chain().mines = false;
        let mut sent = wallet.trader.book().waiting().unwrap().unwrap();
        // Its number is used for some minutes.
        sent.nonce = 0;
        wallet.trader.known().used = Some((sent.id, now() - PATIENCE - 1_000));
        wallet.trader.book().note("block", 9).unwrap();
        assert!(wallet.trader.settle(&sent).await.is_err());
        assert_eq!(wallet.last().state, Progress::Asked);
        {
            let mut note = gmx_note("OrderCreated", &[]);
            (note["transactionHash"], note["blockNumber"]) =
                (sent.hash.clone().into(), "0x9".into());
            wallet.chain().notes = vec![note];
        }
        wallet.trader.settle(&sent).await.unwrap();
        assert_eq!(wallet.last().state, Progress::Placed);
        assert_eq!(wallet.last().order, Some(ORDER));

        // Without a note it did not get there: another transaction has its number.
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        (wallet.chain().mines, wallet.chain().block) = (false, 12);
        let mut sent = wallet.trader.book().waiting().unwrap().unwrap();
        sent.nonce = 0;
        wallet.trader.known().used = Some((sent.id, now() - PATIENCE_IF_USED - 1_000));
        wallet.trader.book().note("block", 15).unwrap();
        wallet.trader.settle(&sent).await.unwrap();
        assert_eq!(wallet.last().state, Progress::Failed);
        // If it did all the same, and only the node did not say so, its position is still known.
        let own = wallet.bets().remove(0);
        assert_eq!(own.sizes, [0, gmx::units_of_size(35.0)]);
        wallet.chain().block = 16;
        (wallet.chain().bet, wallet.chain().cash) = (Some(35), 15_000_000);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
        // And what was seen in a later block stays seen.
        let block: Option<u64> = wallet.trader.book().fact("block").unwrap();
        assert_eq!(block, Some(15));
    }

    #[tokio::test]
    async fn a_close_without_its_bet_is_taken_back() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        wallet.wants(0.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
        wallet.mined();
        {
            // The stop comes first, and no keeper cares for the close.
            let mut chain = wallet.chain();
            (chain.bet, chain.cash) = (None, 50_000_000);
            (chain.orders, chain.closing) = (Vec::new(), true);
        }
        assert!(!wallet.tend().await);
        wallet.chain().time = 1_000;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "take back an order that GMX did not do");
        assert_eq!(wallet.last().state, Progress::Placed);
        wallet.chain().closing = false;
        wallet.executed();
        assert!(!wallet.tend().await);
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty() && wallet.last().state != Progress::Placed);
    }

    #[tokio::test]
    async fn another_one_that_looks_the_same_is_the_owners() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await);
        assert_eq!(wallet.bets()[0].entered_at, Some(70));
        // The owner closed it, and opened it again while the program was down.
        wallet.chain().bet_at = 75;
        wallet.wants(0.0);
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty());
        assert!(!wallet.trader.view().positions.unwrap()[0].by_rule);
    }

    #[tokio::test]
    async fn it_closes_its_own_and_not_the_twin() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        // The same size, with ether behind it, and first in GMX's list.
        wallet.chain().twin = true;
        assert!(!wallet.tend().await);
        let own = wallet.bet_key().await;
        let positions = wallet.trader.view().positions.unwrap();
        let by_rule: Vec<bool> = positions.iter().map(|position| position.by_rule).collect();
        assert_eq!(by_rule, [false, true]);
        wallet.wants(0.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        let asked = wallet.last();
        assert_eq!((asked.change, asked.position), (Change::Close(1.0), own));
    }

    #[tokio::test]
    async fn what_the_owner_closes_stays_closed_for_this_hour() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        // A new hour that wants the same, and is not done yet.
        wallet.wants(-0.5);
        wallet.ended(35).await;
        let sent = wallet.chain().sent.len();
        for _ in 0..3 {
            assert!(!wallet.tend().await);
        }
        assert!(wallet.chain().sent.len() == sent && wallet.bets().is_empty());
        wallet.wants(-0.5);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(matches!(wallet.last().change, Change::Open { .. }));
    }

    #[tokio::test]
    async fn a_stop_that_is_too_far_or_stuck_is_set_again() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        // Nearer is as good.
        for stop in [2_400, 2_200] {
            wallet.chain().stop = stop;
            assert!(!wallet.tend().await);
        }
        wallet.chain().stop = 2_600;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));

        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        wallet.chain().frozen = true;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
    }

    #[tokio::test]
    async fn a_stop_that_cannot_be_set_holds_up_no_close() {
        let wallet = Pretend::with_a_bet(35).await;
        let key = wallet.bet_key().await;
        for _ in 0..3 {
            wallet.asks(&key, Change::Stop(2_400.0));
            let book = wallet.trader.book();
            let id = book.changes(1).unwrap()[0].id;
            (book.end_change(id, Progress::Failed, None, None, now())).unwrap();
        }
        assert!(!wallet.tend().await);
        assert!(wallet.problem().contains("so it waits"));
        wallet.wants(0.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
    }

    #[tokio::test]
    async fn without_the_owners_yes_it_bets_on_nothing() {
        let wallet = Pretend::for_bets(false, -0.5).await;
        assert!(!wallet.tend().await);
        assert!(wallet.chain().sent.is_empty() && wallet.bets().is_empty());
        assert!(!wallet.trader.view().may_bet);
        // Neither for a person who asks for it by its name.
        let open = Change::open(20.0);
        let answer = wallet.trader.change_position("0xaa", open).await;
        assert!(matches!(answer, Err(moments::No::Refused(why)) if why.contains("Only the rule")));
    }

    #[tokio::test]
    async fn a_bet_is_opened_gets_a_stop_and_ends_when_the_rule_turns() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        let asked = wallet.last();
        assert_eq!(
            (asked.change, asked.by_rule, asked.long),
            (Change::open(35.0), true, false)
        );
        assert_eq!(wallet.mined(), "bet $35.00 on ETH on GMX");
        {
            let mut chain = wallet.chain();
            (chain.opening, chain.cash) = (Some(35), 15_000_000);
        }
        // While GMX has the dollars, they still belong to the wallet, and nothing else is asked.
        assert!(!wallet.tend().await);
        let view = wallet.trader.view();
        assert!(
            (view.value - 70.0).abs() < 1e-6 && view.start == 70.0,
            "{view:?}"
        );
        assert_eq!(wallet.trader.book().changes(9).unwrap().len(), 1);

        {
            let mut chain = wallet.chain();
            (chain.opening, chain.bet) = (None, Some(35));
        }
        wallet.executed();
        assert!(!wallet.tend().await);
        assert_eq!(
            (wallet.last().state, wallet.last().paid),
            (Progress::Done, None)
        );

        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
        let position = &wallet.trader.view().positions.unwrap()[0];
        assert!(position.by_rule && !position.long);
        assert_eq!(wallet.bets()[0].sizes, [35 * 10u128.pow(30)]);
        wallet.mined();

        // It has what it wants, so it does nothing until the rule turns.
        (wallet.chain().orders, wallet.chain().stop) = (vec![(ORDER, true)], 2_400);
        wallet.wants(-0.45);
        wallet.trader.book().note_done("ETH").unwrap();
        for _ in 0..2 {
            wallet.tend().await;
        }
        wallet.wants(0.3);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
        wallet.mined();
        wallet.chain().bet = None;
        wallet.chain().orders.clear();
        assert!(!wallet.tend().await);
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty());
    }

    #[tokio::test]
    async fn a_bet_follows_its_share_only_when_it_is_far_off() {
        let wallet = Pretend::with_a_bet(35).await;
        // The stop comes first.
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
    }

    #[tokio::test]
    async fn what_somebody_changes_by_hand_is_left_alone() {
        let wallet = Pretend::with_a_bet(35).await;
        assert!(wallet.tend().await);
        wallet.mined();
        assert_eq!(wallet.bets().len(), 1);
        made_smaller(&wallet, [3; 32], [8; 32]).await;
        wallet.chain().bet = Some(30);
        wallet.chain().cash -= 15_000_000;
        wallet.wants(0.0);
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty());
        // It went to the owner with all that was in it. That is no loss.
        let view = wallet.trader.view();
        assert!((view.start - 35.0).abs() < 1e-6 && (view.value - 35.0).abs() < 1e-6);
        assert!(view.drawdown.abs() < 1e-6, "{view:?}");
        let position = &wallet.trader.view().positions.unwrap()[0];
        assert!(!position.by_rule);
        // The owner's position has the same name as a new bet would have.
        wallet.wants(-0.5);
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
    }

    #[tokio::test]
    async fn what_the_owner_opens_at_the_same_moment_is_not_taken_for_a_bet() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::open(35.0));
        // Before the program sent anything.
        wallet.chain().bet = Some(35);
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Failed);
        assert!(wallet.chain().sent.is_empty() && wallet.bets().is_empty());
        assert!(!wallet.trader.view().positions.unwrap()[0].by_rule);
    }

    #[tokio::test]
    async fn taking_back_the_yes_in_the_last_moment_is_heard() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        let mut sent = wallet.trader.book().waiting().unwrap().unwrap();
        wallet.mined();
        wallet.trader.allow_bets(false).unwrap();
        (sent.nonce, sent.hash) = (9, "0xbb".into());
        let late = wallet.trader.write_down(&sent, false).unwrap_err();
        assert!(
            late.to_string().contains("what it may do has changed"),
            "{late}"
        );
        assert_eq!(wallet.trader.book().waiting().unwrap(), None);
        // The same when it may borrow less than the order does.
        let wallet = Pretend::for_bets(true, -1.0).await;
        wallet.trader.set_leverage(25.0).unwrap();
        wallet.wants(-1.0);
        wallet.chain().ether = 1_500_000_000_000_000;
        assert!(wallet.tend().await);
        let sent = wallet.trader.book().waiting().unwrap().unwrap();
        let may = || {
            let book = wallet.trader.book();
            book.may_still(sent.change.unwrap()).unwrap()
        };
        assert!(may());
        for (times, is_heard) in [(24.0, false), (5.0, true), (1.0, true)] {
            wallet.trader.set_leverage(times).unwrap();
            // Nobody knows yet whether it still wants that much.
            assert!(!may(), "{times}");
            wallet.wants(-1.0);
            assert_eq!(may(), !is_heard, "{times}");
        }
    }

    #[tokio::test]
    async fn a_loss_is_seen_also_while_gmx_is_not() {
        let wallet = Pretend::with_a_bet(35).await;
        let trader = &wallet.trader;
        let block = wallet.chain().block;
        let mut seen = trader.look(block).await.unwrap();
        let blind = Err(anyhow::anyhow!("GMX does not answer"));
        assert!(trader.count_bets(&mut seen, &blind, &[], 9).is_err());
        let look = |seen: &Seen| {
            let mut losses = 2;
            trader.book().note("highest", 80.0).unwrap();
            let paid = Ok(Paid::default());
            trader.watch_blindly(seen, paid, &mut losses).unwrap();
            trader.book().stopped().unwrap().is_some()
        };
        assert!(!look(&seen));
        // Dollars that are on their way to GMX, or that the owner took out, are no loss.
        let mut other = seen;
        other.has.cash = 0;
        assert!(!look(&other));
        // Neither does money that comes in hide one.
        for more in [10_000, 1_000_000, 500_000_000] {
            (other.has.cash, other.prices[ETHER]) = (seen.has.cash + more, 3_600.0);
            assert!(look(&other));
            trader.book().resume(70.0).unwrap();
        }
        // The short loses more than the ether gains. But never more than is behind it.
        seen.prices[ETHER] = 8_000.0;
        assert!(!look(&seen));
        seen.prices[ETHER] = 3_600.0;
        assert!(look(&seen));
    }

    #[tokio::test]
    async fn a_bet_that_ended_unseen_loses_no_more_when_the_price_goes_on() {
        let wallet = Pretend::with_a_bet(35).await;
        assert!(wallet.tend().await);
        let trader = &wallet.trader;
        let blind = Err(anyhow::anyhow!("GMX does not answer"));
        let look = |seen: &Seen, paid: Result<Paid>| {
            let mut losses = 2;
            trader.book().note("highest", 80.0).unwrap();
            trader.watch_blindly(seen, paid, &mut losses).unwrap();
            let is_lost = trader.book().stopped().unwrap().is_some();
            trader.book().resume(70.0).unwrap();
            is_lost
        };
        // Its stop brought $28, and then the price went on. With the short it would be a loss.
        wallet.ended(28).await;
        let block = wallet.chain().block;
        let mut seen = trader.look(block).await.unwrap();
        seen.prices[ETHER] = 3_600.0;
        assert!(trader.count_bets(&mut seen, &blind, &[], 9).is_err());
        let paid = trader.paid_for_ended(&seen, false, block).await.unwrap();
        assert_eq!(paid, [None, brought(28.0)]);
        assert!(!look(&seen, Ok(paid)));
        assert!(look(&seen, Ok(Paid::default())));
        // While nobody says where dollars came from, as many as a bet can bring prove no loss.
        wallet.chain().is_busy = true;
        let unknown = trader.paid_for_ended(&seen, false, block).await;
        assert!(unknown.is_err() && !look(&seen, unknown));
        // A cent that somebody sends does not hide one: $15, $36 of ether and $7 in the short are left
        // of $80. The $28 of a stop do.
        for (cents, is_lost) in [(0, true), (1, true), (2_800, false)] {
            let mut other = seen;
            other.has.cash = seen.has.cash - 28_000_000 + cents * 10_000;
            let busy = Err(anyhow::anyhow!("busy"));
            assert_eq!(look(&other, busy), is_lost, "{cents}");
        }
    }

    #[tokio::test]
    async fn a_bet_that_only_got_smaller_is_not_over() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        wallet.ended(20).await;
        let last = wallet.chain().notes.len() - 1;
        let data = gmx_position(&from_hex(&wallet.bet_key().await).unwrap(), 14);
        wallet.chain().notes[last]["data"] = hex(&data).into();
        let block = wallet.chain().block;
        let seen = wallet.trader.look(block).await.unwrap();
        let paid = wallet.trader.paid_for_ended(&seen, false, block).await;
        assert!(paid.unwrap_err().to_string().contains("smaller"));
    }

    #[test]
    fn dollars_that_came_are_from_a_bet_that_is_over_or_from_nobody() {
        let bet = |brings: f64| {
            Some(Bet {
                key: [0; 32],
                long: false,
                units: 1,
                brings,
                price: 100.0,
                entry: None,
                per_dollar: -brings / 100.0,
            })
        };
        let bets = Bets {
            held: [bet(40.0), bet(20.0)],
            ..Bets::default()
        };
        let near = |came: f64, prices: AllPrices, best: f64| {
            let is = bets.at_best(came, &Bets::default(), &prices);
            assert!((is - best).abs() < 1e-9, "{is} and not {best}");
        };
        let same = [100.0; 2];
        // Without any, all of them are still there.
        near(0.0, same, 60.0);
        near(0.01, same, 60.0);
        // $30 are at most from the smaller one, which can have gained.
        near(30.0, same, 70.0);
        near(1_000.0, same, 90.0);
        // Both lose half of it, and one ended before that: at best the smaller one, with a gain.
        near(32.0, [150.0; 2], 50.0);
        near(0.01, [150.0; 2], 30.0);
        // The larger one can be seen, so the dollars are from the other.
        let mut now = Bets::default();
        now.held[0] = bets.held[0];
        assert!((bets.at_best(60.0, &now, &same) - 70.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn what_a_bet_brought_is_told_from_what_the_owner_takes_out_with_it() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        // The owner closes it for $33, and takes $10 out of the wallet before the next look.
        wallet.ended(33).await;
        wallet.chain().cash -= 10_000_000;
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!((view.value - 58.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 60.0).abs() < 1e-6, "{view:?}");
        assert!((view.drawdown - 2.0 / 70.0).abs() < 1e-6, "{view:?}");
    }

    #[tokio::test]
    async fn what_was_added_to_a_bet_since_the_last_count_is_no_gain() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        wallet.wants(-0.72);
        assert!(wallet.tend().await, "{}", wallet.problem());
        let Change::Open { dollars: more, .. } = wallet.last().change else {
            panic!("{:?}", wallet.last());
        };
        wallet.mined();
        // $12 more go into it, and all of it is stopped for $37 of $47, before the next look.
        assert_eq!(more, 12.0);
        wallet.executed();
        wallet.ended(37).await;
        wallet.chain().cash -= 12_000_000;
        // First nobody has written down whether the order was done. That is no reason to guess.
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!((view.value - 70.0).abs() < 1e-6, "{view:?}");
        assert!(wallet.trader.book().placed_changes().unwrap().is_empty());
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!((view.value - 60.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 70.0).abs() < 1e-6, "{view:?}");
        assert!((view.drawdown - 10.0 / 70.0).abs() < 1e-6, "{view:?}");
    }

    #[tokio::test]
    async fn what_gmx_liquidates_after_more_was_borrowed_for_it_is_lost_at_once() {
        for borrows in [true, false] {
            let wallet = Pretend::with_a_bet_and_its_stop(35).await;
            assert!(!wallet.tend().await, "{}", wallet.problem());
            wallet.wants(-0.72);
            assert!(wallet.tend().await, "{}", wallet.problem());
            wallet.mined();
            if borrows {
                let more = "UPDATE changes SET size = amount * ?1 WHERE kind = 'open'";
                wallet.trader.book().run(more, "27");
            }
            wallet.executed();
            wallet.ended(0).await;
            wallet.chain().cash -= 12_000_000;
            wallet.tend().await;
            wallet.tend().await;
            // Without borrowed money nobody can lose all of it so fast. Then the notes are not complete.
            let view = wallet.trader.view();
            let value = if borrows { 23.0 } else { 70.0 };
            assert!((view.value - value).abs() < 1e-6, "{view:?}");
            assert!((view.start - 70.0).abs() < 1e-6, "{view:?}");
        }
    }

    #[tokio::test]
    async fn nothing_is_opened_while_a_loss_is_looked_at_again() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        wallet.trader.book().note("highest", 100.0).unwrap();
        assert!(!wallet.tend().await);
        assert!(wallet.trader.book().changes(1).unwrap().is_empty());
        wallet.trader.book().note("highest", 80.0).unwrap();
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::open(35.0));
    }

    #[tokio::test]
    async fn a_bet_that_comes_and_goes_between_two_counts_is_counted() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        assert_eq!(wallet.last().change, Change::open(35.0));
        wallet.mined();
        (wallet.chain().opening, wallet.chain().cash) = (Some(35), 15_000_000);
        wallet.tend().await;
        assert!((wallet.trader.view().value - 70.0).abs() < 1e-6);
        // The $35 that waited become a bet, which is stopped for $20.
        wallet.chain().opening = None;
        wallet.executed();
        wallet.ended(20).await;
        wallet.tend().await;
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!((view.value - 55.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 70.0).abs() < 1e-6, "{view:?}");
    }

    #[tokio::test]
    async fn an_end_that_the_notes_do_not_show_in_full_is_not_guessed_at_once() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        // GMX paid in ether, which its notes about dollars do not show.
        wallet.ended(0).await;
        for _ in 0..3 {
            wallet.tend().await;
            assert!((wallet.trader.view().value - 70.0).abs() < 1e-6);
            assert_eq!(wallet.trader.book().stopped().unwrap(), None);
        }
        // After a while all that is missing counts as lost.
        let since = Instant::now().checked_sub(ASKS_FOR * 2).unwrap();
        wallet.doubt.lock().unwrap().unsure = Some(since);
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!((view.value - 35.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 70.0).abs() < 1e-6, "{view:?}");
        // The next one that ends is asked about anew.
        wallet.tend().await;
        assert!(wallet.doubt.lock().unwrap().unsure.is_none());
    }

    #[tokio::test]
    async fn a_position_that_the_owner_opens_after_a_bet_is_another_one() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        // It is stopped for $28. The owner opens the same, and closes it for as much.
        wallet.ended(28).await;
        wallet.ended(28).await;
        wallet.chain().cash -= 28_000_000;
        let block = wallet.chain().block;
        let seen = wallet.trader.look(block).await.unwrap();
        let paid = wallet.trader.paid_for_ended(&seen, false, block).await;
        assert_eq!(paid.unwrap(), [None, brought(28.0)]);
        // Or leaves it open, with $20 in it.
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.bet_at) = (Some(20), 95);
            chain.cash -= 20_000_000;
        }
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!(wallet.bets().is_empty());
        // $7 of $70 are lost, and $20 of the other $63 are the owner's.
        assert!((view.value - 43.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 50.0).abs() < 1e-6, "{view:?}");
        assert!((view.drawdown - 0.1).abs() < 1e-6, "{view:?}");
    }

    #[tokio::test]
    async fn dollars_of_a_refused_order_are_no_gain_when_its_bet_ends() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        wallet.wants(-0.72);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::open(12.0));
        wallet.mined();
        (wallet.chain().opening, wallet.chain().cash) = (Some(12), 3_000_000);
        wallet.tend().await;
        assert!((wallet.trader.view().value - 70.0).abs() < 1e-6);
        // The bet ends as it was, and GMX gives the $12 back.
        wallet.refused();
        wallet.ended(35).await;
        (wallet.chain().opening, wallet.chain().cash) = (None, 50_000_000);
        wallet.tend().await;
        assert!((wallet.trader.view().start - 70.0).abs() < 1e-6);
        assert_eq!(wallet.last().state, Progress::Failed);
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!(wallet.doubt.lock().unwrap().unsure.is_none());
        assert!((view.value - 70.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 70.0).abs() < 1e-6, "{view:?}");
        assert!((view.highest - 70.0).abs() < 1e-6, "{view:?}");
    }

    #[tokio::test]
    async fn an_end_that_the_notes_show_late_is_waited_for() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        // The owner closes it for $33 and takes $10 out. The node does not show the notes yet.
        wallet.ended(33).await;
        wallet.chain().cash -= 10_000_000;
        let notes = std::mem::take(&mut wallet.chain().notes);
        wallet.tend().await;
        assert!((wallet.trader.view().value - 70.0).abs() < 1e-6);
        wallet.chain().notes = notes;
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!((view.value - 58.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 60.0).abs() < 1e-6, "{view:?}");
    }

    #[tokio::test]
    async fn what_nobody_can_say_about_dollars_that_waited_counts_as_lost_in_the_end() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.mined();
        (wallet.chain().opening, wallet.chain().cash) = (Some(35), 15_000_000);
        wallet.tend().await;
        // They become a bet that is stopped for $20, and the node refuses every search.
        wallet.chain().opening = None;
        wallet.ended(20).await;
        wallet.chain().is_busy = true;
        wallet.tend().await;
        assert!((wallet.trader.view().value - 70.0).abs() < 1e-6);
        let since = Instant::now().checked_sub(ASKS_FOR * 2).unwrap();
        wallet.doubt.lock().unwrap().unsure = Some(since);
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!((view.value - 55.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 70.0).abs() < 1e-6, "{view:?}");
        // The next one gets as much time.
        assert!(wallet.doubt.lock().unwrap().unsure.is_none());
    }

    #[tokio::test]
    async fn nothing_is_opened_while_nobody_knows_what_the_wallet_has() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        let trader = &wallet.trader;
        let key = wallet.bet_key().await;
        (trader.book())
            .ask_by_rule((&key, "ETH", false), Change::open(20.0), now())
            .unwrap();
        let seen = trader.look(9).await.unwrap();
        for counted in [false, true] {
            let look = gmx::look(&trader.node, trader.me, &seen.prices, 9).await;
            let look = look.unwrap();
            let sent = trader.next_change(&look, &seen, counted).await.unwrap();
            assert_eq!(sent, counted);
        }
    }

    #[tokio::test]
    async fn a_bet_that_somebody_took_is_no_loss_when_it_has_to_count_again() {
        let mut wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        // The node shows the position, but refuses to search for notes. Then the program crashes.
        {
            let mut chain = wallet.chain();
            (chain.taken_out, chain.is_busy) = (15_000_000, true);
            chain.block += 1;
        }
        wallet.tend().await;
        assert!(wallet.bets().is_empty());
        assert!((wallet.trader.view().start - 70.0).abs() < 1e-6);
        wallet.restart(true);
        wallet.chain().is_busy = false;
        for _ in 0..2 {
            wallet.tend().await;
            let view = wallet.trader.view();
            assert!((view.value - 35.0).abs() < 1e-6, "{view:?}");
            assert!((view.start - 35.0).abs() < 1e-6, "{view:?}");
            assert!(view.drawdown.abs() < 1e-6, "{view:?}");
        }
        let taken: Option<String> = wallet.trader.book().fact("taken").unwrap();
        assert_eq!(taken.as_deref(), Some(""));
    }

    #[tokio::test]
    async fn dollars_that_waited_are_in_a_bet_that_ended_while_gmx_cannot_be_seen() {
        let bet = Some(Bet {
            key: [0; 32],
            long: false,
            units: 1,
            brings: 20.0,
            price: 2_000.0,
            entry: None,
            per_dollar: -0.01,
        });
        let waits = [0.0, 35.0];
        for (held, with_waits, left) in [(None, true, 0.0), (bet, false, 35.0)] {
            let ended = Ended {
                brought: 18.0,
                with_waits,
            };
            let mut bets = Bets {
                held: [None, held],
                waits,
                ..Bets::default()
            };
            assert_eq!(bets.take_ended(&[None, Some(ended)]), Some(18.0));
            assert_eq!(bets.value(&[0.0, 2_000.0]), left);
        }
        // With a bet that was there before, the order can be in it or not. So nobody knows.
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        wallet.wants(-0.72);
        assert!(wallet.tend().await, "{}", wallet.problem());
        wallet.mined();
        (wallet.chain().opening, wallet.chain().cash) = (Some(12), 3_000_000);
        wallet.tend().await;
        wallet.chain().opening = None;
        wallet.ended(28).await;
        let block = wallet.chain().block;
        let seen = wallet.trader.look(block).await.unwrap();
        let paid = |counted| wallet.trader.paid_for_ended(&seen, counted, block);
        assert!(paid(false).await.unwrap_err().to_string().contains("added"));
        // Until somebody knows what became of the order.
        assert!(paid(true).await.unwrap_err().to_string().contains("added"));
    }

    #[tokio::test]
    async fn whoever_takes_dollars_out_of_a_bet_takes_it_over() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.bets()[0].deposit, Some(35_000_000));
        wallet.chain().taken_out = 15_000_000;
        wallet.wants(0.0);
        // It is neither closed nor changed any more.
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty());
        assert!(!wallet.trader.view().positions.unwrap()[0].by_rule);
    }

    #[tokio::test]
    async fn a_bet_that_the_owner_makes_smaller_is_theirs_at_once() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        // GMX pays $15 for a part of it, and says that $20 are left.
        let key = from_hex(&wallet.bet_key().await).unwrap();
        wallet.ended(15).await;
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.orders) = (Some(20), vec![(ORDER, true)]);
            chain.notes.last_mut().unwrap()["data"] = hex(&gmx_position(&key, 20)).into();
        }
        wallet.tend().await;
        assert!(wallet.doubt.lock().unwrap().unsure.is_none());
        let view = wallet.trader.view();
        assert!(wallet.bets().is_empty());
        assert!((view.value - 50.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 50.0).abs() < 1e-6, "{view:?}");
        assert!(view.drawdown.abs() < 1e-6, "{view:?}");
    }

    #[tokio::test]
    async fn stopping_and_taking_back_the_yes_both_close_it() {
        for stops in [true, false] {
            let wallet = Pretend::with_a_bet(35).await;
            assert!(wallet.tend().await);
            wallet.mined();
            wallet.chain().orders = vec![(ORDER, true)];
            if stops {
                wallet.trader.to_cash().unwrap();
            } else {
                wallet.trader.allow_bets(false).unwrap();
            }
            assert!(wallet.tend().await, "{}", wallet.problem());
            assert_eq!(wallet.last().change, Change::Close(1.0));
        }
    }

    #[tokio::test]
    async fn a_stop_before_the_order_is_sent_is_heard() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        (wallet.trader.book())
            .ask_by_rule(("0xaa", "ETH", false), Change::open(20.0), now())
            .unwrap();
        wallet.trader.to_cash().unwrap();
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Failed);
        assert!(wallet.chain().sent.is_empty());
    }

    #[tokio::test]
    async fn money_of_the_owner_is_told_from_the_costs_of_a_bet() {
        let wallet = Pretend::with_a_bet(35).await;
        let view = wallet.trader.view();
        assert!((view.value - 70.0).abs() < 1e-6, "{view:?}");
        assert!((view.start - 70.0).abs() < 1e-6, "{view:?}");
        // The owner takes out $6 while a stop is set, which costs $0.50.
        assert!(wallet.tend().await);
        wallet.mined();
        {
            let mut chain = wallet.chain();
            (chain.orders, chain.cash) = (vec![(ORDER, true)], chain.cash - 6_500_000);
        }
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!((view.start - 63.5).abs() < 1e-6, "{view:?}");
        // The stop is reached in a jump of the price. That is a loss, and nobody took it out.
        {
            let mut chain = wallet.chain();
            chain.orders = Vec::new();
        }
        wallet.ended(25).await;
        wallet.tend().await;
        let view = wallet.trader.view();
        assert!(
            (view.start - 63.5).abs() < 1e-6 && view.value < 54.0,
            "{view:?}"
        );
        wallet.chain().cash += 100_000_000;
        wallet.tend().await;
        assert!((wallet.trader.view().start - 163.5).abs() < 1e-6);
    }

    #[tokio::test]
    async fn an_order_that_is_refused_before_the_next_look_moves_no_money() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.mined();
        {
            let mut chain = wallet.chain();
            chain.block += 1;
            // GMX's keeper has taken a part of its fee, and the dollars are back.
            chain.ether -= 200_000_000_000_000;
            let mut note = gmx_note("OrderCancelled", &[]);
            note["blockNumber"] = format!("{:#x}", chain.block).into();
            chain.notes = vec![note];
        }
        // It counts once it is written down what became of the order.
        assert!(!wallet.tend().await);
        assert_eq!(wallet.trader.view().value, 70.0);
        assert!(!wallet.tend().await);
        let view = wallet.trader.view();
        assert!(view.start == 70.0 && view.value < 69.7, "{view:?}");
    }

    #[tokio::test]
    async fn three_failures_make_it_wait() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        for _ in 0..3 {
            let mut book = wallet.trader.book();
            (book.ask_by_rule(("0xaa", "ETH", false), Change::open(20.0), now())).unwrap();
            let id = book.changes(1).unwrap()[0].id;
            (book.end_change(id, Progress::Failed, None, None, now())).unwrap();
        }
        assert!(!wallet.tend().await);
        assert!(
            wallet.problem().contains("so it waits"),
            "{}",
            wallet.problem()
        );
        assert!(wallet.chain().sent.is_empty());
    }

    #[tokio::test]
    async fn ether_for_the_orders_is_bought_first() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        // $1 of ether, and the coins of the rule are enough to fill it up.
        (wallet.chain().ether, wallet.chain().coins) = (500_000_000_000_000, 0);
        wallet.wants(-0.5);
        assert!(!wallet.tend().await);
        // Uniswap is not there in these tests, so it says that it wanted to ask it.
        assert!(wallet.problem().contains("change"), "{}", wallet.problem());
        wallet.chain().coins = 1_000_000_000_000_000;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "get ether ready for an order on GMX");
    }

    // ── With borrowed money ───────────────────────────────────────────────────

    /// The key of a long one of the program.
    async fn long_key(wallet: &Pretend) -> String {
        let seen = wallet.trader.look(9).await.unwrap();
        hex(&wallet.trader.opening(ETHER, true, (1.0, 1.0), &seen).key())
    }

    /// The rule wants ether for 1.5 times the $70. $43.33 of that are on GMX, with $5.33 behind it.
    async fn with_a_long(times: f64) -> Pretend {
        let wallet = Pretend::for_bets(false, 1.0).await;
        wallet.trader.set_leverage(times).unwrap();
        wallet.wants(1.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        let asked = wallet.last();
        assert!(asked.long && asked.by_rule);
        assert_eq!(asked.position, long_key(&wallet).await);
        wallet.mined();
        wallet.executed();
        let Change::Open { dollars, size } = asked.change else {
            panic!("{asked:?}")
        };
        {
            let mut chain = wallet.chain();
            let behind = USDC.units(dollars);
            (chain.bet, chain.behind, chain.long) = (Some(size as u128), Some(behind), true);
            chain.cash -= behind;
            chain.stop = 1_889;
        }
        // GMX's size is a whole number here.
        let whole = (size as u128).to_string();
        let changes = "UPDATE changes SET size = CAST(?1 AS REAL)";
        let book = wallet.trader.book();
        book.run(changes, &whole);
        drop(book);
        wallet
    }

    #[tokio::test]
    async fn more_than_the_wallet_is_a_long_with_little_behind_it_and_a_near_stop() {
        let wallet = with_a_long(1.5).await;
        assert!(wallet.bets()[0].borrowed);
        let Change::Open { dollars, size } = wallet.last().change else {
            panic!("no opening")
        };
        assert!(
            (dollars - 5.24).abs() < 0.01 && size == 42.0,
            "{dollars} {size}"
        );
        assert!(!wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().state, Progress::Done);
        assert_eq!(wallet.bets()[0].sizes, [gmx::units_of_size(42.0)]);
        // GMX closes it at 1,795.7. The stop is at 60% of the way there, and not at 1,600.
        assert!(wallet.tend().await, "{}", wallet.problem());
        let Change::Stop(stop) = wallet.last().change else {
            panic!("no stop")
        };
        assert!((stop - 1_878.9).abs() < 1.0, "{stop}");
        assert_eq!(wallet.trader.view().leverage, 1.5);
        // Its value is what is behind it, and the rest of the wallet.
        assert!((wallet.trader.view().value - 70.0).abs() < 0.01);
        let held = &wallet.trader.view().held[ETHER];
        assert!(
            (held.share - (20.0 + 42.0) / 70.0).abs() < 0.001,
            "{held:?}"
        );
    }

    #[tokio::test]
    async fn nothing_is_borrowed_before_the_owner_says_so() {
        let wallet = Pretend::for_bets(true, 1.0).await;
        assert!(!wallet.tend().await && wallet.chain().sent.is_empty());
        for wrong in [0.5, 25.5, f64::NAN] {
            assert!(wallet.trader.set_leverage(wrong).is_err());
        }
        assert_eq!(wallet.trader.view().leverage, 1.0);
        // Shorts need their own yes, also with borrowed money.
        let wallet = Pretend::for_bets(false, -1.0).await;
        wallet.trader.set_leverage(25.0).unwrap();
        wallet.wants(-1.0);
        assert!(!wallet.tend().await && wallet.chain().sent.is_empty());
    }

    #[tokio::test]
    async fn a_short_can_be_larger_than_the_wallet_too() {
        let wallet = Pretend::for_bets(true, -1.0).await;
        wallet.trader.set_leverage(25.0).unwrap();
        wallet.wants(-1.0);
        // The ether is sold first.
        wallet.chain().ether = 1_500_000_000_000_000;
        assert!(wallet.tend().await, "{}", wallet.problem());
        let asked = wallet.last();
        let Change::Open { dollars, size } = asked.change else {
            panic!("{asked:?}")
        };
        // $47 of the $50 are free, and carry all that it may: 25 times $53, less what it costs.
        assert!(!asked.long && dollars <= 47.0, "{asked:?}");
        let most = 53.0 * 25.0;
        assert!(size > most * 0.95 && size < most * 0.98, "{size}");
    }

    #[tokio::test]
    async fn taking_the_leverage_back_closes_what_it_opened() {
        let wallet = with_a_long(1.5).await;
        assert!(!wallet.tend().await);
        wallet.trader.book().note_done("ETH").unwrap();
        wallet.trader.set_leverage(1.0).unwrap();
        wallet.wants(1.0);
        wallet.trader.book().note_done("ETH").unwrap();
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));

        // And a short that borrowed more than it may now.
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await);
        wallet.trader.set_leverage(2.0).unwrap();
        let of = |behind: u128| {
            wallet.chain().behind = Some(behind);
            let key = wallet.bets()[0].position.clone();
            let size = gmx::units_of_size(35.0);
            let mut book = wallet.trader.book();
            book.count_bet(&key, size, (70, behind), 9).unwrap();
            book.decide(last_hour().unwrap(), &[("ETH", -0.25)])
                .unwrap();
        };
        of(4_500_000);
        wallet.chain().cash += 30_500_000;
        wallet.chain().stop = 2_050;
        assert!(!wallet.tend().await, "{:?}", wallet.last());
        wallet.trader.set_leverage(1.0).unwrap();
        of(4_500_000);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
    }

    #[tokio::test]
    async fn back_at_one_time_nothing_stays_borrowed() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await);
        wallet.wants(-0.5);
        wallet.trader.book().note_done("ETH").unwrap();
        // What it costs to hold, for one that never borrowed.
        let of = |behind: u128| {
            wallet.chain().behind = Some(behind);
            let (key, size) = (wallet.bets()[0].position.clone(), gmx::units_of_size(35.0));
            let book = wallet.trader.book();
            book.count_bet(&key, size, (70, behind), 9).unwrap();
        };
        of(30_000_000);
        assert!(!wallet.tend().await, "{:?}", wallet.last());
        assert!(!wallet.bets()[0].borrowed);
        assert!(!wallet.trader.view().positions.unwrap()[0].borrows);
        let borrowed = "UPDATE changes SET size = amount + ?1 WHERE kind = 'open'";
        wallet.trader.book().run(borrowed, "0.5");
        of(34_000_000);
        assert!(!wallet.tend().await, "{:?}", wallet.last());
        of(30_000_000);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
        assert!(wallet.trader.view().positions.unwrap()[0].borrows);
    }

    /// A wallet that wants a short of $35, whose transaction never got to the chain.
    async fn with_a_lost_opening() -> Pretend {
        let wallet = Pretend::for_bets(true, -0.5).await;
        wallet.chain().loses = true;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::open(35.0));

        assert!(wallet.chain().sent.is_empty() && wallet.chain().lost.len() == 3);
        wallet.chain().loses = false;
        wallet
    }

    impl Pretend {
        /// What waits, after a look at what became of it.
        async fn settles(&self) -> Option<Sent> {
            let waits = self.trader.book().waiting().unwrap().expect("one");
            self.trader.settle(&waits).await.unwrap();
            self.trader.book().waiting().unwrap()
        }

        /// As if all that waits had been signed this long ago.
        fn ages(&self, by: i64) {
            let at = (now() - by).to_string();
            self.trader.book().run("UPDATE sent SET at = ?1", &at);
            let change = "UPDATE changes SET asked_at = ?1, ended_at = ended_at - ended_at + ?1";
            self.trader.book().run(change, &at);
        }

        fn first_signed(&self) -> String {
            let waits = self.trader.book().waiting().unwrap();
            waits.expect("one").raw
        }
    }

    #[tokio::test]
    async fn an_opening_that_the_owner_does_not_allow_any_more_is_taken_back() {
        let wallet = with_a_lost_opening().await;
        let opening = wallet.first_signed();
        wallet.trader.allow_bets(false).unwrap();
        let waits = wallet.settles().await.expect("both can still come");
        // Only the one that does nothing is sent, with the same number.
        assert_eq!(wallet.chain().sent, [waits.instead[0].raw.clone()]);
        let me = wallet.trader.me;
        let nothing = Transaction {
            nonce: waits.nonce,
            gas: 0x10_0000 + 0x10_0000 / 3,
            max_fee: wallet.chain().base_fee * 2,
            action: Action {
                to: me,
                value: 0,
                data: Vec::new(),
            },
        };
        let nothing = nothing.sign(&wallet.trader.key).unwrap();
        assert_eq!(waits.instead[0].raw, nothing.raw);
        assert_ne!(waits.instead[0].raw, opening);
        assert!(wallet.trader.book().bought_since(0).unwrap() > 0.0);
        assert!(wallet.settles().await.is_none());
        let last = wallet.last();
        assert_eq!(last.state, Progress::Failed);
        assert!(last.why.unwrap().contains("never will"));
        assert_eq!(wallet.trader.book().bought_since(0).unwrap(), 0.0);
        assert_eq!(wallet.trader.book().next_nonce().unwrap(), waits.nonce + 1);
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty());
        assert!((wallet.trader.view().start - 70.0).abs() < 0.01);
        // What the owner opens there afterwards is theirs, also when it is as large.
        wallet.chain().bet = Some(35);
        wallet.chain().cash -= 35_000_000;
        assert!(!wallet.tend().await);
        assert!(!wallet.trader.view().positions.unwrap()[0].by_rule);
    }

    #[tokio::test]
    async fn one_that_is_being_taken_back_is_not_sent_again_after_another_yes() {
        let wallet = with_a_lost_opening().await;
        let opening = wallet.first_signed();
        wallet.trader.allow_bets(false).unwrap();
        wallet.chain().loses = true;
        assert!(wallet.settles().await.is_some());
        wallet.chain().loses = false;
        wallet.trader.allow_bets(true).unwrap();
        wallet.wants(-0.5);
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        assert!(wallet.trader.book().may_send(&waits).unwrap());
        wallet.settles().await;
        assert!(!wallet.chain().sent.contains(&opening));
        assert!(wallet.chain().sent.contains(&waits.instead[0].raw));
    }

    #[tokio::test]
    async fn an_opening_is_sent_only_once() {
        for (age, waits) in [(LASTS - 9_000, true), (LASTS + 1_000, false)] {
            let wallet = with_a_lost_opening().await;
            let opening = wallet.first_signed();
            wallet.ages(age);
            let sent = wallet.settles().await.unwrap();
            assert!(!wallet.chain().sent.contains(&opening));
            assert_eq!(sent.instead.is_empty(), waits);
        }
        // An order that makes a position safer is for the prices of then too.
        for (age, waits) in [(LASTS - 9_000, true), (LASTS + 1_000, false)] {
            let wallet = Pretend::with_a_bet(35).await;
            wallet.chain().loses = true;
            assert!(wallet.tend().await, "{}", wallet.problem());
            wallet.chain().loses = false;
            let (stop, before) = (wallet.first_signed(), wallet.chain().sent.len());
            wallet.ages(age);
            let sent = wallet.settles().await.unwrap();
            assert!(!wallet.chain().sent[before..].contains(&stop));
            assert_eq!(sent.instead.is_empty(), waits);
        }
    }

    #[tokio::test]
    async fn an_opening_that_was_faster_than_what_takes_it_back_is_looked_after() {
        let mut wallet = with_a_lost_opening().await;
        let opening = wallet.first_signed();
        wallet.trader.to_cash().unwrap();
        // What takes it back gets lost too, and the program comes back after a crash.
        wallet.chain().loses = true;
        assert!(wallet.settles().await.is_some());
        wallet.restart(true);
        assert!(wallet.chain().sent.is_empty());
        {
            let mut chain = wallet.chain();
            (chain.sent, chain.makes_orders, chain.loses) = (vec![opening], true, false);
        }
        assert!(wallet.settles().await.is_none());
        let last = wallet.last();
        assert_eq!((last.state, last.order), (Progress::Placed, Some(ORDER)));
        wallet.executed();
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.cash, chain.stop) = (Some(35), chain.cash - 35_000_000, 2_400);
        }
        // It knows it, and closes it, because the owner wants cash.
        wallet.tend().await;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
        assert!(wallet.trader.view().positions.unwrap()[0].by_rule);
    }

    #[tokio::test]
    async fn what_takes_one_back_is_signed_again_when_the_network_costs_more() {
        let wallet = with_a_lost_opening().await;
        wallet.trader.allow_bets(false).unwrap();
        wallet.chain().loses = true;
        let first = wallet.settles().await.unwrap().instead;

        assert_eq!(wallet.settles().await.unwrap().instead, first);
        wallet.chain().base_fee *= 2;
        assert_eq!(wallet.settles().await.unwrap().instead, first);
        // It offers twice as much as it costs, and now that is not enough any more.
        wallet.chain().base_fee += 2;
        let both = wallet.settles().await.unwrap().instead;
        assert_eq!((both.len(), &both[0].hash), (2, &first[0].hash));
        // Any of them will do.
        wallet.chain().sent = vec![both[1].raw.clone()];
        assert!(wallet.settles().await.is_none());
        assert_eq!(wallet.last().state, Progress::Failed);
    }

    #[tokio::test]
    async fn what_takes_one_back_offers_no_more_than_the_wallet_has() {
        let wallet = with_a_lost_opening().await;
        wallet.trader.allow_bets(false).unwrap();
        wallet.chain().loses = true;
        let first = wallet.settles().await.unwrap().instead;
        let most = |one: &Instead| u128::from(one.gas) * one.max_fee;
        // The network was dear when it was signed, and the chain would never take it now.
        wallet.chain().ether = most(&first[0]) / 4 * 3;
        let both = wallet.settles().await.unwrap().instead;
        assert_eq!(both.len(), 2);
        assert!(most(&both[1]) <= wallet.chain().ether);
        assert!(both[1].max_fee >= wallet.chain().base_fee);
        assert_eq!(wallet.settles().await.unwrap().instead, both);

        wallet.chain().ether = most(&first[0]) / 3;
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        let error = wallet.trader.settle(&waits).await.unwrap_err();
        assert!(error.to_string().contains("too little ether"), "{error}");
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        assert_eq!(waits.instead, both);
    }

    #[tokio::test]
    async fn one_that_waits_for_long_is_a_problem_whatever_the_node_says() {
        let wallet = with_a_lost_opening().await;
        wallet.ages(PATIENCE + 1_000);
        wallet.chain().mines = false;
        // It takes what takes it back, and the chain never has it.
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        let count = wallet.chain().sent.len();
        let error = wallet.trader.settle(&waits).await.unwrap_err();
        assert!(
            error.to_string().contains("nothing takes it back"),
            "{error}"
        );
        assert_eq!(wallet.chain().sent.len(), count + 1);
    }

    #[tokio::test]
    async fn a_node_that_takes_long_gets_no_opening_later() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        {
            let mut chain = wallet.chain();
            (chain.loses, chain.slow) = (true, Duration::from_millis(TRIES_FOR as u64 - 500));
        }
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.chain().lost.len(), 1);
    }

    #[tokio::test]
    async fn a_number_that_the_owner_has_used_holds_up_nothing() {
        let wallet = with_a_lost_opening().await;
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        wallet.trader.book().note("block", 3).unwrap();
        let uses = |hash: &str| {
            let mut chain = wallet.chain();
            chain.sent = vec!["0x00".into()];
            chain.last = Some((7, hash.to_owned()));
        };
        uses(&hex(&[0xab; 32]));
        assert!(wallet.settles().await.is_some());
        wallet.trader.known().used = Some((waits.id, now() - LASTS - 1_000));
        // If it was this one, the node will still find its receipt.
        uses(&waits.hash);
        assert!(wallet.settles().await.is_some());
        // That says nothing at all.
        uses("0xab");
        let error = wallet.trader.settle(&waits).await.unwrap_err();
        assert!(error.to_string().contains("without its name"), "{error}");
        uses(&hex(&[0xab; 32]));
        assert!(wallet.settles().await.is_none());
        assert_eq!(wallet.last().state, Progress::Failed);
        assert_eq!(wallet.trader.book().bought_since(0).unwrap(), 0.0);
    }

    #[tokio::test]
    async fn a_receipt_that_leaves_out_the_order_is_asked_for_again() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await, "{}", wallet.problem());
        // It says that dollars moved, and nothing of the order.
        assert!(wallet.settles().await.is_some());
        assert!(wallet.trader.book().bought_since(0).unwrap() > 0.0);
        wallet.chain().makes_orders = true;
        assert!(wallet.settles().await.is_none());
        assert_eq!(wallet.last().state, Progress::Placed);
    }

    #[tokio::test]
    async fn while_one_waits_a_program_that_only_watches_decides_nothing() {
        let mut wallet = Pretend::for_bets(true, -0.5).await;
        wallet.chain().mines = false;
        assert!(wallet.tend().await, "{}", wallet.problem());
        wallet.restart(false);
        {
            // The position is there already, and the node does not say by which transaction.
            let mut chain = wallet.chain();
            (chain.sent, chain.bet, chain.cash) = (Vec::new(), Some(35), 15_000_000);
        }
        for _ in 0..3 {
            wallet.trader.step(&mut Doubt::default()).await.unwrap();
        }
        assert_eq!(wallet.bets().len(), 1);
        assert_eq!(wallet.last().state, Progress::Asked);
        assert!(wallet.chain().sent.is_empty());
    }

    #[tokio::test]
    async fn a_change_of_its_stop_holds_up_no_end() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        let key = wallet.bet_key().await;
        wallet.placed_at(Change::RemoveStop, &key, 5);
        // A part has to wait for it.
        wallet.wants(-0.2);
        assert!(!wallet.tend().await, "{:?}", wallet.last());
        wallet.trader.to_cash().unwrap();
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));

        // The same for one that was only asked for yet, by the owner or by the rule.
        for (by_rule, change) in [
            (false, Change::TakeProfit(1_500.0)),
            (true, Change::Stop(2_400.0)),
        ] {
            let wallet = Pretend::with_a_bet(35).await;
            let key = wallet.bet_key().await;
            if by_rule {
                wallet.asks(&key, change);
            } else {
                let book = wallet.trader.book();
                let of = (key.as_str(), "ETH", false);
                book.ask_change(of, change, now()).unwrap();
            }
            wallet.trader.to_cash().unwrap();
            assert!(wallet.tend().await, "{}", wallet.problem());
            assert_eq!(wallet.last().change, Change::Close(1.0));
            let before = wallet.trader.book().changes(2).unwrap().remove(1);
            assert_eq!((before.change, before.state), (change, Progress::Failed));
        }
    }

    #[tokio::test]
    async fn a_new_one_gets_its_stop_before_anything_else_is_done() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await, "{}", wallet.problem());
        wallet.mined();
        wallet.executed();
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.cash, chain.stop) = (Some(35), 15_000_000, 2_400);
        }
        let mut doubt = Doubt::default();
        assert_eq!(wallet.trader.step(&mut doubt).await.unwrap(), SOON);
        assert_eq!(wallet.last().state, Progress::Done);
        assert_eq!(wallet.trader.step(&mut doubt).await.unwrap(), SOON);
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
    }

    /// As if this had failed so many times in the last minute.
    fn fails(wallet: &Pretend, times: usize, why: &str) {
        for _ in 0..times {
            let sent = "INSERT INTO sent (at, why, value, nonce, hash, raw, state)
                        VALUES (?1, 'a test', 0, 0, '', '', 'replaced')";
            (wallet.trader.book()).run(sent, &(now() - 60_000).to_string());
            (wallet.trader.book()).run("UPDATE sent SET why = ?1 WHERE why = 'a test'", why);
        }
    }

    #[tokio::test]
    async fn what_makes_an_order_ready_does_not_hold_up_everything_for_ever() {
        let why = "get ether ready for a change on GMX";
        for (times, is_sent) in [(2, true), (3, false)] {
            let wallet = Pretend::with_a_bet_and_its_stop(35).await;
            assert!(!wallet.tend().await, "{}", wallet.problem());
            {
                let mut chain = wallet.chain();
                (chain.ether, chain.coins) = (LOW_ETHER / 2, KEEP_ETHER * 2);
            }
            wallet.trader.to_cash().unwrap();
            fails(&wallet, times, why);
            assert_eq!(wallet.tend().await, is_sent, "{}", wallet.problem());
            assert_eq!(wallet.problem().contains(why), !is_sent);
        }
    }

    #[tokio::test]
    async fn what_an_order_may_need_is_kept_also_for_the_owners_positions() {
        for (bet, is_kept) in [(None, false), (Some(35), true)] {
            let wallet = Pretend::for_bets(false, 0.0).await;
            (wallet.chain().bet, wallet.chain().ether) = (bet, 3 * KEEP_ETHER);
            wallet.tend().await;
            let positions = wallet.trader.view().positions.unwrap();
            assert_eq!(positions.len(), bet.iter().len());
            let seen = wallet.trader.look(9).await.unwrap();
            assert!(seen.bets.is_empty());
            assert_eq!(wallet.trader.prepare(&seen).is_none(), is_kept);
        }
    }

    #[tokio::test]
    async fn what_failed_before_the_owner_wants_cash_holds_up_no_sale() {
        let wallet = Pretend::for_bets(false, 0.0).await;
        (wallet.chain().coins, wallet.chain().ether) = (20_000_000_000_000_000, KEEP_ETHER);
        fails(&wallet, 3, "let Uniswap take the USDC of the next swap");
        wallet.trader.to_cash().unwrap();
        let fails_with = async || {
            let step = wallet.trader.step(&mut Doubt::default()).await;
            step.unwrap_err().to_string()
        };
        // It gets as far as Uniswap, which is not there.
        let why = fails_with().await;
        assert!(why.contains("Uniswap pays"), "{why}");
        // One for GMX does not count either, and its own do.
        (wallet.trader.book()).run("UPDATE facts SET value = ?1 WHERE name = 'stopped_at'", "1");
        assert!(fails_with().await.contains("3 transactions failed"));
        (wallet.trader.book()).run("UPDATE sent SET why = ?1", "let GMX take the dollars");
        let why = fails_with().await;
        assert!(why.contains("Uniswap pays"), "{why}");
    }

    #[tokio::test]
    async fn a_receipt_of_another_transaction_says_nothing() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        wallet.chain().makes_orders = true;
        assert!(wallet.tend().await, "{}", wallet.problem());
        wallet.chain().mixes_up = true;
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        let error = wallet.trader.settle(&waits).await.unwrap_err();
        assert!(error.to_string().contains("another transaction"), "{error}");
        wallet.chain().mixes_up = false;
        assert!(wallet.settles().await.is_none());
    }

    #[tokio::test]
    async fn nothing_is_sent_while_its_number_is_used_and_nobody_knows_by_what() {
        let wallet = with_a_lost_opening().await;
        wallet.trader.allow_bets(false).unwrap();
        // The node counts something, and has no receipt.
        wallet.chain().sent.push("0x00".into());
        wallet.ages(2 * PATIENCE_IF_USED);
        let waits = wallet.settles().await.expect("nobody knows");
        assert!(waits.instead.is_empty() && wallet.chain().sent.len() == 1);
        // That counts from when it was first seen, and not from when it was signed.
        let waited = |by: i64| wallet.trader.known().used = Some((waits.id, now() - by));
        waited(LASTS + 1_000);
        // GMX's notes say after a minute that it was this one.
        let mut note = gmx_note("OrderCreated", &[]);
        note["transactionHash"] = waits.hash.clone().into();
        wallet.chain().notes = vec![note];
        wallet.trader.book().note("block", 7).unwrap();
        assert!(wallet.settles().await.is_none());
        assert_eq!(wallet.last().order, Some(ORDER));
    }

    /// GMX's notes that somebody made the bet smaller, with an order that was made in the transaction
    /// with this number.
    async fn made_smaller(wallet: &Pretend, made_in: [u8; 32], order: Word) {
        let key = from_hex(&wallet.bet_key().await).unwrap();
        let mut chain = wallet.chain();
        chain.block += 1;
        let data = hex(&gmx_position(&key, 20)).replacen(&hex(&[8; 32])[2..], &hex(&order)[2..], 1);
        let mut smaller = gmx_note("PositionDecrease", &from_hex(&data).unwrap());
        let mut made = gmx_note("OrderCreated", &[]);
        made["transactionHash"] = hex(&made_in).into();
        made["topics"][2] = hex(&order).into();
        for note in [&mut smaller, &mut made] {
            note["blockNumber"] = format!("{:#x}", chain.block).into();
        }
        chain.notes.extend([smaller, made]);
        (chain.bet, chain.behind) = (Some(20), Some(20_000_000));
        chain.cash += 15_000_000;
    }

    #[tokio::test]
    async fn one_that_gmx_makes_smaller_by_itself_stays_with_the_program() {
        // GMX makes its own order in the transaction that carries it out. That of a person was there
        // before, and one of the program is known.
        for (made_in, order, is_own) in [
            ([2; 32], [8; 32], true),
            ([3; 32], [8; 32], false),
            ([3; 32], ORDER, true),
        ] {
            let wallet = Pretend::with_a_bet_and_its_stop(35).await;
            assert!(!wallet.tend().await, "{}", wallet.problem());
            made_smaller(&wallet, made_in, order).await;
            wallet.tend().await;
            assert_eq!(wallet.bets().len(), usize::from(is_own), "{order:?}");
            let view = wallet.trader.view();
            assert_eq!(view.positions.unwrap()[0].by_rule, is_own);
            assert!((view.start - if is_own { 70.0 } else { 50.0 }).abs() < 1e-6);
        }
    }

    #[tokio::test]
    async fn one_that_gmx_makes_smaller_before_anybody_has_seen_it_is_its_own_too() {
        // And one that is not as it was opened, without any note of GMX, is the owner's after a while.
        for has_note in [true, false] {
            let wallet = Pretend::for_bets(true, -0.5).await;
            assert!(wallet.tend().await);
            wallet.mined();
            wallet.executed();
            wallet.chain().cash -= 35_000_000;
            made_smaller(&wallet, [2; 32], [8; 32]).await;
            if !has_note {
                wallet.chain().notes.truncate(1);
            }
            // The first look finds out what became of the order, and comes after all of that.
            assert!(!wallet.tend().await);
            assert_eq!(wallet.last().state, Progress::Done);
            wallet.chain().stop = 2_400;
            assert!(wallet.tend().await, "{}", wallet.problem());
            assert_eq!(wallet.last().change, Change::Stop(2_400.0));
            assert_eq!(wallet.bets().len(), 1);
            if has_note {
                assert_eq!(wallet.bets()[0].sizes, [gmx::units_of_size(20.0)]);
                continue;
            }
            wallet.mined();
            wallet.chain().orders = vec![(ORDER, true)];
            wallet.chain().block += SOME_BLOCKS + 9;
            assert!(!wallet.tend().await);
            assert!(wallet.bets().is_empty());
        }
    }

    #[tokio::test]
    async fn what_is_opened_after_its_own_was_over_is_the_owners() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        // Its own stop closes it, and the owner opens a smaller one before the next look.
        let key = from_hex(&wallet.bet_key().await).unwrap();
        made_smaller(&wallet, [3; 32], ORDER).await;
        let data = hex(&gmx_position(&key, 0));
        let data = data.replacen(&hex(&[8; 32])[2..], &hex(&ORDER)[2..], 1);
        for note in &mut wallet.chain().notes {
            if note["topics"][1] == hex(&crate::chain::keccak(b"PositionDecrease")) {
                note["data"] = data.clone().into();
            }
        }
        wallet.tend().await;
        assert!(wallet.bets().is_empty());
    }

    #[tokio::test]
    async fn gmxs_notes_are_searched_from_where_it_was_last_as_it_should_be() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        // The program was down for four days, and it happened on the third.
        wallet.chain().block += 2 * DAY_OF_BLOCKS + 9;
        made_smaller(&wallet, [2; 32], [8; 32]).await;
        wallet.chain().block += 2 * DAY_OF_BLOCKS;
        wallet.tend().await;
        assert_eq!(wallet.bets()[0].sizes, [gmx::units_of_size(20.0)]);
    }

    #[tokio::test]
    async fn nothing_is_added_to_one_without_its_stop() {
        let wallet = Pretend::with_a_bet_and_its_stop(25).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        wallet.wants(-0.5);
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::open(10.0));
        // Also while nobody knows what the wallet has: then an opening only waits.
        wallet.chain().orders.clear();
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(matches!(wallet.last().change, Change::Stop(_)));
        let before = wallet.trader.book().changes(2).unwrap().remove(1);
        assert_eq!(before.change, Change::open(10.0));
        assert_eq!(before.state, Progress::Failed);
    }

    #[tokio::test]
    async fn after_an_opening_that_nobody_knows_of_nothing_is_opened_for_a_day() {
        let wallet = with_a_lost_opening().await;
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        wallet.chain().sent.push("0x00".into());
        wallet.trader.known().used = Some((waits.id, now() - PATIENCE_IF_USED - 1_000));
        assert!(wallet.settles().await.is_none());
        // After ten minutes the wallet is counted again.
        assert!(!wallet.tend().await);
        let since = Instant::now().checked_sub(ASKS_FOR * 2).unwrap();
        wallet.doubt.lock().unwrap().unsure = Some(since);
        assert!(!wallet.tend().await);
        wallet.wants(-0.5);
        assert!(!wallet.tend().await, "{:?}", wallet.last());
        assert!(wallet.doubt.lock().unwrap().unsure.is_none());
        // GMX can have the order, so what comes of it is still its own.
        let sizes = [0, gmx::units_of_size(35.0)];
        assert_eq!(wallet.bets()[0].sizes, sizes);
        // The day begins when it was given up, also if the program was away before.
        let long_ago = (now() - DAY_OF_BUYS - 1_000).to_string();
        (wallet.trader.book()).run("UPDATE sent SET at = ?1", &long_ago);
        assert!(!wallet.tend().await);
        assert_eq!(wallet.bets()[0].sizes, sizes);
        wallet.ages(DAY_OF_BUYS + 1_000);
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty());
        wallet.wants(-0.5);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::open(35.0));
        assert_eq!(wallet.trader.book().asked_changes().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn one_that_can_still_grow_keeps_both_sizes() {
        let wallet = Pretend::with_a_bet_and_its_stop(25).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        wallet.wants(-0.9);
        wallet.chain().loses = true;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(matches!(wallet.last().change, Change::Open { .. }));
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        (wallet.trader.book().settle(&waits, End::Lost, 0.0, 9, None)).unwrap();
        let sizes = wallet.bets()[0].sizes.clone();
        assert!(sizes.len() > 1);
        assert!(!wallet.tend().await, "{:?}", wallet.last());
        assert_eq!(wallet.bets()[0].sizes, sizes);
    }

    #[tokio::test]
    async fn a_stop_that_came_after_the_end_is_taken_back() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        (wallet.chain().bet, wallet.chain().cash) = (None, 50_000_000);
        wallet.ended(35).await;
        wallet.chain().orders = vec![(ORDER, true)];
        // GMX needs some seconds for it, and asking again helps nobody.
        wallet.chain().changes = vec![ORDER];
        assert!(!wallet.tend().await, "{:?}", wallet.last());
        // Another one does not wait for that.
        let other: Word = [6; 32];
        let key = wallet.trader.book().changes(1).unwrap()[0].position.clone();
        let renamed = "UPDATE changes SET gmx_order = ?1 WHERE kind = 'stop'";
        (wallet.trader.book()).run(renamed, &hex(&other));
        wallet.chain().orders.push((other, true));
        wallet.chain().changes = vec![other];
        wallet.placed_at(Change::TakeProfit(1_500.0), &key, 5);
        let by_rule = "UPDATE changes SET by_rule = ?1 WHERE kind = 'take_profit'";
        (wallet.trader.book()).run(by_rule, "1");
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "take back an order that GMX did not do");
        wallet.chain().orders.remove(0);
        wallet.chain().changes.clear();
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "take back an order that GMX did not do");
    }

    #[tokio::test]
    async fn nothing_is_added_while_an_order_for_it_changes() {
        let wallet = Pretend::with_a_bet_and_its_stop(25).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        wallet.wants(-0.5);
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::open(10.0));
        let asked = wallet.last();
        let block = wallet.chain().block;
        let seen = wallet.trader.look(block).await.unwrap();
        let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, block);
        let mut position = look.await.unwrap().positions.remove(0);
        position.orders[0].pending = Some(gmx::Pending::Remove);
        let trader = &wallet.trader;
        let why = trader.is_no_longer_right(&asked, (10.0, 10.0), Some(&position), &seen);
        assert!(why.unwrap().unwrap().contains("is changing"));
    }

    #[tokio::test]
    async fn a_receipt_counts_whatever_the_node_says_about_the_number() {
        let wallet = with_a_lost_opening().await;
        wallet.trader.allow_bets(false).unwrap();
        let mut waits = wallet.settles().await.expect("both can still come");
        // This machine has the receipt, and counts like an hour ago. And it cannot say anything of the
        // first one.
        waits.nonce = 99;
        wallet.chain().breaks_at = waits.hash.clone();
        wallet.trader.settle(&waits).await.unwrap();
        assert_eq!(wallet.last().state, Progress::Failed);
    }

    #[tokio::test]
    async fn a_receipt_that_leaves_something_out_is_none() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        wallet.chain().leaves_out = true;
        let waits = wallet.settles().await.expect("no answer yet");
        assert_eq!(wallet.last().state, Progress::Asked);
        wallet.chain().leaves_out = false;
        wallet.chain().makes_orders = true;
        assert!(wallet.settles().await.is_none());
        assert_eq!(wallet.last().state, Progress::Placed);

        // A purchase has to say what arrived.
        let receipt = serde_json::json!({
            "status": "0x1", "gasUsed": "0x1", "effectiveGasPrice": "0x1", "blockNumber": "0x9",
            "logs": [gmx_note("OrderCreated", &[])],
        });
        let mut without = receipt.clone();
        without["logs"] = serde_json::json!([]);
        let [receipt, without] = [receipt, without].map(|one| Receipt::read(&one).unwrap());
        let mut sent = Sent {
            trade: None,
            change: None,
            ..waits
        };
        let says_all = |sent: &Sent| wallet.trader.says_all(sent, &sent.hash, &receipt);
        assert!(says_all(&sent));
        // Also what only makes something ready leaves a note.
        assert!(!wallet.trader.says_all(&sent, &sent.hash, &without));
        sent.trade = Some(Trade {
            symbol: "ETH".into(),
            bought: true,
            value: 20.0,
        });
        assert!(!says_all(&sent));
    }

    #[tokio::test]
    async fn an_opening_is_not_tried_again_after_a_no() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        wallet.chain().loses = true;
        let no = async {
            while wallet.chain().lost.is_empty() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            wallet.trader.allow_bets(false).unwrap();
        };
        let (sent, ()) = tokio::join!(wallet.tend(), no);
        assert!(sent && wallet.chain().lost.len() == 1);
    }

    #[tokio::test]
    async fn one_that_somebody_unknown_made_smaller_can_still_be_closed() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        made_smaller(&wallet, [2; 32], [8; 32]).await;
        wallet.chain().is_busy = true;
        // Nothing is added to it, but it ends with the yes of the owner.
        wallet.wants(-0.72);
        assert!(!wallet.tend().await, "{:?}", wallet.last());
        assert!(wallet.trader.view().positions.unwrap()[0].by_rule);
        wallet.trader.allow_bets(false).unwrap();
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
    }

    #[tokio::test]
    async fn while_nobody_says_who_made_it_smaller_it_is_given_to_nobody() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        made_smaller(&wallet, [2; 32], [8; 32]).await;
        let notes = std::mem::take(&mut wallet.chain().notes);
        wallet.wants(-0.72);
        let count = async || {
            let block = wallet.chain().block;
            let mut seen = wallet.trader.look(block).await.unwrap();
            let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, block).await;
            let smaller = wallet.trader.who_made_smaller(&look, block).await;
            (wallet.trader.count_bets(&mut seen, &look, &smaller, block)).is_ok()
        };
        assert!(!count().await);
        assert_eq!(wallet.bets().len(), 1);
        wallet.chain().notes = notes;
        assert!(count().await);
        assert_eq!(wallet.bets()[0].sizes, [gmx::units_of_size(20.0)]);
        wallet.chain().block += DAY_OF_BLOCKS + 9;
        assert!(count().await);
        // What GMX did before the last look does not say who made it smaller again, also if another
        // one was unclear since then.
        wallet.trader.book().note("counted_at", 1).unwrap();
        wallet.chain().bet = Some(10);
        assert!(!count().await);
        // After more than a day without an answer it is the owner's, also when the node gives none.
        for note in &mut wallet.chain().notes {
            note["data"] = hex(&from_hex(&wallet.bets()[0].position).unwrap()).into();
        }
        assert!(!count().await);
        wallet.chain().notes.clear();
        assert!(!count().await);
        wallet.chain().is_busy = true;
        assert!(!count().await);
        wallet.chain().block += DAY_OF_BLOCKS + 9;
        assert!(count().await);
        assert!(wallet.bets().is_empty());
    }

    #[tokio::test]
    async fn nothing_is_sent_that_has_become_larger_than_the_owner_allows() {
        // All of it may be $43.33 by now. The rule itself would want a little more.
        for (size, is_sent) in [(44.5, false), (43.0, true)] {
            let wallet = Pretend::for_bets(false, 1.0).await;
            wallet.trader.set_leverage(1.5).unwrap();
            wallet.wants(1.0);
            let key = long_key(&wallet).await;
            let wish = Change::Open { dollars: 5.5, size };
            {
                let mut book = wallet.trader.book();
                (book.ask_by_rule((&key, "ETH", true), wish, now())).unwrap();
            }
            assert_eq!(wallet.tend().await, is_sent, "{}", wallet.problem());
            let last = wallet.last();
            assert_eq!(last.state == Progress::Failed, !is_sent, "{last:?}");
        }
    }

    #[tokio::test]
    async fn the_limits_hold_also_when_something_else_was_bought_first() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::open(35.0));
        // Bought in between: with these $35 it is more than $100 in a day.
        let bought = "INSERT INTO sent (at, why, symbol, bought, value, nonce, hash, raw, state)
                      VALUES (?1, '', 'BTC', 1, 66.0, 1, '', '', 'worked')";
        (wallet.trader.book()).run(bought, &(now() - DAY - 60_000).to_string());
        assert!(!wallet.tend().await);
        let last = wallet.last();
        assert_eq!(last.state, Progress::Failed);
        assert!(last.why.unwrap().contains("more than it may"));
    }

    #[tokio::test]
    async fn with_leverage_a_bet_is_made_smaller_once_for_a_decision() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await);
        wallet.trader.set_leverage(2.0).unwrap();
        let decide = |later: i64| {
            let mut book = wallet.trader.book();
            let hour = last_hour().unwrap() + TimeDelta::hours(later);
            book.decide(hour, &[("ETH", -0.04)]).unwrap();
        };
        {
            let mut chain = wallet.chain();
            (chain.behind, chain.stop) = (Some(4_500_000), 2_050);
            chain.cash += 30_500_000;
            let key = wallet.bets()[0].position.clone();
            let size = gmx::units_of_size(35.0);
            (wallet.trader.book())
                .count_bet(&key, size, (70, 4_500_000), 9)
                .unwrap();
        }
        let closes_a_part = || matches!(wallet.last().change, Change::Close(part) if part < 1.0);
        decide(1);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(closes_a_part(), "{:?}", wallet.last());
        // GMX did it, and what it cost asks for less again. Nothing else has changed.
        let first = wallet.last().id;
        let done = "UPDATE changes SET state = ?1 WHERE kind = 'close'";
        wallet.trader.book().run(done, "done");
        wallet.tend().await;
        assert_eq!(wallet.last().id, first, "{:?}", wallet.last());
        decide(2);
        wallet.tend().await;
        assert!(
            closes_a_part() && wallet.last().id > first,
            "{:?}",
            wallet.last()
        );
    }

    #[tokio::test]
    async fn without_leverage_it_closes_one_part_for_a_decision_and_none_of_cents() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await);
        let closes_a_part = || matches!(wallet.last().change, Change::Close(part) if part < 1.0);
        wallet.wants(-0.2);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(closes_a_part(), "{:?}", wallet.last());
        // GMX did it, and it is still as large. The next hour can make it smaller again.
        let first = wallet.last().id;
        let done = "UPDATE changes SET state = ?1 WHERE kind = 'close'";
        wallet.mined();
        wallet.trader.book().run(done, "done");
        wallet.tend().await;
        assert_eq!(wallet.last().id, first, "{:?}", wallet.last());
        wallet.wants(-0.2);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(closes_a_part() && wallet.last().id > first);

        let seen = wallet.trader.look(9).await.unwrap();
        let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, 9).await;
        let position = look.unwrap().positions.remove(0);
        let part = |bet: f64| {
            let wanted = Wanted {
                bet,
                most: f64::INFINITY,
                ..Wanted::default()
            };
            let how = (Leverage::of(None), false, 50.0);
            (wallet.trader).for_a_bet(&position, -0.5, wanted, false, how)
        };
        assert_eq!(part(-34.5), None);
        assert!(matches!(part(-30.0), Some(Change::Close(part)) if part < 0.2));
        assert_eq!(part(-0.0), Some(Change::Close(1.0)));
    }

    #[tokio::test]
    async fn nothing_is_closed_before_it_has_decided_with_another_leverage() {
        let wallet = with_a_long(1.5).await;
        assert!(!wallet.tend().await);
        wallet.trader.set_leverage(3.0).unwrap();
        assert!(wallet.trader.book().targets().unwrap().is_empty());
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(matches!(wallet.last().change, Change::Stop(_)));
        // Without any leverage it may not have it at all, and a wallet that is stopped neither.
        for stops in [false, true] {
            let wallet = with_a_long(1.5).await;
            assert!(!wallet.tend().await);
            if stops {
                wallet.trader.set_leverage(3.0).unwrap();
                wallet.trader.to_cash().unwrap();
            } else {
                wallet.trader.set_leverage(1.0).unwrap();
            }
            assert!(wallet.tend().await, "{}", wallet.problem());
            assert_eq!(wallet.last().change, Change::Close(1.0), "{stops}");
        }
    }

    #[tokio::test]
    async fn another_leverage_counts_at_once_and_not_only_when_it_is_far_off() {
        let wallet = with_a_long(1.5).await;
        assert!(!wallet.tend().await);
        let decide = |later: i64| {
            let mut book = wallet.trader.book();
            let hour = last_hour().unwrap() + TimeDelta::hours(later);
            book.decide(hour, &[("BTC", 0.0), ("ETH", 0.9)]).unwrap();
        };
        // $85 in ether and $43 on GMX, where the rule wants $126 in all. With 1.3 times it wants $109,
        // which is not so much less that it trades in any other hour.
        let wants = || {
            let (chain, book) = (wallet.chain(), wallet.trader.book());
            let has = Balances {
                ether: chain.ether,
                coins: [0, 32_500_000_000_000_000],
                cash: 3_000_000,
                old_cash: 0,
            };
            let mut seen = Seen::new(has, [50_000.0, 2_000.0]);
            seen.bets = Bets::read(&book.fact::<String>("bets").unwrap().unwrap()).unwrap();
            seen.wants(&book).unwrap()[ETHER]
        };
        decide(1);
        decide(2);
        assert!(!wants().bet_is_off && !wants().coin_is_off);
        wallet.trader.set_leverage(1.3).unwrap();
        decide(2);
        // The ether is what it should be already, so only the bet changes.
        assert!(wants().bet_is_off && !wants().coin_is_off);
        // The next decision is one as all others.
        decide(3);
        assert!(!wants().bet_is_off && !wants().coin_is_off);
    }

    #[tokio::test]
    async fn the_coins_of_a_moment_carry_no_borrowed_money() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        wallet.trader.set_leverage(2.0).unwrap();
        wallet.wants(-0.5);
        // $100 in dollars, and $100 in ether that belongs to a moment.
        let units = 50_000_000_000_000_000;
        let has = Balances {
            ether: 0,
            coins: [0, units],
            cash: 100_000_000,
            old_cash: 0,
        };
        let mut seen = Seen::new(has, [50_000.0, 2_000.0]);
        let breakout = hourly::Breakout {
            long: true,
            day: 0.03,
        };
        seen.moments[ETHER] = Some(moments::Open {
            id: 1,
            units,
            stop: hourly::Stop::new(breakout, 2_000.0),
            hit: false,
        });
        let wanted = seen.wants(&wallet.trader.book()).unwrap()[ETHER];
        assert!((wanted.bet + 100.0).abs() < 1e-6, "{wanted:?}");
        assert_eq!(wanted.coin, 0.0);
    }

    #[tokio::test]
    async fn a_long_ends_when_the_rule_turns_or_wants_nothing() {
        for share in [0.0, -0.3] {
            let wallet = with_a_long(1.5).await;
            assert!(!wallet.tend().await);
            wallet.wants(share);
            wallet.trader.book().note_done("ETH").unwrap();
            assert!(wallet.tend().await, "{}", wallet.problem());
            assert_eq!(wallet.last().change, Change::Close(1.0), "{share}");
        }
    }

    #[tokio::test]
    async fn a_long_that_gmx_has_closed_is_a_loss_and_does_not_come_back_in_this_hour() {
        let wallet = with_a_long(1.5).await;
        assert!(!wallet.tend().await);
        let key = from_hex(&long_key(&wallet).await).unwrap();
        let value = wallet.trader.view().value;
        {
            let mut chain = wallet.chain();
            chain.block += 1;
            let mut data = gmx_position(&key, 0);
            // With little left, as GMX writes it: 1,800 dollars for a coin of 18 decimals.
            let mut name = b"executionPrice".to_vec();
            name.resize(32, 0);
            data.extend(uint(1_800 * 10u128.pow(12)));
            data.extend(uint(14));
            data.extend(name);
            let mut note = gmx_note("PositionDecrease", &data);
            note["blockNumber"] = format!("{:#x}", chain.block).into();
            chain.notes = vec![note];
            (chain.bet, chain.paid) = (None, 1);
            chain.cash += 1_000_000;
        }
        let sent = wallet.chain().sent.len();
        assert!(!wallet.tend().await);
        // It is counted at once, as a loss and not as money that the owner took.
        let view = wallet.trader.view();
        assert!(
            (value - view.value - 4.24).abs() < 0.01,
            "{} {}",
            value,
            view.value
        );
        assert!(
            (view.start - 70.0).abs() < 0.01 && view.drawdown > 0.06,
            "{view:?}"
        );
        assert!(!wallet.tend().await);
        assert!(wallet.bets().is_empty() && wallet.chain().sent.len() == sent);
        let targets = wallet.trader.book().targets().unwrap();
        assert!(targets
            .iter()
            .any(|target| target.symbol == "ETH" && target.done));
    }

    #[test]
    fn a_part_that_ended_at_an_old_price_is_no_money_of_the_owner() {
        // $600 on bitcoin at 96,000. GMX closed most of it at 95,050, and then the price rose to
        // 102,000 before the next count. At that price all of it would have been worth $39.62 more.
        let bet = |units: u128, brings: f64, price: f64, tokens: f64| {
            let mut bets = Bets::default();
            bets.held[0] = Some(Bet {
                key: [0; 32],
                long: tokens > 0.0,
                units,
                brings,
                price,
                entry: None,
                per_dollar: tokens,
            });
            bets
        };
        let (before, now) = (
            bet(600, 36.0, 96_000.0, 0.006),
            bet(30, 3.6, 102_000.0, 0.0003),
        );
        let costs = now.costs_since(&before, &[102_000.0, 2_000.0]).unwrap();
        assert!(costs > 39.62, "{costs}");
        // A new one of $500 that loses $30 before it is counted for the first time.
        let mut new = bet(500, 16.45, 106_000.0, -0.005);
        new.held[0].as_mut().unwrap().entry = Some(100_000.0);
        let costs = new.costs_since(&Bets::default(), &[106_000.0, 2_000.0]);
        assert!(costs.unwrap() > 30.0, "{costs:?}");
    }

    #[test]
    fn a_bet_that_no_stop_can_save_is_closed() {
        let bet = |long, behind, liquidation| {
            let mut position = gmx::tests::position(long, &USDC);
            position.deposit = USDC.units(behind);
            position.liquidation = liquidation;
            position
        };
        assert!(!is_at_its_stop(&bet(true, 10.0, Some(1_820.0))));
        assert!(!is_at_its_stop(&bet(false, 10.0, Some(2_180.0))));
        // Holding it has cost more than was behind it. It is there only because of what it gained.
        for (long, price, end) in [(true, 2_100.0, 2_020.0), (false, 1_900.0, 1_980.0)] {
            let mut late = bet(long, 10.0, Some(end));
            late.price = price;
            assert!(is_at_its_stop(&late), "{long}");
        }
        // GMX can close it now. One with all of its dollars behind it has no such price.
        assert!(is_at_its_stop(&bet(true, 10.0, None)));
        assert!(!is_at_its_stop(&bet(true, 100.0, None)));
        assert!(is_at_its_stop(&bet(false, 100.0, None)));
    }

    #[test]
    fn a_change_of_a_large_bet_costs_by_its_size() {
        let bet = |units: u128, brings: f64, tokens: f64| {
            let mut bets = Bets::default();
            bets.held[1] = Some(Bet {
                key: [0; 32],
                long: true,
                units,
                brings,
                price: 2_000.0,
                entry: None,
                per_dollar: tokens,
            });
            bets
        };
        let prices = [50_000.0, 2_000.0];
        let costs = bet(2, 50.0, 0.25).costs_since(&bet(1, 30.0, 0.15), &prices);
        assert_eq!(costs, Some(25.0));
        // And nobody can lose more than is behind it.
        assert_eq!(bet(1, 50.0, 0.25).value(&[50_000.0, 1_700.0]), 0.0);
    }
}
