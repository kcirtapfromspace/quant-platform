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
    gmx::{Change, Look, Opening, Payout, Position, MOST_WORK},
    trader::leverage::{Leverage, Wanted},
};

/// The stop of a bet waits at GMX, this far from the entry, for a time when this program is down.
/// From 2020 to 2026 no hour came closer than 14% before the rule itself had left.
const STOP: f64 = 0.2;
/// Or this far on the way from the entry to where GMX closes it, if that is nearer.
const STOP_BEFORE_THE_END: f64 = 0.6;

/// The size, in dollars. For less the fees of GMX's keepers are too large a part.
pub(super) const SMALLEST_BET: f64 = 5.0;
/// Ether is bought only for one that is at least this large, because prices move until it is there.
const WORTH_ETHER: f64 = SMALLEST_BET * 1.1;
/// In dollars. This much stays free, to buy ether for the orders that end a bet.
pub(super) const FREE: f64 = 3.0;
/// More work than it is for the network to unwrap ether.
const WORK_TO_UNWRAP: u128 = 80_000;
/// And to buy some, with leave for Uniswap to take the dollars.
const WORK_TO_BUY: u128 = 400_000;
/// So many closes or stops for a coin may GMX refuse within this long, in milliseconds. Each of them costs
/// a fee, and what GMX refused it can refuse again.
const MOST_REFUSED: [(u32, i64); 2] = [(9, 3_600_000), (18, 6 * 3_600_000)];
/// What the wallet can lose or gain while an order is done. More is money that the owner moves.
/// First in dollars, for the fees: at least this, and at most that much at the dearest ones. The second is
/// of the size that an order moves, because the price moves too.
const COSTS: f64 = 2.0;
const MOST_COSTS: f64 = 2.0 * DEAREST_FEE_OUT + 0.1;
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
    /// It wants one on this coin that cannot be opened now. It holds up nothing, and stays wanted.
    pub put_off: [bool; COINS.len()],
    /// GMX can have got an order for more, and nobody could say so for a long time. So nothing else is
    /// opened for a day.
    unsure: bool,
}

/// The ether to fetch when this much is needed. The network can be a little dearer at the next look, and
/// that should not take another purchase.
pub(super) fn with_some_more(ether: u128) -> u128 {
    KEEP_ETHER.max(ether / 4 * 5)
}

/// How more ether gets there.
#[derive(Debug, PartialEq)]
enum Way {
    /// There is enough.
    Enough,
    /// From this much of the wrapped ether.
    Unwrap(u128),
    /// For these dollars: the least that is enough, and what is better.
    Buy { least: u128, most: u128 },
}

impl Seen {
    /// The way to as much ether as this `needs`, and better to as much as it `wants`.
    fn way_to(&self, needs: u128, wants: u128) -> Way {
        let (has, wrapped) = (self.has.ether, self.of_the_rule(ETHER));
        if has >= needs {
            return Way::Enough;
        }
        // To fetch it takes some of the ether that is there.
        let needs = needs + WORK_TO_UNWRAP * self.base_fee * 2;
        let wants = wants.max(needs);
        if has + wrapped >= needs {
            return Way::Unwrap((wants - has).min(wrapped));
        }
        // Uniswap may pay a little less than the price.
        let costs = |ether: u128| {
            let missing = ether + WORK_TO_BUY * self.base_fee - has - wrapped;
            self.price_of(missing) * 1.01
        };
        // Less than a dollar is not worth a transaction, if there is more.
        Way::Buy {
            least: USDC.units(costs(needs)),
            most: USDC.units(costs(wants).max(SMALLEST * 1.05)),
        }
    }

    /// How many dollars the fees of an order can take now, or bring back when it is over. The dearest is the
    /// opening, with about half of what is kept for all three. An order that closes a position brings back
    /// what its stop had, too.
    pub(super) fn fees_of_an_order(&self) -> f64 {
        self.orders.map_or(MOST_COSTS, |orders| {
            (self.price_of(orders.purse) / 2.0).clamp(COSTS, MOST_COSTS)
        })
    }

    /// The same for all that a new position needs. It is there before the position is even wished for.
    /// What is still sent before the opening takes a little of it. If there are few dollars, it leaves
    /// those for the smallest position.
    fn way_to_a_purse(&self, orders: Costs, leverage: Leverage) -> Way {
        let needs = orders.purse / 16 * 17;
        match self.way_to(needs, with_some_more(orders.purse)) {
            Way::Buy { least, most } => {
                let stays = USDC.units(leverage.behind(WORTH_ETHER) + FREE + 0.02);
                let free = self.has.cash.saturating_sub(stays);
                let most = most.min(free).max(least);
                Way::Buy { least, most }
            }
            other => other,
        }
    }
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

    /// Coins that have a position, or an order that can open one.
    pub fn count(&self) -> usize {
        let held = self.held.iter().zip(self.waits).zip(self.busy);
        held.filter(|((bet, waits), busy)| bet.is_some() || *waits > 0.0 || *busy)
            .count()
    }

    /// Whether there are only more orders than `before`, and none of those is over.
    pub fn only_placed(&self, before: &Self) -> bool {
        let units = |bet: Option<Bet>| bet.map(|bet| (bet.long, bet.units));
        let same_bets = (self.held.into_iter().zip(before.held))
            .all(|(now, before)| units(now) == units(before));
        let more = self.ever.saturating_sub(before.ever);
        let waits = self.waits.iter().zip(before.waits);
        let none_is_over = waits.into_iter().all(|(now, before)| *now >= before);
        same_bets && none_is_over && more > 0 && self.orders == before.orders + more
    }

    /// By how many dollars the orders of the program can have changed the wallet since `before`, at these
    /// `fees` for one. Missing if there were none. A new price is none.
    pub fn costs_since(&self, before: &Self, prices: &AllPrices, fees: f64) -> Option<f64> {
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
        (!same).then_some(moved.max(fees))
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
        (smaller, stopped): (&[(String, Result<bool>)], Option<i64>),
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
                        // While everything is sold, an order of the owner from the dashboard is as good
                        // as its own. If that was asked for since, the next look asks again. Until
                        // then it is nobody's.
                        Some((_, Ok(false))) if book.stopped()?.map(|stop| stop.at) != stopped => {
                            let why = "it has to find out again who made its bet smaller";
                            trouble = Some(anyhow::anyhow!(why));
                            continue;
                        }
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
    /// Says whether ether for an opening has to be fetched first. Then that is not asked for yet.
    pub(super) fn wish_for_bets(
        &self,
        look: &Look,
        seen: &mut Seen,
        counted: bool,
    ) -> Result<bool> {
        // All that is there has its stop before anything else is opened, however long that takes.
        let is_bare = self.known().bare.is_some();
        let orders = seen.for_an_opening().filter(|_| !is_bare);
        let leverage = self.book().leverage()?;
        let way = orders.map_or(Way::Enough, |orders| seen.way_to_a_purse(orders, leverage));
        // Dollars that may go into a bet now, to a cent, so that it is written down as it is sent.
        let for_ether = match way {
            Way::Buy { most, .. } => most,
            _ => 0,
        };
        let cash = USDC.amount(seen.has.cash.saturating_sub(for_ether));
        let room = (self.room()?).min(cash - FREE);
        let room = (room * 100.0).floor() / 100.0;
        let mut book = self.book();
        let may_bet = book.may_bet_on(true)? || book.may_bet_on(false)?;
        if !self.live || (!may_bet && seen.bets.is_empty()) {
            return Ok(false);
        }
        let (mut asked, placed) = (book.asked_changes()?, book.placed_changes()?);
        let is_stopped = book.stopped()?.is_some();
        let own = book.bets()?;
        for position in &look.positions {
            // An order for more does not hold up what makes it safer, and its stop not its end.
            let key = hex(&position.key);
            let ends = is_stopped || is_at_its_stop(position);
            let is_urgent = ends || position.needs_a_stop(stop_of(position));
            let owns = own.iter().find(|own| own.position == key);
            let is_own = owns.is_some();
            // The owner has taken back what it may have at all.
            let ends = ends
                || owns.is_some_and(|own| !leverage.lets_stay(position, own.borrowed))
                || (is_own && !book.may_bet_on(position.long)?);
            let gives_way = |order: &Asked| {
                let gives_way = match order.change {
                    Change::Open { .. } => order.by_rule && is_urgent,
                    Change::Stop(_) => order.by_rule && ends,
                    // Also one that the owner asked for, if the position is the rule's.
                    Change::Close(part) => is_own && ends && part < 1.0,
                    _ => false,
                };
                order.position == key && gives_way
            };
            if let Some(at) = asked.iter().position(gives_way) {
                let why = Some("What is there has to be made safer first");
                book.end_change(asked.remove(at).id, Progress::Failed, why, None, now())?;
            }
        }
        let targets = book.targets()?;
        let wants = seen.wants(&book)?;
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
            // At the cost of now nothing is opened, and then it holds up nothing else either.
            let can_be_done = |change: &Change| match change {
                // What is left of it after the ether is bought must still be worth it.
                Change::Open { size, .. } => {
                    orders.is_some() && (way == Way::Enough || *size >= WORTH_ETHER)
                }
                _ => true,
            };
            seen.bets.put_off[coin] =
                (wish.as_ref()).is_some_and(|(_, _, change)| !can_be_done(change));
            let wish = wish.filter(|_| !seen.bets.put_off[coin]);
            if let Some((key, long, change)) = wish {
                seen.bets.is_off[coin] = true;
                seen.opens |= matches!(change, Change::Open { .. });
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
        let (mut trouble, mut fetches) = (None, false);
        for wish in wishes {
            // The owner is changing something there. That goes first, but what it changes of a stop
            // holds up no end of everything.
            let ends = wish.change == Change::Close(1.0);
            let moves =
                |order: &Asked| matches!(order.change, Change::Close(_) | Change::Open { .. });
            let is_there = |order: &Asked| order.position == wish.key && (!ends || moves(order));
            // Nothing was signed yet for one that closes only a part.
            let is_part = |order: &Asked| matches!(order.change, Change::Close(part) if part < 1.0);
            let waits = |order: &Asked| {
                let at_gmx = order.order.is_some_and(|order| look.waits(&order));
                at_gmx && !order.change.waits()
            };
            let is_changed = asked
                .iter()
                .any(|order| is_there(order) && !(ends && is_part(order)))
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
            let refused = |(most, within): &(u32, i64)| {
                let refused = book.refused_by_gmx(COINS[wish.coin], wish.change, now() - within)?;
                anyhow::Ok((refused >= *most).then_some((refused, within / 60_000)))
            };
            let refused = MOST_REFUSED
                .iter()
                .map(refused)
                .collect::<Result<Vec<_>>>()?;
            if let Some((refused, minutes)) = refused.into_iter().flatten().next() {
                trouble = Some(anyhow::anyhow!(
                    "GMX refused {refused} orders for its bets within {minutes} minutes, so it waits"
                ));
                continue;
            }
            if let Some(other) = asked.iter().find(|order| order.position == wish.key) {
                // Only one can be asked for at a time, and there is nothing left to change then.
                let why = Some("All of the position is closed instead");
                book.end_change(other.id, Progress::Failed, why, None, now())?;
            }
            if wish.opens() && way != Way::Enough {
                fetches = true;
                continue;
            }
            let of = (wish.key.as_str(), COINS[wish.coin], wish.long);
            book.ask_by_rule(of, wish.change, now())?;
        }
        trouble.map_or(Ok(fetches), Err)
    }

    /// Fetches all the ether for the next opening. Says whether it sent something.
    pub(super) async fn fill_the_purse(&self, seen: &Seen) -> Result<bool> {
        let orders = seen.for_an_opening();
        let orders = orders.context("nobody knows what its orders would cost")?;
        self.may_open_after_failures()?;
        let leverage = self.book().leverage()?;
        let way = seen.way_to_a_purse(orders, leverage);
        let Some(step) = self.fetch(seen, way).await? else {
            return Ok(false);
        };
        self.can_be_tried(&step.why, FOR_GMX)?;
        self.keeps(seen, with_some_more(orders.purse))?;
        self.send(step, seen, false).await?;
        Ok(true)
    }

    /// Notes since when one of the program's positions has no stop that is good enough.
    pub(super) fn look_for_stops(&self, look: &Look) -> Result<()> {
        let own = self.book().bets()?;
        let is_own = |position: &Position| {
            let key = hex(&position.key);
            own.iter().any(|own| own.position == key)
        };
        let lacks_one = |position: &Position| position.is_bare(stop_of(position));
        let mut positions = look.positions.iter();
        let is_bare = positions.any(|position| lacks_one(position) && is_own(position));
        let mut known = self.known();
        known.bare = is_bare.then(|| known.bare.unwrap_or_else(Instant::now));
        Ok(())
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
        // Something else can have taken some of them.
        if dollars > USDC.amount(seen.has.cash) - FREE + 0.01 {
            return Ok(Some("The dollars for its stop would be gone"));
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

    /// What fetches the ether for an order that makes a bet safer or ends it. Missing if there is enough.
    /// What the order really takes now is less than what is kept for it, and is enough to send it.
    pub(super) async fn ether_for_an_end(
        &self,
        action: &Action,
        seen: &Seen,
        base_fee: u128,
    ) -> Result<Option<Step>> {
        let most = MOST_WORK * base_fee * 2;
        let network = match self.fee_for(action).await {
            Ok((gas, max_fee)) => most.min(u128::from(gas) * seen.offers(action, gas, max_fee)),
            // The node may not say it while there is too little.
            Err(_) => most,
        };
        let wants = with_some_more(action.value + most);
        self.fetch_ether(seen, action.value + network, wants).await
    }

    /// The next step to have as much ether as this `needs`, and better as much as it `wants`, from the
    /// wallet's wrapped ether or its dollars. Missing if it is there.
    pub(super) async fn fetch_ether(
        &self,
        seen: &Seen,
        needs: u128,
        wants: u128,
    ) -> Result<Option<Step>> {
        let step = self.fetch(seen, seen.way_to(needs, wants)).await?;
        if step.is_some() {
            self.keeps(seen, wants)?;
        }
        Ok(step)
    }

    /// So much ether is not sold for an hour after it was fetched.
    fn keeps(&self, seen: &Seen, ether: u128) -> Result<()> {
        self.book().note("kept", ether.max(seen.kept))
    }

    async fn fetch(&self, seen: &Seen, way: Way) -> Result<Option<Step>> {
        let (least, most) = match way {
            Way::Enough => return Ok(None),
            Way::Unwrap(units) => {
                return Ok(Some(Step {
                    why: format!("get ether ready {FOR_GMX}"),
                    trade: None,
                    moment: None,
                    change: None,
                    action: unwrap(units),
                }));
            }
            Way::Buy { least, most } => (least, most),
        };
        let units = most.min(seen.has.cash);
        ensure!(
            units >= least,
            "the wallet has too little ether for an order on GMX, and no dollars to buy some"
        );
        let price = seen.prices[ETHER];
        let swap = Swap {
            from: &USDC,
            to: &WETH,
            units,
        };
        let step = self.swap(swap, 1.0 / price, WORST_PRICE, None).await?;
        let why = format!("{} {FOR_GMX}", step.why);
        Ok(Some(Step { why, ..step }))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::positions::{
            tests::{gmx_note, pretend, Pretend, ORDER},
            SENDS_WITHIN,
        },
        *,
    };
    use crate::{
        book::{End, Progress, NOT_IN_TIME},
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
        assert_eq!(later.costs_since(&bets, &prices, COSTS), None);
        // A stop costs its fee, also if the bet behind it is large.
        (later.orders, later.ever) = (1, 1);
        assert_eq!(later.costs_since(&bets, &prices, COSTS), Some(COSTS));
        // One that was refused before the next look is only in the second count.
        later.orders = 0;
        assert_eq!(later.costs_since(&bets, &prices, COSTS), Some(COSTS));
        // The price moves while a bet of $100 becomes another.
        later.held[1].as_mut().unwrap().units = 50;
        let costs = later.costs_since(&bets, &prices, COSTS).unwrap();
        assert!((5.0..6.0).contains(&costs), "{costs}");
        later.held[1] = None;
        assert_eq!(later.costs_since(&bets, &prices, COSTS), Some(5.0));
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
        assert_eq!(
            waits.costs_since(&Bets::default(), &prices, COSTS),
            Some(5.0)
        );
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
            .count_bets(&mut seen, &look, (&[], None), 9)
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
            let counted = wallet
                .trader
                .count_bets(&mut seen, &look, (&[], None), 9)
                .is_ok();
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
        assert!(wallet.mined().starts_with("take back order 0x"));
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
            // Less than a dollar below what it keeps, while the network is dear. It is enough for this.
            let mut chain = wallet.chain();
            (chain.ether, chain.base_fee) = (1_000_000_000_000_000, 50_000_000);
        }
        wallet.wants(0.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "close 100% of ETH on GMX");
        assert_eq!(wallet.last().change, Change::Close(1.0));
        assert_eq!(wallet.last().state, Progress::Placed);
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
        assert!(wallet.mined().starts_with("take back order 0x"));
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
        assert!(trader
            .count_bets(&mut seen, &blind, (&[], None), 9)
            .is_err());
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
        assert!(trader
            .count_bets(&mut seen, &blind, (&[], None), 9)
            .is_err());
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
            (dollars - 5.04).abs() < 0.01 && size == 40.0,
            "{dollars} {size}"
        );
        assert!(!wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().state, Progress::Done);
        assert_eq!(wallet.bets()[0].sizes, [gmx::units_of_size(40.0)]);
        // GMX closes it at about 1,795. The stop is at 60% of the way there, and not at 1,600.
        assert!(wallet.tend().await, "{}", wallet.problem());
        let Change::Stop(stop) = wallet.last().change else {
            panic!("no stop")
        };
        assert!((stop - 1_878.7).abs() < 1.0, "{stop}");
        assert_eq!(wallet.trader.view().leverage, 1.5);
        // Its value is what is behind it, and the rest of the wallet.
        assert!((wallet.trader.view().value - 70.0).abs() < 0.01);
        let held = &wallet.trader.view().held[ETHER];
        assert!(
            (held.share - (20.0 + 40.0) / 70.0).abs() < 0.001,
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
        // $47 of the $50 are free, and carry all that it may: 25 times $53, less what it costs, also if
        // GMX opens it at the worst price that the order allows.
        assert!(!asked.long && dollars <= 47.0, "{asked:?}");
        let most = 53.0 * 25.0;
        assert!(size > most * 0.82 && size < most * 0.85, "{size}");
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
    async fn what_waits_holds_up_no_close_after_less_leverage() {
        for (by_rule, waits) in [
            (true, Change::Close(0.3)),
            (true, Change::Stop(2_000.0)),
            (false, Change::Close(0.3)),
        ] {
            let wallet = Pretend::with_a_bet_and_its_stop(35).await;
            wallet.trader.set_leverage(2.0).unwrap();
            wallet.chain().behind = Some(4_500_000);
            let key = wallet.bets()[0].position.clone();
            {
                let mut book = wallet.trader.book();
                let size = gmx::units_of_size(35.0);
                book.count_bet(&key, size, (70, 4_500_000), 9).unwrap();
                book.decide(last_hour().unwrap(), &[("ETH", -0.25)])
                    .unwrap();
                let of = (key.as_str(), "ETH", false);
                if by_rule {
                    book.ask_by_rule(of, waits, now()).unwrap();
                } else {
                    book.ask_change(of, waits, now()).unwrap();
                }
            }
            wallet.trader.set_leverage(1.0).unwrap();
            assert!(wallet.tend().await, "{}", wallet.problem());
            assert_eq!(wallet.last().change, Change::Close(1.0), "{waits:?}");
            let before = wallet.trader.book().changes(2).unwrap().remove(1);
            assert_eq!((before.change, before.state), (waits, Progress::Failed));
        }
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
        for hash in ["0xab", &waits.hash[2..]] {
            uses(hash);
            let error = wallet.trader.settle(&waits).await.unwrap_err();
            assert!(error.to_string().contains("without its name"), "{error}");
        }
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

        // Also when the rule wants nothing any more, and the owner only a part of it.
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        {
            let key = wallet.bet_key().await;
            let book = wallet.trader.book();
            let of = (key.as_str(), "ETH", false);
            book.ask_change(of, Change::Close(0.4), now()).unwrap();
        }
        wallet.wants(0.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));

        // The same for one that was only asked for yet, by the owner or by the rule.
        for (by_rule, change) in [
            (false, Change::TakeProfit(1_500.0)),
            (false, Change::Close(0.4)),
            (true, Change::Stop(2_400.0)),
            (true, Change::Close(0.4)),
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
        let why = "get ether ready for an order on GMX";
        // Ether that had to be bought for it counts too, and no other.
        for (times, failed, is_sent) in [
            (2, why, true),
            (3, why, false),
            (3, "change 1.37 USDC to ETH for an order on GMX", false),
            (3, "change 1.37 USDC to ETH", true),
        ] {
            let wallet = Pretend::with_a_bet_and_its_stop(35).await;
            assert!(!wallet.tend().await, "{}", wallet.problem());
            {
                let mut chain = wallet.chain();
                (chain.ether, chain.coins) = (LOW_ETHER / 2, KEEP_ETHER * 2);
            }
            wallet.trader.to_cash().unwrap();
            fails(&wallet, times, failed);
            assert_eq!(wallet.tend().await, is_sent, "{}", wallet.problem());
            assert_eq!(wallet.problem().contains(why), !is_sent);
        }
    }

    #[tokio::test]
    async fn an_order_that_cannot_be_taken_back_holds_up_no_other() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        (wallet.chain().bet, wallet.chain().cash) = (None, 50_000_000);
        wallet.ended(35).await;
        let other: Word = [6; 32];
        let key = wallet.trader.book().changes(1).unwrap()[0].position.clone();
        let renamed = "UPDATE changes SET gmx_order = ?1 WHERE kind = 'stop'";
        (wallet.trader.book()).run(renamed, &hex(&other));
        wallet.placed_at(Change::TakeProfit(1_500.0), &key, 5);
        let by_rule = "UPDATE changes SET by_rule = ?1 WHERE kind = 'take_profit'";
        (wallet.trader.book()).run(by_rule, "1");
        wallet.chain().orders = vec![(ORDER, true), (other, true)];
        for order in [other, ORDER] {
            let why = format!("take back order {} that GMX did not do", &hex(&order)[..10]);
            assert!(wallet.tend().await, "{}", wallet.problem());
            assert_eq!(wallet.mined(), why);
            fails(&wallet, 3, &why);
        }
        // Both failed too often by now, so the sales have their turn.
        assert!(!wallet.tend().await);
        assert!(wallet.problem().contains("so it waits"));
    }

    #[tokio::test]
    async fn an_opening_is_followed_before_anything_else_is_sent_or_asked_for() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await, "{}", wallet.problem());
        wallet.mined();
        // GMX has the order. Nothing that takes long begins, such as the decision of the next hour.
        wallet.chain().orders = vec![(ORDER, true)];
        (wallet.trader.book()).run(
            "UPDATE facts SET value = ?1 WHERE name = 'decided'",
            "2026-01-01T00:00:00Z",
        );
        let mut doubt = Doubt::default();
        assert_eq!(wallet.trader.step(&mut doubt).await.unwrap(), SOON);
        assert!(wallet.trader.waits_for_an_opening().unwrap());
        // An opening of which nobody hears any more holds up nothing.
        (wallet.trader.book()).run(
            "UPDATE changes SET asked_at = ?1",
            &(now() - 2 * SENDS_WITHIN).to_string(),
        );
        assert!(!wallet.trader.waits_for_an_opening().unwrap());
        (wallet.trader.book()).run("UPDATE changes SET asked_at = ?1", &now().to_string());

        // It is done, and the owner wants something of it. First it is known, and then it gets its stop.
        wallet.chain().orders.clear();
        wallet.executed();
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.cash, chain.stop) = (Some(35), 15_000_000, 2_400);
        }
        let key = wallet.bets()[0].position.clone();
        let of = (key.as_str(), "ETH", false);
        (wallet.trader.book())
            .ask_change(of, Change::TakeProfit(1_500.0), now())
            .unwrap();
        let sent = wallet.chain().sent.len();
        assert!(!wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.chain().sent.len(), sent);
        assert!(!wallet.trader.waits_for_an_opening().unwrap());
    }

    #[tokio::test]
    async fn nothing_is_opened_with_the_dollars_for_its_stop() {
        for (cash, is_sent) in [(28_000_000, true), (27_980_000, false)] {
            let wallet = Pretend::for_bets(true, -0.6).await;
            let key = wallet.bet_key().await;
            let wish = Change::Open {
                dollars: 25.0,
                size: 25.0,
            };
            (wallet.trader.book())
                .ask_by_rule((&key, "ETH", false), wish, now())
                .unwrap();
            wallet.chain().cash = cash;
            assert_eq!(wallet.tend().await, is_sent, "{}", wallet.problem());
            if !is_sent {
                assert!(wallet.last().why.unwrap().contains("for its stop"));
            }
        }
    }

    #[tokio::test]
    async fn a_coin_that_did_not_fail_is_sold_also_after_others_did() {
        for (failed, tries) in [("BTC", true), ("ETH", false)] {
            let wallet = Pretend::for_bets(false, 0.0).await;
            (wallet.chain().coins, wallet.chain().ether) = (20_000_000_000_000_000, KEEP_ETHER);
            fails(
                &wallet,
                3,
                &format!("let Uniswap take the {failed} of the next swap"),
            );
            let mut doubt = Doubt::default();
            let why = wallet
                .trader
                .step(&mut doubt)
                .await
                .unwrap_err()
                .to_string();
            assert_eq!(why.contains("Uniswap pays"), tries, "{why}");
            assert_eq!(why.contains("3 transactions failed"), !tries, "{why}");
        }
    }

    #[tokio::test]
    async fn a_sale_offers_what_is_left_for_its_fee_and_nothing_else_does() {
        let wallet = Pretend::for_bets(false, 0.0).await;
        let step = || Step {
            why: "a test".into(),
            trade: None,
            moment: None,
            change: None,
            action: wrap(0),
        };
        let (gas, max_fee) = wallet.trader.fee_for(&step().action).await.unwrap();
        let most = u128::from(gas) * max_fee;
        let mut seen = wallet.trader.look(9).await.unwrap();
        for (ether, leaving, is_sent) in [
            (most, false, true),
            (most - 1, false, false),
            (most / 2, true, false),
            (most / 5 * 3, true, true),
        ] {
            seen.has.ether = ether;
            let done = wallet.trader.send(step(), &seen, leaving).await;
            assert_eq!(done.is_ok(), is_sent, "{ether} {most} {done:?}");
            (wallet.trader.book()).run("DELETE FROM sent WHERE why = ?1", "a test");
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
        assert_eq!(wallet.problem(), "");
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
        assert!(wallet.mined().starts_with("take back order 0x"));
        wallet.chain().orders.remove(0);
        wallet.chain().changes.clear();
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(wallet.mined().starts_with("take back order 0x"));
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
            (wallet
                .trader
                .count_bets(&mut seen, &look, (&smaller, None), block))
            .is_ok()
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
        // All of it may be about $41.30 by now, with what its orders cost. The rule itself would want more.
        for (size, is_sent) in [(41.7, false), (40.9, true)] {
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
            (value - view.value - 4.04).abs() < 0.01,
            "{} {}",
            value,
            view.value
        );
        assert!(
            (view.start - 70.0).abs() < 0.01 && view.drawdown > 0.0575,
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
        let costs = now
            .costs_since(&before, &[102_000.0, 2_000.0], COSTS)
            .unwrap();
        assert!(costs > 39.62, "{costs}");
        // A new one of $500 that loses $30 before it is counted for the first time.
        let mut new = bet(500, 16.45, 106_000.0, -0.005);
        new.held[0].as_mut().unwrap().entry = Some(100_000.0);
        let costs = new.costs_since(&Bets::default(), &[106_000.0, 2_000.0], COSTS);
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
        let costs = bet(2, 50.0, 0.25).costs_since(&bet(1, 30.0, 0.15), &prices, COSTS);
        assert_eq!(costs, Some(25.0));
        // And nobody can lose more than is behind it.
        assert_eq!(bet(1, 50.0, 0.25).value(&[50_000.0, 1_700.0]), 0.0);
    }

    // ── Ether for the orders ──────────────────────────────────────────────────

    #[tokio::test]
    async fn the_ether_for_a_stop_can_always_be_fetched() {
        // The network takes more than on other days, so the stop needs more than the wallet keeps.
        let wallet = Pretend::with_a_bet(35).await;
        {
            let mut chain = wallet.chain();
            (chain.ether, chain.base_fee) = (700_000_000_000_000, 70_000_000);
        }
        // Uniswap is not there in these tests, so it says that it wanted to ask it.
        assert!(!wallet.tend().await);
        assert!(wallet.problem().contains("change"), "{}", wallet.problem());
        // What is there is enough for it, but not for all that it would like to have.
        wallet.chain().coins = 600_000_000_000_000;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "get ether ready for an order on GMX");
        (wallet.chain().ether, wallet.chain().coins) = (1_380_000_000_000_000, 0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
    }

    #[tokio::test]
    async fn the_way_to_more_ether() {
        let wallet = Pretend::for_bets(true, 0.0).await;
        let mut seen = wallet.trader.look(9).await.unwrap();
        (seen.has.ether, seen.has.coins[ETHER]) = (KEEP_ETHER, KEEP_ETHER / 4);
        assert_eq!(seen.way_to(KEEP_ETHER, 9 * KEEP_ETHER), Way::Enough);
        // No more than what is there, and no more than what it wants.
        let needs = KEEP_ETHER / 10 * 11;
        let all = Way::Unwrap(KEEP_ETHER / 4);
        assert_eq!(seen.way_to(needs, 2 * KEEP_ETHER), all);
        let some = Way::Unwrap(KEEP_ETHER / 5);
        assert_eq!(seen.way_to(needs, KEEP_ETHER / 5 * 6), some);
        // What it takes to unwrap it has to be there too.
        let buys = |way: Way| match way {
            Way::Buy { least, most } => (least, most),
            other => panic!("{other:?}"),
        };
        let (least, most) = buys(seen.way_to(KEEP_ETHER / 4 * 5, 0));
        assert!(least > 0 && least < 50_000, "{least}");
        // Less than a dollar only if there is no more.
        assert_eq!(most, 1_050_000);
        // $2.40 are missing of that, with what Uniswap may pay less, and its own fees.
        let (_, most) = buys(seen.way_to(KEEP_ETHER / 4 * 5, KEEP_ETHER / 4 * 9));
        assert!((2_430_000..2_450_000).contains(&most), "{most}");
        // The least is never more than what it offers, at any fee.
        for base_fee in [10_000_000, 40_000_000, 300_000_000] {
            seen.base_fee = base_fee;
            for needs in (11..40).map(|part| part * KEEP_ETHER / 8) {
                let (least, most) = buys(seen.way_to(needs, needs / 2));
                assert!(least <= most);
            }
        }
        // A little dearer network takes no second purchase.
        assert_eq!(with_some_more(4 * KEEP_ETHER), 5 * KEEP_ETHER);
        assert_eq!(with_some_more(0), KEEP_ETHER);
    }

    #[tokio::test]
    async fn the_ether_for_all_of_it_comes_before_an_opening() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        let orders = wallet.trader.look(9).await.unwrap().orders.unwrap();
        // All of this pays for the three orders, each at twice what the network takes now.
        let terms = wallet.trader.terms().await.unwrap();
        let sends = 3 * MOST_WORK * 20_000_000 * 2;
        assert!(orders.purse >= 3 * terms.fee(20_000_000) + sends);
        assert!(orders.purse >= 3 * orders.one && orders.one > orders.keepers);
        // While something is missing it is not even asked for.
        wallet.chain().ether = orders.purse;
        assert!(!wallet.tend().await);
        assert!(wallet.problem().contains("change"), "{}", wallet.problem());
        assert!(wallet.trader.book().changes(1).unwrap().is_empty());
        // Wrapped ether is not sold first and then bought again. Only what is over is sold.
        wallet.chain().coins = 2 * KEEP_ETHER;
        assert!(!wallet.tend().await);
        assert_eq!(wallet.problem(), "");
        wallet.chain().coins = KEEP_ETHER / 2;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "get ether ready for an order on GMX");
        assert!(wallet.trader.book().changes(1).unwrap().is_empty());
        // Then it is opened with what the wallet has after that.
        (wallet.chain().ether, wallet.chain().coins) = (orders.purse / 4 * 5, 0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert!(matches!(wallet.last().change, Change::Open { .. }));

        // The network gets dearer after it was asked for: that is no failure, and it is asked for anew.
        let wallet = Pretend::for_bets(true, -0.5).await;
        let wish = Change::Open {
            dollars: 25.0,
            size: 25.0,
        };
        wallet.asks(&wallet.bet_key().await, wish);
        wallet.chain().ether = orders.purse - 1;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        assert!(wallet.trader.book().changes(1).unwrap().is_empty());
        let failed = wallet.trader.book().failed_by_rule("ETH", wish, 0);
        assert_eq!(failed.unwrap(), 0);
    }

    #[tokio::test]
    async fn what_the_ether_costs_is_not_put_into_the_position() {
        let wallet = Pretend::for_bets(true, -1.0).await;
        let orders = wallet.trader.look(9).await.unwrap().orders.unwrap();
        // $8 are enough for the smallest position, and $9 are not if the ether for it is missing.
        for (cash, ether, fetches, opens) in [
            (50, orders.purse, true, false),
            (50, 2 * orders.purse, false, true),
            (8, 2 * orders.purse, false, true),
            (9, orders.purse / 2, false, false),
            // For the first one there are few dollars, and it takes only what it needs.
            (9, orders.purse, true, false),
        ] {
            let wallet = Pretend::for_bets(true, -1.0).await;
            (wallet.chain().ether, wallet.chain().cash) = (ether, cash * 1_000_000);
            wallet.wants(-1.0);
            assert_eq!(wallet.tend().await, opens, "{cash} {}", wallet.problem());
            assert_eq!(wallet.problem().contains("change"), fetches, "{cash}");
            assert_eq!(wallet.chain().sent.len(), usize::from(opens));
        }
        // After the ether $5.30 would be left, which is so near the smallest that it may not be enough.
        (wallet.chain().ether, wallet.chain().cash) = (orders.purse, 8_500_000);
        wallet.wants(-1.0);
        assert!(!wallet.tend().await);
        assert_eq!(wallet.problem(), "");
    }

    #[tokio::test]
    async fn at_dear_fees_nothing_is_opened_and_nothing_else_is_held_up() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        // Its stop would cost more than $1.50.
        wallet.chain().base_fee = 70_000_000;
        wallet.wants(-0.5);
        let mut seen = wallet.trader.look(9).await.unwrap();
        assert!(seen.orders.is_some() && seen.for_an_opening().is_none());
        assert!(!wallet.tend().await && wallet.chain().sent.is_empty());
        assert_eq!(wallet.problem(), "");
        assert!(wallet.trader.book().changes(1).unwrap().is_empty());
        let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, 9).await;
        let fetches = wallet.trader.wish_for_bets(&look.unwrap(), &mut seen, true);
        assert!(!fetches.unwrap() && seen.bets.is_off == [false; COINS.len()]);
    }

    #[tokio::test]
    async fn a_stop_that_is_too_dear_waits_and_is_no_failure() {
        let wallet = Pretend::with_a_bet(35).await;
        wallet.chain().base_fee = 300_000_000;
        for _ in 0..4 {
            assert!(!wallet.tend().await);
            assert!(wallet.problem().contains("keepers"), "{}", wallet.problem());
            assert_eq!(wallet.last().state, Progress::Asked);
        }
        wallet.chain().base_fee = 20_000_000;
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
    }

    #[tokio::test]
    async fn an_order_that_ends_something_needs_only_what_it_costs() {
        let wallet = Pretend::with_a_bet(35).await;
        let terms = wallet.trader.terms().await.unwrap();
        // Less than what is kept for it, and no dollars to buy more. The node says what it really takes.
        let costs = terms.costs(20_000_000);
        (wallet.chain().ether, wallet.chain().cash) = (costs.one - 1_000, 0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
        // A few cents are enough, if they are what is missing.
        let wallet = Pretend::with_a_bet(35).await;
        (wallet.chain().ether, wallet.chain().cash) = (costs.keepers - 1_000, 800_000);
        assert!(!wallet.tend().await);
        assert!(wallet.problem().contains("change"), "{}", wallet.problem());
        (wallet.chain().ether, wallet.chain().cash) = (costs.keepers - 1_000, 1_000);
        assert!(!wallet.tend().await);
        assert!(
            wallet.problem().contains("too little ether"),
            "{}",
            wallet.problem()
        );
    }

    #[tokio::test]
    async fn ether_that_a_bet_may_need_is_not_sold() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        {
            let mut chain = wallet.chain();
            (chain.ether, chain.coins) = (KEEP_ETHER, KEEP_ETHER);
            chain.base_fee = 30_000_000;
        }
        let look = async || {
            let mut seen = wallet.trader.look(9).await.unwrap();
            let bet = Bet {
                key: [1; 32],
                long: false,
                units: 35,
                brings: 35.0,
                price: 2_000.0,
                entry: None,
                per_dollar: -0.0175,
            };
            seen.bets.held[ETHER] = Some(bet);
            seen
        };
        let mut seen = look().await;
        let orders = wallet.trader.terms().await.unwrap().costs(50_000_000);
        seen.orders = Some(orders);
        let missing = KEEP_ETHER / 4;
        seen.has.ether = 2 * orders.one - missing;
        assert_eq!(seen.for_gmx(true), 0);
        assert_eq!(seen.for_gmx(false), missing);
        let nothing = Wanted {
            coin: 0.0,
            bet: 0.0,
            most: 0.0,
            most_coins: 0.0,
            coin_is_off: true,
            bet_is_off: false,
        };
        assert_eq!(seen.surplus(ETHER, nothing), KEEP_ETHER - missing);
        let sold = |seen: &Seen| {
            let ways = wallet.trader.ways_out(seen).unwrap();
            ways.into_iter().find_map(|way| match way {
                WayOut::Sell(deal) => Some(deal.units),
                _ => None,
            })
        };
        // On the way out of everything only what the end costs, and nothing if it cannot be paid for.
        seen.has.ether = orders.one - missing;
        assert_eq!(sold(&seen), Some(KEEP_ETHER - missing));
        seen.orders = wallet
            .trader
            .terms()
            .await
            .ok()
            .map(|terms| terms.costs(300_000_000));
        assert_eq!((seen.for_gmx(false), seen.for_gmx(true)), (0, 0));
        assert_eq!(sold(&seen), Some(KEEP_ETHER));
        seen.orders = Some(orders);
        // What was fetched for an opening stays, also before there is anything.
        (seen.bets, seen.opens) = (Bets::default(), true);
        let missing = with_some_more(orders.purse) - seen.has.ether;
        assert_eq!(seen.for_gmx(false), missing.min(KEEP_ETHER));
        assert_eq!(seen.for_gmx(true), 0);
        // Once there is nothing on GMX, all of it is.
        seen.opens = false;
        assert_eq!(seen.surplus(ETHER, nothing), KEEP_ETHER);
        assert_eq!(sold(&seen), Some(KEEP_ETHER));
    }

    #[tokio::test]
    async fn ether_for_the_sales_comes_before_the_ether_is_sold() {
        // $30 of ether and $18 of bitcoin, and the network is forty times as dear as on other days.
        let wallet = Pretend::for_bets(false, 0.0).await;
        let mut seen = wallet.trader.look(9).await.unwrap();
        seen.has.coins = [36_000, 15_000_000_000_000_000];
        seen.has.ether = 459_000_000_000_000;
        seen.prices[0] = 50_000.0;
        let sells = |ways: &[WayOut]| -> Vec<usize> {
            let sold = ways.iter().filter_map(|way| match way {
                WayOut::Sell(deal) => Some(deal.coin),
                _ => None,
            });
            sold.collect()
        };
        for (base_fee, is_first) in [(20_000_000, false), (900_000_000, true)] {
            seen.base_fee = base_fee;
            let ways = wallet.trader.ways_out(&seen).unwrap();
            // The ether is the last one, though it is the largest. While there is too little for the
            // sales, nothing else is sent, or it could take what fills it up.
            let sold = if is_first { vec![] } else { vec![0, ETHER] };
            assert_eq!(sells(&ways), sold, "{base_fee}");
            let prepares = |way: &WayOut| matches!(way, WayOut::Prepare(_));
            assert!(prepares(&ways[0]) == is_first && (ways.len() == 1) == is_first);
            // The same for one at its stop, and nothing for none.
            let hit = wallet.trader.ways_at_a_stop(&seen, [36_000, 0]).unwrap();
            assert!(hit.len() == 1 && prepares(&hit[0]) == is_first);
            let hit = wallet.trader.ways_at_a_stop(&seen, [0, 0]).unwrap();
            assert!(hit.is_empty());
            // And then it is more than what it has to have, or the next look would do it again.
            assert!(seen.keeps_ether() > seen.low_ether() / 4 * 5);
        }
    }

    // ── What the eighth review found ──────────────────────────────────────────

    #[tokio::test]
    async fn the_ether_for_fees_makes_no_short_of_a_small_signal() {
        for (ether, coins, signal, opens) in [
            (3 * KEEP_ETHER, 0, -0.1, false),
            (KEEP_ETHER, 0, -0.1, false),
            // Also not when coins of the other side have to go.
            (KEEP_ETHER, 3 * KEEP_ETHER, -0.1, false),
            (3 * KEEP_ETHER, 0, -0.4, true),
        ] {
            let wallet = Pretend::for_bets(true, signal).await;
            wallet.trader.set_leverage(10.0).unwrap();
            (wallet.chain().ether, wallet.chain().coins) = (ether, coins);
            wallet.wants(signal);
            let seen = wallet.trader.look(9).await.unwrap();
            let wanted = seen.wants(&wallet.trader.book()).unwrap()[ETHER];
            assert_eq!(wanted.bet_is_off, opens);
            assert_eq!(wallet.tend().await, opens, "{signal} {}", wallet.problem());
            assert_eq!(wallet.chain().sent.is_empty(), !opens);
        }
    }

    #[tokio::test]
    async fn a_part_is_not_closed_when_all_of_it_has_to_go() {
        let id = |wallet: &Pretend| wallet.trader.book().changes(1).unwrap()[0].id;
        for what in ["cash", "no shorts", "less leverage", "nothing"] {
            let wallet = Pretend::with_a_bet_and_its_stop(35).await;
            assert!(!wallet.tend().await, "{}", wallet.problem());
            let key = wallet.bet_key().await;
            {
                let of = (key.as_str(), "ETH", false);
                let book = wallet.trader.book();
                book.ask_change(of, Change::Close(0.4), now()).unwrap();
            }
            let part = id(&wallet);
            assert!(wallet.trader.book().may_still(part).unwrap());
            // All of these while the order is made.
            match what {
                "cash" => wallet.trader.to_cash().unwrap(),
                "no shorts" => wallet.trader.allow_bets(false).unwrap(),
                "less leverage" => wallet.trader.set_leverage(2.0).unwrap(),
                _ => {}
            }
            let may = wallet.trader.book().may_still(part).unwrap();
            assert_eq!(may, what == "nothing", "{what}");
            // For a position of the owner it is theirs to say.
            wallet.trader.book().forget_bet(&key).unwrap();
            assert!(wallet.trader.book().may_still(part).unwrap());
        }
    }

    #[tokio::test]
    async fn a_part_that_the_rule_asked_for_gives_way_to_all_of_it() {
        // $43 of ether with $5 behind it, and then nothing may be borrowed any more.
        let wallet = with_a_long(1.5).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        let key = long_key(&wallet).await;
        let of = (key.as_str(), "ETH", true);
        (wallet
            .trader
            .book()
            .ask_by_rule(of, Change::Close(0.4), now()))
        .unwrap();
        wallet.trader.set_leverage(1.0).unwrap();
        wallet.wants(1.0);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));

        // And a short that the owner allows no more.
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        wallet.asks(&wallet.bet_key().await, Change::Close(0.4));
        wallet.trader.allow_bets(false).unwrap();
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
    }

    #[tokio::test]
    async fn what_an_order_of_the_owner_leaves_is_closed_when_all_has_to_go() {
        for stops in [true, false] {
            let wallet = Pretend::with_a_bet_and_its_stop(35).await;
            assert!(!wallet.tend().await, "{}", wallet.problem());
            let key = wallet.bet_key().await;
            let order: Word = [6; 32];
            wallet.placed_at(Change::Close(0.4), &key, 5);
            let of_it = "UPDATE changes SET gmx_order = ?1 WHERE kind = 'close'";
            (wallet.trader.book()).run(of_it, &hex(&order));
            if stops {
                wallet.trader.to_cash().unwrap();
            }
            made_smaller(&wallet, [3; 32], order).await;
            wallet.tend().await;
            assert_eq!(
                wallet.bets().len(),
                usize::from(stops),
                "{}",
                wallet.problem()
            );
        }
    }

    #[tokio::test]
    async fn nothing_else_is_done_before_a_new_one_has_its_stop() {
        let wallet = Pretend::with_a_bet(35).await;
        // The decision of this hour would take minutes, and here it is not possible at all.
        (wallet.trader.book()).run(
            "UPDATE facts SET value = ?1 WHERE name = 'decided'",
            "2026-01-01T00:00:00Z",
        );
        wallet.chain().refuses = 9;
        let mut doubt = Doubt::default();
        for _ in 0..2 {
            assert_eq!(wallet.trader.step(&mut doubt).await.unwrap(), SOON);
            assert!(!wallet.problem().is_empty());
        }
        assert!(wallet.trader.waits_for_a_stop());
        // A frozen one does nothing either.
        wallet.chain().orders = vec![(ORDER, true)];
        wallet.chain().frozen = true;
        wallet.chain().refuses = 9;
        assert!(!wallet.tend().await);
        assert!(wallet.trader.waits_for_a_stop());
        // But not for ever.
        let long_ago = Instant::now()
            .checked_sub(Duration::from_secs(601))
            .unwrap();
        wallet.trader.known().bare = Some(long_ago);
        assert!(!wallet.trader.waits_for_a_stop());
        // And one of the owner needs none.
        let wallet = Pretend::for_bets(false, 0.0).await;
        wallet.chain().bet = Some(35);
        wallet.tend().await;
        let positions = wallet.trader.view().positions.unwrap();
        assert!(positions[0].is_bare() && !positions[0].by_rule);
        assert!(!wallet.trader.waits_for_a_stop());
    }

    #[tokio::test]
    async fn what_an_order_may_cost_is_no_money_of_the_owner() {
        let wallet = Pretend::for_bets(true, 0.0).await;
        let mut seen = wallet.trader.look(9).await.unwrap();
        let terms = wallet.trader.terms().await.unwrap();
        let mut fees = |base_fee: u128| {
            let orders = terms.costs(base_fee);
            seen.orders = Some(orders);
            // The opening is the dearest of them, and a bet that is over brings back what two had.
            let opens = seen.price_of(orders.purse - 2 * orders.one);
            let ends = seen.price_of(2 * orders.keepers);
            (seen.fees_of_an_order(), opens.max(ends / 3.0 * 2.0))
        };
        // $3 that the owner adds while a stop is placed for 33 cents are theirs, as the ninth review
        // reckoned it.
        assert!(fees(10_000_000).0 < 3.0 - 0.33);
        for base_fee in [10_000_000, 20_000_000, 50_000_000, 80_000_000] {
            let (fees, most) = fees(base_fee);
            assert!(fees >= most, "{base_fee}: {fees} {most}");
        }
        assert_eq!(fees(900_000_000).0, MOST_COSTS);
        seen.orders = None;
        assert_eq!(seen.fees_of_an_order(), MOST_COSTS);
    }

    #[tokio::test]
    async fn nothing_is_opened_while_another_one_has_no_stop() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        let mut seen = wallet.trader.look(9).await.unwrap();
        let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, 9).await;
        let look = look.unwrap();
        // Also after the minutes in which nothing else is done.
        let long_ago = Instant::now()
            .checked_sub(Duration::from_secs(601))
            .unwrap();
        wallet.trader.known().bare = Some(long_ago);
        let fetches = wallet.trader.wish_for_bets(&look, &mut seen, true);
        assert!(!fetches.unwrap() && !seen.opens);
        assert_eq!(seen.bets.is_off, [false; COINS.len()]);
        assert!(wallet.trader.book().changes(1).unwrap().is_empty());
        // One that was asked for before waits.
        let wish = Change::Open {
            dollars: 25.0,
            size: 25.0,
        };
        wallet.asks(&wallet.bet_key().await, wish);
        let sent = wallet.trader.next_change(&look, &seen, true).await;
        assert!(!sent.unwrap() && wallet.chain().sent.is_empty());
        wallet.trader.known().bare = None;
        let sent = wallet.trader.next_change(&look, &seen, true).await;
        assert!(sent.unwrap());
    }

    #[tokio::test]
    async fn after_failures_the_ether_for_fees_comes_before_the_sales_too() {
        let wallet = Pretend::for_bets(false, 0.0).await;
        (wallet.chain().coins, wallet.chain().ether) = (20_000_000_000_000_000, LOW_ETHER / 2);
        fails(&wallet, 3, "let Uniswap take the BTC of the next swap");
        let mut doubt = Doubt::default();
        let done = wallet.trader.step(&mut doubt).await;
        assert_eq!(done.unwrap(), SOON);
        assert_eq!(wallet.mined(), "fill up the ether for network fees");
        // Without it the wrapped ether is not sold either, or nothing could pay for the rest.
        fails(&wallet, 3, "fill up the ether for network fees");
        let why = wallet.trader.step(&mut doubt).await.unwrap_err();
        assert!(why.to_string().contains("could not fill up"), "{why}");
    }

    #[tokio::test]
    async fn who_made_it_smaller_is_asked_again_when_the_owner_wants_cash_meanwhile() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        made_smaller(&wallet, [3; 32], [8; 32]).await;
        let block = wallet.chain().block;
        let mut seen = wallet.trader.look(block).await.unwrap();
        let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, block).await;
        let smaller = wallet.trader.who_made_smaller(&look, block).await;
        assert!(matches!(smaller[..], [(_, Ok(false))]));
        // The answer is from before the owner asked for it.
        wallet.trader.to_cash().unwrap();
        let counted = wallet
            .trader
            .count_bets(&mut seen, &look, (&smaller, None), block);
        assert!(counted.is_err() && wallet.bets().len() == 1);
        // Until then the program does not close it, because it can be the owner's.
        let sent = wallet.chain().sent.len();
        let tended = wallet
            .trader
            .tend_positions(&mut seen, block, look, false)
            .await;
        assert!(!tended && wallet.chain().sent.len() == sent);
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
        // An answer from after it counts at once.
        let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, block).await;
        let stopped = wallet.trader.book().stopped().unwrap().map(|stop| stop.at);
        let counted = (wallet.trader).count_bets(&mut seen, &look, (&smaller, stopped), block);
        assert!(counted.is_ok() && wallet.bets().is_empty());
    }

    // ── What the tenth review found ───────────────────────────────────────────

    #[tokio::test]
    async fn a_new_one_that_is_not_seen_yet_is_looked_for_at_once() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await, "{}", wallet.problem());
        wallet.mined();
        // GMX has done the order, but the look is from just before. The next decision would take minutes.
        wallet.executed();
        (wallet.trader.book()).run(
            "UPDATE facts SET value = ?1 WHERE name = 'decided'",
            "2026-01-01T00:00:00Z",
        );
        let mut doubt = Doubt::default();
        let pause = wallet.trader.step(&mut doubt).await;
        assert_eq!(pause.unwrap(), SOON);
        assert_eq!(wallet.last().state, Progress::Done);
    }

    #[tokio::test]
    async fn a_missing_stop_does_not_hold_up_what_pays_for_it() {
        let wallet = Pretend::with_a_bet(35).await;
        (wallet.chain().ether, wallet.chain().coins) = (LOW_ETHER / 4, 2 * KEEP_ETHER);
        fails(&wallet, 3, "get ether ready for an order on GMX");
        let mut doubt = Doubt::default();
        let pause = wallet.trader.step(&mut doubt).await;
        assert_eq!(pause.unwrap(), SOON);
        assert_eq!(wallet.mined(), "fill up the ether for network fees");
    }

    #[tokio::test]
    async fn nothing_is_done_while_nobody_says_what_the_network_takes() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        wallet.chain().hides_fee = true;
        assert!(wallet.trader.look(9).await.is_err());
        let mut doubt = Doubt::default();
        assert!(wallet.trader.step(&mut doubt).await.is_err());
        assert!(wallet.chain().sent.is_empty());
    }

    #[tokio::test]
    async fn the_ether_for_a_stop_stays_too_and_a_frozen_stop_is_none() {
        let wallet = Pretend::with_a_bet(35).await;
        let terms = wallet.trader.terms().await.unwrap();
        let one = terms.costs(80_000_000).one;
        assert!(one > KEEP_ETHER);
        wallet.chain().base_fee = 80_000_000;
        (wallet.chain().ether, wallet.chain().coins) = (LOW_ETHER, 2 * KEEP_ETHER);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "get ether ready for an order on GMX");
        assert_eq!(wallet.trader.kept().unwrap(), with_some_more(one));

        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        for frozen in [false, true] {
            wallet.chain().frozen = frozen;
            wallet.tend().await;
            let positions = wallet.trader.view().positions.unwrap();
            assert_eq!(positions[0].is_bare(), frozen);
        }
    }

    #[tokio::test]
    async fn ether_that_was_fetched_stays_whatever_the_fees_are_later() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        let orders = wallet.trader.look(9).await.unwrap().orders.unwrap();
        assert_eq!(wallet.trader.kept().unwrap(), 0);
        (wallet.chain().ether, wallet.chain().coins) = (orders.purse, KEEP_ETHER / 2);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.mined(), "get ether ready for an order on GMX");
        let kept = with_some_more(orders.purse);
        assert_eq!(wallet.trader.kept().unwrap(), kept);
        // Cheaper, too dear for any order, and nothing to open any more.
        (wallet.chain().ether, wallet.chain().coins) = (KEEP_ETHER / 2, 2 * KEEP_ETHER);
        for base_fee in [1_000_000, 20_000_000, 900_000_000] {
            wallet.chain().base_fee = base_fee;
            let mut seen = wallet.trader.look(9).await.unwrap();
            assert!(!seen.opens && seen.for_gmx(false) == kept - KEEP_ETHER / 2);
            // The next one is never less than that.
            wallet.trader.keeps(&seen, 1).unwrap();
            assert_eq!(wallet.trader.kept().unwrap(), kept);
            // It is not wrapped either, until everything is sold.
            seen.has.ether = 9 * KEEP_ETHER;
            assert!(wallet.trader.prepare(&seen).is_none());
        }
        (wallet.trader.book()).run("UPDATE sent SET at = at - ?1", "3600001");
        assert_eq!(wallet.trader.kept().unwrap(), 0);
    }

    #[tokio::test]
    async fn on_the_way_out_only_the_ether_for_the_ends_stays() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        let terms = wallet.trader.terms().await.unwrap();
        let mut seen = wallet.trader.look(9).await.unwrap();
        seen.bets.held[ETHER] = Some(Bet {
            key: [1; 32],
            long: false,
            units: 35,
            brings: 35.0,
            price: 2_000.0,
            entry: None,
            per_dollar: -0.0175,
        });
        seen.has.ether = 11 * KEEP_ETHER;
        let wraps = |seen: &Seen| wallet.trader.prepare(seen).map(|step| step.action);
        // The keepers would cost more than $2, so nothing is sent to them. But it may be again.
        seen.orders = Some(terms.costs(200_000_000));
        assert_eq!(wraps(&seen), None);
        wallet.trader.to_cash().unwrap();
        seen.kept = 9 * KEEP_ETHER;
        assert_eq!(wraps(&seen), Some(wrap(8 * KEEP_ETHER)));
        // What the end costs stays, and a little more.
        seen.prices[ETHER] = 500.0;
        let ends = with_some_more(terms.costs(200_000_000).one);
        assert!(ends > 3 * KEEP_ETHER);
        assert_eq!(wraps(&seen), Some(wrap(11 * KEEP_ETHER - ends)));
    }

    #[tokio::test]
    async fn an_opening_that_was_never_sent_costs_nothing() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        let orders = wallet.trader.look(9).await.unwrap().orders.unwrap();
        // It is also larger than it may be now, for the same reason.
        let wish = Change::Open {
            dollars: 49.0,
            size: 49.0,
        };
        wallet.asks(&wallet.bet_key().await, wish);
        assert!(wallet.trader.book().bought_since(0).unwrap() > 48.0);
        wallet.chain().ether = orders.purse - 1;
        assert!(!wallet.tend().await, "{}", wallet.problem());
        assert!(wallet.trader.book().changes(9).unwrap().is_empty());
        assert_eq!(wallet.trader.book().bought_since(0).unwrap(), 0.0);
        // One for which something was sent stays in the file.
        wallet.asks(&wallet.bet_key().await, wish);
        let id = wallet.last().id;
        fails(&wallet, 1, "a test");
        (wallet.trader.book()).run("UPDATE sent SET change = ?1", &id.to_string());
        assert!(!wallet.trader.book().drop_change(id).unwrap());
        assert_eq!(wallet.last().id, id);
    }

    #[tokio::test]
    async fn after_too_many_failures_no_ether_is_fetched_for_an_opening() {
        for (times, is_sent) in [(2, true), (3, false)] {
            let wallet = Pretend::for_bets(true, -0.5).await;
            (wallet.chain().ether, wallet.chain().coins) = (KEEP_ETHER / 2, KEEP_ETHER);
            // Longer ago than what would hold up only the ether itself.
            fails(&wallet, times, "let Uniswap take the BTC of the next swap");
            let long_ago = "UPDATE sent SET state = 'failed', at = at - ?1";
            (wallet.trader.book()).run(long_ago, "1800000");
            assert_eq!(wallet.tend().await, is_sent, "{}", wallet.problem());
            assert_eq!(wallet.problem().contains("for some hours"), !is_sent);
        }
    }

    #[tokio::test]
    async fn few_dollars_buy_only_the_ether_that_is_needed() {
        let wallet = Pretend::for_bets(true, -1.0).await;
        let mut seen = wallet.trader.look(9).await.unwrap();
        let orders = seen.orders.unwrap();
        (seen.has.ether, seen.has.coins[ETHER]) = (orders.purse, 0);
        let mut buys = |cash: u128, times: f64| {
            seen.has.cash = cash;
            match seen.way_to_a_purse(orders, Leverage::of(Some(times))) {
                Way::Buy { least, most } => (least, most),
                other => panic!("{other:?}"),
            }
        };
        let (least, most) = buys(50_000_000, 1.0);
        assert!(least < 200_000 && most == 1_050_000, "{least} {most}");
        // $5.50 for the position and $3 stay.
        let (_, most) = buys(9_000_000, 1.0);
        assert!((470_000..490_000).contains(&most), "{most}");
        assert_eq!(buys(8_000_000, 1.0), (least, least));
        // With borrowed money there is less behind it.
        assert_eq!(buys(9_000_000, 10.0), (least, 1_050_000));
        // And then it is wished for.
        (wallet.chain().ether, wallet.chain().cash) = (orders.purse, 9_000_000);
        wallet.wants(-1.0);
        assert!(!wallet.tend().await);
        assert!(wallet.problem().contains("change"), "{}", wallet.problem());
    }

    #[tokio::test]
    async fn what_is_too_dear_to_open_now_is_opened_later_in_the_hour() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        wallet.chain().base_fee = 70_000_000;
        wallet.chain().ether = KEEP_ETHER;
        let mut doubt = Doubt::default();
        for _ in 0..3 {
            let _ = wallet.trader.step(&mut doubt).await;
        }
        let is_done = |symbol: &str| {
            let targets = wallet.trader.book().targets().unwrap();
            targets
                .iter()
                .any(|target| target.symbol == symbol && target.done)
        };
        assert!(is_done("BTC") && !is_done("ETH"), "{}", wallet.problem());
        (wallet.chain().base_fee, wallet.chain().ether) = (20_000_000, 2 * KEEP_ETHER);
        assert!(wallet.tend().await, "{}", wallet.problem());
    }

    #[tokio::test]
    async fn a_stop_offers_the_network_what_is_left_if_that_is_enough() {
        for (part, is_sent) in [(6, true), (5, false)] {
            let wallet = Pretend::with_a_bet(35).await;
            let terms = wallet.trader.terms().await.unwrap();
            let action = wrap(0);
            let (gas, max_fee) = wallet.trader.fee_for(&action).await.unwrap();
            let network = u128::from(gas) * max_fee;
            (
                wallet.chain().ether,
                wallet.chain().cash,
                wallet.chain().coins,
            ) = (terms.fee(20_000_000) + network / 10 * part, 0, 0);
            assert_eq!(wallet.tend().await, is_sent, "{}", wallet.problem());
        }
    }

    #[tokio::test]
    async fn orders_that_gmx_refuses_again_and_again_wait_longer() {
        for (times, minutes, is_sent) in [
            (8, 30, true),
            (9, 30, false),
            (9, 90, true),
            (17, 90, true),
            (18, 90, false),
        ] {
            let wallet = Pretend::with_a_bet_and_its_stop(35).await;
            assert!(!wallet.tend().await, "{}", wallet.problem());
            let key = wallet.bet_key().await;
            for _ in 0..times {
                let refused = "INSERT INTO changes
                                   (position, symbol, long, kind, amount, asked_at, state, by_rule,
                                    gmx_order)
                               VALUES (?1, 'ETH', 0, 'close', 1, 0, 'failed', 1, ?1)";
                wallet.trader.book().run(refused, &key);
                let at = now() - minutes * 60_000;
                let change = "UPDATE changes SET asked_at = ?1 WHERE asked_at = 0";
                wallet.trader.book().run(change, &at.to_string());
            }
            wallet.wants(0.0);
            assert_eq!(wallet.tend().await, is_sent, "{times} {}", wallet.problem());
            assert_eq!(wallet.problem().contains("GMX refused"), !is_sent);
            if !is_sent {
                // Those for a part of it do not hold up the end of all of it.
                let part =
                    "UPDATE changes SET amount = ?1 WHERE kind = 'close' AND state = 'failed'";
                wallet.trader.book().run(part, "0.5");
                let count = |wish: Change| {
                    let book = wallet.trader.book();
                    book.refused_by_gmx("ETH", wish, now() - 6 * 3_600_000)
                        .unwrap()
                };
                assert_eq!(count(Change::Close(1.0)), 0);
                assert_eq!(count(Change::Close(0.3)), times);
                wallet.trader.book().run(part, "1");
                assert_eq!(count(Change::Close(1.0)), times);
                // While no keeper works at all, nothing is refused and nothing is paid.
                let late = "UPDATE changes SET why = ?1 || '. Closing again' WHERE kind = 'close'";
                wallet.trader.book().run(late, NOT_IN_TIME);
                assert!(wallet.tend().await, "{times} {}", wallet.problem());
            }
        }
    }

    #[tokio::test]
    async fn a_sale_pays_for_a_stop_only_after_the_ether_for_it() {
        let pays = async |ether: u128, failed: usize| {
            let wallet = Pretend::for_bets(false, 0.0).await;
            (wallet.chain().coins, wallet.chain().ether) = (20_000_000_000_000_000, ether);
            fails(&wallet, failed, "let Uniswap take the ETH of the next swap");
            let seen = wallet.trader.look(9).await.unwrap();
            let paid = wallet.trader.pays_for_a_stop(&seen, FAILURES_WITHIN).await;
            match paid {
                Ok(Some(_)) => wallet.mined(),
                Ok(None) => "nothing".into(),
                Err(error) => error.to_string(),
            }
        };
        assert_eq!(
            pays(LOW_ETHER / 2, 0).await,
            "fill up the ether for network fees"
        );
        // One that failed once is tried again, and not three times.
        for failed in [0, 1, 2] {
            let what = pays(KEEP_ETHER, failed).await;
            assert!(what.contains("Uniswap pays"), "{what}");
        }
        assert_eq!(pays(KEEP_ETHER, 3).await, "nothing");
    }

    #[tokio::test]
    async fn what_the_owner_adds_while_an_order_is_placed_is_theirs() {
        // More than a dollar cannot come from an order that is only placed, though one that is over can
        // bring back more.
        for (added, is_theirs) in [(1_500_000, true), (900_000, false)] {
            let wallet = Pretend::with_a_bet(35).await;
            assert!(wallet.tend().await, "{}", wallet.problem());
            wallet.mined();
            let start = wallet.trader.view().start;
            wallet.chain().orders = vec![(ORDER, true)];
            wallet.chain().cash += added;
            assert!(!wallet.tend().await, "{}", wallet.problem());
            let moved = wallet.trader.view().start - start;
            assert_eq!(moved > 1.4, is_theirs, "{moved}");
        }
        let orders = |orders, ever, waits| Bets {
            waits: [waits, 0.0],
            orders,
            ever,
            ..Bets::default()
        };
        let before = orders(1, 1, 5.0);
        assert!(orders(2, 2, 5.0).only_placed(&before));
        assert!(orders(2, 2, 9.0).only_placed(&before));
        // One of them is over.
        assert!(!orders(1, 2, 5.0).only_placed(&before));
        assert!(!orders(2, 2, 0.0).only_placed(&before));
        assert!(!orders(1, 1, 5.0).only_placed(&before));
    }
}
