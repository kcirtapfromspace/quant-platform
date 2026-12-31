//! The bets of the rule on falling prices: positions on GMX that belong to the program.
//!
//! There are none until the owner allows them, see [`Trader::allow_bets`]. A bet has as many dollars
//! behind it as it is large, so nothing is borrowed. Rising prices need none: plain coins cost less.
//!
//! What belongs to the program is written down before there is an order for it. Everything else on
//! GMX is the owner's. A bet that is not as the orders of the program left it is the owner's from
//! then on too, and the rule leaves it alone.

use super::*;
use crate::{
    book::{Asked, OwnBet},
    chain::{hex, Word},
    gmx::{Change, Look, Opening, Position},
};

/// The stop of a bet waits at GMX, this far from the entry, for a time when this program is down.
/// From 2020 to 2026 no hour came closer than 14% before the rule itself had left.
const STOP: f64 = 0.2;
/// Finding out what a bet brought holds up nothing for longer.
const NOTES_FOR: Duration = Duration::from_secs(10);
/// In dollars. For less the fees of GMX's keepers are too large a part.
const SMALLEST_BET: f64 = 5.0;
/// In dollars. This much stays free, to buy ether for the orders that end a bet.
pub(super) const FREE: f64 = 3.0;
/// What the wallet can lose or gain while an order is done. More is money that the owner moves.
/// First in dollars, for the fees. Then of the dollars that an order moves, because the price moves
/// too.
pub(super) const COSTS: f64 = 2.0;
const MOVES: f64 = 0.05;
/// A bet brings at least this part of what it was worth at the last count, because of its stop. If
/// the notes say less, GMX paid in a way that they do not show, such as ether instead of dollars.
const BRINGS_AT_LEAST: f64 = 0.5;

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
            per_dollar: position.per_dollar,
        }
    }

    fn at(&self, price: f64) -> f64 {
        self.brings + (price - self.price) * self.per_dollar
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
            let worth = |bet: Option<Bet>| bet.map_or(0.0, |bet| bet.at(*price).abs());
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

    /// What the bets and `came` are worth at best, if nobody knows which of them are over. None is that
    /// can be seen `now`. The dollars that came can be from those, but not from one that is still there. Anybody can send some to the
    /// wallet, so more than a bet can bring counts for nothing.
    pub fn at_best(&self, came: f64, now: &Self, prices: &AllPrices) -> f64 {
        let without = |over: usize| {
            let (mut left, mut brought) = (*self, 0.0);
            for (coin, bet) in left.held.iter_mut().enumerate() {
                if let Some(bet) =
                    bet.take_if(|_| over >> coin & 1 == 1 && now.held[coin].is_none())
                {
                    brought += bet.brings.max(0.0) * 1.5;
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

fn worth_a_bet(dollars: f64) -> Option<f64> {
    (dollars >= SMALLEST_BET).then_some(dollars)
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

/// To a cent, as a person would set it.
fn stop_of(position: &Position) -> f64 {
    let up = if position.long { 1.0 } else { -1.0 };
    (position.entry() * (1.0 - up * STOP) * 100.0).round() / 100.0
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
        matches!(self.change, Change::Open(_))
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
    pub(super) fn count_bets(&self, seen: &mut Seen, look: &Result<Look>) -> Result<()> {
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
            let mut positions = look.positions.iter();
            let Some(position) = positions.find(|position| hex(&position.key) == *key) else {
                if let Some(why) = &look.trouble {
                    trouble = Some(anyhow::anyhow!("it cannot see its bets on GMX: {why}"));
                    continue;
                }
                if !on_its_way && !asked.iter().any(is_for_it) {
                    info!("the bet on {symbol} is over");
                    book.forget_bet(key)?;
                }
                continue;
            };
            if !on_its_way {
                if !is_as_left(position, &bet) {
                    warn!("the position in {symbol} is not as the program left it, so it is the owner's");
                    book.give_bet_away(key, symbol)?;
                    bets.taken[coin] = true;
                    continue;
                }
                let (units, at) = (position.units, position.entered_at);
                book.count_bet(key, units, at, position.deposit)?;
            }
            bets.held[coin] = Some(Bet::of(position));
        }
        for waiting in &look.orders {
            let Some(order) = placed.iter().find(|order| order.order == Some(waiting.key)) else {
                continue;
            };
            bets.orders += 1;
            if let Change::Open(_) = order.change {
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
            let ((added, unknown), went_in) = {
                let book = self.book();
                let went_in = book.went_in(sent, COINS[coin])?;
                (book.added_after(sent, COINS[coin])?, went_in)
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
            let long = bet.is_some_and(|bet| bet.long);
            let key = self.opening(coin, long, 0.0, seen).key();
            let search = gmx::paid(&self.node, self.me, key, &seen.prices, (from, block));
            let found = if from <= block {
                let found = timeout(NOTES_FOR, search).await;
                found.context("the node takes too long to find their end")??
            } else {
                None
            };
            let Some((dollars, true)) = found else {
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
            let had = bet.map_or(0.0, |bet| bet.brings) + waited + added;
            ensure!(
                dollars >= had * BRINGS_AT_LEAST,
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
        let may_bet = book.may_bet()?;
        if !self.live || (!may_bet && seen.bets.is_empty()) {
            return Ok(());
        }
        let (asked, placed) = (book.asked_changes()?, book.placed_changes()?);
        let may_open = may_bet && book.stopped()?.is_none();
        let targets = book.targets()?;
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
            let (share, done) = target.map_or((0.0, true), |target| (target.share, target.done));
            let share = if may_open { share.min(0.0) } else { 0.0 };
            let wish = match seen.bets.held[coin] {
                Some(bet) => {
                    let mut positions = look.positions.iter();
                    let position = positions.find(|position| position.key == bet.key);
                    let position = position.context("a bet without its position")?;
                    self.for_a_bet(position, share, done || !counted, room, seen)
                        .map(|change| (position.key, position.long, change))
                }
                None if share < 0.0 && !done && counted => {
                    self.for_a_new_bet(coin, share, room, look, seen)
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
            && !asked.iter().any(|order| order.by_rule)
            && !self.sells(&targets, seen);
        let mut trouble = None;
        for wish in wishes {
            // The owner is changing something there. That goes first.
            let is_there = |order: &Asked| order.position == wish.key;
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
        dollars: f64,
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
            Some(position) if !position.is_before(stop_of(position)) => {
                return Ok(Some("The price has reached the stop"));
            }
            _ => {}
        }
        let targets = book.targets()?;
        let target = targets.iter().find(|target| target.symbol == asked.symbol);
        let wanted = target.map_or(0.0, |target| target.share.abs()) * seen.value();
        let has = position.map_or(0.0, |position| position.tokens * position.price);
        if has + dollars > wanted * 1.02 + 1.0 {
            return Ok(Some("The rule wants less by now"));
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
        Ok(book.may_bet()?
            && book.stopped()?.is_none()
            && target.is_some_and(|target| target.share * up > 0.0))
    }

    /// What there is to do for a bet. `share` is what the rule wants, negative for a falling price.
    fn for_a_bet(
        &self,
        position: &Position,
        share: f64,
        done: bool,
        room: f64,
        seen: &Seen,
    ) -> Option<Change> {
        let up = if position.long { 1.0 } else { -1.0 };
        if share * up <= 0.0 {
            return Some(Change::Close(1.0));
        }
        let stop = stop_of(position);
        if !position.is_before(stop) {
            return Some(Change::Close(1.0));
        }
        // After it was added to, the old stop can be too far from the new entry.
        if position.needs_a_stop(stop) {
            return Some(Change::Stop(stop));
        }
        let (value, size) = (seen.value(), position.tokens * position.price);
        if done || !wallet_is_off(share, up * size / value) {
            return None;
        }
        let wanted = share.abs() * value;
        if wanted < size {
            return Some(Change::Close(1.0 - wanted / size));
        }
        worth_a_bet((wanted - size).min(room)).map(Change::Open)
    }

    fn for_a_new_bet(
        &self,
        coin: usize,
        share: f64,
        room: f64,
        look: &Look,
        seen: &Seen,
    ) -> Option<(Word, bool, Change)> {
        if !wallet_is_off(share, 0.0) {
            return None;
        }
        let dollars = worth_a_bet((share.abs() * seen.value()).min(room))?;
        let key = self.opening(coin, false, dollars, seen).key();
        if look.positions.iter().any(|position| position.key == key) {
            // What the owner has there would become one with it.
            return None;
        }
        Some((key, false, Change::Open(dollars)))
    }

    pub(super) fn opening(&self, coin: usize, long: bool, dollars: f64, seen: &Seen) -> Opening {
        Opening {
            owner: self.me,
            coin,
            long,
            dollars,
            price: seen.prices[coin],
        }
    }

    /// Whether coins have to be sold for the last decision.
    fn sells(&self, targets: &[Target], seen: &Seen) -> bool {
        targets.iter().any(|target| {
            let coin = coin_of(&target.symbol);
            !target.done && coin.is_ok_and(|coin| seen.surplus(coin, target.share) > 0)
        })
    }

    /// An order of the rule that no keeper did. The dollars of an opening wait there until somebody
    /// takes it back. A close whose position is over would wait for the next one.
    pub(super) fn forgotten_order(&self, look: &Look) -> Result<Option<Step>> {
        let placed = self.book().placed_changes()?;
        let forgotten = placed.into_iter().find_map(|placed| {
            let has_position = || {
                let mut positions = look.positions.iter();
                positions.any(|position| hex(&position.key) == placed.position)
            };
            // Closing again takes the old order back, if there is still something to close.
            let is_ours = placed.by_rule
                && match placed.change {
                    Change::Open(_) => true,
                    Change::Close(_) => look.trouble.is_none() && !has_position(),
                    _ => false,
                };
            placed
                .order
                .filter(|order| is_ours && look.is_expired(order))
        });
        Ok(forgotten.map(|order| Step {
            why: "take back an order that GMX did not do".into(),
            trade: None,
            moment: None,
            change: None,
            action: gmx::take_back(order),
        }))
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
            hex(&self.trader.opening(ETHER, false, 35.0, &seen).key())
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
        wallet.asks(&key, Change::Open(12.0));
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
        assert_eq!(wallet.last().change, Change::Open(12.0));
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
            (&[gmx::size(12.0)][..], Some(80))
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
        assert!(wallet.trader.count_bets(&mut seen, &look).is_err());
        assert!(
            !wallet
                .trader
                .tend_positions(&mut seen, 9, look, false)
                .await
        );
        assert_eq!(wallet.trader.book().changes(9).unwrap().len(), changes);
        // An old wish does not make it larger than the rule wants.
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::Open(18.0));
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
            (book.ask_by_rule(("0xbb", "BTC", false), Change::Open(9.0), now())).unwrap();
            let id = book.changes(1).unwrap()[0].id;
            (book.end_change(id, Progress::Failed, None, None, now())).unwrap();
            book.count_bet("0xbb", 9, 60, 9).unwrap();
        }
        let look = async || {
            let mut seen = wallet.trader.look(9).await.unwrap();
            let look = gmx::look(&wallet.trader.node, wallet.trader.me, &seen.prices, 9).await;
            let mut look = look.unwrap();
            look.trouble = Some("the node does not answer".into());
            let look = Ok(look);
            let counted = wallet.trader.count_bets(&mut seen, &look).is_ok();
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
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Placed);
        wallet.asked_for_long();
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Ended);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Stop(2_400.0));
        assert_eq!(wallet.bets()[0].sizes, [gmx::size(35.0)]);
    }

    #[tokio::test]
    async fn at_its_stop_a_bet_is_closed_and_neither_grows_nor_comes_back() {
        let wallet = Pretend::with_a_bet_and_its_stop(35).await;
        wallet.wants(-1.0);
        let key = wallet.bet_key().await;
        wallet.asks(&key, Change::Open(12.0));
        // Opened at $1,600, so its stop at $1,920 is behind.
        wallet.chain().entry = 1_600;
        let sent = wallet.chain().sent.len();
        assert!(!wallet.tend().await);
        assert!(wallet.last().why.unwrap().contains("reached the stop"));
        assert_eq!(wallet.chain().sent.len(), sent);
        assert!(wallet.tend().await, "{}", wallet.problem());
        assert_eq!(wallet.last().change, Change::Close(1.0));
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
        // Some minutes ago, and its number is used.
        (sent.at, sent.nonce) = (now() - PATIENCE - 1_000, 0);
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
        (sent.at, sent.nonce) = (now() - 2 * PATIENCE_IF_USED, 0);
        wallet.trader.book().note("block", 15).unwrap();
        wallet.trader.settle(&sent).await.unwrap();
        assert_eq!(wallet.last().state, Progress::Failed);
        // If it did all the same, and only the node did not say so, its position is still known.
        let own = wallet.bets().remove(0);
        assert_eq!(own.sizes, [0, gmx::size(35.0)]);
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
        assert!(matches!(wallet.last().change, Change::Open(_)));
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
        let open = Change::Open(20.0);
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
            (Change::Open(35.0), true, false)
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
        wallet.chain().bet = Some(30);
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
        wallet.asks(&key, Change::Open(35.0));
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
        assert!(late.to_string().contains("may not bet any more"), "{late}");
        assert_eq!(wallet.trader.book().waiting().unwrap(), None);
    }

    #[tokio::test]
    async fn a_loss_is_seen_also_while_gmx_is_not() {
        let wallet = Pretend::with_a_bet(35).await;
        let trader = &wallet.trader;
        let block = wallet.chain().block;
        let mut seen = trader.look(block).await.unwrap();
        let blind = Err(anyhow::anyhow!("GMX does not answer"));
        assert!(trader.count_bets(&mut seen, &blind).is_err());
        let look = |seen: &Seen| {
            let mut losses = 2;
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
            (other.has.cash, other.prices[ETHER]) = (seen.has.cash + more, 8_000.0);
            assert!(look(&other));
            trader.book().resume(70.0).unwrap();
        }
        // The short loses more than the ether gains.
        seen.prices[ETHER] = 8_000.0;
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
            trader.watch_blindly(seen, paid, &mut losses).unwrap();
            let is_lost = trader.book().stopped().unwrap().is_some();
            trader.book().resume(70.0).unwrap();
            is_lost
        };
        // Its stop brought $28, and then the price went on. With the short it would be a loss.
        wallet.ended(28).await;
        let block = wallet.chain().block;
        let mut seen = trader.look(block).await.unwrap();
        seen.prices[ETHER] = 5_000.0;
        assert!(trader.count_bets(&mut seen, &blind).is_err());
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
            other.prices[ETHER] = 3_600.0;
            other.has.cash = seen.has.cash - 28_000_000 + cents * 10_000;
            trader.book().note("highest", 80.0).unwrap();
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
        let Change::Open(more) = wallet.last().change else {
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
    async fn a_bet_that_comes_and_goes_between_two_counts_is_counted() {
        let wallet = Pretend::for_bets(true, -0.5).await;
        assert!(wallet.tend().await);
        assert_eq!(wallet.last().change, Change::Open(35.0));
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
        assert_eq!(wallet.last().change, Change::Open(12.0));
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
            .ask_by_rule((&key, "ETH", false), Change::Open(20.0), now())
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
        wallet.ended(15).await;
        {
            let mut chain = wallet.chain();
            (chain.bet, chain.orders) = (Some(20), vec![(ORDER, true)]);
            let key = chain.notes.last().unwrap()["data"].clone();
            let was = hex(&uint(0));
            let left = hex(&uint(20 * 10u128.pow(30)));
            let data = key.as_str().unwrap().replacen(&was[2..], &left[2..], 1);
            chain.notes.last_mut().unwrap()["data"] = data.into();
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
            .ask_by_rule(("0xaa", "ETH", false), Change::Open(20.0), now())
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
            (book.ask_by_rule(("0xaa", "ETH", false), Change::Open(20.0), now())).unwrap();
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
}
