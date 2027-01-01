//! The positions on GMX, and what the owner and the rule want of them. The owner opened them by
//! hand, but for the bets of the rule: see [`super::bets`].
//!
//! One press of a button makes at most one order. Whatever happens on the way, nothing is tried a
//! second time without another press. The dashboard names a position, a kind of change, and a price
//! or a part; everything else is found out here.
//!
//! A stop is an order that waits at GMX. So it also works while this program is down.

use std::collections::HashMap;

use super::{leverage::still_borrows, moments::No, *};
use crate::{
    book::{Asked, OwnBet, Progress, NOT_IN_TIME},
    chain::hex,
    gmx::{Change, Kind, Look, Outcome, Pending, Position, Terms, MOST_WORK},
    prices::HOUR,
};

/// In milliseconds. After this the prices are not those that the owner said yes to.
pub(super) const SENDS_WITHIN: i64 = 5 * 60_000;
/// In milliseconds. The same part of a position closed twice within this time is a double click.
const SAME_CLOSE: i64 = 60_000;
/// GMX changes its fees and its contracts a few times in a year.
const TERMS_LAST: Duration = Duration::from_secs(600);
/// Nothing else is done for so long while a position of the rule has no stop.
const STOP_COMES_FIRST: Duration = Duration::from_secs(600);

const SHOWN: usize = 30;
/// Blocks that are searched at once, a little less than a day. The public node still allows three
/// days, and refuses a week.
const PIECE: u64 = 250_000;
/// Searches in one look. They take about a second, and are enough for a week.
const PIECES: u32 = 8;
/// The wallet's own stops wait while it searches.
const SEARCHES_FOR: Duration = Duration::from_secs(10);
/// After this it no longer asks what became of an order of the rule. The position itself says it as
/// well, and has to get its stop or be closed.
const RULE_ASKS_FOR: Duration = Duration::from_secs(120);

/// What it knows of GMX and of the coins, and does not ask at every look.
#[derive(Default)]
pub struct Known {
    terms: Option<(Instant, Terms)>,
    /// The hour in which it was found out, and how far each coin goes on a normal day.
    days: [Option<(i64, f64)>; COINS.len()],
    /// By the number of the change: those whose order GMX does not have any more, until it is known
    /// what became of it. After a restart the search begins again.
    gone: HashMap<i64, Gone>,
    /// The number of a transaction without a receipt, and when it was first known that the chain has it,
    /// or another one in its place.
    pub(super) used: Option<(i64, i64)>,
    /// An opening of the rule was done since the last look.
    pub(super) has_opened: bool,
    /// Since when one of the rule's positions has no stop at GMX.
    pub(super) bare: Option<Instant>,
}

struct Gone {
    /// From this block on there is nothing about the order.
    searched: u64,
    /// The one that was not tried for longest is the next, so none holds up the others.
    tried: Instant,
    since: Instant,
}

/// A position for the dashboard. All in dollars.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PositionView {
    /// GMX's key, to name it with.
    pub key: String,
    /// It is a bet of the rule. All others are the owner's.
    pub by_rule: bool,
    /// And the rule has borrowed something for it.
    pub borrows: bool,
    pub symbol: String,
    pub long: bool,
    /// When it was opened, or added to for the last time, in milliseconds. The entry is the mean of
    /// all that was added.
    pub entered_at: i64,
    pub size: f64,
    pub entry: f64,
    pub price: f64,
    /// After all costs, also those of closing it.
    pub gain: f64,
    pub costs: f64,
    /// What it pays when all of it is closed now.
    pub brings: f64,
    /// Coins that it stands for, and how much more it pays when the price is a dollar higher. They
    /// tell what a stop at another price would bring.
    pub tokens: f64,
    pub per_dollar: f64,
    /// Where GMX closes it.
    pub liquidation: Option<f64>,
    pub orders: Vec<OrderView>,
    /// How far the price goes on a normal day, as a fraction, and the stop that follows from it.
    pub normal_day: Option<f64>,
    pub sensible_stop: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OrderView {
    pub kind: Kind,
    pub price: f64,
    /// The part of the position that it closes.
    pub share: f64,
    /// GMX tried it and could not.
    pub frozen: bool,
    /// The price that it gets within seconds, or that it is about to be removed.
    pub becomes: Option<f64>,
    pub leaves: bool,
}

impl PositionView {
    fn new(position: &Position, day: Option<f64>, own: Option<&OwnBet>) -> Self {
        let order = |order: &gmx::Order| OrderView {
            kind: order.kind,
            price: order.price,
            share: order.share,
            frozen: order.frozen,
            becomes: match order.pending {
                Some(Pending::Move(price)) => Some(price),
                _ => None,
            },
            leaves: order.pending == Some(Pending::Remove),
        };
        Self {
            key: hex(&position.key),
            by_rule: own.is_some(),
            borrows: own.is_some_and(|own| still_borrows(position, own.borrowed)),
            symbol: COINS[position.coin].into(),
            long: position.long,
            entered_at: position.entered_at * 1000,
            size: position.size,
            entry: position.entry(),
            price: position.price,
            gain: position.gain(),
            costs: position.costs,
            brings: position.brings,
            tokens: position.tokens,
            per_dollar: position.per_dollar,
            liquidation: position.liquidation,
            orders: position.orders.iter().map(order).collect(),
            normal_day: day,
            sensible_stop: day.map(|day| position.sensible_stop(day)),
        }
    }

    /// It has no stop at GMX, or not for long.
    pub fn is_bare(&self) -> bool {
        let mut orders = self.orders.iter();
        !orders.any(|order| order.kind == Kind::Stop && !order.leaves && !order.frozen)
    }

    /// GMX does something to one of its orders within seconds.
    pub fn is_changing(&self) -> bool {
        let mut orders = self.orders.iter();
        orders.any(|order| order.leaves || order.becomes.is_some())
    }
}

/// What the owner or the rule wanted, for the dashboard.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChangeView {
    pub id: i64,
    pub position: String,
    pub symbol: String,
    pub long: bool,
    pub change: &'static str,
    pub by_rule: bool,
    /// The price in dollars, or the part to close, or the dollars to open it with.
    pub amount: Option<f64>,
    /// Of what it opens, in dollars.
    pub size: Option<f64>,
    pub at: i64,
    pub state: Progress,
    pub why: Option<String>,
    /// Dollars that GMX paid to the wallet for it.
    pub paid: Option<f64>,
    pub ended_at: Option<i64>,
    /// GMX does not have its order any more, and it is not known yet what became of it.
    pub gone: bool,
    /// Its order is one that waits for a price.
    #[serde(skip)]
    waits: bool,
}

impl ChangeView {
    /// Something happens to it within seconds. A stop can wait for weeks.
    pub fn is_on_its_way(&self) -> bool {
        let placed = self.state == Progress::Placed && !self.waits && !self.gone;
        self.state == Progress::Asked || placed
    }
}

/// Whether there is enough ether for a change.
#[derive(Debug, PartialEq)]
enum Ether {
    Enough,
    /// There will be, with some of the ether that the rule trades.
    FillUp,
    /// With the reason for the person who asked.
    Short(String),
    /// More would not help: the network is too expensive now.
    Dear(String),
}

fn describe(change: Change, symbol: &str) -> String {
    match change {
        Change::Open { dollars, size } if size > dollars => {
            format!("bet ${size:.2} on {symbol} on GMX with ${dollars:.2} behind it")
        }
        Change::Open { dollars, .. } => format!("bet ${dollars:.2} on {symbol} on GMX"),
        Change::Stop(price) => format!("set the stop of {symbol} on GMX to {price:.2}"),
        Change::TakeProfit(price) => {
            format!("set the take-profit of {symbol} on GMX to {price:.2}")
        }
        Change::Close(share) => format!("close {:.0}% of {symbol} on GMX", share * 100.0),
        Change::RemoveStop => format!("remove the stop of {symbol} on GMX"),
        Change::RemoveTakeProfit => format!("remove the take-profit of {symbol} on GMX"),
    }
}

impl Trader {
    // ── What a person can do ──────────────────────────────────────────────────

    /// Makes a position smaller or safer. Asking twice for the same makes one order.
    pub async fn change_position(&self, key: &str, change: Change) -> Result<(), No> {
        let refuse = |why: &str| Err(No::Refused(why.into()));
        if !change.is_for_people() {
            return refuse("Only the rule of the wallet opens positions. Use GMX's own page");
        }
        if !self.live {
            return refuse("The wallet's program only watches for now, and changes nothing");
        }
        if self.is_asked(&self.book(), key, change)? {
            return Ok(());
        }
        let look = async {
            let block = self.node.block().await?;
            let seen = self.look(block).await?;
            let look = gmx::look(&self.node, self.me, &seen.prices, block);
            let (look, terms, base_fee) =
                tokio::try_join!(look, self.terms(), self.node.base_fee())?;
            anyhow::Ok((seen, look, terms, base_fee))
        };
        let (mut seen, look, terms, base_fee) = match look.await {
            Ok(found) => found,
            Err(error) => {
                warn!("could not look at a position: {error:#}");
                return Err(No::Refused(format!("Nothing was changed: {error}")));
            }
        };
        let position = look.positions.iter().find(|known| hex(&known.key) == key);
        let Some(position) = position else {
            return match look.trouble {
                Some(trouble) => refuse(&format!("Nothing was changed: {trouble}")),
                None => refuse("The wallet does not have this position any more"),
            };
        };
        position.known_for(change).map_err(No::Refused)?;
        if position.has(change) {
            return Ok(());
        }
        position.check(change).map_err(No::Refused)?;
        self.tell_apart(&mut seen)?;
        let action = position.action(change, terms, base_fee);
        let ether = self.ether_for(&seen, action.value, base_fee);
        if let Ether::Short(why) | Ether::Dear(why) = ether {
            return Err(No::Refused(why));
        }
        {
            // Somebody else may have asked in the meantime.
            let book = self.book();
            if self.is_asked(&book, key, change)? {
                return Ok(());
            }
            let of = (key, COINS[position.coin], position.long);
            book.ask_change(of, change, now())?;
        }
        info!(
            "a person wants to {}",
            describe(change, COINS[position.coin])
        );
        self.show_book()?;
        self.hurry.notify_one();
        Ok(())
    }

    /// Whether the same is on its way already. Refuses when something else is.
    fn is_asked(&self, book: &Book, key: &str, change: Change) -> Result<bool, No> {
        for asked in book.changes(SHOWN)? {
            if asked.position != key {
                continue;
            }
            // Whatever became of an order that is gone, it is over, and holds up nothing.
            let gone = self.is_gone(&asked);
            let on_its_way = asked.state == Progress::Asked
                || (asked.state == Progress::Placed && !asked.change.waits() && !gone);
            if on_its_way {
                if asked.change == change {
                    return Ok(true);
                }
                let why = "Something else is changed there right now. Wait until that is done";
                return Err(No::Refused(why.into()));
            }
            // After all of it there is nothing to close twice, and a new position has the same key.
            let part = matches!(change, Change::Close(share) if share < 1.0);
            let again = part && asked.change == change;
            let over = asked.state == Progress::Done || gone;
            if again && over && now() - asked.at < SAME_CLOSE {
                let why = "The same part was closed a moment ago. Wait a minute to close more";
                return Err(No::Refused(why.into()));
            }
        }
        Ok(false)
    }

    fn is_gone(&self, asked: &Asked) -> bool {
        asked.state == Progress::Placed && self.known().gone.contains_key(&asked.id)
    }

    pub(super) fn show_changes(&self, book: &Book) -> Result<Vec<ChangeView>> {
        let show = |asked: Asked| {
            let (change, amount) = asked.change.name();
            ChangeView {
                id: asked.id,
                gone: self.is_gone(&asked),
                position: asked.position,
                symbol: asked.symbol,
                long: asked.long,
                change,
                by_rule: asked.by_rule,
                amount,
                size: match asked.change {
                    Change::Open { size, .. } => Some(size),
                    _ => None,
                },
                waits: asked.change.waits(),
                at: asked.at,
                state: asked.state,
                why: asked.why,
                paid: asked.paid,
                ended_at: asked.ended_at,
            }
        };
        Ok(book.changes(SHOWN)?.into_iter().map(show).collect())
    }

    // ── Doing it ──────────────────────────────────────────────────────────────

    /// Looks at the positions and does what the owner wants of them. Says whether it sent something.
    /// Trouble with GMX is shown, and holds up nothing else that the wallet has to do. Trouble with
    /// one order or one change holds up no other either.
    pub(super) async fn tend_positions(
        &self,
        seen: &mut Seen,
        block: u64,
        look: Result<Look>,
        counted: bool,
    ) -> bool {
        let dropped = self.drop_old_changes();
        // With an old wish still in the file nothing is done for any.
        let may_send = dropped.is_ok();
        let mut troubles = vec![dropped.err()];
        let mut sent = false;
        match look {
            Ok(mut look) => {
                troubles.push(self.note_orders(&look, block).err());
                troubles.push(self.show_positions(&look).err());
                troubles.push(self.look_for_stops(&look).err());
                let mut fetches = false;
                if may_send {
                    match self.wish_for_bets(&look, seen, counted) {
                        Ok(first) => fetches = first,
                        Err(error) => troubles.push(Some(error)),
                    }
                }
                // One that GMX has done needs its stop before anything is sent for another one.
                let follows = self.has_an_opening_to_follow();
                let followed = matches!(follows, Ok(true));
                troubles.push(follows.err());
                if followed {
                    troubles.push(self.follow_orders(&look, seen).await.err());
                }
                let has_opened = self.known().has_opened;
                if may_send && !has_opened {
                    match self.next_change(&look, seen, counted).await {
                        Ok(done) => sent = done,
                        Err(error) => troubles.push(Some(error)),
                    }
                    if fetches && !sent {
                        match self.fill_the_purse(seen).await {
                            Ok(done) => sent = done,
                            Err(error) => troubles.push(Some(error)),
                        }
                    }
                }
                troubles.push(look.trouble.take().map(anyhow::Error::msg));
                // The rest can wait for the next look, which comes soon then.
                if !sent && !has_opened {
                    if !followed {
                        troubles.push(self.follow_orders(&look, seen).await.err());
                    }
                    let learns = self.learn_normal_days(&look.positions);
                    let is_urgent = self.known().has_opened;
                    if !is_urgent && timeout(SEARCHES_FOR, learns).await.is_err() {
                        warn!("the prices of the last days take too long");
                    }
                    troubles.push(self.show_positions(&look).err());
                }
            }
            Err(error) => troubles.push(Some(error)),
        }
        let problem = troubles.into_iter().flatten().next();
        let problem = problem.map(|error| format!("{error:#}"));
        if let Some(problem) = &problem {
            if self.view().positions_problem.as_ref() != Some(problem) {
                warn!("with the positions on GMX: {problem}");
            }
        }
        self.change_view(|view| view.positions_problem = problem);
        sent
    }

    /// Openings of the rule that GMX has, or had at the last look. They are done or taken back after some
    /// minutes, and if one is not, it holds up nothing any more.
    fn openings(&self) -> Result<Vec<i64>> {
        let mut placed = self.book().placed_changes()?;
        placed.retain(|placed| {
            let opens = matches!(placed.change, Change::Open { .. });
            placed.by_rule && opens && now() - placed.at < 2 * SENDS_WITHIN
        });
        Ok(placed.into_iter().map(|placed| placed.id).collect())
    }

    pub(super) fn waits_for_an_opening(&self) -> Result<bool> {
        Ok(!self.openings()?.is_empty())
    }

    /// The same for a position without its stop: to send it can fail, and the next look tries again.
    pub(super) fn waits_for_a_stop(&self) -> bool {
        let bare = self.known().bare;
        bare.is_some_and(|since| since.elapsed() < STOP_COMES_FIRST)
    }

    fn has_an_opening_to_follow(&self) -> Result<bool> {
        let openings = self.openings()?;
        let known = self.known();
        Ok(openings.iter().any(|id| known.gone.contains_key(id)))
    }

    /// An old wish must not be done at a new price, also when GMX cannot be seen for long.
    fn drop_old_changes(&self) -> Result<()> {
        let asked = self.book().asked_changes()?;
        for old in asked {
            if let Some(why) = self.is_over(&old) {
                self.fail(old.id, &why)?;
            }
        }
        Ok(())
    }

    /// Why nothing may be sent any more for what the owner wanted. Missing if it may.
    fn is_over(&self, asked: &Asked) -> Option<String> {
        let is_wanted = || {
            !matches!(asked.change, Change::Open { .. }) || self.still_wants(asked).unwrap_or(false)
        };
        if !self.live {
            Some("The wallet's program only watches now".into())
        } else if !is_wanted() {
            Some("The rule does not want it any more, or may not bet now".into())
        } else if now() - asked.at > SENDS_WITHIN {
            let problem = self.view().positions_problem.unwrap_or_default();
            let why = format!("It could not be done within five minutes. {problem}");
            Some(why.trim().into())
        } else {
            None
        }
    }

    fn show_positions(&self, look: &Look) -> Result<()> {
        let days = self.known().days.map(|day| day.map(|(_, day)| day));
        let bets = self.book().bets()?;
        let shown = (look.positions.iter())
            .map(|position| {
                let key = hex(&position.key);
                let own = bets.iter().find(|bet| bet.position == key);
                PositionView::new(position, days[position.coin], own)
            })
            .collect();
        self.change_view(|view| {
            (view.positions, view.other_positions) = (Some(shown), look.others);
        });
        Ok(())
    }

    /// Does the first of the changes that is possible.
    pub(super) async fn next_change(
        &self,
        look: &Look,
        seen: &Seen,
        counted: bool,
    ) -> Result<bool> {
        let mut asked = self.book().asked_changes()?;
        // What the wallet has must be known before the rule bets more of it, and all that is there has its
        // stop before that.
        let may_open = counted && self.known().bare.is_none();
        asked.retain(|asked| may_open || !matches!(asked.change, Change::Open { .. }));
        let forgotten = self.forgotten_orders(look)?;
        if look.positions.is_empty() && asked.is_empty() && forgotten.is_empty() {
            return Ok(false);
        }
        let (terms, base_fee) = tokio::try_join!(self.terms(), self.node.base_fee())?;
        // The network can have got dearer since the look.
        let orders = Some(terms.costs(base_fee));
        let seen = &Seen {
            base_fee,
            orders,
            ..*seen
        };
        let fee = seen.price_of(terms.fee(base_fee));
        self.change_view(|view| view.order_fee = Some(fee));
        let mut trouble = None;
        for asked in asked {
            match self
                .make_change(&asked, look, seen, (terms, base_fee))
                .await
            {
                Ok(true) => return Ok(true),
                Ok(false) => {}
                // Nothing was sent for it, so the next look can try it again.
                Err(error) => {
                    trouble.get_or_insert(error);
                }
            }
        }
        for (order, change) in forgotten {
            // None of them holds up the others.
            match self.take_back_an_order(order, change, terms, seen).await {
                Ok(true) => return Ok(true),
                Ok(false) => {}
                Err(error) => {
                    trouble.get_or_insert(error);
                }
            }
        }
        trouble.map_or(Ok(false), Err)
    }

    /// Says whether it sent something.
    async fn take_back_an_order(
        &self,
        order: crate::chain::Word,
        change: Change,
        terms: Terms,
        seen: &Seen,
    ) -> Result<bool> {
        // That takes GMX some seconds, or much longer if no keeper does it.
        if change.waits() && gmx::is_changing(&self.node, order).await? {
            return Ok(false);
        }
        let step = Step {
            why: format!("take back order {} that GMX did not do", &hex(&order)[..10]),
            trade: None,
            moment: None,
            change: None,
            action: gmx::take_back(order, change, terms),
        };
        self.can_be_tried(&step.why, &step.why)?;
        self.send(step, seen, true).await?;
        Ok(true)
    }

    /// Fails if what says this of itself did not work some times in the last minutes. It comes before the
    /// sales each time, and could hold them up for ever.
    pub(super) fn can_be_tried(&self, why: &str, what: &str) -> Result<()> {
        let within = FAILURES_WITHIN_OUT;
        let failures = self.book().failed_with(what, now() - within)?;
        ensure!(
            failures < MOST_FAILURES,
            "could not {why} {failures} times within {} minutes, so it waits",
            within / 60_000
        );
        Ok(())
    }

    /// Fails for some hours after too many transactions did.
    pub(super) fn may_open_after_failures(&self) -> Result<()> {
        let failures = self.book().failed_since(now() - FAILURES_WITHIN, false)?;
        ensure!(
            failures < MOST_FAILURES,
            "{failures} transactions failed, so it opens nothing for some hours"
        );
        Ok(())
    }

    /// Says whether it sent something. Without that, and without trouble, the change is over.
    async fn make_change(
        &self,
        asked: &Asked,
        look: &Look,
        seen: &Seen,
        (terms, base_fee): (Terms, u128),
    ) -> Result<bool> {
        if asked.by_rule {
            let bets = self.book().bets()?;
            if !bets.iter().any(|bet| bet.position == asked.position) {
                self.fail(asked.id, "The position there is the owner's now")?;
                return Ok(false);
            }
        }
        // The position and the price may have moved since the owner said yes.
        let mut positions = look.positions.iter();
        let position = positions.find(|known| hex(&known.key) == asked.position);
        if let Some(position) = position {
            ensure!(
                !asked.by_rule || seen.bets.has(&position.key),
                "it cannot tell now whether the position in {} is its own",
                asked.symbol
            );
            (position.known_for(asked.change)).map_err(anyhow::Error::msg)?;
            if position.has(asked.change) {
                (self.book()).end_change(asked.id, Progress::Done, None, None, now())?;
                return Ok(false);
            }
            if let Err(why) = position.check(asked.change) {
                self.fail(asked.id, &why)?;
                return Ok(false);
            }
        }
        let action = match (asked.change, position) {
            (Change::Open { dollars, size }, _) => {
                let how = (dollars, size);
                let opening = self.opening(coin_of(&asked.symbol)?, asked.long, how, seen);
                ensure!(
                    hex(&opening.key()) == asked.position && look.trouble.is_none(),
                    "it cannot tell what it has on GMX, so it opens nothing"
                );
                // Enough for this order, and for those that end it, so nothing has to be fetched for what
                // is there. Otherwise that is no failure: the next look asks for it anew.
                let can_end = seen.for_an_opening();
                if can_end.is_none_or(|orders| seen.has.ether < orders.purse) {
                    let why = "The network has become dearer, so its stop has to be paid for first";
                    info!("a change on GMX is not done yet: {why}");
                    if !self.book().drop_change(asked.id)? {
                        self.fail(asked.id, why)?;
                    }
                    return Ok(false);
                }
                if let Some(why) = self.is_no_longer_right(asked, how, position, seen)? {
                    self.fail(asked.id, why)?;
                    return Ok(false);
                }
                self.may_open_after_failures()?;
                if !opening.is_allowed(&self.node).await? {
                    let step = Step {
                        why: "let GMX take the dollars of the next bet".into(),
                        trade: None,
                        moment: None,
                        change: None,
                        action: opening.allow(),
                    };
                    self.send(step, seen, false).await?;
                    return Ok(true);
                }
                opening.action(terms, base_fee)
            }
            (Change::Close(share), Some(bet)) if asked.by_rule => {
                let leverage = self.book().leverage()?;
                let stays = leverage.behind(bet.size * (1.0 - share));
                bet.close_with_its_dollars(share, stays, terms, base_fee)
            }
            (change, Some(position)) => position.action(change, terms, base_fee),
            (_, None) => {
                if let Some(trouble) = &look.trouble {
                    anyhow::bail!("{trouble}");
                }
                self.fail(asked.id, "The position was closed in the meantime")?;
                return Ok(false);
            }
        };
        let opens = matches!(asked.change, Change::Open { .. });
        let mut step = Step {
            why: describe(asked.change, &asked.symbol),
            trade: None,
            moment: None,
            change: Some(asked.id),
            action,
        };
        if asked.by_rule {
            // In a moment it can be less, so this is no failure, and the next look tries again.
            let fee = seen.price_of(step.action.value);
            ensure!(
                fee <= DEAREST_FEE_OUT,
                "GMX's keepers would cost up to ${fee:.2} now, so it waits to {}",
                step.why
            );
            if !opens {
                let ready = self.ether_for_an_end(&step.action, seen, base_fee).await?;
                step = ready.unwrap_or(step);
            }
        } else {
            match self.ether_for(seen, step.action.value, base_fee) {
                Ether::Enough => {}
                Ether::FillUp => {
                    step = Step {
                        why: format!("get ether ready {FOR_GMX}"),
                        trade: None,
                        moment: None,
                        change: None,
                        action: unwrap(KEEP_ETHER),
                    }
                }
                Ether::Short(why) | Ether::Dear(why) => {
                    self.fail(asked.id, &why)?;
                    return Ok(false);
                }
            }
        }
        // The last moment before something is signed for it, also for the ether that it needs.
        if let Some(why) = self.is_over(asked) {
            self.fail(asked.id, &why)?;
            return Ok(false);
        }
        // A wallet that is stopped, or on its way out, still closes a position.
        if !opens && step.change.is_none() {
            // Each time it can be for another amount.
            self.can_be_tried(&step.why, FOR_GMX)?;
        }
        self.send(step, seen, !opens).await?;
        Ok(true)
    }

    fn fail(&self, id: i64, why: &str) -> Result<()> {
        info!("a change on GMX is not done: {why}");
        (self.book()).end_change(id, Progress::Failed, Some(why), None, now())
    }

    // ── What became of the orders ─────────────────────────────────────────────

    /// Writes down which orders still wait at GMX, and remembers which do not.
    fn note_orders(&self, look: &Look, block: u64) -> Result<()> {
        let placed = self.book().placed_changes()?;
        let known = self.known().gone.keys().copied().collect::<Vec<_>>();
        for over in known {
            if !placed.iter().any(|placed| placed.id == over) {
                self.known().gone.remove(&over);
            }
        }
        for placed in placed {
            let Some(order) = placed.order else {
                self.fail(placed.id, "GMX's order for it is not known")?;
                continue;
            };
            if look.waits(&order) {
                self.known().gone.remove(&placed.id);
                self.book().still_waits(placed.id, block)?;
                let mut positions = look.positions.iter();
                let is_there = positions.any(|known| hex(&known.key) == placed.position);
                let is_taken_back = placed.by_rule && !is_there;
                // Otherwise it would hold up everything else that the owner wants of the position.
                if matches!(placed.change, Change::Close(_))
                    && look.is_expired(&order)
                    && !is_taken_back
                {
                    let why = format!("{NOT_IN_TIME}. Closing again takes the old order back");
                    // Until then a keeper can still do it.
                    self.book()
                        .end_in_doubt(placed.id, Progress::Failed, &why, now())?;
                }
            } else if block > placed.block {
                let gone = || Gone {
                    searched: block + 1,
                    tried: Instant::now(),
                    since: Instant::now(),
                };
                self.known().gone.entry(placed.id).or_insert_with(gone);
            }
        }
        Ok(())
    }

    /// Whether the position has the size that this order gives it.
    fn has_opened(&self, placed: &Asked, look: &Look) -> Result<bool> {
        let Change::Open { size, .. } = placed.change else {
            return Ok(false);
        };
        let bets = self.book().bets()?;
        let bet = bets.iter().find(|bet| bet.position == placed.position);
        let mut positions = look.positions.iter();
        let position = positions.find(|position| hex(&position.key) == placed.position);
        let Some((bet, position)) = bet.zip(position) else {
            return Ok(false);
        };
        let more = gmx::units_of_size(size);
        let is_new = (bet.sizes.iter()).any(|before| before + more == position.units);
        Ok(placed.by_rule && is_new && !bet.sizes.contains(&position.units))
    }

    /// Finds out what became of the orders that GMX does not have any more. The search goes on at
    /// the next look where it ends at this one.
    async fn follow_orders(&self, look: &Look, seen: &Seen) -> Result<()> {
        let placed = self.book().placed_changes()?;
        let mut gone: Vec<_> = {
            let known = self.known();
            let with_time = |placed: Asked| Some((known.gone.get(&placed.id)?.tried, placed));
            placed.into_iter().filter_map(with_time).collect()
        };
        gone.sort_by_key(|(tried, _)| *tried);
        let all = async {
            let (mut pieces, mut trouble) = (PIECES, None);
            for (_, placed) in gone {
                let since = self.known().gone.get(&placed.id).map(|gone| gone.since);
                if placed.by_rule && since.is_some_and(|since| since.elapsed() > RULE_ASKS_FOR) {
                    self.end_order(&placed, None, seen).await?;
                    continue;
                }
                if let Err(error) = self.follow(&placed, &mut pieces, seen).await {
                    trouble.get_or_insert(error.context(format!(
                        "could not find out what became of the order to {}, and tries again",
                        describe(placed.change, &placed.symbol)
                    )));
                }
            }
            trouble.map_or(Ok(()), Err)
        };
        let done = timeout(SEARCHES_FOR, all).await;
        let done = done.context("the Arbitrum node takes too long to say what became of an order");
        let done = done.and_then(|done| done);
        if done.is_err() {
            // Without its stop a new position cannot wait until the node finds GMX's notes.
            let placed = self.book().placed_changes()?;
            for placed in placed {
                let is_gone = self.known().gone.contains_key(&placed.id);
                if is_gone && self.has_opened(&placed, look)? {
                    self.note_end(&placed, Progress::Done, None, None)?;
                }
            }
        }
        done
    }

    /// Searches from the newest block back to the last one in which the order was seen.
    async fn follow(&self, placed: &Asked, pieces: &mut u32, seen: &Seen) -> Result<()> {
        let order = placed.order.context("an order without its key")?;
        while *pieces > 0 {
            *pieces -= 1;
            let searched = {
                let mut known = self.known();
                let gone = known.gone.get_mut(&placed.id);
                let gone = gone.context("an order that is not looked for")?;
                gone.tried = Instant::now();
                gone.searched
            };
            let from = searched.saturating_sub(PIECE).max(placed.block);
            let outcome = gmx::outcome(&self.node, order, (from, searched - 1)).await?;
            if outcome.is_some() || from == placed.block {
                return self.end_order(placed, outcome, seen).await;
            }
            if let Some(gone) = self.known().gone.get_mut(&placed.id) {
                gone.searched = from;
            }
        }
        Ok(())
    }

    async fn end_order(&self, placed: &Asked, outcome: Option<Outcome>, seen: &Seen) -> Result<()> {
        let removes = matches!(placed.change, Change::RemoveStop | Change::RemoveTakeProfit);
        let (state, why, paid) = match outcome {
            Some(Outcome::Withdrawn(_)) if removes => (Progress::Done, None, None),
            Some(Outcome::Executed(_)) if removes => {
                let why = "GMX carried the order out before it was removed";
                (Progress::Failed, Some(why.into()), None)
            }
            // An opening pays nothing, so it is over also when the node has no receipt for it.
            Some(Outcome::Executed(_)) if matches!(placed.change, Change::Open { .. }) => {
                (Progress::Done, None, None)
            }
            Some(Outcome::Executed(hash)) => {
                let receipt = self.node.receipt(&hash).await?;
                let receipt = receipt.context("the node has no receipt for GMX's order");
                // A bet may need another order now. That is worth more than to know what it paid.
                let receipt = match receipt {
                    Err(_) if placed.by_rule => None,
                    receipt => Some(receipt?),
                };
                let Some(receipt) = receipt else {
                    return self.note_end(placed, Progress::Done, None, None);
                };
                let paid = gmx::brought(&receipt, self.me, &seen.prices)?;
                (Progress::Done, None, Some(paid))
            }
            Some(Outcome::Withdrawn(_)) if matches!(placed.change, Change::Open { .. }) => {
                let why = "GMX's keepers did not do it in time, so its dollars were taken back";
                (Progress::Failed, Some(why.into()), None)
            }
            Some(Outcome::Withdrawn(why)) => (Progress::Ended, Some(why.to_string()), None),
            Some(Outcome::Refused(why)) => {
                let why = format!("GMX did not do it. {why}");
                (Progress::Failed, Some(why), None)
            }
            None => {
                let why = "GMX does not have it any more. Its own page shows why";
                self.book()
                    .end_in_doubt(placed.id, Progress::Ended, why, now())?;
                (Progress::Ended, Some(why.into()), None)
            }
        };
        self.note_end(placed, state, why, paid)
    }

    fn note_end(
        &self,
        placed: &Asked,
        state: Progress,
        why: Option<String>,
        paid: Option<f64>,
    ) -> Result<()> {
        // The rule does not try the same again and again. The next hour decides anew.
        if state != Progress::Done && matches!(placed.change, Change::Open { .. }) {
            self.book().note_no_bet(placed)?;
        }
        let what = describe(placed.change, &placed.symbol);
        info!(
            "GMX, to {what}: {state:?} {}",
            why.as_deref().unwrap_or_default()
        );
        (self.book()).end_change(placed.id, state, why.as_deref(), paid, now())?;
        if placed.by_rule {
            // A new bet needs its stop now, and not at the next look.
            self.hurry.notify_one();
            let opened = matches!(placed.change, Change::Open { .. }) && state == Progress::Done;
            self.known().has_opened |= opened;
        }
        Ok(())
    }

    /// What has to be there: GMX's fee, the most that the network can take, and enough to sell the
    /// wallet's own coins afterwards, if it has any.
    fn ether_for(&self, seen: &Seen, value: u128, base_fee: u128) -> Ether {
        // Ether pays for its own sale.
        let sells = (0..COINS.len())
            .filter(|coin| *coin != ETHER)
            .any(|coin| TOKENS[coin].amount(seen.has.coins[coin]) * seen.prices[coin] >= SMALLEST);
        let stays = if sells { LOW_ETHER } else { 0 };
        let needed = value + MOST_WORK * base_fee * 2 + stays;
        let dollars = |units: u128| WETH.amount(units) * seen.prices[ETHER];
        if dollars(value) > DEAREST_FEE_OUT {
            Ether::Dear(format!(
                "GMX's keepers would cost up to ${:.2} now, because the network is busy. Try again \
                 later, or use GMX's own page",
                dollars(value)
            ))
        } else if seen.has.ether >= needed {
            Ether::Enough
        } else if seen.of_the_rule(ETHER) >= KEEP_ETHER && seen.has.ether + KEEP_ETHER >= needed {
            Ether::FillUp
        } else {
            let why = format!(
                "The wallet has ${:.2} of ether for fees, and this needs ${:.2}: for GMX's keepers, \
                 for the network, and to sell the wallet's own coins later. Send it a little ether",
                dollars(seen.has.ether),
                dollars(needed)
            );
            Ether::Short(why)
        }
    }

    pub(super) fn known(&self) -> MutexGuard<'_, Known> {
        self.known.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) async fn terms(&self) -> Result<Terms> {
        let known = self.known().terms;
        if let Some((_, terms)) = known.filter(|(at, _)| at.elapsed() < TERMS_LAST) {
            return Ok(terms);
        }
        let terms = Terms::read(&self.node).await?;
        self.known().terms = Some((Instant::now(), terms));
        Ok(terms)
    }

    /// How far each coin that has a position goes on a normal day. It changes slowly, so once in a
    /// day is enough. Without it there is no stop to suggest, and everything else works.
    async fn learn_normal_days(&self, positions: &[Position]) {
        let hour = now() / HOUR;
        for (coin, symbol) in COINS.into_iter().enumerate() {
            let known = self.known().days[coin];
            let fresh = known.is_some_and(|(at, _)| hour - at < 24);
            if fresh || !positions.iter().any(|position| position.coin == coin) {
                continue;
            }
            match self.coinbase.hours(symbol, hour * HOUR).await {
                Ok(hours) => {
                    let day = hourly::normal_day(&hours).filter(|day| *day > 0.0);
                    self.known().days[coin] = day.map(|day| (hour, day));
                }
                Err(error) => warn!("no normal day of {symbol}: {error:#}"),
            }
        }
    }
}

#[cfg(test)]
pub(in crate::trader) mod tests {
    use std::sync::{Arc, Mutex};

    use axum::{extract::State, http::StatusCode, Json, Router};
    use serde_json::{json, Value};

    use super::{super::tests::trader_at, *};
    use crate::{
        chain::{call_data, from_hex, keccak, uint, Address, Word},
        gmx::tests::note,
    };

    pub(in crate::trader) const ETHER_PRICE: f64 = 2_000.0;
    const MARKET: Address = Address::new("70d95587d40A2caf56bd97485aB3Eec10Bee6336");
    pub(in crate::trader) const ORDER: Word = [5; 32];

    /// The public node works for this many blocks, and refuses some more.
    const NODE_SEARCHES: u64 = 866_220;
    const DAY_OF_BLOCKS: u64 = 288_740;

    /// What the chain has. The wallet has $20 of ether for fees, $50 of dollars and maybe a long
    /// position of $100 with $50 behind it. A second one is short.
    pub(in crate::trader) struct Chain {
        pub block: u64,
        pub positions: u128,
        /// Dollars in a short position with as much behind it, and in an order that opens one.
        pub bet: Option<u128>,
        /// Or it is a long one, with fewer dollars behind it, in the smallest unit.
        pub long: bool,
        pub behind: Option<u128>,
        pub opening: Option<u128>,
        /// What somebody took out of what is behind it, in the smallest unit.
        pub taken_out: u128,
        /// When it was opened, by the clock of the chain, which stands at `time`.
        pub bet_at: u128,
        /// The price at which it was opened.
        pub entry: u128,
        pub time: u64,
        /// The owner has the same short with ether behind it, and GMX lists it first.
        pub twin: bool,
        /// An order that closes the bet waits.
        pub closing: bool,
        /// The price of the stops that wait, and whether GMX has tried them in vain.
        pub stop: u128,
        pub frozen: bool,
        /// Orders that wait, and whether they can be read.
        pub orders: Vec<(Word, bool)>,
        /// The searches for notes, and whether all are refused as too many.
        searches: Vec<(u64, u64)>,
        pub is_busy: bool,
        /// So many transactions are refused before one is tried.
        pub refuses: u32,
        /// Transactions get into the chain.
        pub mines: bool,
        /// They do not even get to it, and wait here.
        pub loses: bool,
        pub lost: Vec<String>,
        /// So long it takes to take or to refuse one.
        pub slow: Duration,
        /// GMX is changing these orders.
        pub changes: Vec<Word>,
        /// It answers with the receipt of another transaction.
        pub mixes_up: bool,
        /// The transaction whose receipt it cannot give, and whether all receipts have no notes.
        pub breaks_at: String,
        pub leaves_out: bool,
        /// The block of the last transaction of the wallet, and how it is called.
        pub last: Option<(u64, String)>,
        /// A transaction makes an order at GMX.
        pub makes_orders: bool,
        pub ether: u128,
        /// In its smallest unit.
        pub cash: u128,
        pub coins: u128,
        pub base_fee: u128,
        /// It does not say what the network takes.
        pub hides_fee: bool,
        /// GMX's notes about the order.
        pub notes: Vec<Value>,
        /// What a transaction paid to the wallet, in dollars.
        pub paid: u128,
        pub sent: Vec<String>,
    }

    pub(in crate::trader) struct Pretend {
        chain: Arc<Mutex<Chain>>,
        pub trader: Trader,
        address: String,
        folder: tempfile::TempDir,
        pub doubt: Mutex<Doubt>,
    }

    pub(in crate::trader) async fn pretend(live: bool) -> Pretend {
        let chain = Arc::new(Mutex::new(Chain {
            block: 9,
            positions: 1,
            bet: None,
            long: false,
            behind: None,
            opening: None,
            taken_out: 0,
            bet_at: 70,
            entry: ETHER_PRICE as u128,
            time: 100,
            twin: false,
            closing: false,
            stop: 1_800,
            frozen: false,
            hides_fee: false,
            orders: Vec::new(),
            searches: Vec::new(),
            is_busy: false,
            refuses: 0,
            mines: true,
            loses: false,
            lost: Vec::new(),
            slow: Duration::ZERO,
            changes: Vec::new(),
            mixes_up: false,
            breaks_at: String::new(),
            leaves_out: false,
            last: None,
            makes_orders: false,
            ether: 10_000_000_000_000_000,
            cash: 50_000_000,
            coins: 0,
            base_fee: 20_000_000,
            notes: Vec::new(),
            paid: 0,
            sent: Vec::new(),
        }));
        let folder = tempfile::TempDir::new().unwrap();
        let app = Router::new().fallback(answer);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let trader = trader_at(&folder, &address, live);
        let app = app.with_state((chain.clone(), trader.me));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Pretend {
            chain,
            trader,
            address,
            folder,
            doubt: Mutex::default(),
        }
    }

    async fn answer(
        State((chain, me)): State<(Arc<Mutex<Chain>>, Address)>,
        request: axum::extract::Request,
    ) -> (StatusCode, Json<Value>) {
        let fine = |answer: Value| (StatusCode::OK, Json(answer));
        let path = request.uri().path().to_owned();
        if path.ends_with("ticker") {
            let price = if path.contains("ETH") {
                ETHER_PRICE
            } else {
                50_000.0
            };
            let price = price.to_string();
            return fine(json!({ "bid": price, "ask": price, "time": Utc::now() }));
        }
        let body = axum::body::to_bytes(request.into_body(), 1 << 20).await;
        let Ok(asked) = serde_json::from_slice::<Value>(&body.unwrap()) else {
            return fine(json!([]));
        };
        if asked["method"] == "eth_sendRawTransaction" {
            let slow = chain.lock().unwrap().slow;
            tokio::time::sleep(slow).await;
        }
        let mut chain = chain.lock().unwrap();
        let result = match asked["method"].as_str().unwrap() {
            "eth_blockNumber" => json!(format!("{:#x}", chain.block)),
            "eth_getBalance" => json!(format!("{:#x}", chain.ether)),
            "eth_getTransactionCount" => {
                let at = asked["params"][1].as_str().unwrap();
                let at = u64::from_str_radix(at.trim_start_matches("0x"), 16).ok();
                let (at, last) = (at.unwrap_or(u64::MAX), chain.last.as_ref());
                let is_later = last.is_some_and(|(block, _)| at < *block);
                json!(format!(
                    "{:#x}",
                    3 + chain.sent.len() - usize::from(is_later)
                ))
            }
            "eth_getBlockByNumber" if asked["params"][1] == true => {
                let (block, hash) = chain.last.clone().unwrap();
                assert_eq!(asked["params"][0], format!("{block:#x}"));
                let nonce = format!("{:#x}", 2 + chain.sent.len());
                let others = json!({ "from": MARKET.to_string(), "nonce": nonce, "hash": "0xee" });
                let own = json!({ "from": me.to_string(), "nonce": nonce, "hash": hash });
                json!({ "transactions": [others, own] })
            }
            "eth_estimateGas" if chain.refuses > 0 => {
                chain.refuses -= 1;
                return fine(json!({ "error": { "message": "execution reverted" } }));
            }
            "eth_estimateGas" => json!("0x100000"),
            "eth_getBlockByNumber" => {
                let (fee, time) = (chain.base_fee, chain.time);
                let fee = (!chain.hides_fee).then(|| format!("{fee:#x}"));
                json!({ "baseFeePerGas": fee, "timestamp": format!("{time:#x}") })
            }
            "eth_getLogs" => {
                let of = |value: &Value| {
                    let digits = value.as_str().unwrap().trim_start_matches("0x");
                    u64::from_str_radix(digits, 16).unwrap()
                };
                let what = &asked["params"][0];
                let (from, to) = (of(&what["fromBlock"]), of(&what["toBlock"]));
                chain.searches.push((from, to));
                if chain.is_busy {
                    let error = json!({ "error": { "code": 429, "message": "too many" } });
                    return (StatusCode::TOO_MANY_REQUESTS, Json(error));
                }
                if to > chain.block || to - from > NODE_SEARCHES {
                    return fine(json!({ "error": { "message": "log query timed out" } }));
                }
                let mut notes = chain.notes.clone();
                notes.retain(|note| (from..=to).contains(&of(&note["blockNumber"])));
                json!(notes)
            }
            "eth_getTransactionReceipt" if asked["params"][0] == *chain.breaks_at => {
                return fine(json!({ "error": { "message": "internal error" } }));
            }
            "eth_getTransactionReceipt" if !chain.mines || is_lost(&chain, &asked) => Value::Null,
            "eth_getTransactionReceipt" if chain.mixes_up => json!({
                "transactionHash": hex(&[0xee; 32]), "status": "0x0", "gasUsed": "0x1",
                "effectiveGasPrice": "0x1", "blockNumber": "0x9", "logs": [],
            }),
            "eth_getTransactionReceipt" if chain.leaves_out => json!({
                "transactionHash": asked["params"][0], "status": "0x1", "gasUsed": "0x1", "effectiveGasPrice": "0x1",
                "blockNumber": "0x9", "logs": [],
            }),
            "eth_getTransactionReceipt" if chain.makes_orders => {
                let mut note = gmx_note("OrderCreated", &[]);
                note["topics"][3] = hex(&me.word()).into();
                json!({
                    "transactionHash": asked["params"][0],
                    "status": "0x1", "gasUsed": "0x1", "effectiveGasPrice": "0x1",
                    "blockNumber": "0x9", "logs": [note],
                })
            }
            "eth_getTransactionReceipt" => {
                let transfer = hex(&keccak(b"Transfer(address,address,uint256)"));
                let mut logs = vec![json!({
                    "address": USDC.address.to_string(),
                    "topics": [transfer, hex(&MARKET.word()), hex(&me.word())],
                    "data": hex(&uint(chain.paid * 1_000_000)),
                })];
                let of_it = |note: &&Value| note["transactionHash"] == asked["params"][0];
                logs.extend(chain.notes.iter().filter(of_it).cloned());
                json!({
                    "transactionHash": asked["params"][0],
                    "status": "0x1", "gasUsed": "0x1", "effectiveGasPrice": "0x1",
                    "blockNumber": "0x9", "logs": logs,
                })
            }
            "eth_sendRawTransaction" if chain.loses => {
                let raw = asked["params"][0].as_str().unwrap().to_owned();
                chain.lost.push(raw);
                return fine(json!({ "error": { "code": 429, "message": "too many" } }));
            }
            "eth_sendRawTransaction" => {
                let raw = asked["params"][0].as_str().unwrap().to_owned();
                chain.sent.push(raw);
                json!(hex(&[1; 32]))
            }
            _ => {
                let (to, data) = (&asked["params"][0]["to"], &asked["params"][0]["data"]);
                let data = from_hex(data.as_str().unwrap()).unwrap();
                json!(hex(&words(&chain, me, to.as_str().unwrap(), &data).concat()))
            }
        };
        fine(json!({ "result": result }))
    }

    /// Whether the transaction that is asked for never got to the chain.
    fn is_lost(chain: &Chain, asked: &Value) -> bool {
        let hash = |raw: &String| hex(&keccak(&from_hex(raw).unwrap()));
        let mut lost = chain.lost.iter().filter(|raw| !chain.sent.contains(raw));
        lost.any(|raw| asked["params"][0] == *hash(raw))
    }

    fn words(chain: &Chain, me: Address, to: &str, data: &[u8]) -> Vec<Word> {
        let asks = |signature: &str| data[..4] == call_data(signature, &[]);
        let dollars = |n: u128| uint(n * 10u128.pow(30));
        if asks("getAccountPositions(address,address,uint256,uint256)") {
            let bets = u128::from(chain.bet.is_some()) + u128::from(chain.twin);
            let mut list = vec![uint(32), uint(chain.positions + bets)];
            for number in 0..chain.positions {
                list.extend([me.word(), MARKET.word(), USDC.address.word()]);
                list.extend([dollars(100), uint(5 * 10u128.pow(16)), uint(50_000_000)]);
                list.extend([uint(0); 8]);
                list.extend([uint(90), uint(0), uint(0), uint(0)]);
                list.push(uint((number == 0).into()));
            }
            if let Some(size) = chain.bet {
                let tokens = size * 10u128.pow(18) / chain.entry;
                let twin = chain.twin.then_some((WETH.address, tokens));
                let in_it = chain.behind.unwrap_or(size * 1_000_000);
                for (behind, units) in twin
                    .into_iter()
                    .chain([(USDC.address, in_it - chain.taken_out)])
                {
                    list.extend([me.word(), MARKET.word(), behind.word()]);
                    list.extend([dollars(size), uint(tokens), uint(units)]);
                    list.extend([uint(0); 8]);
                    list.extend([uint(chain.bet_at), uint(0), uint(0), uint(0)]);
                    list.push(uint(chain.long.into()));
                }
            }
            list
        } else if asks("getAccountOrders(address,address,uint256,uint256)") {
            let openings = chain.opening.map(|dollars| (ORDER, dollars));
            let others = u128::from(openings.is_some()) + u128::from(chain.closing);
            let count = chain.orders.len() as u128 + others;
            let mut list = vec![uint(32), uint(count)];
            list.extend((0..count).map(|at| uint(32 * (count + at * 28))));
            let mut write = |key: Word, order: [Word; 19]| {
                let who = [me, me, NOBODY, NOBODY, NOBODY].map(Address::word);
                list.extend([key, uint(64)]);
                list.extend(order);
                list.extend(who);
                list.extend([MARKET.word(), USDC.address.word()]);
            };
            for (key, readable) in &chain.orders {
                // A stop for all of the position, as the first one is.
                let mut order = [uint(0); 19];
                order[0] = uint(19 * 32);
                order[1] = if *readable { uint(6) } else { [0xff; 32] };
                order[3] = [0xff; 32];
                order[5] = uint(chain.stop * 10u128.pow(12));
                let is_long = chain.long || chain.bet.is_none();
                (order[14], order[17]) = (uint(is_long.into()), uint(1));
                order[16] = uint(chain.frozen.into());
                write(*key, order);
            }
            if let Some((key, dollars)) = openings {
                let mut order = [uint(0); 19];
                order[0] = uint(19 * 32);
                (order[1], order[4]) = (uint(2), uint(dollars * 1_000_000));
                write(key, order);
            }
            if chain.closing {
                let mut order = [uint(0); 19];
                (order[0], order[1], order[3]) = (uint(19 * 32), uint(4), [0xff; 32]);
                write(ORDER, order);
            }
            list
        } else if data.len() > 400 {
            // What would be left of the collateral, and what has to be.
            let left = chain.bet.filter(|_| chain.positions == 0).unwrap_or(49);
            let left = (chain.behind).map_or(dollars(left), |units| uint(units * 10u128.pow(24)));
            vec![uint(0), uint(160), left, dollars(1), dollars(1)]
        } else if to == USDC.address.to_string() {
            vec![uint(chain.cash)]
        } else if to == WETH.address.to_string() {
            vec![uint(chain.coins)]
        } else if to == WBTC.address.to_string() {
            vec![uint(0)]
        } else if asks("getUint(bytes32)") {
            vec![uint(1_000_000)]
        } else if asks("hasRole(address,bytes32)") {
            vec![uint(1)]
        } else if asks("router()") {
            vec![crate::gmx::TAKER.word()]
        } else if asks("getPendingOrderChange(bytes32)") {
            let changes = u128::from(chain.changes.iter().any(|order| data[4..36] == *order));
            vec![uint(changes), uint(0), uint(0), uint(0), uint(0)]
        } else {
            vec![uint(0)]
        }
    }

    impl Pretend {
        pub fn chain(&self) -> MutexGuard<'_, Chain> {
            self.chain.lock().unwrap()
        }

        /// GMX's key of the position in this wallet.
        async fn key(&self) -> String {
            let look = gmx::look(
                &self.trader.node,
                self.trader.me,
                &[50_000.0, ETHER_PRICE],
                9,
            );
            hex(&look.await.unwrap().positions[0].key)
        }

        pub async fn ask(&self, change: Change) -> Result<(), String> {
            let key = self.key().await;
            match self.trader.change_position(&key, change).await {
                Ok(()) => Ok(()),
                Err(No::Refused(why)) => Err(why),
                Err(other) => panic!("{other:?}"),
            }
        }

        /// One look, as the program takes it.
        pub async fn tend(&self) -> bool {
            let block = self.chain().block;
            let mut seen = self.trader.look(block).await.unwrap();
            let look = gmx::look(&self.trader.node, self.trader.me, &seen.prices, block).await;
            let mut doubt = std::mem::take(&mut *self.doubt.lock().unwrap());
            doubt.losses = 0;
            let counted = (self.trader)
                .count(&mut seen, &look, None, block, &mut doubt)
                .await
                .unwrap()
                .is_ok();
            let counted = counted && doubt.is_calm();
            *self.doubt.lock().unwrap() = doubt;
            let sent = self
                .trader
                .tend_positions(&mut seen, block, look, counted)
                .await;
            // As in a step: the next look begins at once then.
            self.trader.known().has_opened = false;
            self.trader.show_book().unwrap();
            sent
        }

        /// As the program comes back after a crash: with its file, and nothing else.
        pub fn restart(&mut self, live: bool) {
            self.trader = trader_at(&self.folder, &self.address, live);
        }

        /// Whatever was wrong with the file or with the order of things: the queue without the look
        /// that drops old wishes first.
        async fn straight_to_the_queue(&self) -> Result<bool> {
            let seen = self.trader.look(9).await.unwrap();
            let look = gmx::look(&self.trader.node, self.trader.me, &seen.prices, 9).await;
            self.trader.next_change(&look.unwrap(), &seen, true).await
        }

        /// As if it had asked for what became of its orders for longer than it does.
        pub fn asked_for_long(&self) {
            for gone in self.trader.known().gone.values_mut() {
                gone.since -= RULE_ASKS_FOR * 2;
            }
        }

        /// What the last look has searched, the newest first, without gaps.
        fn searched(&self) -> Option<(u64, u64)> {
            let searches = std::mem::take(&mut self.chain().searches);
            for pair in searches.windows(2) {
                assert_eq!(pair[0].0, pair[1].1 + 1, "{searches:?}");
            }
            assert!(searches.len() <= PIECES as usize);
            Some((searches.last()?.0, searches.first()?.1))
        }

        pub fn problem(&self) -> String {
            self.trader.view().positions_problem.unwrap_or_default()
        }

        pub fn last(&self) -> Asked {
            self.trader.book().changes(1).unwrap().remove(0)
        }

        /// A change whose order GMX has.
        fn placed(&self, change: Change) {
            self.placed_at(change, "0xaa", 5);
        }

        pub fn placed_at(&self, change: Change, position: &str, block: u64) {
            let mut book = self.trader.book();
            book.ask_change((position, "ETH", true), change, now())
                .unwrap();
            let id = book.changes(1).unwrap()[0].id;
            let sent = crate::book::Sent {
                id: 0,
                at: now(),
                why: "a test".into(),
                trade: None,
                moment: None,
                change: Some(id),
                nonce: 1,
                hash: "0xaa".into(),
                raw: "0x02".into(),
                instead: Vec::new(),
            };
            book.note_sent(&sent).unwrap();
            let sent = book.waiting().unwrap().unwrap();
            book.settle(&sent, crate::book::End::Changed(ORDER), 0.0, block, None)
                .unwrap();
        }
    }

    pub(in crate::trader) fn gmx_note(name: &str, data: &[u8]) -> Value {
        let topics = [
            keccak(b"EventLog2(...)"),
            keccak(name.as_bytes()),
            ORDER,
            [0; 32],
        ];
        json!({
            "address": "0xc8ee91a54287db53897056e12d9819156d3822fb",
            "topics": topics.map(|topic| hex(&topic)),
            "data": hex(data),
            "transactionHash": hex(&[2; 32]),
            "blockNumber": "0x7",
        })
    }

    #[tokio::test]
    async fn asking_twice_makes_one_transaction_and_something_else_has_to_wait() {
        let wallet = pretend(true).await;
        let stop = Change::Stop(1_900.0);
        let (one, two) = tokio::join!(wallet.ask(stop), wallet.ask(stop));
        assert_eq!((one, two), (Ok(()), Ok(())));
        assert_eq!(wallet.ask(stop).await, Ok(()));
        let other = wallet.ask(Change::Close(1.0)).await.unwrap_err();
        assert!(other.contains("Something else is changed"), "{other}");
        assert_eq!(wallet.trader.book().changes(9).unwrap().len(), 1);

        assert!(wallet.tend().await);
        assert_eq!(wallet.chain().sent.len(), 1);
        let sent = wallet.trader.book().waiting().unwrap().unwrap();
        assert_eq!(sent.change, Some(1));
        let view = wallet.trader.view();
        let shown = &view.positions.unwrap()[0];
        assert_eq!((shown.symbol.as_str(), shown.long), ("ETH", true));
        assert_eq!(shown.entered_at, 90_000);
        assert!((shown.entry - 2_000.0).abs() < 1e-9 && (shown.brings - 49.0).abs() < 1e-9);
        assert!((shown.liquidation.unwrap() - 1_040.0).abs() < 1e-6);
        assert!(view.order_fee.unwrap() > 0.0);
    }

    #[tokio::test]
    async fn the_wrong_position_or_price_is_refused_and_nothing_is_written_down() {
        let wallet = pretend(true).await;
        let stop = Change::Stop(1_900.0);
        let answer = wallet.trader.change_position("0xbb", stop).await;
        assert!(matches!(answer, Err(No::Refused(why)) if why.contains("not have this position")));
        for (change, why) in [
            (Change::Stop(2_100.0), "below the price"),
            (Change::Stop(1_000.0), "comes too late"),
            (Change::TakeProfit(1_900.0), "above the price"),
            (Change::Close(2.0), "at most all of it"),
        ] {
            let answer = wallet.ask(change).await.unwrap_err();
            assert!(answer.contains(why), "{answer}");
        }
        // There is no stop, so there is nothing to remove.
        assert_eq!(wallet.ask(Change::RemoveStop).await, Ok(()));
        assert!(wallet.trader.book().changes(9).unwrap().is_empty());
        assert!(!wallet.tend().await);
        assert!(wallet.chain().sent.is_empty());
    }

    #[tokio::test]
    async fn a_program_that_only_watches_changes_nothing_and_drops_what_was_asked_before() {
        let wallet = pretend(false).await;
        let why = wallet.ask(Change::Close(1.0)).await.unwrap_err();
        assert!(why.contains("only watches"));
        let of = ("0xaa", "ETH", true);
        (wallet.trader.book())
            .ask_change(of, Change::Close(1.0), now())
            .unwrap();
        assert!(!wallet.tend().await);
        assert_eq!(wallet.last().state, Progress::Failed);
        assert!(wallet.chain().sent.is_empty());
        assert!(wallet.trader.view().positions.is_some(), "it still shows");
    }

    #[tokio::test]
    async fn a_stopped_wallet_still_takes_a_stop_and_a_close() {
        let wallet = pretend(true).await;
        (wallet.trader.book())
            .stop(now(), StopReason::Person)
            .unwrap();
        assert_eq!(wallet.ask(Change::Close(0.5)).await, Ok(()));
        assert!(wallet.tend().await);
        assert_eq!(wallet.chain().sent.len(), 1);
    }

    #[tokio::test]
    async fn what_is_old_or_has_no_position_any_more_is_dropped() {
        let wallet = pretend(true).await;
        let key = wallet.key().await;
        for (position, asked_at, why) in [
            (key.as_str(), now() - SENDS_WITHIN - 1_000, "five minutes"),
            ("0xaa", now(), "closed in the meantime"),
        ] {
            let of = (position, "ETH", true);
            (wallet.trader.book())
                .ask_change(of, Change::Stop(1_900.0), asked_at)
                .unwrap();
            assert!(!wallet.tend().await);
            let last = wallet.last();
            assert_eq!(last.state, Progress::Failed);
            assert!(last.why.as_ref().unwrap().contains(why), "{last:?}");
        }
        assert!(wallet.chain().sent.is_empty());
    }

    #[tokio::test]
    async fn too_little_ether_is_refused_and_some_of_the_rules_is_used_first() {
        let wallet = pretend(true).await;
        wallet.chain().ether = 100_000_000_000_000;
        let stop = Change::Stop(1_900.0);
        let why = wallet.ask(stop).await.unwrap_err();
        assert!(why.contains("Send it a little ether"), "{why}");

        wallet.chain().coins = 10 * KEEP_ETHER;
        assert_eq!(wallet.ask(stop).await, Ok(()));
        assert!(wallet.tend().await);
        let sent = wallet.trader.book().waiting().unwrap().unwrap();
        assert_eq!(sent.change, None, "first it gets the ether ready");
        assert_eq!(wallet.last().state, Progress::Asked);

        let wallet = pretend(true).await;
        wallet.chain().base_fee = 2_000_000_000;
        let why = wallet.ask(stop).await.unwrap_err();
        assert!(why.contains("the network is busy"), "{why}");
    }

    #[tokio::test]
    async fn says_what_became_of_an_order_that_gmx_does_not_have_any_more() {
        let cancelled = |reason: &[u8]| {
            let data = note(6, "reason", reason);
            vec![gmx_note("OrderCancelled", &data)]
        };
        let executed = vec![gmx_note("OrderExecuted", &[])];
        let by_owner = cancelled(b"USER_INITIATED_CANCEL");
        for (change, notes, state, paid) in [
            (
                Change::Stop(1_900.0),
                executed.clone(),
                Progress::Done,
                Some(42.0),
            ),
            (
                Change::Stop(1_900.0),
                by_owner.clone(),
                Progress::Ended,
                None,
            ),
            (
                Change::Close(1.0),
                cancelled(b"A REASON"),
                Progress::Failed,
                None,
            ),
            (Change::RemoveStop, by_owner, Progress::Done, None),
            (Change::RemoveStop, executed, Progress::Failed, None),
            (Change::Stop(1_900.0), Vec::new(), Progress::Ended, None),
        ] {
            let wallet = pretend(true).await;
            {
                let mut chain = wallet.chain();
                (chain.notes, chain.paid) = (notes, 42);
            }
            wallet.placed(change);
            assert!(!wallet.tend().await);
            let last = wallet.last();
            assert_eq!((last.state, last.paid), (state, paid), "{change:?}");
            let gives_reason = state != Progress::Done;
            assert_eq!(last.why.is_some(), gives_reason, "{last:?}");
        }
    }

    #[tokio::test]
    async fn the_same_part_is_not_closed_twice_by_a_double_click() {
        let wallet = pretend(true).await;
        let key = wallet.key().await;
        let half = Change::Close(0.5);
        wallet.ask(half).await.unwrap();
        (wallet.trader.book())
            .end_change(1, Progress::Done, None, None, now())
            .unwrap();
        let why = wallet.ask(half).await.unwrap_err();
        assert!(why.contains("a moment ago"));
        // GMX gives a new position the key of the one that was closed.
        for id in [2, 3] {
            assert_eq!(wallet.ask(Change::Close(1.0)).await, Ok(()));
            assert_eq!((wallet.last().id, &wallet.last().position), (id, &key));
            (wallet.trader.book())
                .end_change(id, Progress::Done, None, None, now())
                .unwrap();
        }
    }

    fn executed_in(block: u64) -> Vec<Value> {
        let mut note = gmx_note("OrderExecuted", &[]);
        note["blockNumber"] = json!(format!("{block:#x}"));
        vec![note]
    }

    #[tokio::test]
    async fn a_stop_that_was_watched_for_thirty_days_is_followed_with_one_short_search() {
        let wallet = pretend(true).await;
        wallet.placed(Change::Stop(1_800.0));
        wallet.chain().orders = vec![(ORDER, true)];
        // It would ask for the hourly prices again at each look, and there are none here.
        wallet.trader.known().days = [Some((now() / HOUR, 0.03)); COINS.len()];
        for day in 1..=30 {
            wallet.chain().block = day * DAY_OF_BLOCKS;
            assert!(!wallet.tend().await);
            assert_eq!(wallet.searched(), None);
        }
        let seen = 30 * DAY_OF_BLOCKS;
        assert_eq!(
            (wallet.last().state, wallet.last().block),
            (Progress::Placed, seen)
        );
        let view = wallet.trader.view();
        assert!(!view.changes[0].gone && view.positions.unwrap()[0].orders.len() == 1);
        {
            let mut chain = wallet.chain();
            (chain.block, chain.paid) = (seen + 240, 42);
            chain.orders.clear();
            chain.notes = executed_in(seen + 100);
        }
        assert!(!wallet.tend().await);
        assert_eq!(wallet.searched(), Some((seen, seen + 240)));
        let last = wallet.last();
        assert_eq!((last.state, last.paid), (Progress::Done, Some(42.0)));
        assert_eq!(wallet.problem(), "");
    }

    /// The program was away for 30 days, so the search is long. It is cut off in the middle.
    #[tokio::test]
    async fn a_long_search_goes_on_at_the_next_look_and_ends_also_after_a_restart() {
        let mut wallet = pretend(true).await;
        wallet.placed(Change::Stop(1_800.0));
        let now = 30 * DAY_OF_BLOCKS;
        {
            let mut chain = wallet.chain();
            (chain.block, chain.paid) = (now, 42);
            chain.notes = executed_in(now - 12 * PIECE);
        }
        for starts_again in [false, true] {
            assert!(!wallet.tend().await);
            let newest = Some((now + 1 - 8 * PIECE, now));
            assert_eq!(wallet.searched(), newest, "{starts_again}");
            let view = wallet.trader.view();
            assert!(view.positions.is_some() && view.positions_problem.is_none());
            assert!(view.changes[0].gone && !view.changes[0].is_on_its_way());
            assert_eq!(wallet.last().state, Progress::Placed);
            if !starts_again {
                wallet.restart(true);
            }
        }
        assert!(!wallet.tend().await);
        let next = Some((now + 1 - 13 * PIECE, now - 8 * PIECE));
        assert_eq!(wallet.searched(), next);
        let last = wallet.last();
        assert_eq!((last.state, last.paid), (Progress::Done, Some(42.0)));
        assert!(!wallet.trader.view().changes[0].gone);
    }

    #[tokio::test]
    async fn an_order_without_any_note_is_over_only_after_all_blocks_are_searched() {
        let wallet = pretend(true).await;
        wallet.placed(Change::Stop(1_800.0));
        let now = 30 * DAY_OF_BLOCKS;
        wallet.chain().block = now;
        let mut open = now + 1;
        // 35 pieces, 8 at a look.
        for look in 1..=5 {
            assert_eq!(wallet.last().state, Progress::Placed, "{look}");
            assert!(!wallet.tend().await);
            let (from, to) = wallet.searched().unwrap();
            assert_eq!(to + 1, open);
            open = from;
            wallet.chain().block += 40;
        }
        assert_eq!(open, 5, "back to the block that it was made in");
        let last = wallet.last();
        assert_eq!(last.state, Progress::Ended);
        assert!(last.why.unwrap().contains("Its own page shows why"));
    }

    #[tokio::test]
    async fn a_node_that_cannot_say_what_became_of_an_order_holds_up_no_other_change() {
        let wallet = pretend(true).await;
        let key = wallet.key().await;
        wallet.placed_at(Change::Close(1.0), &key, 5);
        {
            let mut chain = wallet.chain();
            (chain.is_busy, chain.paid) = (true, 42);
            chain.notes = executed_in(7);
        }
        // A close that may still be going on is waited for.
        let stop = Change::Stop(1_900.0);
        assert!(wallet
            .ask(stop)
            .await
            .unwrap_err()
            .contains("Something else"));

        assert!(!wallet.tend().await);
        let problem = wallet.problem();
        assert!(problem.contains("could not find out what became of the order to close 100%"));
        assert!(problem.contains("too many"), "{problem}");
        let view = wallet.trader.view();
        assert_eq!(view.positions.unwrap().len(), 1);
        assert!(view.changes[0].gone);

        assert_eq!(wallet.ask(stop).await, Ok(()));
        assert!(wallet.tend().await, "it is sent");
        assert_eq!(wallet.chain().sent.len(), 1);
        let sent = wallet.trader.book().waiting().unwrap().unwrap();
        assert_eq!(sent.change, Some(2));
        let end = crate::book::End::Changed([6; 32]);
        (wallet.trader.book())
            .settle(&sent, end, 0.0, 8, None)
            .unwrap();

        {
            let mut chain = wallet.chain();
            chain.is_busy = false;
            chain.orders = vec![([6; 32], true)];
        }
        assert!(!wallet.tend().await);
        assert_eq!(wallet.problem(), "");
        let changes = wallet.trader.book().changes(2).unwrap();
        assert_eq!(changes[0].state, Progress::Placed);
        assert_eq!(
            (changes[1].state, changes[1].paid),
            (Progress::Done, Some(42.0))
        );
    }

    #[tokio::test]
    async fn an_order_that_cannot_be_read_hides_nothing_and_is_not_taken_for_gone() {
        let wallet = pretend(true).await;
        wallet.placed(Change::Stop(1_800.0));
        wallet.chain().orders = vec![(ORDER, false), ([6; 32], true)];
        assert!(!wallet.tend().await);
        assert_eq!(wallet.searched(), None);
        assert_eq!(wallet.last().state, Progress::Placed);
        assert!(wallet
            .problem()
            .contains("could not read one of the orders"));
        let shown = wallet.trader.view().positions.unwrap();
        assert_eq!((shown.len(), shown[0].orders.len()), (1, 1));

        // Nobody can say which stops there are. Closing needs none of them.
        for change in [Change::Stop(1_900.0), Change::RemoveTakeProfit] {
            let why = wallet.ask(change).await.unwrap_err();
            assert!(why.contains("cannot be read now"), "{why}");
        }
        assert_eq!(wallet.ask(Change::Close(1.0)).await, Ok(()));
        assert!(wallet.tend().await);
    }

    #[tokio::test]
    async fn an_order_that_waits_without_a_position_is_not_taken_for_gone() {
        let wallet = pretend(true).await;
        wallet.placed(Change::Close(1.0));
        {
            let mut chain = wallet.chain();
            (chain.positions, chain.orders) = (0, vec![(ORDER, true)]);
        }
        assert!(!wallet.tend().await);
        assert_eq!(wallet.searched(), None);
        assert_eq!(
            (wallet.last().state, wallet.last().block),
            (Progress::Placed, 9)
        );
    }

    #[tokio::test]
    async fn a_change_that_cannot_be_sent_holds_up_no_other() {
        let wallet = pretend(true).await;
        wallet.chain().positions = 2;
        assert!(!wallet.tend().await);
        for position in wallet.trader.view().positions.unwrap() {
            let done = wallet
                .trader
                .change_position(&position.key, Change::Close(1.0))
                .await;
            assert!(done.is_ok());
        }
        wallet.chain().refuses = 1;
        assert!(wallet.tend().await);
        let sent = wallet.trader.book().waiting().unwrap().unwrap();
        assert_eq!(sent.change, Some(2));
        assert!(wallet.problem().is_empty());
        assert_eq!(wallet.trader.book().asked_changes().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn while_an_old_wish_cannot_be_dropped_nothing_is_sent_and_the_rest_goes_on() {
        let wallet = pretend(true).await;
        wallet.placed(Change::Close(1.0));
        {
            let mut chain = wallet.chain();
            (chain.positions, chain.notes, chain.paid) = (2, executed_in(7), 42);
        }
        let look = gmx::look(
            &wallet.trader.node,
            wallet.trader.me,
            &[50_000.0, 2_000.0],
            9,
        );
        let keys = look.await.unwrap().positions;
        let keys = keys.iter().map(|position| hex(&position.key));
        // The first is too old, and the second is not.
        for (key, age) in keys.zip([SENDS_WITHIN + 1_000, 0]) {
            (wallet.trader.book())
                .ask_change((&key, "ETH", true), Change::Close(1.0), now() - age)
                .unwrap();
        }
        let file = rusqlite::Connection::open(wallet.folder.path().join("wallet.db")).unwrap();
        file.execute_batch(
            "CREATE TRIGGER broken BEFORE UPDATE ON changes WHEN NEW.state = 'failed'
             BEGIN SELECT RAISE(ABORT, 'the disk is full'); END",
        )
        .unwrap();

        assert!(!wallet.tend().await);
        assert!(wallet.chain().sent.is_empty());
        assert!(wallet.trader.book().waiting().unwrap().is_none());
        assert!(wallet.problem().contains("the disk is full"));
        assert_eq!(wallet.trader.view().positions.unwrap().len(), 2);
        let changes = wallet.trader.book().changes(3).unwrap();
        let states = [0, 1, 2].map(|at| changes[at].state);
        let asked = Progress::Asked;
        assert_eq!(
            states,
            [asked, asked, Progress::Done],
            "orders are followed"
        );

        file.execute_batch("DROP TRIGGER broken").unwrap();
        assert!(wallet.tend().await);
        let changes = wallet.trader.book().changes(3).unwrap();
        assert_eq!(changes[1].state, Progress::Failed);
        let sent = wallet.trader.book().waiting().unwrap().unwrap();
        assert_eq!(sent.change, Some(3), "only the one that is not too old");
        assert_eq!(wallet.chain().sent.len(), 1);
    }

    #[tokio::test]
    async fn an_old_wish_that_reaches_the_queue_is_not_sent_nor_is_ether_made_ready_for_it() {
        for ether_is_short in [false, true] {
            let wallet = pretend(true).await;
            if ether_is_short {
                let mut chain = wallet.chain();
                (chain.ether, chain.coins) = (100_000_000_000_000, 10 * KEEP_ETHER);
            }
            let key = wallet.key().await;
            let ask = |age: i64| {
                let of = (key.as_str(), "ETH", true);
                let asked = Change::Stop(1_900.0);
                wallet.trader.book().ask_change(of, asked, now() - age)
            };
            ask(SENDS_WITHIN + 1_000).unwrap();
            assert!(!wallet.straight_to_the_queue().await.unwrap());
            assert!(wallet.chain().sent.is_empty());
            let last = wallet.last();
            assert_eq!(last.state, Progress::Failed);
            assert!(last.why.unwrap().contains("within five minutes"));

            // The same way sends one that is not too old.
            ask(0).unwrap();
            assert!(wallet.straight_to_the_queue().await.unwrap());
            assert_eq!(wallet.chain().sent.len(), 1);
        }
    }

    #[tokio::test]
    async fn a_wish_that_reaches_the_queue_of_a_program_that_only_watches_is_not_sent() {
        let wallet = pretend(false).await;
        let key = wallet.key().await;
        (wallet.trader.book())
            .ask_change((&key, "ETH", true), Change::Close(1.0), now())
            .unwrap();
        assert!(!wallet.straight_to_the_queue().await.unwrap());
        assert!(wallet.chain().sent.is_empty());
        let last = wallet.last();
        assert_eq!(last.state, Progress::Failed);
        assert!(last.why.unwrap().contains("only watches"));
    }

    #[tokio::test]
    async fn a_program_that_only_watches_signs_nothing_whoever_asks_it_to() {
        for (live, transactions) in [(true, 1), (false, 0)] {
            let wallet = pretend(live).await;
            let seen = wallet.trader.look(9).await.unwrap();
            let step = Step {
                why: "make its ether ready to trade".into(),
                trade: None,
                moment: None,
                change: None,
                action: wrap(1),
            };
            let done = wallet.trader.send(step, &seen, true).await;
            assert_eq!(done.is_ok(), live);
            assert_eq!(wallet.chain().sent.len(), transactions);
            let written = wallet.trader.book().waiting().unwrap();
            assert_eq!(written.is_some(), live, "nothing is written down either");
            if let Err(error) = done {
                assert!(error.to_string().contains("only watches"), "{error}");
            }
        }
    }

    /// It was written down before a crash. Nobody knows whether it got out.
    #[tokio::test]
    async fn a_program_that_only_watches_follows_an_old_transaction_and_does_not_send_it() {
        for (live, transactions) in [(true, 1), (false, 0)] {
            let mut wallet = pretend(true).await;
            wallet.chain().loses = true;
            wallet.ask(Change::Close(1.0)).await.unwrap();
            assert!(wallet.tend().await);
            assert!(wallet.chain().sent.is_empty());

            wallet.chain().loses = false;
            wallet.restart(live);
            let sent = wallet.trader.book().waiting().unwrap().unwrap();
            let long_ago = (now() - LASTS - 1_000).to_string();
            (wallet.trader.book()).run("UPDATE sent SET at = ?1", &long_ago);
            let sent = Sent {
                at: now() - LASTS - 1_000,
                ..sent
            };
            wallet.trader.settle(&sent).await.unwrap();
            assert_eq!(wallet.chain().sent.len(), transactions, "live: {live}");
            assert!(wallet.trader.book().waiting().unwrap().is_some());

            {
                let mut chain = wallet.chain();
                (chain.sent, chain.makes_orders) = (vec![sent.raw.clone()], true);
            }
            wallet.trader.settle(&sent).await.unwrap();
            assert!(wallet.trader.book().waiting().unwrap().is_none());
            assert_eq!(wallet.chain().sent.len(), 1);
        }
    }
}
