//! Strategies that trade on their own, each with its own play money in its own file.
//!
//! Once a day, after midnight UTC, a strategy decides with the finished days and trades at once, at
//! GMX's prices, fees and network fee. The wave does so every hour, and [`moments`] asks a person
//! first. A strategy stays in cash after a person stopped it, or after it lost too much: then it
//! sells everything and waits for a person.

use axum::body::Bytes;
use chrono::{DateTime, Days, NaiveDate};
use quant_strategy::coins::{
    self, coin_rules, hold_coins, replay_coins, replay_wallet, worth_a_trade, CoinBook, CoinRule,
    COINS, COIN_COST, LONG_COST, SAVED,
};
use quant_strategy::hourly::{wave, wave_is_off, HourlyRule, BREAKOUTS, HOURLY_COINS, WAVE};
use rusqlite::OptionalExtension;
use serde::Serializer;

use super::{
    hours::HOUR,
    moments::{self, MomentsView},
    *,
};

/// Up to this much of its money a strategy pays for coins in full. For more it borrows.
const MOST_USED: f64 = 0.9;
/// In dollars. Smaller orders are not worth the network fee.
pub(super) const SMALLEST_ORDER: f64 = 10.0;
/// An hourly strategy says so when Coinbase has sent nothing new for this long.
const OLDEST_HOUR: i64 = 2 * HOUR;
const SHOWN_ORDERS: usize = 20;

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS strategy (
    only_one INTEGER PRIMARY KEY CHECK (only_one = 1),
    saved REAL NOT NULL, mark REAL NOT NULL, month TEXT NOT NULL, network_fees REAL NOT NULL,
    decided TEXT, stopped_at INTEGER, stopped_by TEXT
);
CREATE TABLE IF NOT EXISTS targets (
    day TEXT NOT NULL, symbol TEXT NOT NULL, share REAL NOT NULL, PRIMARY KEY (day, symbol)
);
CREATE TABLE IF NOT EXISTS orders (
    at INTEGER NOT NULL, symbol TEXT NOT NULL, size REAL NOT NULL, price REAL NOT NULL,
    fee REAL NOT NULL, network_fee REAL NOT NULL
);";

// ── What the dashboard gets ───────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StrategyView {
    pub key: &'static str,
    pub name: &'static str,
    pub rule: &'static str,
    /// What is known from past prices, if the dashboard does not work it out itself.
    pub tested: Option<&'static str>,
    pub since: NaiveDate,
    pub every: Every,
    /// Missing until GMX has answered.
    pub account: Option<CryptoAccount>,
    /// The part of the value that is out of the strategy's reach.
    pub saved: f64,
    pub network_fees: f64,
    pub positions: Vec<PositionView>,
    /// Newest first.
    pub orders: Vec<Order>,
    /// What it wants to hold, as a share of the money it works with. Negative: sold short.
    pub targets: Vec<Target>,
    /// The last finished day or hour that it has decided with.
    pub decided: Option<Until>,
    pub stopped: Option<Stop>,
    /// Why it could not do what it should, if so.
    pub problem: Option<String>,
    /// Only for the strategy that asks a person.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moments: Option<MomentsView>,
}

/// How often a strategy decides.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Every {
    Day,
    Hour,
}

/// Up to when a strategy knew the prices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Until {
    /// To the end of this day.
    Day(NaiveDate),
    /// To this moment, the end of an hour.
    Hour(i64),
}

impl Until {
    /// In milliseconds.
    pub fn end(self) -> i64 {
        match self {
            Self::Day(day) => {
                let next = day.and_time(Default::default()) + Days::new(1);
                next.and_utc().timestamp_millis()
            }
            Self::Hour(end) => end,
        }
    }
}

/// A strategy uses only one of the two. Sorted as texts, each kind is in the order of time.
impl std::fmt::Display for Until {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Day(day) => write!(f, "{day}"),
            Self::Hour(end) => {
                let time = DateTime::from_timestamp_millis(*end).ok_or(std::fmt::Error)?;
                write!(f, "{}", time.format("%Y-%m-%dT%H:%M:%SZ"))
            }
        }
    }
}

impl std::str::FromStr for Until {
    type Err = chrono::ParseError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text.contains('T') {
            let time = DateTime::parse_from_rfc3339(text)?;
            return Ok(Self::Hour(time.timestamp_millis()));
        }
        Ok(Self::Day(text.parse()?))
    }
}

impl Serialize for Until {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Target {
    pub symbol: String,
    pub share: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Order {
    pub at: i64,
    pub symbol: String,
    /// Dollars. Negative for a sale.
    pub size: f64,
    pub price: f64,
    pub fee: f64,
    pub network_fee: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Stop {
    pub at: i64,
    pub by: StopReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum StopReason {
    Person,
    Loss,
}

// ── The account of a strategy ─────────────────────────────────────────────────

pub(super) struct Account {
    pub book: Book,
    saved: f64,
    /// Gains are saved from what is above this.
    mark: f64,
    /// The last month in which gains were saved.
    month: String,
    network_fees: f64,
    pub decided: Option<Until>,
    pub stopped: Option<Stop>,
}

impl Account {
    fn open(path: &Path, start: f64) -> Result<Self> {
        let book = Book::open(path, start)?;
        book.file.execute_batch(TABLES)?;
        book.file.execute(
            "INSERT OR IGNORE INTO strategy VALUES (1, 0, ?1, '', 0, NULL, NULL, NULL)",
            [book.start],
        )?;
        let (saved, mark, month, network_fees, decided, at, by) = book.file.query_row(
            "SELECT saved, mark, month, network_fees, decided, stopped_at, stopped_by
             FROM strategy",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get::<_, Option<String>>(4)?,
                    row.get::<_, Option<i64>>(5)?,
                    row.get::<_, Option<String>>(6)?,
                ))
            },
        )?;
        let by = match by.as_deref() {
            Some("loss") => StopReason::Loss,
            _ => StopReason::Person,
        };
        Ok(Self {
            book,
            saved,
            mark,
            month,
            network_fees,
            decided: decided.map(|until| until.parse()).transpose()?,
            stopped: at.map(|at| Stop { at, by }),
        })
    }

    pub fn position(&self, symbol: &str) -> Option<&Position> {
        self.book.positions.iter().find(|p| p.symbol == symbol)
    }

    /// Once a month, moves a part of the new gains out of reach. `works` is what the strategy has.
    fn save_gains(&mut self, day: NaiveDate, works: f64) -> Result<()> {
        // Decided with the last day of a month means traded on the first of the next one.
        let month = (day + Days::new(1)).format("%Y-%m").to_string();
        if month == self.month {
            return Ok(());
        }
        let first = self.month.is_empty();
        let gain = if first { 0.0 } else { works - self.mark };
        // What is tied up in positions cannot be moved.
        let moved = (gain * SAVED).clamp(0.0, self.book.cash.max(0.0));
        let mark = if gain > 0.0 { works - moved } else { self.mark };
        let (saved, cash) = (self.saved + moved, self.book.cash - moved);
        let file = self.book.file.transaction()?;
        file.execute(
            "UPDATE strategy SET saved = ?1, mark = ?2, month = ?3",
            params![saved, mark, month],
        )?;
        file.execute("UPDATE account SET cash = ?1", [cash])?;
        file.commit()?;
        (self.saved, self.mark, self.month) = (saved, mark, month);
        self.book.cash = cash;
        Ok(())
    }

    fn is_done(&self, until: Until, symbol: &str) -> Result<bool> {
        let found = self.book.file.query_row(
            "SELECT 1 FROM targets WHERE day = ?1 AND symbol = ?2",
            params![until.to_string(), symbol],
            |_| Ok(()),
        );
        Ok(found.optional()?.is_some())
    }

    fn note_target(&self, until: Until, target: &Target) -> Result<()> {
        write_target(&self.book.file, until, target)?;
        Ok(())
    }

    fn note_decided(&mut self, until: Until) -> Result<()> {
        let text = until.to_string();
        self.book
            .file
            .execute("UPDATE strategy SET decided = ?1", [text])?;
        self.decided = Some(until);
        Ok(())
    }

    /// Writes down an order together with what it changed, and with what `more` writes: all of it,
    /// or nothing. `paid` is without the network fee.
    fn book_order(
        &mut self,
        id: &str,
        after: Option<Position>,
        closed: Option<&Trade>,
        paid: f64,
        order: Order,
        more: impl FnOnce(&Transaction) -> rusqlite::Result<()>,
    ) -> Result<()> {
        let fee = order.network_fee;
        self.book.change(id, after, closed, paid - fee, |file| {
            file.execute(
                "INSERT INTO orders VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    order.at,
                    order.symbol,
                    order.size,
                    order.price,
                    order.fee,
                    fee
                ],
            )?;
            file.execute(
                "UPDATE strategy SET network_fees = network_fees + ?1",
                [fee],
            )?;
            more(file)
        })?;
        self.network_fees += fee;
        Ok(())
    }

    fn stop(&mut self, by: StopReason) -> Result<()> {
        if self.stopped.is_none() {
            let (at, name) = (
                now(),
                match by {
                    StopReason::Person => "person",
                    StopReason::Loss => "loss",
                },
            );
            self.book.file.execute(
                "UPDATE strategy SET stopped_at = ?1, stopped_by = ?2",
                params![at, name],
            )?;
            self.stopped = Some(Stop { at, by });
        }
        Ok(())
    }

    /// Starts again from what is left: the loss up to here no longer counts for the limit, and
    /// today's decision is made anew.
    fn resume(&mut self) -> Result<()> {
        let highest = self.book.cash + self.saved;
        let file = self.book.file.transaction()?;
        file.execute(
            "UPDATE strategy SET stopped_at = NULL, stopped_by = NULL, decided = NULL",
            [],
        )?;
        file.execute(
            "DELETE FROM targets WHERE day = (SELECT max(day) FROM targets)",
            [],
        )?;
        file.execute("UPDATE account SET highest = ?1", [highest])?;
        file.commit()?;
        self.book.highest = highest;
        (self.stopped, self.decided) = (None, None);
        Ok(())
    }

    fn orders(&self) -> Result<Vec<Order>> {
        let mut query = self
            .book
            .file
            .prepare("SELECT * FROM orders ORDER BY rowid DESC LIMIT ?1")?;
        let orders = query.query_map([SHOWN_ORDERS as i64], |row| {
            Ok(Order {
                at: row.get(0)?,
                symbol: row.get(1)?,
                size: row.get(2)?,
                price: row.get(3)?,
                fee: row.get(4)?,
                network_fee: row.get(5)?,
            })
        })?;
        Ok(orders.collect::<Result<_, _>>()?)
    }

    /// What it decided last.
    fn targets(&self) -> Result<Vec<Target>> {
        let mut query = self.book.file.prepare(
            "SELECT symbol, share FROM targets WHERE day = (SELECT max(day) FROM targets)
             ORDER BY symbol",
        )?;
        let targets = query.query_map([], |row| {
            Ok(Target {
                symbol: row.get(0)?,
                share: row.get(1)?,
            })
        })?;
        Ok(targets.collect::<Result<_, _>>()?)
    }
}

fn write_target(file: &Connection, until: Until, target: &Target) -> rusqlite::Result<()> {
    file.execute(
        "INSERT INTO targets VALUES (?1, ?2, ?3)",
        params![until.to_string(), target.symbol, target.share],
    )?;
    Ok(())
}

// ── A strategy at work ────────────────────────────────────────────────────────

enum Rule {
    Daily(CoinRule),
    Wave,
    /// Asks a person, see [`moments`].
    Moments,
}

/// What a strategy wants to hold, and from when on it has to.
struct Plan {
    until: Until,
    coins: &'static [&'static str],
    /// Shares of the money, one for each of the coins.
    shares: Vec<f64>,
    /// Whether a coin is far enough from its share to pay for a trade.
    is_off: fn(f64, f64) -> bool,
}

pub(super) struct Runner {
    pub key: &'static str,
    pub name: &'static str,
    rule: Rule,
    loss_limit: f64,
    max_leverage: f64,
    /// Held while it trades, so a person who stops it and the strategy take turns.
    pub account: Mutex<Account>,
    view: RwLock<StrategyView>,
}

/// Opens the file of every strategy, next to that of the account.
pub(super) fn open(
    path: &Path,
    settings: &StrategySettings,
    max_leverage: f64,
) -> Result<Vec<Runner>> {
    let (start, limit) = (settings.start, settings.loss_limit);
    anyhow::ensure!(
        start >= 100.0 && limit > 0.0 && limit < 1.0,
        "a strategy needs at least $100, and a loss limit between 0 and 1"
    );
    let open = |rule: Rule, about: About| -> Result<Runner> {
        let file = path.with_file_name(format!("strategy-{}.db", about.key));
        let account = Account::open(&file, start)?;
        if let Rule::Moments = rule {
            moments::prepare(&account)?;
        }
        let view = StrategyView {
            key: about.key,
            name: about.name,
            rule: about.rule,
            tested: about.tested,
            since: about.since,
            every: about.every,
            account: None,
            saved: account.saved,
            network_fees: account.network_fees,
            positions: Vec::new(),
            orders: Vec::new(),
            targets: Vec::new(),
            decided: account.decided,
            stopped: account.stopped,
            problem: None,
            moments: None,
        };
        Ok(Runner {
            key: about.key,
            name: about.name,
            rule,
            loss_limit: limit,
            max_leverage,
            account: Mutex::new(account),
            view: RwLock::new(view),
        })
    };
    let daily = coin_rules().into_iter().map(|rule| {
        let about = About {
            key: rule.key,
            name: rule.name,
            rule: rule.rule,
            tested: None,
            since: rule.since,
            every: Every::Day,
        };
        (Rule::Daily(rule), about)
    });
    let hourly = [(Rule::Wave, WAVE), (Rule::Moments, BREAKOUTS)];
    let hourly = hourly.map(|(kind, rule)| (kind, About::from(rule)));
    (daily.chain(hourly))
        .map(|(rule, about)| open(rule, about))
        .collect()
}

/// What a person can know about a strategy before it has done anything.
struct About {
    key: &'static str,
    name: &'static str,
    rule: &'static str,
    tested: Option<&'static str>,
    since: NaiveDate,
    every: Every,
}

impl From<HourlyRule> for About {
    fn from(rule: HourlyRule) -> Self {
        Self {
            key: rule.key,
            name: rule.name,
            rule: rule.rule,
            tested: Some(rule.tested),
            since: rule.since,
            every: Every::Hour,
        }
    }
}

impl Runner {
    pub(super) fn view(&self) -> StrategyView {
        let view = self.view.read().unwrap_or_else(PoisonError::into_inner);
        view.clone()
    }

    fn change_view(&self, change: impl FnOnce(&mut StrategyView)) {
        change(&mut self.view.write().unwrap_or_else(PoisonError::into_inner));
    }

    /// Does what is due. Called every few seconds.
    pub(super) async fn keep_going(&self, desk: &Desk, prices: &Prices, save: bool) {
        let mut account = self.account.lock().await;
        let result = self.step(desk, &mut account, prices, save).await;
        let shown = self.show(desk, &account);
        let problem = result.and(shown).err().map(|error| format!("{error:#}"));
        self.change_view(|view| {
            if let (Some(problem), None) = (&problem, &view.problem) {
                warn!("the crypto strategy {}: {problem}", self.key);
            }
            view.problem = problem;
        });
    }

    /// Whether this is the strategy that asks a person.
    pub(super) fn asks(&self) -> bool {
        matches!(self.rule, Rule::Moments)
    }

    async fn step(
        &self,
        desk: &Desk,
        account: &mut Account,
        prices: &Prices,
        save: bool,
    ) -> Result<()> {
        desk.close_what_must(&mut account.book, prices).await?;
        let value = desk.valued(&account.book)?.1 + account.saved;
        account.book.highest = account.book.highest.max(value);
        if save {
            account.book.save_progress()?;
        }
        if account.stopped.is_none() && 1.0 - value / account.book.highest >= self.loss_limit {
            account.stop(StopReason::Loss)?;
            warn!("the crypto strategy {} lost too much and stopped", self.key);
        }
        if self.asks() {
            return self.mind_moments(desk, account, prices).await;
        }
        if account.stopped.is_some() {
            return self.sell_everything(desk, account, prices).await;
        }
        match self.plan(desk, account.decided)? {
            Some(plan) => self.follow(desk, account, prices, plan).await,
            None => Ok(()),
        }
    }

    /// What the rule says, if there are prices that it has not decided with.
    fn plan(&self, desk: &Desk, decided: Option<Until>) -> Result<Option<Plan>> {
        match &self.rule {
            Rule::Daily(rule) => {
                let day = today() - Days::new(1);
                if decided == Some(Until::Day(day)) {
                    return Ok(None);
                }
                // Just after midnight, GMX's newest days can still be those from before it.
                let closes = desk.closes()?;
                let Some(closes) = closes.filter(|c| c.days.last() == Some(&day)) else {
                    return Ok(None);
                };
                let shares = (coins::targets(rule, &closes.closes).iter())
                    .map(|targets| targets.last().copied().unwrap_or_default())
                    .collect();
                Ok(Some(Plan {
                    until: Until::Day(day),
                    coins: &COINS,
                    shares,
                    is_off: worth_a_trade,
                }))
            }
            Rule::Wave => {
                let Some(hours) = desk.hours() else {
                    return Ok(None);
                };
                let until = Until::Hour(hours.end);
                if decided == Some(until) {
                    // Nothing to do, unless it should have heard more by now.
                    return hours_are_new(hours.end).map(|()| None);
                }
                let shares = (hours.coins.iter())
                    .map(|hours| {
                        let closes: Vec<f64> = hours.iter().map(|hour| hour.close).collect();
                        wave(&closes).last().copied().unwrap_or_default()
                    })
                    .collect();
                Ok(Some(Plan {
                    until,
                    coins: &HOURLY_COINS,
                    shares,
                    is_off: wave_is_off,
                }))
            }
            Rule::Moments => Ok(None),
        }
    }

    /// Brings the account to what the rule says. If GMX fails halfway, the rest is done later.
    async fn follow(
        &self,
        desk: &Desk,
        account: &mut Account,
        prices: &Prices,
        plan: Plan,
    ) -> Result<()> {
        let until = plan.until;
        // The wave lets its gains work.
        if let Until::Day(day) = until {
            account.save_gains(day, desk.valued(&account.book)?.1)?;
        }
        let works = desk.valued(&account.book)?.1;
        let used: f64 = plan.shares.iter().map(|share| share.abs()).sum();
        let leverage = (used / MOST_USED).max(1.0);
        let mut steps = Vec::new();
        for (symbol, share) in plan.coins.iter().zip(plan.shares) {
            let price = desk.known(symbol)?.1.middle();
            let held = account.position(symbol).map_or(0.0, |p| worth(p, price));
            steps.push((*symbol, share, held));
        }
        // What frees money comes before what needs it.
        let grows = |(_, share, held): &(&str, f64, f64)| share.abs() * works - held.abs();
        steps.sort_by(|a, b| grows(a).total_cmp(&grows(b)));
        for (symbol, share, held) in steps {
            if account.is_done(until, symbol)? {
                continue;
            }
            let target = Target {
                symbol: symbol.into(),
                share,
            };
            if !(plan.is_off)(share, held / works) {
                account.note_target(until, &target)?;
                continue;
            }
            let turned = held * share <= 0.0;
            if turned && held != 0.0 {
                let done = (share == 0.0).then_some((until, &target));
                self.sell(desk, account, prices, symbol, 1.0, done).await?;
                if share == 0.0 {
                    continue;
                }
            }
            let (from, to) = (if turned { 0.0 } else { held.abs() }, share.abs() * works);
            let done = (until, &target);
            if to < from {
                let part = 1.0 - to / from;
                self.sell(desk, account, prices, symbol, part, Some(done))
                    .await?;
            } else {
                self.buy(desk, account, prices, to - from, leverage, done)
                    .await?;
            }
        }
        account.note_decided(until)
    }

    /// Makes a position larger by `size` dollars, or opens it.
    async fn buy(
        &self,
        desk: &Desk,
        account: &mut Account,
        prices: &Prices,
        size: f64,
        leverage: f64,
        (until, target): (Until, &Target),
    ) -> Result<()> {
        let (_, _, rates, _) = desk.known(&target.symbol)?;
        let (long, network_fee) = (target.share > 0.0, desk.network_fee()?);
        let size = size.min(rates.room(long));
        let payment = (size / leverage).min(account.book.cash - network_fee);
        let size = size.min(payment * self.max_leverage);
        if size < SMALLEST_ORDER {
            return account.note_target(until, target);
        }
        let wish = Wish {
            symbol: target.symbol.clone(),
            side: side(long),
            payment,
            leverage: size / payment,
        };
        self.add(desk, account, prices, wish, |file, _| {
            write_target(file, until, target)
        })
        .await
    }

    /// Opens a position or makes it larger, together with what `more` writes down about it.
    pub(super) async fn add(
        &self,
        desk: &Desk,
        account: &mut Account,
        prices: &Prices,
        wish: Wish,
        more: impl FnOnce(&Transaction, &Position) -> rusqlite::Result<()>,
    ) -> Result<()> {
        let (market, price, _, rules) = desk.known(&wish.symbol)?;
        let (long, network_fee) = (wish.side == Side::Long, desk.network_fee()?);
        let (payment, size) = (wish.payment, wish.payment * wish.leverage);
        desk.is_new(market, prices)?;
        let fill = desk.gmx.open(market, prices, long, size).await?;
        let held = account.position(&wish.symbol).cloned();
        let id = match &held {
            Some(held) => held.id.clone(),
            None => format!("{}-{}-{}", self.key, wish.symbol, now()),
        };
        let added = Position::open(id.clone(), &wish, price, fill, &rules, now());
        let order = Order {
            at: now(),
            symbol: wish.symbol,
            size: if long { size } else { -size },
            price: fill.price,
            fee: payment - added.collateral,
            network_fee,
        };
        let after = match held {
            Some(held) => held.with(added.clone()),
            None => added.clone(),
        };
        anyhow::ensure!(
            !after.must_close(price, &rules),
            "GMX would close the position at once"
        );
        info!("the crypto strategy {} traded {}", self.key, order.symbol);
        account.book_order(&id, Some(after), None, -payment, order, |file| {
            more(file, &added)
        })
    }

    /// Closes a part of a position. 1 is all of it.
    pub(super) async fn sell(
        &self,
        desk: &Desk,
        account: &mut Account,
        prices: &Prices,
        symbol: &str,
        part: f64,
        done: Option<(Until, &Target)>,
    ) -> Result<()> {
        let held = account.position(symbol).context("nothing to sell")?.clone();
        let (market, price, _, rules) = desk.known(symbol)?;
        let network_fee = desk.network_fee()?;
        desk.is_new(market, prices)?;
        let closed = Position {
            // A position can be closed in several parts, and each is a trade of its own.
            id: format!("{}-{}", held.id, now()),
            ..held.part(part)
        };
        let (long, size) = (held.long(), closed.size);
        let fill = desk
            .gmx
            .close(market, prices, long, held.held(), size)
            .await?;
        let (trade, payout) = closed.close(price, fill, &rules, false, now());
        let order = Order {
            at: now(),
            symbol: symbol.into(),
            size: if long { -size } else { size },
            price: fill.price,
            fee: trade.fees - (closed.payment - closed.collateral),
            network_fee,
        };
        info!("the crypto strategy {} traded {symbol}", self.key);
        let after = (part < 1.0).then(|| held.part(1.0 - part));
        account.book_order(&held.id, after, Some(&trade), payout, order, |file| {
            done.map_or(Ok(()), |(until, target)| write_target(file, until, target))
        })
    }

    pub(super) async fn sell_everything(
        &self,
        desk: &Desk,
        account: &mut Account,
        prices: &Prices,
    ) -> Result<()> {
        for position in account.book.positions.clone() {
            self.sell(desk, account, prices, &position.symbol, 1.0, None)
                .await?;
        }
        Ok(())
    }

    pub(super) async fn past(&self) -> Result<Past> {
        let account = self.account.lock().await;
        let (book, saved) = (&account.book, account.saved);
        Past::read(&book.file, book.start, book.cash + saved, true)
    }

    pub(super) fn show(&self, desk: &Desk, account: &Account) -> Result<()> {
        let stops = match self.asks() {
            true => moments::stops(account)?,
            false => HashMap::new(),
        };
        let (positions, works) = desk.valued_with(&account.book, |id| stops.get(id).copied())?;
        let (book, value) = (&account.book, works + account.saved);
        let (orders, targets) = (account.orders()?, account.targets()?);
        let moments = match self.asks() {
            true => Some(moments::view(desk, account, works)?),
            false => None,
        };
        let shown = desk.account_view(book, &positions, value);
        self.change_view(|view| {
            view.account = Some(shown);
            view.saved = account.saved;
            view.network_fees = account.network_fees;
            view.positions = positions;
            view.orders = orders;
            view.targets = targets;
            view.decided = account.decided;
            view.stopped = account.stopped;
            view.moments = moments;
        });
        Ok(())
    }

    /// Stops the strategy and sells what it has. If GMX does not answer, it is stopped all the same
    /// and sells as soon as GMX does.
    async fn stop(&self, desk: &Desk, prices: &Result<Prices, ApiError>) -> Result<(), ApiError> {
        let mut account = self.account.lock().await;
        account.stop(StopReason::Person)?;
        let sold = match prices {
            Ok(prices) => self.sell_everything(desk, &mut account, prices).await,
            Err(_) => Err(anyhow::anyhow!("GMX does not answer")),
        };
        if self.asks() {
            moments::tidy(&account, |_| None)?;
        }
        let shown = self.show(desk, &account);
        sold.and(shown).map_err(|error| {
            warn!("could not sell everything: {error:#}");
            ApiError::Unavailable(format!(
                "{} is stopped, but GMX does not answer. It sells everything as soon as GMX does.",
                self.name
            ))
        })
    }

    async fn resume(&self, desk: &Desk) -> Result<(), ApiError> {
        let mut account = self.account.lock().await;
        if account.stopped.is_none() {
            return Ok(());
        }
        if !account.book.positions.is_empty() {
            let reason = "It still sells what it has. Try again in a moment";
            return Err(refused(reason));
        }
        account.resume()?;
        self.show(desk, &account)?;
        Ok(())
    }
}

/// Dollars that a position moves with the price. Negative for a bet on a falling price.
fn worth(position: &Position, price: f64) -> f64 {
    let worth = position.tokens * price;
    if position.long() {
        worth
    } else {
        -worth
    }
}

/// Fails when Coinbase should have told about later hours.
pub(super) fn hours_are_new(end: i64) -> Result<()> {
    anyhow::ensure!(
        now() - end < OLDEST_HOUR,
        "Coinbase has sent no new hourly prices"
    );
    Ok(())
}

fn today() -> NaiveDate {
    DateTime::from_timestamp_millis(now()).map_or(NaiveDate::MIN, |time| time.date_naive())
}

// ── What a person can do ──────────────────────────────────────────────────────

impl Desk {
    fn runner(&self, key: &str) -> Result<&Runner, ApiError> {
        (self.runners.iter())
            .find(|runner| runner.key == key)
            .ok_or_else(|| ApiError::NotFound("There is no such strategy".into()))
    }

    pub async fn stop_strategy(&self, key: &str) -> Result<CryptoView, ApiError> {
        let runner = self.runner(key)?;
        let prices = self.new_prices().await.map_err(silent);
        runner.stop(self, &prices).await?;
        Ok(self.view())
    }

    pub async fn resume_strategy(&self, key: &str) -> Result<CryptoView, ApiError> {
        self.runner(key)?.resume(self).await?;
        Ok(self.view())
    }

    /// Stops every strategy, and turns all positions of all paper accounts into cash.
    pub async fn everything_to_cash(&self) -> Result<CryptoView, ApiError> {
        let prices = self.new_prices().await.map_err(silent);
        let mut trouble = None;
        for runner in &self.runners {
            if let Err(error) = runner.stop(self, &prices).await {
                trouble = Some(error);
            }
        }
        let own: Vec<String> = {
            let book = self.book.lock().await;
            (book.positions.iter()).map(|p| p.id.clone()).collect()
        };
        for id in own {
            if let Err(error) = self.close(&id).await {
                trouble = Some(error);
            }
        }
        match trouble {
            Some(error) => Err(error),
            None => Ok(self.view()),
        }
    }

    pub(super) fn network_fee(&self) -> Result<f64> {
        self.read_feed(|feed| feed.network_fee)
            .context("the network fee is not known yet")
    }

    pub(super) fn is_new(&self, market: &Market, prices: &Prices) -> Result<()> {
        let age = now() - prices.time(market)? * 1000;
        anyhow::ensure!(age <= OLDEST_PRICE, "GMX's price is too old to trade at");
        Ok(())
    }

    pub(super) fn hours(&self) -> Option<Arc<Hours>> {
        self.read_feed(|feed| feed.hours.clone())
    }

    /// The closes of all finished days, once the earlier ones are here.
    fn closes(&self) -> Result<Option<coins::Closes>> {
        self.read_feed(|feed| {
            let earlier = feed.earlier.as_ref();
            earlier
                .map(|earlier| history::closes(earlier, &feed.days))
                .transpose()
        })
    }
}

// ── What the strategies would have done before ────────────────────────────────

/// The last answer, and the last day that it was made from.
pub(super) type Remembered = Mutex<Option<(NaiveDate, Bytes)>>;

#[derive(Serialize)]
struct Results {
    start: NaiveDate,
    as_of: NaiveDate,
    /// Of each trade, as a fraction of its value.
    cost: f64,
    /// Of a position on a rising price in a year, as a fraction of its value.
    long_cost: f64,
    /// The part of new gains that is saved.
    saved: f64,
    days: Vec<NaiveDate>,
    /// The first one is what the others are compared with.
    strategies: Vec<Entry>,
}

#[derive(Serialize)]
struct Entry {
    key: &'static str,
    name: &'static str,
    since: NaiveDate,
    book: CoinBook,
}

impl Desk {
    /// Answer of `/api/v1/crypto/strategies/results`.
    pub async fn results(&self) -> Result<Bytes, ApiError> {
        let waiting = || ApiError::Unavailable("The price history is not here yet".into());
        let closes = self.closes()?.ok_or_else(waiting)?;
        let last = *closes.days.last().ok_or_else(waiting)?;
        // Whoever comes while they are calculated waits for the same results.
        let mut remembered = self.results.lock().await;
        if let Some((day, answer)) = &*remembered {
            if *day == last {
                return Ok(answer.clone());
            }
        }
        let wallet = self.trader.is_some();
        let answer = tokio::task::spawn_blocking(move || calculate(&closes, wallet)).await??;
        Ok(remembered.insert((last, answer.into())).1.clone())
    }
}

fn calculate(closes: &coins::Closes, wallet: bool) -> Result<String> {
    let rules = coin_rules();
    let since = rules.first().context("there are no rules")?.since;
    let mut strategies = vec![Entry {
        key: "hold",
        name: "Holding both coins",
        since,
        book: hold_coins(since, closes)?,
    }];
    for rule in rules {
        strategies.push(Entry {
            key: rule.key,
            name: rule.name,
            since: rule.since,
            book: replay_coins(&rule, closes)?,
        });
    }
    if wallet {
        strategies.push(Entry {
            key: "wallet",
            name: "Your wallet",
            since,
            book: replay_wallet(closes)?,
        });
    }
    for entry in &mut strategies {
        for value in &mut entry.book.values {
            *value = (*value * 1e4).round() / 1e4;
        }
    }
    let days = closes.replayed().to_vec();
    Ok(serde_json::to_string(&Results {
        start: days[0],
        as_of: days[days.len() - 1],
        cost: COIN_COST,
        long_cost: LONG_COST,
        saved: SAVED,
        days,
        strategies,
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(text: &str) -> NaiveDate {
        text.parse().unwrap()
    }

    fn account(folder: &tempfile::TempDir) -> Account {
        Account::open(&folder.path().join("strategy-test.db"), 5_000.0).unwrap()
    }

    #[test]
    fn a_quarter_of_new_gains_is_saved_once_a_month() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = account(&folder);
        // It starts in the middle of a month, with nothing to save.
        book.save_gains(day("2026-12-27"), 5_000.0).unwrap();
        book.save_gains(day("2026-12-28"), 6_000.0).unwrap();
        assert_eq!((book.saved, book.book.cash), (0.0, 5_000.0));
        // The last day of the month is over: this is the first of the next one.
        for _ in 0..2 {
            book.save_gains(day("2026-12-31"), 6_000.0).unwrap();
            assert_eq!((book.saved, book.book.cash), (250.0, 4_750.0));
            book = account(&folder);
        }
        // Below the last mark of 5,750 there is nothing new to save.
        book.save_gains(day("2027-01-31"), 5_700.0).unwrap();
        assert_eq!(book.saved, 250.0);
        book.save_gains(day("2027-02-28"), 5_950.0).unwrap();
        assert_eq!(book.saved, 300.0);
        // Only cash can be moved.
        book.book.cash = 10.0;
        book.save_gains(day("2027-03-31"), 9_000.0).unwrap();
        assert_eq!((book.saved, book.book.cash), (310.0, 0.0));
    }

    #[test]
    fn a_stop_survives_a_restart_and_keeps_its_first_reason() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = account(&folder);
        book.book.highest = 9_000.0;
        book.note_decided(Until::Day(day("2026-12-27"))).unwrap();
        book.stop(StopReason::Loss).unwrap();
        book.stop(StopReason::Person).unwrap();
        let mut book = account(&folder);
        assert_eq!(book.stopped.unwrap().by, StopReason::Loss);
        assert_eq!(book.decided, Some(Until::Day(day("2026-12-27"))));

        book.resume().unwrap();
        for book in [&book, &account(&folder)] {
            assert!(book.stopped.is_none() && book.decided.is_none());
            // Otherwise the old loss would stop it again at once.
            assert_eq!(book.book.highest, 5_000.0);
        }
    }

    #[test]
    fn a_decision_is_done_once() {
        let folder = tempfile::TempDir::new().unwrap();
        let book = account(&folder);
        let (today, target) = (
            Until::Day(day("2026-12-27")),
            Target {
                symbol: "BTC".into(),
                share: 0.3,
            },
        );
        assert!(!book.is_done(today, "BTC").unwrap());
        book.note_target(today, &target).unwrap();
        assert!(book.is_done(today, "BTC").unwrap());
        assert!(!book.is_done(today, "ETH").unwrap());
        assert!(!(book.is_done(Until::Day(day("2026-12-28")), "BTC")).unwrap());
        assert!(book.note_target(today, &target).is_err());
        assert_eq!(book.targets().unwrap(), [target]);
    }

    #[test]
    fn days_and_hours_are_kept_as_texts_in_the_order_of_time() {
        let ends = [
            Until::Day(day("2026-12-26")),
            Until::Day(day("2027-01-02")),
            Until::Hour(1_798_416_000_000),
            Until::Hour(1_798_452_000_000),
        ];
        let texts = ends.map(|until| until.to_string());
        assert_eq!(texts[2], "2026-12-28T00:00:00Z");
        assert!(texts[..2].is_sorted() && texts[2..].is_sorted());
        for (until, text) in ends.iter().zip(&texts) {
            assert_eq!(text.parse::<Until>().unwrap(), *until);
        }
        assert_eq!(Until::Day(day("2026-12-27")).end(), 1_798_416_000_000);
    }
}
