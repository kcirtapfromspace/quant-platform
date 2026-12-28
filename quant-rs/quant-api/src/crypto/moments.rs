//! The strategy that asks a person: a price breaks out of its range, and somebody takes the moment
//! or skips it.
//!
//! Taking it opens one position together with its stop, in one step. The stop follows the price and
//! is looked at with every new price of GMX. A moment that nobody answers in time is missed.
//!
//! Every moment also gets a [`Shadow`]: the trade that the rule itself would have made, whatever
//! the answer was. So the moments that a person took can be compared with the others.

use quant_strategy::hourly::{self, breakouts, Breakout, Shadow, HOURLY_COINS};
use rusqlite::{OptionalExtension, Row};

use super::{
    hours::HOUR,
    strategies::{hours_are_new, Account, SMALLEST_ORDER},
    *,
};

/// The part of the account that a position loses at its first stop.
const RISK: f64 = 0.01;
/// How many times the account a position can be. Only a very calm coin gets near it.
const MOST_LEVERAGE: f64 = 10.0;
/// A position is this many times what is put in, so there is room for all three coins.
const LEVERAGE: f64 = 3.0;
/// What is put in has to last for this many normal days against the position: GMX must never close
/// it before its stop does.
const DAYS_OF_ROOM: f64 = 2.0;
/// How long a moment waits for an answer.
const WAITS: i64 = 2 * HOUR;
const SHOWN: usize = 50;

const TABLE: &str = "
CREATE TABLE IF NOT EXISTS moments (
    id TEXT PRIMARY KEY, symbol TEXT NOT NULL, long INTEGER NOT NULL, day REAL NOT NULL,
    hour INTEGER NOT NULL, price REAL NOT NULL, ends_at INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('waiting', 'taken', 'skipped', 'missed')),
    position TEXT, entry REAL, stop REAL, best REAL, risk REAL, opened_at INTEGER,
    result REAL, closed_at INTEGER,
    shadow_hour INTEGER NOT NULL, shadow_entry REAL, shadow_stop REAL, shadow_best REAL,
    shadow_last REAL, shadow_costs REAL, shadow_result REAL
);";

// ── What the dashboard gets ───────────────────────────────────────────────────

/// Results are multiples of what was at risk: at −1 a trade lost that, at 3 it gained it three times.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MomentsView {
    /// Those that wait for an answer.
    pub waiting: Vec<MomentView>,
    /// The others, newest first.
    pub past: Vec<MomentView>,
    pub taken: Group,
    pub skipped: Group,
    pub missed: Group,
    /// What the positions really brought, on average.
    pub result: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MomentView {
    pub id: String,
    pub symbol: String,
    pub side: Side,
    /// The end of the hour in which the price broke out.
    pub at: i64,
    /// The price at that time.
    pub price: f64,
    /// How far the price goes on a normal day, as a fraction.
    pub day: f64,
    pub ends_at: i64,
    pub state: State,
    /// What taking it would do now.
    pub offer: Option<Offer>,
    pub taken: Option<Taken>,
    /// The result of the rule's own trade, once it is over.
    pub shadow: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Waiting,
    Taken,
    Skipped,
    Missed,
}

/// All in dollars.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Offer {
    pub price: f64,
    pub stop: f64,
    pub size: f64,
    pub payment: f64,
    /// What is lost at the stop, without fees.
    pub risk: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Taken {
    pub entry: f64,
    pub stop: f64,
    pub risk: f64,
    pub result: Option<f64>,
    pub closed_at: Option<i64>,
}

/// Moments with the same answer, by what the rule's own trades did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Group {
    pub count: usize,
    pub finished: usize,
    pub won: usize,
    pub mean: Option<f64>,
}

// ── The file ──────────────────────────────────────────────────────────────────

struct Moment {
    id: String,
    symbol: String,
    breakout: Breakout,
    hour: i64,
    price: f64,
    ends_at: i64,
    state: State,
    position: Option<OwnTrade>,
    /// The last hour that the shadow has seen.
    shadow_hour: i64,
    shadow: Option<Shadow>,
    shadow_result: Option<f64>,
}

/// The position of a moment that was taken.
struct OwnTrade {
    id: String,
    stop: hourly::Stop,
    risk: f64,
    result: Option<f64>,
    closed_at: Option<i64>,
}

pub(super) fn prepare(account: &Account) -> Result<()> {
    Ok(account.book.file.execute_batch(TABLE)?)
}

fn read(row: &Row) -> rusqlite::Result<Moment> {
    let breakout = Breakout {
        long: row.get("long")?,
        day: row.get("day")?,
    };
    let stop = |entry: f64, price: f64, best: f64| hourly::Stop {
        breakout,
        entry,
        price,
        best,
    };
    let position = match row.get::<_, Option<String>>("position")? {
        Some(id) => Some(OwnTrade {
            id,
            stop: stop(row.get("entry")?, row.get("stop")?, row.get("best")?),
            risk: row.get("risk")?,
            result: row.get("result")?,
            closed_at: row.get("closed_at")?,
        }),
        None => None,
    };
    let shadow = match row.get::<_, Option<f64>>("shadow_entry")? {
        Some(entry) => Some(Shadow {
            stop: stop(entry, row.get("shadow_stop")?, row.get("shadow_best")?),
            last: row.get("shadow_last")?,
            costs: row.get("shadow_costs")?,
        }),
        None => None,
    };
    let state = match row.get::<_, String>("state")?.as_str() {
        "waiting" => State::Waiting,
        "taken" => State::Taken,
        "skipped" => State::Skipped,
        _ => State::Missed,
    };
    Ok(Moment {
        id: row.get("id")?,
        symbol: row.get("symbol")?,
        breakout,
        hour: row.get("hour")?,
        price: row.get("price")?,
        ends_at: row.get("ends_at")?,
        state,
        position,
        shadow_hour: row.get("shadow_hour")?,
        shadow,
        shadow_result: row.get("shadow_result")?,
    })
}

/// `which` is a part of a query and never comes from a person.
fn some(file: &Connection, which: &str) -> Result<Vec<Moment>> {
    let mut query = file.prepare(&format!("SELECT * FROM moments {which}"))?;
    let moments = query.query_map([], read)?;
    Ok(moments.collect::<Result<_, _>>()?)
}

fn one(file: &Connection, id: &str) -> Result<Option<Moment>> {
    let found = file.query_row("SELECT * FROM moments WHERE id = ?1", [id], read);
    Ok(found.optional()?)
}

impl Moment {
    fn side(&self) -> Side {
        side(self.breakout.long)
    }

    /// The price went back so far that the breakout is over.
    fn is_over(&self, price: f64) -> bool {
        hourly::Stop::new(self.breakout, self.price).is_hit(price)
    }

    fn write(&self, file: &Connection) -> rusqlite::Result<()> {
        let state = if self.state == State::Waiting {
            "waiting"
        } else {
            "missed"
        };
        file.execute(
            "INSERT INTO moments (id, symbol, long, day, hour, price, ends_at, state, shadow_hour)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?5)",
            params![
                self.id,
                self.symbol,
                self.breakout.long,
                self.breakout.day,
                self.hour,
                self.price,
                self.ends_at,
                state
            ],
        )?;
        Ok(())
    }

    fn write_shadow(&self, file: &Connection) -> rusqlite::Result<()> {
        let shadow = self.shadow.as_ref();
        file.execute(
            "UPDATE moments SET shadow_hour = ?2, shadow_entry = ?3, shadow_stop = ?4,
                 shadow_best = ?5, shadow_last = ?6, shadow_costs = ?7, shadow_result = ?8
             WHERE id = ?1",
            params![
                self.id,
                self.shadow_hour,
                shadow.map(|s| s.stop.entry),
                shadow.map(|s| s.stop.price),
                shadow.map(|s| s.stop.best),
                shadow.map(|s| s.last),
                shadow.map(|s| s.costs),
                self.shadow_result
            ],
        )?;
        Ok(())
    }

    fn view(&self, offer: Option<Offer>) -> MomentView {
        MomentView {
            id: self.id.clone(),
            symbol: self.symbol.clone(),
            side: self.side(),
            at: self.hour,
            price: self.price,
            day: self.breakout.day,
            ends_at: self.ends_at,
            state: self.state,
            offer,
            taken: self.position.as_ref().map(|trade| Taken {
                entry: trade.stop.entry,
                stop: trade.stop.price,
                risk: trade.risk,
                result: trade.result,
                closed_at: trade.closed_at,
            }),
            shadow: self.shadow_result,
        }
    }
}

/// Ends what is over: moments that nobody answered, and positions that are closed. `price` is what
/// a coin costs now, if that is known.
pub(super) fn tidy(account: &Account, price: impl Fn(&str) -> Option<f64>) -> Result<()> {
    let file = &account.book.file;
    for moment in some(file, "WHERE state = 'waiting'")? {
        let over = price(&moment.symbol).is_some_and(|price| moment.is_over(price));
        if over || moment.ends_at <= now() || account.stopped.is_some() {
            let missed = "UPDATE moments SET state = 'missed' WHERE id = ?1";
            file.execute(missed, [&moment.id])?;
        }
    }
    for moment in some(file, "WHERE state = 'taken' AND result IS NULL")? {
        let Some(trade) = &moment.position else {
            continue;
        };
        if account.book.positions.iter().any(|p| p.id == trade.id) {
            continue;
        }
        // However it was closed: by its stop, by a person, or by GMX.
        file.execute(
            "UPDATE moments SET
                 result = ((SELECT total(gain) FROM trades WHERE trades.id LIKE ?2 || '%')
                     - (SELECT total(network_fee) FROM orders
                        WHERE orders.symbol = moments.symbol AND orders.at >= moments.opened_at)
                 ) / risk,
                 closed_at = (SELECT max(closed_at) FROM trades WHERE trades.id LIKE ?2 || '%')
             WHERE id = ?1",
            [&moment.id, &trade.id],
        )?;
    }
    Ok(())
}

// ── What taking a moment would do ─────────────────────────────────────────────

fn offer(desk: &Desk, account: &Account, moment: &Moment, works: f64) -> Result<Offer> {
    let (_, price, rates, _) = desk.known(&moment.symbol)?;
    let Breakout { long, day } = moment.breakout;
    let price = price.to_open(long);
    let size = (works * (RISK / day).min(MOST_LEVERAGE)).min(rates.room(long));
    let payment = (size / LEVERAGE).min(account.book.cash - desk.network_fee()?);
    let payment = payment.max(0.0);
    let size = size.min(payment * MOST_LEVERAGE);
    Ok(Offer {
        price,
        stop: hourly::Stop::new(moment.breakout, price).price,
        size,
        payment,
        risk: size * day,
    })
}

/// The price that closes each open position, by its id.
pub(super) fn stops(account: &Account) -> Result<HashMap<String, f64>> {
    let mut query = account
        .book
        .file
        .prepare("SELECT position, stop FROM moments WHERE state = 'taken' AND result IS NULL")?;
    let stops = query.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
    Ok(stops.collect::<Result<_, _>>()?)
}

pub(super) fn view(desk: &Desk, account: &Account, works: f64) -> Result<MomentsView> {
    let file = &account.book.file;
    let mut waiting = Vec::new();
    for moment in some(file, "WHERE state = 'waiting' ORDER BY hour, id")? {
        waiting.push(moment.view(Some(offer(desk, account, &moment, works)?)));
    }
    let past = some(
        file,
        &format!("WHERE state <> 'waiting' ORDER BY hour DESC, id LIMIT {SHOWN}"),
    )?;
    let group = |state: &str| -> Result<Group> {
        Ok(file.query_row(
            "SELECT count(*), count(shadow_result), total(shadow_result > 0), avg(shadow_result)
             FROM moments WHERE state = ?1",
            [state],
            |row| {
                Ok(Group {
                    count: row.get(0)?,
                    finished: row.get(1)?,
                    won: row.get::<_, f64>(2)? as usize,
                    mean: row.get(3)?,
                })
            },
        )?)
    };
    Ok(MomentsView {
        waiting,
        past: past.iter().map(|moment| moment.view(None)).collect(),
        taken: group("taken")?,
        skipped: group("skipped")?,
        missed: group("missed")?,
        result: file.query_row("SELECT avg(result) FROM moments", [], |row| row.get(0))?,
    })
}

// ── At work ───────────────────────────────────────────────────────────────────

impl Runner {
    /// Called every few seconds. The money that is out there comes first.
    pub(super) async fn mind_moments(
        &self,
        desk: &Desk,
        account: &mut Account,
        prices: &Prices,
    ) -> Result<()> {
        let sold = if account.stopped.is_some() {
            self.sell_everything(desk, account, prices).await
        } else {
            self.mind_stops(desk, account, prices).await
        };
        let heard = read_hours(desk, account);
        let price = |symbol: &str| Some(desk.known(symbol).ok()?.1.middle());
        let tidied = tidy(account, price);
        sold.and(heard).and(tidied)
    }

    async fn mind_stops(&self, desk: &Desk, account: &mut Account, prices: &Prices) -> Result<()> {
        let mut trouble = Ok(());
        let taken = some(
            &account.book.file,
            "WHERE state = 'taken' AND result IS NULL",
        )?;
        for moment in taken {
            let Some(OwnTrade { id, mut stop, .. }) = moment.position else {
                continue;
            };
            if !account.book.positions.iter().any(|p| p.id == id) {
                continue;
            }
            let price = desk.known(&moment.symbol)?.1.to_close(stop.breakout.long);
            if stop.is_hit(price) {
                // Trouble with one of them is no reason to leave the others alone.
                let (symbol, by) = (&moment.symbol, ClosedBy::Stop);
                let sale = self.sell(desk, account, prices, symbol, 1.0, by, None);
                trouble = sale.await.and(trouble);
                continue;
            }
            let before = stop;
            stop.follow(price);
            if stop != before {
                account.book.file.execute(
                    "UPDATE moments SET stop = ?2, best = ?3 WHERE id = ?1",
                    params![moment.id, stop.price, stop.best],
                )?;
            }
        }
        trouble
    }
}

/// Goes through the hours that are new: what they do to the shadows, and whether a price broke out.
fn read_hours(desk: &Desk, account: &mut Account) -> Result<()> {
    let Some(hours) = desk.hours() else {
        return Ok(());
    };
    let decided = match account.decided {
        Some(Until::Hour(end)) => Some(end),
        _ => None,
    };
    if decided == Some(hours.end) {
        return hours_are_new(hours.end);
    }
    // At first only the last hour counts. Nobody can answer for those before it.
    let decided = decided.unwrap_or(hours.end - HOUR);
    let mut shadows: [Option<Moment>; HOURLY_COINS.len()] = Default::default();
    for moment in some(&account.book.file, "WHERE shadow_result IS NULL")? {
        if let Some(coin) = HOURLY_COINS.iter().position(|c| *c == moment.symbol) {
            shadows[coin] = Some(moment);
        }
    }
    let seen = shadows.iter().flatten().map(|moment| moment.shadow_hour);
    let first = seen.fold(decided, i64::min);
    let first = first.max(hours.end - hours.len() as i64 * HOUR);
    let found: Vec<_> = hours.coins.iter().map(|hours| breakouts(hours)).collect();
    let mut yearly = [[0.0; 2]; HOURLY_COINS.len()];
    for (costs, symbol) in yearly.iter_mut().zip(HOURLY_COINS) {
        let rates = desk.known(symbol)?.2;
        *costs = [rates.cost(false), rates.cost(true)];
    }
    // One trade at a time for each coin, as in the research.
    let free = HOURLY_COINS.map(|coin| account.position(coin).is_none());
    let runs = account.stopped.is_none();
    let file = account.book.file.transaction()?;
    for end in (first + HOUR..=hours.end).step_by(HOUR as usize) {
        let i = hours.at(end).context("an hour is missing")?;
        for (coin, symbol) in HOURLY_COINS.iter().enumerate() {
            let hour = &hours.coins[coin][i];
            if let Some(moment) = &mut shadows[coin] {
                if end <= moment.shadow_hour {
                    continue;
                }
                moment.shadow_hour = end;
                let long = usize::from(moment.breakout.long);
                match &mut moment.shadow {
                    Some(shadow) => moment.shadow_result = shadow.next(hour, yearly[coin][long]),
                    None => moment.shadow = Some(Shadow::new(moment.breakout, hour.close)),
                }
                moment.write_shadow(&file)?;
                if moment.shadow_result.is_some() {
                    shadows[coin] = None;
                }
                continue;
            }
            let Some(breakout) = found[coin][i].filter(|_| end > decided && runs && free[coin])
            else {
                continue;
            };
            let ends_at = end + WAITS;
            let moment = Moment {
                id: format!("{symbol}-{}", end / 1000),
                symbol: (*symbol).into(),
                breakout,
                hour: end,
                price: hour.close,
                ends_at,
                state: if ends_at > now() {
                    State::Waiting
                } else {
                    State::Missed
                },
                position: None,
                shadow_hour: end,
                shadow: None,
                shadow_result: None,
            };
            moment.write(&file)?;
            info!("a moment for the crypto strategy that asks");
            shadows[coin] = Some(moment);
        }
    }
    let until = Until::Hour(hours.end);
    file.execute("UPDATE strategy SET decided = ?1", [until.to_string()])?;
    file.commit()?;
    account.decided = Some(until);
    Ok(())
}

// ── What a person can do ──────────────────────────────────────────────────────

impl Desk {
    fn asking(&self) -> Result<&Runner, ApiError> {
        let missing = || ApiError::NotFound("Nothing asks for an answer here".into());
        self.runners
            .iter()
            .find(|runner| runner.asks())
            .ok_or_else(missing)
    }

    pub async fn take_moment(&self, id: &str) -> Result<CryptoView, ApiError> {
        let runner = self.asking()?;
        // Whoever presses twice waits here, and finds that it is taken.
        let mut account = runner.account.lock().await;
        let moment = known(&account, id)?;
        match moment.state {
            State::Waiting => {}
            State::Taken => return Ok(self.view()),
            State::Skipped => return Err(refused("You have skipped this moment")),
            State::Missed => return Err(refused(TOO_LATE)),
        }
        let prices = self.new_prices().await.map_err(silent)?;
        let (_, price, _, rules) = self.known(&moment.symbol).map_err(silent)?;
        if moment.ends_at <= now() || moment.is_over(price.middle()) {
            tidy(&account, |symbol| Some(self.known(symbol).ok()?.1.middle()))?;
            runner.show(self, &account)?;
            return Err(refused(TOO_LATE));
        }
        if account.position(&moment.symbol).is_some() {
            return Err(refused(format!(
                "There is still a position in {} here",
                moment.symbol
            )));
        }
        let works = self.valued(&account.book).map_err(silent)?.1;
        let offer = offer(self, &account, &moment, works).map_err(silent)?;
        let day = moment.breakout.day;
        let room = offer.payment / offer.size - rules.min_collateral;
        if offer.size < SMALLEST_ORDER || room < DAYS_OF_ROOM * day {
            return Err(refused("There is too little cash left for this moment"));
        }
        let wish = Wish {
            symbol: moment.symbol.clone(),
            side: moment.side(),
            payment: offer.payment,
            leverage: offer.size / offer.payment,
        };
        let opened = runner.add(self, &mut account, &prices, wish, |file, opened| {
            let stop = hourly::Stop::new(moment.breakout, opened.entry_price);
            file.execute(
                "UPDATE moments SET state = 'taken', position = ?2, entry = ?3, stop = ?4,
                     best = ?5, risk = ?6, opened_at = ?7
                 WHERE id = ?1",
                params![
                    moment.id,
                    opened.id,
                    stop.entry,
                    stop.price,
                    stop.best,
                    opened.size * day,
                    opened.opened_at
                ],
            )?;
            Ok(())
        });
        opened.await.map_err(silent)?;
        runner.show(self, &account)?;
        Ok(self.view())
    }

    /// The coin of a moment, and the end of the hour in which its price broke out.
    pub async fn breakout(&self, id: &str) -> Result<(String, i64), ApiError> {
        let account = self.asking()?.account.lock().await;
        let moment = known(&account, id)?;
        Ok((moment.symbol, moment.hour))
    }

    pub async fn skip_moment(&self, id: &str) -> Result<CryptoView, ApiError> {
        let runner = self.asking()?;
        let account = runner.account.lock().await;
        match known(&account, id)?.state {
            State::Waiting => {
                let skipped = "UPDATE moments SET state = 'skipped' WHERE id = ?1";
                account.book.file.execute(skipped, [id])?;
                runner.show(self, &account)?;
                Ok(self.view())
            }
            State::Skipped => Ok(self.view()),
            State::Taken => Err(refused("You have taken this moment")),
            State::Missed => Err(refused(TOO_LATE)),
        }
    }
}

const TOO_LATE: &str = "It is too late for this moment";

fn known(account: &Account, id: &str) -> Result<Moment, ApiError> {
    one(&account.book.file, id)?.ok_or_else(|| ApiError::NotFound("There is no such moment".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        crypto::strategies::{self, StopReason},
        wallet::Wallets,
    };
    use quant_strategy::hourly::{Hour, HOURS_NEEDED};

    const LENGTH: usize = HOURS_NEEDED;

    /// BTC rises slowly and leaves its range at the hour `jump`. Then it goes on as `after` says,
    /// which gets how many hours that is ago.
    fn bitcoin(jump: usize, after: fn(usize) -> f64) -> Vec<Hour> {
        (0..LENGTH)
            .map(|i| {
                let swing = if i % 2 == 0 { 0.998 } else { 1.0 };
                let (close, volume) = if i < jump {
                    (49_000.0 * (1.0 - 5e-5 * (jump - i) as f64) * swing, 100.0)
                } else {
                    (after(i - jump), if i == jump { 900.0 } else { 100.0 })
                };
                Hour {
                    high: close * 1.001,
                    low: close * 0.999,
                    close,
                    volume,
                }
            })
            .collect()
    }

    fn last_hour() -> i64 {
        now() / HOUR * HOUR
    }

    /// The first `count` of the hours, as if they ended just now minus what is missing.
    fn hours(bitcoin: &[Hour], count: usize) -> Arc<Hours> {
        let still = Hour {
            high: 100.0,
            low: 100.0,
            close: 100.0,
            volume: 1.0,
        };
        Arc::new(Hours {
            end: last_hour() - (bitcoin.len() - count) as i64 * HOUR,
            coins: [
                bitcoin[..count].to_vec(),
                vec![still; count],
                vec![still; count],
            ],
        })
    }

    struct Fixture {
        desk: Desk,
        _folder: tempfile::TempDir,
    }

    fn fixture() -> Fixture {
        let folder = tempfile::TempDir::new().unwrap();
        let path = folder.path().join("crypto.db");
        let strategies = StrategySettings {
            start: 5_000.0,
            loss_limit: 0.25,
            history: None,
        };
        let desk = Desk {
            gmx: Gmx::new(None, None).unwrap(),
            runners: strategies::open(&path, &strategies, 3.0).unwrap(),
            settings: Settings {
                start: 1_000.0,
                max_leverage: 3.0,
                wallet: None,
                networks: Vec::new(),
                strategies: Some(strategies),
            },
            wallets: Wallets::open(&path.with_file_name("wallets.db"), None, &[]).unwrap(),
            trader: None,
            results: Default::default(),
            feed: RwLock::default(),
            book: Mutex::new(Book::open(&path, 1_000.0).unwrap()),
            view: RwLock::default(),
        };
        desk.change_feed(|feed| {
            for symbol in HOURLY_COINS {
                let rates = Rates {
                    long: 0.0,
                    short: 0.0,
                    room_long: 1e6,
                    room_short: 1e6,
                };
                feed.rates.insert(symbol, rates);
                feed.prices.insert(
                    symbol,
                    Price {
                        min: 50_000.0,
                        max: 50_000.0,
                    },
                );
                let rules = Rules {
                    fee_balancing: 0.0004,
                    fee: 0.0006,
                    min_collateral: 0.005,
                    min_collateral_usd: 1.0,
                    liquidation_fee: 0.002,
                    max_liquidation_impact: 0.0,
                };
                feed.rules.insert(symbol, rules);
            }
        });
        Fixture {
            desk,
            _folder: folder,
        }
    }

    impl Fixture {
        fn account(&self) -> tokio::sync::MutexGuard<'_, Account> {
            self.desk.asking().unwrap().account.try_lock().unwrap()
        }

        /// Hears these hours, and tells all moments that there are then.
        fn hear(&self, hours: Arc<Hours>) -> Vec<Moment> {
            self.desk.change_feed(|feed| feed.hours = Some(hours));
            let mut account = self.account();
            read_hours(&self.desk, &mut account).unwrap();
            some(&account.book.file, "ORDER BY hour").unwrap()
        }
    }

    /// What the rule's own trade has at the end of these hours.
    fn alone(bitcoin: &[Hour], jump: usize) -> (Option<Shadow>, Option<f64>) {
        let breakout = breakouts(bitcoin)[jump].unwrap();
        let mut shadow = Shadow::new(breakout, bitcoin[jump + 1].close);
        let result = bitcoin[jump + 2..].iter().find_map(|h| shadow.next(h, 0.0));
        (Some(shadow), result)
    }

    #[test]
    fn hour_by_hour_or_all_at_once_the_shadow_is_the_same() {
        let rises = |ago: usize| 50_000.0 + 100.0 * ago as f64;
        let falls = |ago: usize| 50_000.0 - 150.0 * ago as f64;
        for (after, ends) in [(rises as fn(usize) -> f64, false), (falls, true)] {
            let jump = LENGTH - 9;
            let bitcoin = bitcoin(jump, after);
            let (shadow, result) = alone(&bitcoin, jump);
            assert_eq!(result.is_some(), ends);

            let slow = fixture();
            for count in jump..=LENGTH {
                slow.hear(hours(&bitcoin, count));
            }
            // This server was off for the last hours, and hears of them together.
            let quick = fixture();
            assert!(quick.hear(hours(&bitcoin, jump)).is_empty());
            quick.hear(hours(&bitcoin, LENGTH));
            for fixture in [slow, quick] {
                let moments = fixture.hear(hours(&bitcoin, LENGTH));
                assert_eq!(moments.len(), 1);
                assert_eq!(moments[0].hour, last_hour() - 8 * HOUR);
                assert_eq!(moments[0].shadow_result, result);
                if !ends {
                    assert_eq!(moments[0].shadow, shadow);
                }
                // Nobody could answer in time.
                assert_eq!(moments[0].state, State::Missed);
            }
        }
    }

    #[test]
    fn a_new_server_starts_with_the_last_hour() {
        let bitcoin = bitcoin(LENGTH - 2, |_| 50_000.0);
        assert!(fixture().hear(hours(&bitcoin, LENGTH)).is_empty());
        let one = fixture();
        let moments = one.hear(hours(&bitcoin, LENGTH - 1));
        assert_eq!((moments.len(), moments[0].state), (1, State::Waiting));
        assert_eq!(moments[0].ends_at, last_hour() + HOUR);
        // The next hour is the entry of the shadow. An answer changes nothing about it.
        let skipped = "UPDATE moments SET state = 'skipped'";
        one.account().book.file.execute(skipped, []).unwrap();
        let moments = one.hear(hours(&bitcoin, LENGTH));
        assert_eq!(moments[0].shadow.unwrap().stop.entry, 50_000.0);
        assert_eq!(moments[0].state, State::Skipped);
    }

    #[test]
    fn a_stopped_strategy_makes_no_moments_but_follows_those_that_it_had() {
        let bitcoin = bitcoin(LENGTH - 5, |ago| 50_000.0 - 400.0 * ago as f64);
        let stopped = fixture();
        assert!(stopped.hear(hours(&bitcoin, LENGTH - 5)).is_empty());
        let stop = Some(strategies::Stop {
            at: 0,
            by: StopReason::Person,
        });
        stopped.account().stopped = stop;
        assert!(stopped.hear(hours(&bitcoin, LENGTH)).is_empty());

        let later = fixture();
        assert_eq!(later.hear(hours(&bitcoin, LENGTH - 4)).len(), 1);
        later.account().stopped = stop;
        let moments = later.hear(hours(&bitcoin, LENGTH));
        assert!(moments[0].shadow_result.unwrap() < -1.0);
    }

    #[test]
    fn a_coin_with_a_position_makes_no_moment() {
        let bitcoin = bitcoin(LENGTH - 1, |_| 50_000.0);
        let one = fixture();
        let wish = Wish {
            symbol: "BTC".into(),
            side: Side::Short,
            payment: 100.0,
            leverage: 1.0,
        };
        let (_, price, _, rules) = one.desk.known("BTC").unwrap();
        let fill = Fill {
            price: 50_000.0,
            impact: 0.0,
            balancing: false,
        };
        let position = Position::open("one".into(), &wish, price, fill, &rules, now());
        one.account().book.add(position, None, None).unwrap();
        assert!(one.hear(hours(&bitcoin, LENGTH)).is_empty());
    }

    #[test]
    fn says_when_coinbase_is_silent() {
        let bitcoin = bitcoin(LENGTH - 1, |_| 50_000.0);
        let one = fixture();
        one.hear(hours(&bitcoin, LENGTH - 3));
        let error = read_hours(&one.desk, &mut one.account()).unwrap_err();
        assert!(error.to_string().contains("no new hourly prices"));
        one.hear(hours(&bitcoin, LENGTH));
        read_hours(&one.desk, &mut one.account()).unwrap();
    }

    #[test]
    fn a_position_that_gmx_closed_has_a_result_too() {
        let bitcoin = bitcoin(LENGTH - 1, |_| 50_000.0);
        let one = fixture();
        one.hear(hours(&bitcoin, LENGTH));
        let account = one.account();
        let file = &account.book.file;
        let taken = "UPDATE moments SET state = 'taken', position = 'gone', entry = 50000,
                         stop = 49000, best = 50000, risk = 50, opened_at = 5";
        assert_eq!(file.execute(taken, []).unwrap(), 1);
        file.execute(
            "INSERT INTO trades VALUES ('gone', 'BTC', 1, 900, 300, 50000, 33000, -300, 1, 0, 1, 5, 7)",
            [],
        )
        .unwrap();
        for (at, fee) in [(4, 9.0), (5, 0.5)] {
            let order = "INSERT INTO orders VALUES (?1, 'BTC', 900, 50000, 1, ?2)";
            file.execute(order, params![at, fee]).unwrap();
        }
        tidy(&account, |_| None).unwrap();
        let moment = &some(file, "").unwrap()[0];
        let trade = moment.position.as_ref().unwrap();
        // Only the network fee since it was opened is a part of it.
        assert_eq!(
            (trade.result, trade.closed_at),
            (Some(-300.5 / 50.0), Some(7))
        );
    }

    #[test]
    fn an_offer_risks_one_percent_and_never_more_than_the_cash_can_carry() {
        let bitcoin = bitcoin(LENGTH - 1, |_| 50_000.0);
        let one = fixture();
        one.desk.change_feed(|feed| feed.network_fee = Some(0.5));
        let mut moment = one.hear(hours(&bitcoin, LENGTH)).remove(0);
        let mut account = one.account();
        for (day, cash, size, payment) in [
            (0.02, 5_000.0, 2_500.0, 2_500.0 / 3.0),
            // A very calm coin: ten times the account, and all of the cash behind it.
            (0.0005, 5_000.0, 49_995.0, 4_999.5),
            (0.02, 200.5, 2_000.0, 200.0),
            (0.02, 0.0, 0.0, 0.0),
        ] {
            moment.breakout.day = day;
            account.book.cash = cash;
            let offer = offer(&one.desk, &account, &moment, 5_000.0).unwrap();
            assert!((offer.size - size).abs() < 1e-6, "{offer:?}");
            assert!((offer.payment - payment).abs() < 1e-6, "{offer:?}");
            assert!((offer.risk - size * day).abs() < 1e-6, "{offer:?}");
        }
    }
}
