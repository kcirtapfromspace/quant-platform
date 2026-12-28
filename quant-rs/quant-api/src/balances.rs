//! Writes down what every crypto account was worth and what was at risk, about every five minutes.
//!
//! What nobody wrote down is lost, so this only depends on what the dashboard shows anyway. A line
//! is left out when the prices are old: a gap is honest, and a guess is not. Money that the owner
//! moves into a wallet or out of it is written down too, because it is no gain and no loss.
//!
//! For the time before the first line, an account's own books say what it was worth while it had no
//! positions. Such lines are marked as worked out. All other times would need prices and costs that
//! nobody kept.

mod file;
mod moved;

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError},
    time::Duration,
};

use anyhow::{ensure, Result};
use chrono::Utc;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use tokio::time::sleep;
use tracing::{info, warn};

use crate::{
    crypto::{CryptoAccount, Side},
    wallet::PROGRAMS,
    AppState,
};
use file::{File, Known, Steps};
pub use moved::{Position as SeenPosition, Seen, Token as SeenToken};

const PAUSE: Duration = Duration::from_secs(5);
// In milliseconds, like all times here.
const FIVE_MINUTES: i64 = 300_000;
const HOUR: i64 = 3_600_000;
const DAY: i64 = 24 * HOUR;
/// How long there is a line for every five minutes. Afterwards there is one for every hour.
const KEPT: i64 = 60 * DAY;
/// Nothing is written down with prices that are older than this.
const OLDEST: i64 = 60_000;
/// More points than this do not fit on a screen.
const SHOWN: i64 = 400;

/// All wallets with real money together, and all accounts with play money together.
const REAL: &str = "real";
const PLAY: &str = "play";
pub const GMX: &str = "gmx";
pub const DYDX: &str = "dydx";

/// What an account has in the market, and what of it can be lost. All in dollars.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Exposure {
    pub long: f64,
    pub short: f64,
    /// How much less it is worth if the price goes to every stop.
    pub at_stops: f64,
    /// In positions without a stop. Nothing says how much of it can be lost.
    pub without_stop: f64,
}

impl Exposure {
    /// `lost` is what the position is worth less at its stop. None without a stop.
    pub fn add(&mut self, side: Side, dollars: f64, lost: Option<f64>) {
        match side {
            Side::Long => self.long += dollars,
            Side::Short => self.short += dollars,
        }
        match lost {
            Some(lost) => self.at_stops += lost.max(0.0),
            None => self.without_stop += dollars,
        }
    }

    fn read([long, short, at_stops, without_stop]: [Option<f64>; 4]) -> Option<Self> {
        Some(Self {
            long: long?,
            short: short?,
            at_stops: at_stops?,
            without_stop: without_stop?,
        })
    }

    fn and(self, other: Self) -> Self {
        Self {
            long: self.long + other.long,
            short: self.short + other.short,
            at_stops: self.at_stops + other.at_stops,
            without_stop: self.without_stop + other.without_stop,
        }
    }
}

/// What an account was worth at one time.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Line {
    at: i64,
    value: f64,
    /// Missing when nobody knew it.
    exposure: Option<Exposure>,
    /// From the account's books, and not written down at the time.
    worked_out: bool,
}

/// Money that the owner put in. Negative: took out.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Move {
    pub at: i64,
    pub amount: f64,
}

// ── What an account's books say about the past ────────────────────────────────

/// Everything that changed the value of an account of play money for good.
pub struct Past {
    start: f64,
    /// Cash, and what was put into the positions that are open.
    owns: f64,
    /// From when to when there was a position.
    busy: Vec<(i64, i64)>,
    results: Vec<(i64, f64)>,
}

impl Past {
    /// Reads the tables that all accounts of play money have. `orders` is for those that also pay
    /// the network for every order.
    pub fn read(file: &Connection, start: f64, cash: f64, orders: bool) -> Result<Self> {
        let mut past = Self {
            start,
            owns: cash,
            busy: Vec::new(),
            results: Vec::new(),
        };
        let mut trades = file.prepare("SELECT opened_at, closed_at, gain FROM trades")?;
        let mut rows = trades.query([])?;
        while let Some(row) = rows.next()? {
            let closed_at = row.get(1)?;
            past.busy.push((row.get(0)?, closed_at));
            past.results.push((closed_at, row.get(2)?));
        }
        let mut open = file.prepare("SELECT opened_at, payment FROM positions")?;
        let mut rows = open.query([])?;
        while let Some(row) = rows.next()? {
            past.busy.push((row.get(0)?, i64::MAX));
            past.owns += row.get::<_, f64>(1)?;
        }
        if orders {
            let mut fees = file.prepare("SELECT at, -network_fee FROM orders")?;
            let mut rows = fees.query([])?;
            while let Some(row) = rows.next()? {
                past.results.push((row.get(0)?, row.get(1)?));
            }
        }
        past.busy.sort_unstable();
        Ok(past)
    }

    /// A line every five minutes for the times without a position. Before the first position there
    /// is only one, because nobody wrote down when the account began.
    fn lines(&self, until: i64) -> Vec<Line> {
        let Some((first, mut end)) = self.busy.first().copied() else {
            return Vec::new();
        };
        let adds_up = self.start + self.results.iter().map(|(_, gain)| gain).sum::<f64>();
        if (adds_up - self.owns).abs() > 0.01 {
            warn!("the books of an account do not add up, so its past stays empty");
            return Vec::new();
        }
        let line = |at, value| Line {
            at,
            value,
            exposure: Some(Exposure::default()),
            worked_out: true,
        };
        let mut lines = vec![line(first, self.start)];
        let next = self.busy[1..].iter().copied();
        for (from, to) in next.chain([(until, until)]) {
            if from > end && from - end >= FIVE_MINUTES {
                let results = self.results.iter().filter(|(at, _)| *at < from);
                let value = self.start + results.map(|(_, gain)| gain).sum::<f64>();
                let whole = (end / FIVE_MINUTES + 1) * FIVE_MINUTES;
                let times = (whole..from).step_by(FIVE_MINUTES as usize);
                lines.extend(times.map(|at| line(at, value)));
            }
            end = end.max(to);
        }
        lines
    }
}

// ── Writing down ──────────────────────────────────────────────────────────────

/// The history of this server, if it keeps one.
#[derive(Default)]
pub struct Balances(OnceLock<Mutex<File>>);

/// An account as it is now.
struct Reading {
    account: String,
    at: i64,
    value: f64,
    exposure: Option<Exposure>,
    /// The price of the stop of each position that has one.
    stops: Vec<(String, f64)>,
    /// Only for wallets.
    seen: Option<Seen>,
}

/// Opens the file and writes to it in the background.
pub fn start(state: Arc<AppState>, path: &Path) -> Result<()> {
    let file = File::open(path)?;
    file.thin_out(now())?;
    ensure!(
        state.balances.0.set(Mutex::new(file)).is_ok(),
        "the history is already open"
    );
    info!("history of the crypto accounts in {}", path.display());
    tokio::spawn(async move {
        let mut told = false;
        let mut day = now() / DAY;
        loop {
            let mut done = note(&state).await;
            if day != now() / DAY {
                day = now() / DAY;
                done = done.and(state.balances.thin_out());
            }
            match done {
                Ok(()) => told = false,
                Err(error) if !told => {
                    warn!("the history of the crypto accounts has a gap: {error:#}");
                    told = true;
                }
                Err(_) => {}
            }
            sleep(PAUSE).await;
        }
    });
    Ok(())
}

fn now() -> i64 {
    Utc::now().timestamp_millis()
}

/// Writes down what is due. Called every few seconds.
pub async fn note(state: &AppState) -> Result<()> {
    let Some(file) = state.balances.file() else {
        return Ok(());
    };
    drop(file);
    let mut trouble = Ok(());
    for reading in readings(state) {
        // Trouble with one account is no reason to forget the others.
        trouble = trouble.and(note_one(state, reading).await);
    }
    trouble
}

async fn note_one(state: &AppState, reading: Reading) -> Result<()> {
    let Reading { account, at, .. } = reading;
    if now() - at > OLDEST {
        return Ok(());
    }
    let last = state.balances.file().and_then(|file| file.last(&account));
    // Asked for before the file is held, because the account can be busy with a trade.
    let past = match last {
        None => past(state, &account).await?,
        Some(_) => None,
    };
    let Some(mut file) = state.balances.file() else {
        return Ok(());
    };
    // Somebody can have removed it in the meantime, and then nothing of it must come back.
    if is_real(&account) && !state.crypto.has_wallet(&account) {
        return Ok(());
    }
    let mut moved = None;
    if let Some(seen) = &reading.seen {
        let before = file.seen(&account)?;
        let amount = (before.as_ref()).and_then(|before| moved::moved(before, seen));
        moved = amount.map(|amount| Move { at, amount });
        // The prices of an old look matter little, so it is kept until the amounts change.
        if before.is_none_or(|before| !before.has_as_much_as(seen)) {
            file.note_seen(&account, seen, moved)?;
        }
    }
    for (position, price) in &reading.stops {
        file.note_stop(&account, position, at, *price)?;
    }
    let is_due = last.is_none_or(|last| at / FIVE_MINUTES > last / FIVE_MINUTES);
    if !is_due && moved.is_none() {
        return Ok(());
    }
    let mut lines = past.map_or(Vec::new(), |past| past.lines(at));
    lines.push(Line {
        at,
        value: reading.value,
        exposure: reading.exposure,
        worked_out: false,
    });
    file.add(&account, &lines)
}

async fn past(state: &AppState, account: &str) -> Result<Option<Past>> {
    match account {
        DYDX => Ok(Some(state.dydx.desk().map_err(told)?.past().await?)),
        wallet if is_real(wallet) => Ok(None),
        _ => state.crypto.desk().map_err(told)?.past(account).await,
    }
}

fn told(error: crate::error::ApiError) -> anyhow::Error {
    anyhow::anyhow!(error.reason())
}

fn is_real(account: &str) -> bool {
    account.starts_with(PROGRAMS)
}

/// Every account whose value is known.
fn readings(state: &AppState) -> Vec<Reading> {
    let play = |name: &str, account: &CryptoAccount, stops: Vec<(String, f64)>| Reading {
        account: name.into(),
        at: account.at,
        value: account.value,
        exposure: Some(account.exposure),
        stops,
        seen: None,
    };
    let mut readings = Vec::new();
    let crypto = state.crypto.view();
    let own = crypto.account.as_ref().map(|a| (GMX, a, &crypto.positions));
    let strategies =
        (crypto.strategies.iter()).filter_map(|s| Some((s.key, s.account.as_ref()?, &s.positions)));
    for (name, account, positions) in own.into_iter().chain(strategies) {
        let stops = positions
            .iter()
            .filter_map(|p| Some((p.id.clone(), p.stop?)));
        readings.push(play(name, account, stops.collect()));
    }
    let dydx = state.dydx.view();
    if let Some(account) = &dydx.account {
        let stops = dydx.positions.iter().map(|p| (p.id.clone(), p.stop));
        readings.push(play(DYDX, account, stops.collect()));
    }
    for wallet in crypto.wallet.into_iter().chain(crypto.wallets) {
        // Without all of its networks its value would be too small.
        let Some(seen) = wallet.seen.clone() else {
            continue;
        };
        readings.push(Reading {
            account: wallet.id.clone(),
            at: wallet.priced_at,
            value: wallet.value,
            exposure: wallet.exposure,
            stops: wallet.stops(),
            seen: Some(seen),
        });
    }
    readings
}

// ── What the dashboard gets ───────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Range {
    Day,
    Week,
    Month,
    All,
}

impl Range {
    fn from(self, now: i64) -> i64 {
        match self {
            Self::Day => now - DAY,
            Self::Week => now - 7 * DAY,
            Self::Month => now - 30 * DAY,
            Self::All => 0,
        }
    }
}

/// Answer of `/api/v1/crypto/balances/{account}`. Times are in milliseconds.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct History {
    /// When the first line was written down. Points before it are worked out.
    pub since: Option<i64>,
    /// About how far the points are apart.
    pub step: i64,
    /// Oldest first.
    pub points: Vec<Point>,
    /// Of all lines, also of those that are left out to fit on a screen.
    pub highest: Option<Level>,
    pub lowest: Option<Level>,
    /// Between the first point and the last one. For several accounts together, one that begins or
    /// ends brings its money or takes it away.
    pub moves: Vec<Move>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Point {
    pub at: i64,
    pub value: f64,
    pub exposure: Option<Exposure>,
    /// From the books of the account, and not written down at the time.
    pub worked_out: bool,
    /// Nothing is known between the point before and this one.
    pub gap: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Level {
    pub at: i64,
    pub value: f64,
}

impl Balances {
    fn file(&self) -> Option<MutexGuard<'_, File>> {
        let file = self.0.get()?;
        Some(file.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn thin_out(&self) -> Result<()> {
        self.file()
            .map_or(Ok(()), |file| file.thin_out(now()).map(|_| ()))
    }

    /// An account, or all of one kind together.
    pub fn history(&self, account: &str, range: Range) -> Result<History> {
        let Some(file) = self.file() else {
            return Ok(History::default());
        };
        let mut known = file.accounts()?;
        known.retain(|one| match account {
            REAL => is_real(&one.account),
            PLAY => !is_real(&one.account),
            _ => one.account == account,
        });
        let from = range.from(now());
        let mut lines = Vec::new();
        let mut moves = Vec::new();
        for one in &mut known {
            let mut own = file.lines(&one.account, from)?;
            if [REAL, PLAY].contains(&account) {
                // Each account was without positions at other times, so such lines do not add up.
                own.retain(|line| !line.worked_out);
                one.first = one.recorded.unwrap_or(one.first);
            }
            lines.push(own);
            moves.extend(file.moves(&one.account, from)?);
        }
        drop(file);
        Ok(together(&known, &lines, moves, now()))
    }

    /// A wallet was removed. Its history is kept for the day on which it comes back, or forgotten.
    pub fn end(&self, account: &str, keep: bool) -> Result<()> {
        self.file()
            .map_or(Ok(()), |mut file| file.end(account, keep))
    }

    /// Where the stops of positions were, by account and position, for those of the last 60 days.
    pub fn stops(&self) -> Result<Steps> {
        self.file()
            .map_or(Ok(Steps::new()), |file| file.stops(now() - KEPT))
    }

    /// For the cluster's monitoring. It names no amounts and no accounts.
    pub fn metrics(&self) -> String {
        let Some(file) = self.file() else {
            return String::new();
        };
        let name = "quant_crypto_history_last_timestamp_seconds";
        let at = file.newest().unwrap_or(0) as f64 / 1000.0;
        format!(
            "# HELP {name} When the history of the crypto accounts got its last line. 0 means \
             never.\n# TYPE {name} gauge\n{name} {at}\n"
        )
    }
}

/// Adds up accounts, each with its own lines. A time at which one of them is not known is left out,
/// because the sum of the others would look like a loss.
fn together(known: &[Known], lines: &[Vec<Line>], mut moves: Vec<Move>, now: i64) -> History {
    // Lines of old times are an hour apart, and all others five minutes.
    let slot = |at: i64| {
        let length = if at < now - KEPT { HOUR } else { FIVE_MINUTES };
        at / length * length
    };
    let mut slots: BTreeMap<i64, HashMap<usize, Line>> = BTreeMap::new();
    for (one, lines) in lines.iter().enumerate() {
        for line in lines {
            // The last one of each slot counts.
            slots.entry(slot(line.at)).or_default().insert(one, *line);
        }
    }
    // An account without a line for a day is no longer there. Before that it is only late.
    let is_gone = |one: &Known| one.ended || now - one.last > DAY;
    let mut sums: Vec<Line> = Vec::new();
    for (at, found) in slots {
        let is_there = |one: &Known| slot(one.first) <= at && (!is_gone(one) || one.last >= at);
        let missing = |(i, one): (usize, &Known)| is_there(one) && !found.contains_key(&i);
        if known.iter().enumerate().any(missing) {
            continue;
        }
        let mut sum = Line {
            at,
            value: 0.0,
            exposure: Some(Exposure::default()),
            worked_out: false,
        };
        for line in found.values() {
            sum.at = sum.at.max(line.at);
            sum.value += line.value;
            sum.exposure = sum.exposure.zip(line.exposure).map(|(a, b)| a.and(b));
            sum.worked_out |= line.worked_out;
        }
        sums.push(sum);
    }
    let (Some(first), Some(last)) = (sums.first().copied(), sums.last().copied()) else {
        return History {
            since: known.iter().filter_map(|one| one.recorded).min(),
            ..History::default()
        };
    };
    if known.len() > 1 {
        for (one, lines) in known.iter().zip(lines) {
            let (begins, ends) = (lines.first(), lines.last());
            if let Some(line) = begins.filter(|line| line.at == one.first) {
                moves.push(Move {
                    at: line.at,
                    amount: line.value,
                });
            }
            if let Some(line) = ends.filter(|_| is_gone(one)) {
                // It is counted up to its last line, and gone right after it.
                moves.push(Move {
                    at: line.at + 1,
                    amount: -line.value,
                });
            }
        }
    }
    moves.retain(|one| one.at > first.at && one.at <= last.at);
    moves.sort_by_key(|one| one.at);
    let level = |line: &Line| Level {
        at: line.at,
        value: line.value,
    };
    let highest = sums.iter().max_by(|a, b| a.value.total_cmp(&b.value));
    let lowest = sums.iter().min_by(|a, b| a.value.total_cmp(&b.value));
    let (highest, lowest) = (highest.map(level), lowest.map(level));
    let step = step(last.at - first.at);
    let kept = |i: usize| {
        let (line, next) = (sums[i], sums.get(i + 1));
        // The last one of each step, and what the labels point at.
        next.is_none_or(|next| next.at / step != line.at / step)
            || i == 0
            || [highest, lowest].contains(&Some(level(&line)))
    };
    let mut points: Vec<Point> = Vec::new();
    for (_, line) in sums.iter().enumerate().filter(|(i, _)| kept(*i)) {
        let before = points.last().map_or(line.at, |point| point.at);
        points.push(Point {
            at: line.at,
            value: line.value,
            exposure: line.exposure,
            worked_out: line.worked_out,
            gap: line.at - before > 5 * step / 2,
        });
    }
    History {
        since: known.iter().filter_map(|one| one.recorded).min(),
        step,
        points,
        highest,
        lowest,
        moves,
    }
}

/// A round length of time, of which not too many fit into this one.
fn step(length: i64) -> i64 {
    const MINUTE: i64 = 60_000;
    let steps = [5, 10, 15, 30, 60, 120, 180, 240, 360, 720].map(|minutes| minutes * MINUTE);
    let fits = steps.into_iter().find(|step| length / step <= SHOWN);
    fits.unwrap_or((length / SHOWN / DAY + 1) * DAY)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_000 * DAY + 7 * FIVE_MINUTES;

    fn line(at: i64, value: f64) -> Line {
        let mut exposure = Exposure::default();
        exposure.add(Side::Long, value / 2.0, Some(value / 100.0));
        exposure.add(Side::Short, value / 10.0, None);
        Line {
            at,
            value,
            exposure: Some(exposure),
            worked_out: false,
        }
    }

    /// A line every five minutes up to now, of which the last one is `last` slots ago.
    fn lines(count: i64, last: i64, value: f64) -> Vec<Line> {
        (last..last + count)
            .rev()
            .map(|ago| line(NOW - ago * FIVE_MINUTES, value))
            .collect()
    }

    fn known(lines: &[Line]) -> Known {
        Known {
            account: "one".into(),
            first: lines[0].at,
            last: lines[lines.len() - 1].at,
            recorded: Some(lines[0].at),
            ended: false,
        }
    }

    fn sum(accounts: &[Vec<Line>]) -> History {
        let known: Vec<Known> = accounts.iter().map(|lines| known(lines)).collect();
        together(&known, accounts, Vec::new(), NOW)
    }

    #[test]
    fn accounts_add_up_with_what_is_at_risk() {
        let history = sum(&[lines(10, 0, 100.0), lines(10, 0, 50.0)]);
        assert_eq!(history.points.len(), 10);
        let point = history.points[9];
        assert_eq!((point.at, point.value), (NOW, 150.0));
        let risk = point.exposure.unwrap();
        assert_eq!((risk.long, risk.short), (75.0, 15.0));
        assert_eq!((risk.at_stops, risk.without_stop), (1.5, 15.0));
        assert!(history.moves.is_empty() && history.points.iter().all(|p| !p.gap));
    }

    #[test]
    fn a_time_at_which_one_account_is_not_known_is_a_gap_and_no_loss() {
        let mut second = lines(20, 0, 50.0);
        second.drain(8..13);
        let history = sum(&[lines(20, 0, 100.0), second]);
        assert_eq!(history.points.len(), 15);
        assert!(history.points.iter().all(|point| point.value == 150.0));
        let gaps: Vec<bool> = history.points.iter().map(|point| point.gap).collect();
        assert_eq!(gaps.iter().filter(|gap| **gap).count(), 1);
        assert!(gaps[8]);
        // The newest line of one is there a moment before that of the other.
        let late = sum(&[lines(20, 0, 100.0), lines(19, 1, 50.0)]);
        assert_eq!(late.points.last().unwrap().at, NOW - FIVE_MINUTES);
    }

    #[test]
    fn an_account_that_begins_or_ends_brings_its_money_and_takes_it_away() {
        let begins = sum(&[lines(20, 0, 100.0), lines(5, 0, 50.0)]);
        let at = NOW - 4 * FIVE_MINUTES;
        assert_eq!(begins.moves, [Move { at, amount: 50.0 }]);
        assert_eq!(begins.points[0].value, 100.0);
        assert_eq!(begins.points.last().unwrap().value, 150.0);

        let two_days = 2 * DAY / FIVE_MINUTES;
        let ends = sum(&[lines(two_days + 20, 0, 100.0), lines(20, two_days, 50.0)]);
        let at = NOW - 2 * DAY + 1;
        assert_eq!(ends.moves, [Move { at, amount: -50.0 }]);
        assert_eq!(ends.points[0].value, 150.0);
        assert_eq!(ends.points.last().unwrap().value, 100.0);
    }

    #[test]
    fn what_does_not_fit_on_a_screen_is_left_out_but_never_the_highest_and_the_lowest() {
        let month = 30 * DAY / FIVE_MINUTES;
        let mut many = lines(month, 0, 100.0);
        many[1_234].value = 180.0;
        many[4_321].value = 20.0;
        let history = sum(&[many.clone()]);
        assert!(history.points.len() < 410, "{}", history.points.len());
        assert_eq!(history.step, 2 * HOUR);
        let highest = history.highest.unwrap();
        assert_eq!((highest.at, highest.value), (many[1_234].at, 180.0));
        assert_eq!(history.lowest.unwrap().value, 20.0);
        for value in [180.0, 20.0] {
            assert!(history.points.iter().any(|point| point.value == value));
        }
        assert_eq!(history.points[0].at, many[0].at);
        assert_eq!(history.points.last().unwrap().at, NOW);
        assert!(history.points.iter().all(|point| !point.gap));
        assert_eq!(together(&[], &[], Vec::new(), NOW), History::default());
    }

    #[test]
    fn the_books_tell_the_value_while_there_was_no_position() {
        let minutes = |count: i64| count * 60_000;
        let past = |owns| Past {
            start: 1_000.0,
            owns,
            // Two that overlap, a pause of an hour, and one that lasted ten minutes.
            busy: vec![
                (minutes(100), minutes(200)),
                (minutes(150), minutes(301)),
                (minutes(361), minutes(371)),
            ],
            results: vec![
                (minutes(200), 50.0),
                (minutes(301), -20.0),
                (minutes(301) + 3, -1.0),
                (minutes(371), 10.0),
            ],
        };
        let lines = past(1_039.0).lines(minutes(391));
        assert!(lines.iter().all(|line| line.worked_out));
        assert_eq!((lines[0].at, lines[0].value), (minutes(100), 1_000.0));
        let times: Vec<i64> = lines[1..].iter().map(|line| line.at / 60_000).collect();
        let pause: Vec<i64> = (305..361).step_by(5).collect();
        assert_eq!(times, [pause, vec![375, 380, 385, 390]].concat());
        assert_eq!(lines[1].value, 1_029.0);
        assert_eq!(lines.last().unwrap().value, 1_039.0);
        assert_eq!(lines[1].exposure, Some(Exposure::default()));
        // Something is missing in the books, so they say nothing.
        assert!(past(1_050.0).lines(minutes(391)).is_empty());
    }

    #[test]
    fn old_lines_are_thinned_out_to_one_for_each_hour() {
        let folder = tempfile::TempDir::new().unwrap();
        let path = folder.path().join("history.db");
        let mut file = File::open(&path).unwrap();
        let now = 1_000 * DAY;
        let times = (now - KEPT - 5 * HOUR..now).step_by(FIVE_MINUTES as usize);
        let many: Vec<Line> = times.map(|at| line(at, 100.0)).collect();
        for account in ["one", "two"] {
            file.add(account, &many).unwrap();
        }
        assert_eq!(file.thin_out(now).unwrap(), 2 * 5 * 11);
        assert_eq!(file.thin_out(now).unwrap(), 0);
        let left = file.lines("one", 0).unwrap();
        assert_eq!(left.len(), many.len() - 5 * 11);
        assert_eq!(left[0], many[0]);
        assert_eq!(left[1].at - left[0].at, HOUR);
        assert_eq!(left[6].at - left[5].at, FIVE_MINUTES);
        assert_eq!(
            File::open(&path).unwrap().last("two"),
            Some(many.last().unwrap().at)
        );
    }

    #[test]
    fn a_stop_that_follows_leaves_steps() {
        let folder = tempfile::TempDir::new().unwrap();
        let mut file = File::open(&folder.path().join("history.db")).unwrap();
        for (at, price) in [
            (0, 90.0),
            (10_000, 90.0),
            // Too soon after the last step, so it waits.
            (20_000, 91.0),
            (FIVE_MINUTES, 92.0),
            (2 * FIVE_MINUTES, 92.0),
        ] {
            file.note_stop("moments", "one", at, price).unwrap();
        }
        let steps = file.stops(0).unwrap();
        assert_eq!(steps["moments"]["one"], [(0, 90.0), (FIVE_MINUTES, 92.0)]);
        // Old ones stay complete as long as a part of them is new.
        assert_eq!(file.stops(FIVE_MINUTES).unwrap(), steps);
        assert!(file.stops(FIVE_MINUTES + 1).unwrap().is_empty());
    }
}
