//! The owner's accounts at E*TRADE: what is in them, and the orders that the owner sends.
//!
//! Everything that changes something at E*TRADE is in [`orders`], and starts with a person who has
//! seen the preview of that one order and says yes to it. Nothing here sends an order on its own,
//! and no strategy may be connected to it. [`advice`] only says what deserves a look.
//!
//! E*TRADE wants a person to log in on its own page every day, and to bring back a code. The
//! password never comes near this program. What E*TRADE gives for the code is kept in memory only,
//! and is useless after midnight in New York.

pub mod advice;
pub mod orders;
pub mod past;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::Path,
    sync::{Arc, PoisonError},
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use chrono::{DateTime, Days, NaiveDate, Utc};
use chrono_tz::America::New_York;
use hmac::{Hmac, Mac};
use reqwest::{
    header::{HeaderValue, AUTHORIZATION, CONTENT_TYPE},
    redirect::Policy,
    Method, StatusCode, Url,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use sha1::{Digest, Sha1};
use tokio::sync::Mutex;
use tracing::warn;

use crate::{
    history::{Balances, Event, History, Point, Range, Risk, ALL},
    prices::{day_of, Prices},
};
use advice::Advice;
use orders::{OpenOrder, Prepared};

const ETRADE: &str = "https://api.etrade.com";
/// Made-up accounts, and orders that go nowhere.
const SANDBOX: &str = "https://apisb.etrade.com";
/// Only the person's browser opens this one.
const LOGIN_PAGE: &str = "https://us.etrade.com/e/t/etws/authorize";
/// E*TRADE forgets a login that is not finished within this time.
const TIME_TO_LOG_IN: Duration = Duration::from_secs(5 * 60);
/// Several looks within this time share one answer, also when it was an error.
const FRESH: Duration = Duration::from_secs(30);
/// Less of a share than this is none.
const NOTHING: f64 = 1e-6;
/// About as often as the history gets a line.
const BETWEEN_LINES: Duration = Duration::from_secs(240);
/// E*TRADE knows what happened in the last two years. In days.
const OLDEST_EVENT: u64 = 729;
const MOST_EVENT_PAGES: usize = 100;
const EVENTS_A_PAGE: usize = 50;
const PATIENCE: Duration = Duration::from_secs(20);
const POSITIONS_A_PAGE: &str = "50";
const MOST_PAGES: u32 = 20;

/// What the dashboard gets.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct View {
    pub logged_in: bool,
    /// Orders can be sent. Without it they end with the preview.
    pub sends_orders: bool,
    /// The most that one order may buy for, in dollars.
    pub largest_buy: f64,
    /// E*TRADE's sandbox can be used as well.
    pub has_practice: bool,
    /// When E*TRADE showed the accounts like this, in milliseconds.
    pub updated_at: Option<i64>,
    /// Without a login: when the prices were like this, if they are newer than that.
    pub priced_at: Option<i64>,
    /// Why there is nothing newer, if so.
    pub problem: Option<String>,
    pub accounts: Vec<Account>,
    /// What deserves a look, the most urgent first.
    pub advice: Vec<Advice>,
    /// By the names of the accounts, and [`ALL`] for all of them together.
    pub risk: BTreeMap<String, Risk>,
}

/// What E*TRADE does not say is `None`, never 0.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Account {
    /// Stands for E*TRADE's key of the account, which stays here.
    pub id: String,
    pub name: String,
    /// The last four digits.
    pub number: String,
    /// Gains and losses count for the taxes of the year. Not so in a retirement account.
    pub taxable: bool,
    pub value: Option<f64>,
    /// Negative when it is borrowed.
    pub cash: Option<f64>,
    pub positions: Vec<Position>,
    /// Those that can still be filled or cancelled. `None` when E*TRADE did not say.
    pub orders: Option<Vec<OpenOrder>>,
    /// Why the numbers and the positions of this account are missing, if so.
    pub problem: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Stock,
    /// Many things at once, so a large part of an account can be in it.
    Fund,
    Option,
    /// Only shown. Orders for it are left to E*TRADE's own page.
    Other,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Position {
    pub id: i64,
    /// What to call it. For an option its description.
    pub name: String,
    /// For an option that of its stock.
    pub symbol: String,
    pub kind: Kind,
    pub option: Option<Terms>,
    /// Negative for a short position.
    pub quantity: f64,
    pub price: Option<f64>,
    pub value: Option<f64>,
    pub day_gain: Option<f64>,
    /// `None` also when E*TRADE does not know what the position cost.
    pub gain: Option<f64>,
    pub cost: Option<f64>,
    /// When what is in it was bought, the oldest first. Empty when E*TRADE does not know.
    pub lots: Vec<Lot>,
    /// The price at which an order that waits at E*TRADE gets out of it, or of a part of it.
    pub stop: Option<f64>,
    /// All of these orders, the one that comes first at the start. Never for more than there is.
    #[serde(default)]
    pub stops: Vec<Stop>,
}

/// What gets out of a position, or of a part of it, when the price goes the wrong way.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stop {
    pub price: f64,
    pub quantity: f64,
    pub placed_at: Option<i64>,
}

/// What an option is about.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Terms {
    pub call: bool,
    pub strike: f64,
    pub expires: NaiveDate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lot {
    pub bought: NaiveDate,
    pub quantity: f64,
    pub gain: Option<f64>,
}

/// The key and its secret. It has no `Debug`, so that it cannot be printed by accident.
pub struct Keys {
    key: String,
    secret: String,
}

impl Keys {
    /// Reads the files `key` and `secret`. An error names the file, not what is in it.
    pub fn from_folder(folder: &Path) -> Result<Self> {
        let read = |name: &str| {
            let text = std::fs::read_to_string(folder.join(name));
            let text = text.with_context(|| format!("there is no file for the {name}"))?;
            checked(name, text.trim())
        };
        Ok(Self {
            key: read("key")?,
            secret: read("secret")?,
        })
    }
}

fn checked(name: &str, value: &str) -> Result<String> {
    ensure!(
        !value.starts_with("op://") && !value.starts_with('<'),
        "the {name} is still a placeholder"
    );
    ensure!(
        !value.is_empty() && value.chars().all(|c| c.is_ascii_graphic()),
        "the {name} is empty, or has a character that no key has"
    );
    Ok(value.into())
}

#[cfg(test)]
impl Keys {
    pub fn made_up() -> Self {
        Self {
            key: "made-up-key".into(),
            secret: "made-up-secret".into(),
        }
    }
}

/// Everything that E*TRADE is ever asked.
enum Page<'a> {
    RequestToken,
    AccessToken {
        code: &'a str,
    },
    RenewToken,
    RevokeToken,
    Accounts,
    Balance {
        account: &'a str,
    },
    Portfolio {
        account: &'a str,
        page: u32,
    },
    OpenOrders {
        account: &'a str,
    },
    Events {
        account: &'a str,
        from: NaiveDate,
        to: NaiveDate,
        marker: Option<&'a str>,
    },
    // These three change something. Only `orders` asks them.
    Preview {
        account: &'a str,
        body: &'a Value,
    },
    Place {
        account: &'a str,
        body: &'a Value,
    },
    Cancel {
        account: &'a str,
        body: &'a Value,
    },
}

impl Page<'_> {
    fn path(&self) -> String {
        let orders = |what: &str, account: &str| {
            format!("/v1/accounts/{}/orders/{what}.json", encode(account))
        };
        match self {
            Page::RequestToken => "/oauth/request_token".into(),
            Page::AccessToken { .. } => "/oauth/access_token".into(),
            Page::RenewToken => "/oauth/renew_access_token".into(),
            Page::RevokeToken => "/oauth/revoke_access_token".into(),
            Page::Accounts => "/v1/accounts/list.json".into(),
            Page::Balance { account } => format!("/v1/accounts/{}/balance.json", encode(account)),
            Page::Portfolio { account, .. } => {
                format!("/v1/accounts/{}/portfolio.json", encode(account))
            }
            Page::OpenOrders { account } => format!("/v1/accounts/{}/orders.json", encode(account)),
            Page::Events { account, .. } => {
                format!("/v1/accounts/{}/transactions.json", encode(account))
            }
            Page::Preview { account, .. } => orders("preview", account),
            Page::Place { account, .. } => orders("place", account),
            Page::Cancel { account, .. } => orders("cancel", account),
        }
    }

    fn body(&self) -> Option<&Value> {
        match self {
            Page::Preview { body, .. } | Page::Place { body, .. } | Page::Cancel { body, .. } => {
                Some(body)
            }
            _ => None,
        }
    }

    fn method(&self) -> Method {
        match self {
            Page::Preview { .. } | Page::Place { .. } => Method::POST,
            Page::Cancel { .. } => Method::PUT,
            _ => Method::GET,
        }
    }

    fn query(&self) -> Vec<(&'static str, String)> {
        match self {
            Page::Balance { .. } => vec![
                ("instType", "BROKERAGE".into()),
                ("realTimeNAV", "true".into()),
            ],
            Page::Portfolio { page, .. } => vec![
                ("count", POSITIONS_A_PAGE.into()),
                ("pageNumber", page.to_string()),
                ("lotsRequired", "true".into()),
            ],
            Page::OpenOrders { .. } => vec![("count", "100".into()), ("status", "OPEN".into())],
            Page::Events {
                from, to, marker, ..
            } => {
                let day = |day: &NaiveDate| day.format("%m%d%Y").to_string();
                let mut query = vec![
                    ("count", EVENTS_A_PAGE.to_string()),
                    ("startDate", day(from)),
                    ("endDate", day(to)),
                ];
                query.extend(marker.map(|marker| ("marker", marker.to_owned())));
                query
            }
            _ => vec![],
        }
    }
}

struct Token {
    token: String,
    secret: String,
}

/// Why something did not work, for the person who asked.
#[derive(Debug)]
pub struct Refused(pub String);

/// Why there is no answer to use.
#[derive(Debug, PartialEq)]
enum Trouble {
    /// E*TRADE does not accept the key, the code or the login.
    NotAllowed,
    /// E*TRADE has seen an order and does not take it.
    Refused(String),
    /// For the person who looks.
    Other(String),
}

fn other(text: impl Into<String>) -> Trouble {
    Trouble::Other(text.into())
}

#[derive(Default)]
struct Session {
    asked: Option<(Token, Instant)>,
    token: Option<Token>,
    looked: Option<Instant>,
    view: View,
    /// E*TRADE's keys of the accounts, by the names that the dashboard knows.
    keys: HashMap<String, String>,
    /// Orders that a person has seen the preview of, and not said yes to so far.
    prepared: HashMap<String, Prepared>,
    /// When E*TRADE did not say whether it took an order, by account.
    unclear: HashMap<String, Instant>,
    /// For which accounts and days E*TRADE was asked what happened, whatever came of it.
    tried: HashSet<(String, NaiveDate)>,
}

impl Session {
    /// Without a login, and with nothing left of the last one.
    fn ended(problem: Option<String>) -> Self {
        Self {
            view: View {
                problem,
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

/// The accounts at E*TRADE.
pub struct Etrade {
    http: reqwest::Client,
    address: String,
    keys: Keys,
    rules: Rules,
    /// None in the sandbox, whose accounts are made up.
    history: Option<History>,
    /// For the times without a login.
    prices: Option<Prices>,
    /// The accounts as E*TRADE showed them last, and when. They stay after the login.
    seen: std::sync::Mutex<Option<Arc<Seen>>>,
    session: Mutex<Session>,
}

type Seen = (i64, Vec<Account>);

/// What a person may do here.
#[derive(Clone, Copy, Debug)]
pub struct Rules {
    pub sends_orders: bool,
    pub largest_buy: f64,
    pub has_practice: bool,
}

impl Etrade {
    /// Asks E*TRADE nothing before somebody logs in.
    pub fn new(
        keys: Keys,
        rules: Rules,
        history: Option<History>,
        prices: Option<Prices>,
    ) -> Result<Self> {
        Self::at(ETRADE, keys, rules, history, prices)
    }

    /// E*TRADE's sandbox, with a key of its own. There is no real money behind it.
    pub fn practice(keys: Keys, rules: Rules) -> Result<Self> {
        let sends_orders = true;
        Self::at(
            SANDBOX,
            keys,
            Rules {
                sends_orders,
                ..rules
            },
            None,
            None,
        )
    }

    fn at(
        address: &str,
        keys: Keys,
        rules: Rules,
        history: Option<History>,
        prices: Option<Prices>,
    ) -> Result<Self> {
        let seen = history.as_ref().map(History::kept).transpose();
        let mut seen = seen.unwrap_or_else(|error| {
            warn!("cannot read the last accounts: {error:#}");
            None
        });
        // An older version of this program wrote down less about them.
        if let Some((_, accounts)) = seen.as_mut().and_then(Option::as_mut) {
            accounts.iter_mut().for_each(Account::note_stops);
        }
        let http = reqwest::Client::builder()
            // Not through the gateway for coins: a login must not come from another country.
            .no_proxy()
            .https_only(!cfg!(test))
            .redirect(Policy::none())
            .timeout(PATIENCE)
            .user_agent("quant-accounts")
            .build()?;
        Ok(Self {
            http,
            address: address.into(),
            keys,
            rules,
            history,
            prices,
            seen: std::sync::Mutex::new(seen.flatten().map(Arc::new)),
            session: Mutex::default(),
        })
    }
}

impl Etrade {
    /// The address of the page on which the person logs in.
    pub async fn begin_login(&self) -> Result<String, Refused> {
        let mut session = self.session.lock().await;
        let answer = self.ask(Page::RequestToken, None).await;
        let token = answer.and_then(|text| token_in(&text)).map_err(|trouble| {
            refused(
                trouble,
                "E*TRADE does not accept the key. Check the key and the secret in the cluster",
            )
        })?;
        let parts = [("key", &self.keys.key), ("token", &token.token)];
        let page = Url::parse_with_params(LOGIN_PAGE, parts).expect("a valid address");
        session.asked = Some((token, Instant::now()));
        Ok(page.into())
    }

    /// `code` is what E*TRADE showed the person after the login.
    pub async fn finish_login(&self, code: &str) -> Result<View, Refused> {
        let code = code.trim();
        if code.is_empty() || code.len() > 32 || !code.chars().all(|c| c.is_ascii_alphanumeric()) {
            let text = "This is not a code from E*TRADE. It has only letters and digits";
            return Err(Refused(text.into()));
        }
        let mut session = self.session.lock().await;
        let asked = session.asked.take();
        let Some((asked, at)) = asked.filter(|(_, at)| at.elapsed() < TIME_TO_LOG_IN) else {
            let text = "This login took more than five minutes, or was used already. Start again";
            return Err(Refused(text.into()));
        };
        match self.ask(Page::AccessToken { code }, Some(&asked)).await {
            Ok(text) => {
                let token = token_in(&text)
                    .map_err(|trouble| refused(trouble, "E*TRADE did not finish the login"))?;
                *session = Session::ended(None);
                session.token = Some(token);
                session.view.logged_in = true;
                self.look(&mut session).await;
                Ok(self.shown(&session))
            }
            Err(trouble) => {
                // The same code can still be good when E*TRADE has not seen it.
                if trouble != Trouble::NotAllowed {
                    session.asked = Some((asked, at));
                }
                let text = "E*TRADE does not accept this code. Start again to get a new one";
                Err(refused(trouble, text))
            }
        }
    }

    pub async fn log_out(&self) -> View {
        let mut session = self.session.lock().await;
        let mut problem = None;
        if let Some(token) = &session.token {
            if self.ask(Page::RevokeToken, Some(token)).await.is_err() {
                problem = Some("This program has forgotten the login, but E*TRADE did not confirm that it ended. It ends by itself at midnight in New York".into());
            }
        }
        *session = Session::ended(problem);
        self.shown(&session)
    }

    pub async fn view(&self) -> View {
        let mut session = self.session.lock().await;
        self.look_if_old(&mut session).await;
        self.shown(&session)
    }

    fn shown(&self, session: &Session) -> View {
        let mut view = View {
            sends_orders: self.rules.sends_orders,
            largest_buy: self.rules.largest_buy,
            has_practice: self.rules.has_practice,
            ..session.view.clone()
        };
        let now = Utc::now().timestamp_millis();
        if let Some(seen) = self.seen().filter(|_| !view.logged_in) {
            let (at, mut accounts) = (*seen).clone();
            if let Some(prices) = &self.prices {
                let known = prices.known();
                let newest = accounts
                    .iter_mut()
                    .filter_map(|account| account.at_prices_of(&known, at, now));
                view.priced_at = newest.max();
            }
            view.advice = advice::advice(&accounts, day_of(now));
            view.accounts = accounts;
            view.updated_at = Some(at);
        }
        view.risk = self.risk(&view).unwrap_or_else(|error| {
            warn!("cannot work out the risk: {error:#}");
            BTreeMap::new()
        });
        view
    }

    fn seen(&self) -> Option<Arc<Seen>> {
        let seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.clone()
    }

    fn risk(&self, view: &View) -> Result<BTreeMap<String, Risk>> {
        let Some(history) = &self.history else {
            return Ok(BTreeMap::new());
        };
        let at = view.priced_at.or(view.updated_at);
        let values = view.accounts.iter().map(|a| (a.id.as_str(), a.value));
        let sum: Option<f64> = view.accounts.iter().map(|a| a.value).sum();
        let mut risk = BTreeMap::new();
        for (account, value) in values.chain([(ALL, sum)]) {
            let found = history.risk(account, &self.worked_out(account)?, at.zip(value))?;
            risk.extend(found.map(|found| (account.to_owned(), found)));
        }
        Ok(risk)
    }

    /// What an account was worth, also without a login and before the first one.
    pub fn balances(&self, account: &str, range: Range) -> Result<Balances> {
        let Some(history) = &self.history else {
            return Ok(Balances::default());
        };
        let now = Utc::now().timestamp_millis();
        history.balances(account, range, now, &self.worked_out(account)?)
    }

    /// One account, or [`ALL`].
    fn worked_out(&self, account: &str) -> Result<BTreeMap<i64, Point>> {
        let (Some(history), Some(prices), Some(seen)) = (&self.history, &self.prices, self.seen())
        else {
            return Ok(BTreeMap::new());
        };
        let (at, accounts) = &*seen;
        let known = prices.known();
        let mut all = Vec::new();
        for one in accounts
            .iter()
            .filter(|a| account == ALL || a.id == account)
        {
            let book = past::Book {
                account: one,
                at: *at,
                events: &history.events(&one.id, u32::MAX)?,
                // Before E*TRADE was asked, only the time after the look is certain.
                since: history.since(&one.id)?.unwrap_or(NaiveDate::MAX),
            };
            all.push(past::worked_out(&book, &known));
        }
        Ok(past::together(&all))
    }

    /// Looks again when it is time for another line of the history. This also keeps a login awake.
    pub async fn write_down(&self) {
        {
            let mut session = self.session.lock().await;
            let due = |at: Instant| at.elapsed() >= BETWEEN_LINES;
            if session.token.is_some() && session.looked.is_none_or(due) {
                self.look(&mut session).await;
            }
            self.ask_what_happened(&mut session).await;
        }
        // Nobody who looks at the page has to wait for this.
        if let Some(prices) = &self.prices {
            match self.shares() {
                Ok(symbols) => {
                    let now = Utc::now().timestamp_millis();
                    prices.refresh(symbols, now).await;
                }
                Err(error) => warn!("cannot read what happened: {error:#}"),
            }
        }
    }

    /// Every stock and fund that is or was in the accounts.
    fn shares(&self) -> Result<BTreeSet<String>> {
        let (Some(history), Some(seen)) = (&self.history, self.seen()) else {
            return Ok(BTreeSet::new());
        };
        let positions = seen.1.iter().flat_map(|account| &account.positions);
        let held = positions.filter(|p| p.is_share()).map(|p| p.symbol.clone());
        let events = history.events(ALL, u32::MAX)?;
        let traded = events
            .into_iter()
            .filter(|e| past::moved(e).is_some_and(|shares| shares != 0.0))
            .filter_map(|e| e.symbol);
        Ok(held.chain(traded).collect())
    }

    pub fn history(&self) -> Option<&History> {
        self.history.as_ref()
    }

    /// Asks for one account at a time, and never while somebody waits for the login: two years can
    /// be many pages.
    async fn ask_what_happened(&self, session: &mut Session) {
        let (Some(history), Some(token)) = (&self.history, &session.token) else {
            return;
        };
        let today = Utc::now().with_timezone(&New_York).date_naive();
        for account in &session.view.accounts {
            let asked = history.asked(&account.id).ok().flatten();
            // Once a day is enough. Something can be put into the list some days later.
            if asked == Some(today) || !session.tried.insert((account.id.clone(), today)) {
                continue;
            }
            let oldest = today - Days::new(OLDEST_EVENT);
            let from = asked.map_or(oldest, |day| (day - Days::new(7)).max(oldest));
            let Some(key) = session.keys.get(&account.id) else {
                continue;
            };
            match self.events(key, from, today, token).await {
                Ok(events) => {
                    // Without a name or an amount. An empty list can be an error of E*TRADE.
                    println!(
                        "E*TRADE's list for an account has {} entries since {from}",
                        events.len()
                    );
                    if let Err(error) = history.note_events(&account.id, from, today, &events) {
                        warn!("cannot write down what happened: {error:#}");
                    }
                }
                Err(_) => warn!("E*TRADE did not say what happened in an account"),
            }
            return;
        }
    }

    /// Everything between two days. E*TRADE sends the newest first, at most 50 at once, and does not
    /// always say how to get the next ones. Then the question is what happened before the last one.
    async fn events(
        &self,
        account: &str,
        from: NaiveDate,
        to: NaiveDate,
        token: &Token,
    ) -> Result<Vec<Event>, Trouble> {
        let mut events: Vec<Event> = Vec::new();
        let mut known = HashSet::new();
        let (mut to, mut marker) = (to, None);
        for _ in 0..MOST_EVENT_PAGES {
            let page = Page::Events {
                account,
                from,
                to,
                marker: marker.as_deref(),
            };
            let Some(list) = self.read::<EventList>(page, token).await? else {
                return Ok(events);
            };
            let list = list.response;
            let found = Vec::from(list.events);
            let full = found.len() >= EVENTS_A_PAGE;
            let found = found.into_iter().filter_map(RawEvent::event);
            let new: Vec<Event> = found.filter(|e| known.insert(e.id.clone())).collect();
            let nothing_new = new.is_empty();
            events.extend(new);
            marker = list
                .marker
                .filter(|m| !m.is_empty() && list.more != Some(false) && !nothing_new);
            if marker.is_some() {
                continue;
            }
            if !full {
                return Ok(events);
            }
            let oldest = events.iter().map(|e| day_of(e.at)).min();
            match oldest.filter(|day| *day < to || !nothing_new) {
                Some(day) => to = day,
                // More on one day than fit on a page.
                None => break,
            }
        }
        Err(other("This account has too many entries"))
    }

    async fn look_if_old(&self, session: &mut Session) {
        let old = |at: Instant| at.elapsed() >= FRESH;
        if session.token.is_some() && session.looked.is_none_or(old) {
            self.look(session).await;
        }
    }

    fn is_practice(&self) -> bool {
        self.address == SANDBOX
    }

    /// Asks for the accounts. After a problem the last ones stay, with their time.
    async fn look(&self, session: &mut Session) {
        let Some(token) = &session.token else { return };
        let mut found = self.accounts(token).await;
        if found == Err(Trouble::NotAllowed) {
            // Two hours without a question put a login to sleep. This wakes it up.
            found = match self.ask(Page::RenewToken, Some(token)).await {
                Ok(_) => self.accounts(token).await,
                Err(trouble) => Err(trouble),
            };
        }
        session.looked = Some(Instant::now());
        match found {
            Ok((accounts, keys)) => {
                let today = Utc::now().with_timezone(&New_York).date_naive();
                session.view.advice = advice::advice(&accounts, today);
                session.view.accounts = accounts;
                session.keys = keys;
                session.view.updated_at = Some(Utc::now().timestamp_millis());
                session.view.problem = None;
                if let Some(history) = &self.history {
                    self.remember(history, &session.view.accounts);
                }
            }
            // This is so every midnight. The page says it without a warning.
            Err(Trouble::NotAllowed) => *session = Session::ended(None),
            Err(Trouble::Refused(text) | Trouble::Other(text)) => session.view.problem = Some(text),
        }
    }

    fn remember(&self, history: &History, accounts: &[Account]) {
        let now = Utc::now().timestamp_millis();
        if let Err(error) = history.note(now, accounts) {
            warn!("the history has a gap: {error:#}");
        }
        // With a hole in it, the last complete one is worth more.
        if accounts.iter().any(|a| a.problem.is_some()) {
            return;
        }
        if let Err(error) = history.keep(now, accounts) {
            warn!("these accounts are gone after a restart: {error:#}");
        }
        let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        *seen = Some(Arc::new((now, accounts.to_vec())));
    }

    async fn accounts(&self, token: &Token) -> Result<Found, Trouble> {
        let list: Option<AccountList> = self.read(Page::Accounts, token).await?;
        let list = list.map(|l| l.response.accounts.account);
        let mut accounts = Vec::new();
        let mut keys = HashMap::new();
        for raw in list.unwrap_or_default() {
            if raw.status == "CLOSED" || raw.institution != "BROKERAGE" {
                continue;
            }
            let names = [raw.name, raw.description];
            let name = names.into_iter().flatten().find(|n| !n.trim().is_empty());
            let mut account = Account {
                id: short_name(&raw.id),
                taxable: is_taxable(raw.kind.as_deref(), raw.mode.as_deref()),
                orders: None,
                name: name.unwrap_or_else(|| "Account".into()),
                number: last_four(&raw.id),
                value: None,
                cash: None,
                positions: vec![],
                problem: None,
            };
            match self.inside(&raw.key, token).await {
                Ok((computed, positions, orders)) => {
                    account.value = computed.real_time.and_then(|r| r.total);
                    account.cash = computed.net_cash;
                    account.positions = positions;
                    account.orders = orders;
                    account.note_stops();
                }
                Err(Trouble::NotAllowed) => return Err(Trouble::NotAllowed),
                // One account that E*TRADE cannot show must not hide the others.
                Err(Trouble::Refused(text) | Trouble::Other(text)) => account.problem = Some(text),
            }
            keys.insert(account.id.clone(), raw.key);
            accounts.push(account);
        }
        // When all of them fail, the last numbers are worth more than a list of errors.
        let mut problems = accounts.iter().map(|a| a.problem.clone());
        match problems.next().flatten() {
            Some(first) if problems.all(|p| p.is_some()) => Err(Trouble::Other(first)),
            _ => Ok((accounts, keys)),
        }
    }

    async fn inside(
        &self,
        account: &str,
        token: &Token,
    ) -> Result<(Computed, Vec<Position>, Option<Vec<OpenOrder>>), Trouble> {
        let balance: Option<Balance> = self.read(Page::Balance { account }, token).await?;
        let computed = balance.map(|b| b.response.computed).unwrap_or_default();
        let positions = self.positions(account, token).await?;
        Ok((computed, positions, self.open_orders(account, token).await?))
    }

    async fn positions(&self, account: &str, token: &Token) -> Result<Vec<Position>, Trouble> {
        let mut positions = Vec::new();
        let mut known = HashSet::new();
        for page in 1.. {
            let asked = Page::Portfolio { account, page };
            let Some(portfolio) = self.read::<Portfolio>(asked, token).await? else {
                break;
            };
            let mut pages = 1;
            for part in portfolio.response.parts {
                pages = pages.max(part.pages.unwrap_or(1));
                // A list that changes between two pages can show a position on both.
                let new = part.positions.into_iter().filter(|p| known.insert(p.id));
                positions.extend(new.map(Position::from));
            }
            if page >= pages {
                break;
            }
            if page >= MOST_PAGES {
                return Err(other("This account has too many positions to show here"));
            }
        }
        Ok(positions)
    }

    /// `None` when E*TRADE says that there is nothing.
    async fn read<T: DeserializeOwned>(
        &self,
        page: Page<'_>,
        token: &Token,
    ) -> Result<Option<T>, Trouble> {
        let path = match page {
            Page::Accounts => "the list of accounts",
            Page::Balance { .. } => "a balance",
            Page::Events { .. } => "what happened",
            _ => "the positions",
        };
        let text = self.ask(page, Some(token)).await?;
        if text.is_empty() {
            return Ok(None);
        }
        serde_json::from_str(&text).map(Some).map_err(|error| {
            // Where it failed, not what was there.
            warn!(
                "cannot read {path} at line {} column {}",
                error.line(),
                error.column()
            );
            other(format!(
                "E*TRADE sent {path} in a form that this page cannot read"
            ))
        })
    }

    async fn ask(&self, page: Page<'_>, token: Option<&Token>) -> Result<String, Trouble> {
        let address = format!("{}{}", self.address, page.path());
        let query = page.query();
        let header = self.authorization(&address, &page, &query, token);
        let mut header = HeaderValue::try_from(header).map_err(|_| other("The key is damaged"))?;
        header.set_sensitive(true);
        let whole = match &*join(&query, "&", |name, value| format!("{name}={value}")) {
            "" => address,
            query => format!("{address}?{query}"),
        };
        let silent = |error: reqwest::Error| {
            warn!("E*TRADE: {}", error.without_url());
            other("E*TRADE does not answer")
        };
        let mut request = self.http.request(page.method(), whole);
        request = request.header(AUTHORIZATION, header);
        if let Some(body) = page.body() {
            let json = HeaderValue::from_static("application/json");
            request = request.header(CONTENT_TYPE, json).body(body.to_string());
        }
        let answer = request.send().await.map_err(silent)?;
        match answer.status() {
            StatusCode::OK => answer.text().await.map_err(silent),
            StatusCode::NO_CONTENT => Ok(String::new()),
            StatusCode::UNAUTHORIZED => Err(Trouble::NotAllowed),
            status => {
                let text = answer.text().await.unwrap_or_default();
                if let (true, Some(reason)) = (
                    status.is_client_error() && page.body().is_some(),
                    error_message(&text),
                ) {
                    return Err(Trouble::Refused(format!("E*TRADE says: {reason}")));
                }
                let code = error_code(&text).map_or(String::new(), |code| format!(", code {code}"));
                let text = format!("E*TRADE answered with error {}{code}", status.as_u16());
                Err(match page.body() {
                    Some(_) if status.is_client_error() => Trouble::Refused(text),
                    _ => other(text),
                })
            }
        }
    }

    /// OAuth 1.0a, RFC 5849. The query is part of what is signed, but not of the header.
    fn authorization(
        &self,
        address: &str,
        page: &Page,
        query: &[(&'static str, String)],
        token: Option<&Token>,
    ) -> String {
        let mut oauth = vec![
            ("oauth_consumer_key", self.keys.key.clone()),
            ("oauth_nonce", uuid::Uuid::new_v4().simple().to_string()),
            ("oauth_signature_method", "HMAC-SHA1".into()),
            ("oauth_timestamp", Utc::now().timestamp().to_string()),
        ];
        oauth.extend(token.map(|t| ("oauth_token", t.token.clone())));
        match page {
            Page::RequestToken => oauth.push(("oauth_callback", "oob".into())),
            Page::AccessToken { code } => oauth.push(("oauth_verifier", (*code).into())),
            _ => {}
        }
        let signed = [&oauth[..], query].concat();
        let token_secret = token.map_or("", |t| &t.secret);
        let method = page.method();
        let signature = signature(&method, address, &signed, &self.keys.secret, token_secret);
        oauth.push(("oauth_signature", signature));
        let parts = join(&oauth, ",", |name, value| format!("{name}=\"{value}\""));
        format!("OAuth realm=\"\",{parts}")
    }
}

/// The accounts, and E*TRADE's keys of them by the names that the dashboard knows.
type Found = (Vec<Account>, HashMap<String, String>);

impl Account {
    /// Notes at each position what gets out of it by itself. No order counts for more than it has,
    /// and none counts twice.
    fn note_stops(&mut self) {
        for held in &mut self.positions {
            held.stops.clear();
        }
        let orders = self.orders.iter().flatten();
        let mut stops: Vec<_> = orders.filter_map(|o| Some((o, o.stop?))).collect();
        // A falling price comes to the highest one first, and a rising price to the lowest.
        stops.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        let (selling, mut buying): (Vec<_>, Vec<_>) =
            stops.into_iter().partition(|(o, _)| o.sells());
        buying.reverse();
        for (order, price) in selling.into_iter().chain(buying) {
            let mut left = order.quantity - order.filled;
            for held in &mut self.positions {
                let quantity = left.min(held.without_stop());
                if quantity > NOTHING && order.guards(held) {
                    left -= quantity;
                    held.stops.push(Stop {
                        price,
                        quantity,
                        placed_at: order.placed_at,
                    });
                }
            }
        }
        for held in &mut self.positions {
            held.stop = held.stops.first().map(|s| s.price);
        }
    }
}

impl Position {
    /// How much of it no stop gets out of.
    fn without_stop(&self) -> f64 {
        let guarded: f64 = self.stops.iter().map(|s| s.quantity).sum();
        self.quantity.abs() - guarded
    }
}

/// The same for an account every day, so that its history stays together. It is no secret: whoever
/// has it can find the number by trying all of them. Only the owner's browser gets it.
fn short_name(number: &str) -> String {
    let hash = Sha1::digest(format!("quant-etrade {number}"));
    hash.iter()
        .take(6)
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Retirement and education accounts are not taxed year by year.
fn is_taxable(kind: Option<&str>, mode: Option<&str>) -> bool {
    const LATER: [&str; 7] = [
        "IRA",
        "ROTH",
        "401",
        "PROFIT_SHARING",
        "MONEY_PURCHASE",
        "ESA",
        "INDIVIDUAL_K",
    ];
    let says = |text: Option<&str>| {
        text.is_some_and(|t| LATER.iter().any(|l| t.to_uppercase().contains(l)))
    };
    !says(kind) && !says(mode)
}

fn refused(trouble: Trouble, not_allowed: &str) -> Refused {
    match trouble {
        Trouble::NotAllowed => Refused(not_allowed.into()),
        Trouble::Refused(text) | Trouble::Other(text) => Refused(text),
    }
}

/// A body of JSON is not part of what is signed.
fn signature(
    method: &Method,
    address: &str,
    signed: &[(&str, String)],
    secret: &str,
    token_secret: &str,
) -> String {
    let mut pairs: Vec<_> = signed.iter().map(|(n, v)| (encode(n), encode(v))).collect();
    pairs.sort();
    let pairs: Vec<_> = pairs.iter().map(|(n, v)| format!("{n}={v}")).collect();
    let text = format!("{method}&{}&{}", encode(address), encode(&pairs.join("&")));
    let key = format!("{}&{}", encode(secret), encode(token_secret));
    let mut mac = Hmac::<Sha1>::new_from_slice(key.as_bytes()).expect("a key can have any length");
    mac.update(text.as_bytes());
    STANDARD.encode(mac.finalize().into_bytes())
}

fn join(pairs: &[(&str, String)], between: &str, show: fn(String, String) -> String) -> String {
    let shown = pairs.iter().map(|(n, v)| show(encode(n), encode(v)));
    shown.collect::<Vec<_>>().join(between)
}

/// Percent-encodes as RFC 5849 wants it: everything but letters, digits and `-._~`.
fn encode(text: &str) -> String {
    let mut encoded = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
            encoded.push(byte.into());
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

/// Reads `oauth_token=…&oauth_token_secret=…`.
fn token_in(text: &str) -> Result<Token, Trouble> {
    let read = || -> Result<Token> {
        let answer = Url::parse(&format!("form:?{}", text.trim()))?;
        let part = |name: &str| {
            let mut pairs = answer.query_pairs();
            pairs.find(|(n, v)| n == name && !v.is_empty())
        };
        match (part("oauth_token"), part("oauth_token_secret")) {
            (Some((_, token)), Some((_, secret))) => Ok(Token {
                token: token.into(),
                secret: secret.into(),
            }),
            _ => bail!("no token"),
        }
    };
    read().map_err(|_| other("E*TRADE answered the login with something else"))
}

/// The number of the reason, in an answer such as `{"Error": {"code": 102, "message": …}}` or
/// `<code>102</code>`. The message is left out, because it can name the account.
fn error_code(text: &str) -> Option<&str> {
    let (_, rest) = text.split_once("code")?;
    let start = rest
        .find(|c: char| c.is_ascii_digit())
        .filter(|at| *at <= 4)?;
    let rest = &rest[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    Some(&rest[..end]).filter(|code| code.len() <= 6)
}

/// Why E*TRADE does not take an order. Only for the person: it is never logged.
fn error_message(text: &str) -> Option<String> {
    let json = serde_json::from_str::<Value>(text).ok();
    let json = json.and_then(|e| e["Error"]["message"].as_str().map(str::to_owned));
    let xml = || {
        Some(
            text.split_once("<message>")?
                .1
                .split_once("</message>")?
                .0
                .to_owned(),
        )
    };
    let message = json.or_else(xml)?;
    let message: String = message.trim().chars().take(400).collect();
    Some(message).filter(|m| !m.is_empty())
}

fn last_four(number: &str) -> String {
    let start = number.char_indices().rev().nth(3).map_or(0, |(i, _)| i);
    number[start..].into()
}

// What E*TRADE sends. Everything that is not needed here is left out.

#[derive(Deserialize)]
struct AccountList {
    #[serde(rename = "AccountListResponse")]
    response: AccountListResponse,
}

#[derive(Deserialize)]
struct AccountListResponse {
    #[serde(rename = "Accounts")]
    accounts: RawAccounts,
}

#[derive(Deserialize)]
struct RawAccounts {
    #[serde(rename = "Account", default)]
    account: Vec<RawAccount>,
}

#[derive(Deserialize)]
struct RawAccount {
    #[serde(rename = "accountId")]
    id: String,
    #[serde(rename = "accountIdKey")]
    key: String,
    #[serde(rename = "accountName")]
    name: Option<String>,
    #[serde(rename = "accountDesc")]
    description: Option<String>,
    #[serde(rename = "accountStatus")]
    status: String,
    #[serde(rename = "institutionType")]
    institution: String,
    #[serde(rename = "accountType")]
    kind: Option<String>,
    #[serde(rename = "accountMode")]
    mode: Option<String>,
}

#[derive(Deserialize)]
struct Balance {
    #[serde(rename = "BalanceResponse")]
    response: BalanceResponse,
}

#[derive(Deserialize)]
struct BalanceResponse {
    #[serde(rename = "Computed", default)]
    computed: Computed,
}

#[derive(Default, Deserialize)]
struct Computed {
    #[serde(rename = "netCash")]
    net_cash: Option<f64>,
    #[serde(rename = "RealTimeValues")]
    real_time: Option<RealTimeValues>,
}

#[derive(Deserialize)]
struct RealTimeValues {
    #[serde(rename = "totalAccountValue")]
    total: Option<f64>,
}

#[derive(Deserialize)]
struct EventList {
    #[serde(rename = "TransactionListResponse")]
    response: EventListResponse,
}

#[derive(Deserialize)]
struct EventListResponse {
    #[serde(rename = "Transaction", default)]
    events: OneOrMany<RawEvent>,
    marker: Option<String>,
    #[serde(rename = "moreTransactions")]
    more: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawEvent {
    transaction_id: Value,
    transaction_date: i64,
    amount: Option<f64>,
    transaction_type: Option<String>,
    #[serde(alias = "Brokerage")]
    brokerage: Option<RawBrokerage>,
}

#[derive(Deserialize)]
struct RawBrokerage {
    #[serde(alias = "Product")]
    product: Option<Value>,
    quantity: Option<f64>,
    price: Option<f64>,
}

impl RawEvent {
    fn event(self) -> Option<Event> {
        let details = self.brokerage;
        let symbol = details.as_ref().and_then(|d| d.product.as_ref());
        let text = |name: &str| symbol.and_then(|p| p[name].as_str()).map(str::trim);
        let is_share = text("securityType").is_none_or(|t| t.is_empty() || t == "EQ");
        let symbol = text("symbol");
        Some(Event {
            is_share,
            id: match self.transaction_id {
                Value::String(id) => id,
                Value::Number(id) => id.to_string(),
                _ => return None,
            },
            at: self.transaction_date,
            kind: self.transaction_type.unwrap_or_default(),
            symbol: symbol.filter(|s| !s.is_empty()).map(str::to_owned),
            quantity: details.as_ref().and_then(|d| d.quantity).unwrap_or(0.0),
            price: details.as_ref().and_then(|d| d.price).unwrap_or(0.0),
            amount: self.amount.unwrap_or(0.0),
        })
    }
}

#[derive(Deserialize)]
struct Portfolio {
    #[serde(rename = "PortfolioResponse")]
    response: PortfolioResponse,
}

#[derive(Deserialize)]
struct PortfolioResponse {
    #[serde(rename = "AccountPortfolio", default)]
    parts: Vec<AccountPortfolio>,
}

#[derive(Deserialize)]
struct AccountPortfolio {
    #[serde(rename = "Position", default)]
    positions: Vec<RawPosition>,
    /// The description names it `totalNoOfPages`, and the example `totalPages`.
    #[serde(rename = "totalPages", alias = "totalNoOfPages")]
    pages: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawPosition {
    #[serde(rename = "positionId")]
    id: i64,
    #[serde(rename = "Product")]
    product: Product,
    symbol_description: Option<String>,
    quantity: f64,
    market_value: Option<f64>,
    days_gain: Option<f64>,
    total_cost: Option<f64>,
    total_gain: Option<f64>,
    date_acquired: Option<i64>,
    #[serde(rename = "Quick")]
    quick: Option<Quick>,
    #[serde(rename = "positionLot", alias = "PositionLot", default)]
    lots: OneOrMany<RawLot>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Product {
    symbol: String,
    security_type: Option<String>,
    security_sub_type: Option<String>,
    call_put: Option<String>,
    expiry_year: Option<i32>,
    expiry_month: Option<u32>,
    expiry_day: Option<u32>,
    strike_price: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Quick {
    last_trade: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawLot {
    acquired_date: Option<i64>,
    remaining_qty: Option<f64>,
    total_cost: Option<f64>,
    total_gain: Option<f64>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany<T> {
    Many(Vec<T>),
    One(T),
}

impl<T> Default for OneOrMany<T> {
    fn default() -> Self {
        Self::Many(vec![])
    }
}

impl<T> From<OneOrMany<T>> for Vec<T> {
    fn from(some: OneOrMany<T>) -> Self {
        match some {
            OneOrMany::Many(all) => all,
            OneOrMany::One(one) => vec![one],
        }
    }
}

/// E*TRADE counts milliseconds until midnight in New York. Without a date it sends one before 1970.
fn day(milliseconds: i64) -> Option<NaiveDate> {
    let time = DateTime::from_timestamp_millis(milliseconds).filter(|_| milliseconds > 0)?;
    Some(time.with_timezone(&New_York).date_naive())
}

impl Product {
    fn kind(&self) -> Kind {
        let sub = self.security_sub_type.as_deref().unwrap_or_default();
        match self.security_type.as_deref() {
            Some("OPTN") => Kind::Option,
            Some("EQ") if ["ETF", "FUND"].iter().any(|f| sub.contains(f)) => Kind::Fund,
            Some("EQ") => Kind::Stock,
            _ => Kind::Other,
        }
    }

    fn terms(&self) -> Option<Terms> {
        let (year, month, day) = (self.expiry_year?, self.expiry_month?, self.expiry_day?);
        Some(Terms {
            call: match self.call_put.as_deref()? {
                "CALL" => true,
                "PUT" => false,
                _ => return None,
            },
            strike: self.strike_price?,
            // Two digits are of this century.
            expires: NaiveDate::from_ymd_opt(
                if year < 100 { 2000 + year } else { year },
                month,
                day,
            )?,
        })
    }
}

impl From<RawPosition> for Position {
    fn from(raw: RawPosition) -> Self {
        let mut kind = raw.product.kind();
        let option = raw.product.terms().filter(|_| kind == Kind::Option);
        if kind == Kind::Option && option.is_none() {
            // Nobody could say which one to sell.
            kind = Kind::Other;
        }
        // An option has the symbol of its stock. Only the description tells them apart.
        let is_option = raw.product.security_type.as_deref() == Some("OPTN");
        let described = raw
            .symbol_description
            .filter(|d| is_option && !d.trim().is_empty());
        // E*TRADE reports a cost of 0 when it has none, and then calls the whole value a gain.
        let cost = raw.total_cost.filter(|cost| *cost != 0.0);
        let gain = raw.total_gain.filter(|_| cost.is_some());
        let mut lots: Vec<Lot> = Vec::from(raw.lots)
            .into_iter()
            .filter_map(|lot| {
                Some(Lot {
                    bought: day(lot.acquired_date?)?,
                    quantity: lot.remaining_qty?,
                    gain: lot
                        .total_gain
                        .filter(|_| lot.total_cost.is_some_and(|c| c != 0.0)),
                })
            })
            .collect();
        if lots.is_empty() {
            let (bought, quantity) = (raw.date_acquired.and_then(day), raw.quantity);
            lots.extend(bought.map(|bought| Lot {
                bought,
                quantity,
                gain,
            }));
        }
        lots.sort_by_key(|lot| lot.bought);
        Self {
            id: raw.id,
            name: described.unwrap_or_else(|| raw.product.symbol.clone()),
            symbol: raw.product.symbol,
            kind,
            option,
            quantity: raw.quantity,
            price: raw.quick.and_then(|q| q.last_trade),
            value: raw.market_value,
            day_gain: raw.days_gain,
            gain,
            cost,
            lots,
            stop: None,
            stops: vec![],
        }
    }
}

#[cfg(test)]
mod tests;
