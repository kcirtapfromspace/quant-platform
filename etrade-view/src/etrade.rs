//! A look at the owner's real accounts at E*TRADE.
//!
//! It only looks, and has to stay that way. Every request is a GET to one of the seven pages in
//! [`Page`], none of which can preview, place, change or cancel an order. That limit is only here:
//! E*TRADE has no key that can do less than another. Section 4.9 of its API Developer License
//! Agreement does not allow orders that a program generates, and wants a person's own instruction
//! for each order. So no strategy may ever be connected to this.
//!
//! E*TRADE wants a person to log in on its own page every day, and to bring back a code. The
//! password never comes near this program. What E*TRADE gives for the code is kept in memory only,
//! and is useless after midnight in New York.

use std::{
    collections::HashSet,
    path::Path,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use chrono::Utc;
use hmac::{Hmac, Mac};
use reqwest::{
    header::{HeaderValue, AUTHORIZATION},
    redirect::Policy,
    StatusCode, Url,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha1::Sha1;
use tokio::sync::Mutex;
use tracing::warn;

const ETRADE: &str = "https://api.etrade.com";
/// Only the person's browser opens this one.
const LOGIN_PAGE: &str = "https://us.etrade.com/e/t/etws/authorize";
/// E*TRADE forgets a login that is not finished within this time.
const TIME_TO_LOG_IN: Duration = Duration::from_secs(5 * 60);
/// Several looks within this time share one answer, also when it was an error.
const FRESH: Duration = Duration::from_secs(30);
const PATIENCE: Duration = Duration::from_secs(20);
const POSITIONS_A_PAGE: &str = "50";
const MOST_PAGES: u32 = 20;

/// What the page gets.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct View {
    pub logged_in: bool,
    /// When the accounts were like this, in milliseconds.
    pub updated_at: Option<i64>,
    /// Why there is nothing newer, if so.
    pub problem: Option<String>,
    pub accounts: Vec<Account>,
}

/// What E*TRADE does not say is `None`, never 0.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Account {
    pub name: String,
    /// The last four digits.
    pub number: String,
    pub value: Option<f64>,
    pub cash: Option<f64>,
    pub positions: Vec<Position>,
    /// Why the numbers and the positions of this account are missing, if so.
    pub problem: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Position {
    pub id: i64,
    pub symbol: String,
    /// Negative for a short position.
    pub quantity: f64,
    pub price: Option<f64>,
    pub value: Option<f64>,
    pub day_gain: Option<f64>,
    /// `None` also when E*TRADE does not know what the position cost.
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
    AccessToken { code: &'a str },
    RenewToken,
    RevokeToken,
    Accounts,
    Balance { account: &'a str },
    Portfolio { account: &'a str, page: u32 },
}

impl Page<'_> {
    fn path(&self) -> String {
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
            ],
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
    session: Mutex<Session>,
}

impl Etrade {
    /// Asks E*TRADE nothing before somebody logs in.
    pub fn new(keys: Keys) -> Result<Self> {
        Self::at(ETRADE, keys)
    }

    fn at(address: &str, keys: Keys) -> Result<Self> {
        let http = reqwest::Client::builder()
            // Not through the gateway for coins: a login must not come from another country.
            .no_proxy()
            .https_only(!cfg!(test))
            .redirect(Policy::none())
            .timeout(PATIENCE)
            .user_agent("account-view")
            .build()?;
        Ok(Self {
            http,
            address: address.into(),
            keys,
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
                Ok(session.view.clone())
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
        session.view.clone()
    }

    pub async fn view(&self) -> View {
        let mut session = self.session.lock().await;
        let old = |at: Instant| at.elapsed() >= FRESH;
        if session.token.is_some() && session.looked.is_none_or(old) {
            self.look(&mut session).await;
        }
        session.view.clone()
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
            Ok(accounts) => {
                session.view.accounts = accounts;
                session.view.updated_at = Some(Utc::now().timestamp_millis());
                session.view.problem = None;
            }
            Err(Trouble::NotAllowed) => {
                *session = Session::ended(Some("The login has ended. Log in again".into()));
            }
            Err(Trouble::Other(text)) => session.view.problem = Some(text),
        }
    }

    async fn accounts(&self, token: &Token) -> Result<Vec<Account>, Trouble> {
        let list: Option<AccountList> = self.read(Page::Accounts, token).await?;
        let list = list.map(|l| l.response.accounts.account);
        let mut accounts = Vec::new();
        for raw in list.unwrap_or_default() {
            if raw.status == "CLOSED" || raw.institution != "BROKERAGE" {
                continue;
            }
            let names = [raw.name, raw.description];
            let name = names.into_iter().flatten().find(|n| !n.trim().is_empty());
            let mut account = Account {
                name: name.unwrap_or_else(|| "Account".into()),
                number: last_four(&raw.id),
                value: None,
                cash: None,
                positions: vec![],
                problem: None,
            };
            match self.inside(&raw.key, token).await {
                Ok((computed, positions)) => {
                    account.value = computed.real_time.and_then(|r| r.total);
                    account.cash = computed.net_cash;
                    account.positions = positions;
                }
                Err(Trouble::NotAllowed) => return Err(Trouble::NotAllowed),
                // One account that E*TRADE cannot show must not hide the others.
                Err(Trouble::Other(text)) => account.problem = Some(text),
            }
            accounts.push(account);
        }
        // When all of them fail, the last numbers are worth more than a list of errors.
        let mut problems = accounts.iter().map(|a| a.problem.clone());
        match problems.next().flatten() {
            Some(first) if problems.all(|p| p.is_some()) => Err(Trouble::Other(first)),
            _ => Ok(accounts),
        }
    }

    async fn inside(
        &self,
        account: &str,
        token: &Token,
    ) -> Result<(Computed, Vec<Position>), Trouble> {
        let balance: Option<Balance> = self.read(Page::Balance { account }, token).await?;
        let computed = balance.map(|b| b.response.computed).unwrap_or_default();
        Ok((computed, self.positions(account, token).await?))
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
        let request = self.http.get(whole).header(AUTHORIZATION, header);
        let answer = request.send().await.map_err(silent)?;
        match answer.status() {
            StatusCode::OK => answer.text().await.map_err(silent),
            StatusCode::NO_CONTENT => Ok(String::new()),
            StatusCode::UNAUTHORIZED => Err(Trouble::NotAllowed),
            status => {
                let text = answer.text().await.unwrap_or_default();
                let code = error_code(&text).map_or(String::new(), |code| format!(", code {code}"));
                let status = status.as_u16();
                Err(other(format!("E*TRADE answered with error {status}{code}")))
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
        let signature = signature(address, &signed, &self.keys.secret, token_secret);
        oauth.push(("oauth_signature", signature));
        let parts = join(&oauth, ",", |name, value| format!("{name}=\"{value}\""));
        format!("OAuth realm=\"\",{parts}")
    }
}

fn refused(trouble: Trouble, not_allowed: &str) -> Refused {
    match trouble {
        Trouble::NotAllowed => Refused(not_allowed.into()),
        Trouble::Other(text) => Refused(text),
    }
}

/// The signature of a GET.
fn signature(address: &str, signed: &[(&str, String)], secret: &str, token_secret: &str) -> String {
    let mut pairs: Vec<_> = signed.iter().map(|(n, v)| (encode(n), encode(v))).collect();
    pairs.sort();
    let pairs: Vec<_> = pairs.iter().map(|(n, v)| format!("{n}={v}")).collect();
    let text = format!("GET&{}&{}", encode(address), encode(&pairs.join("&")));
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
    #[serde(rename = "Quick")]
    quick: Option<Quick>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Product {
    symbol: String,
    security_type: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Quick {
    last_trade: Option<f64>,
}

impl From<RawPosition> for Position {
    fn from(raw: RawPosition) -> Self {
        // An option has the symbol of its stock. Only the description tells them apart.
        let is_option = raw.product.security_type.as_deref() == Some("OPTN");
        let described = raw.symbol_description.filter(|_| is_option);
        // E*TRADE reports a cost of 0 when it has none, and then calls the whole value a gain.
        let cost_known = raw.total_cost.is_some_and(|cost| cost != 0.0);
        Self {
            id: raw.id,
            symbol: described.unwrap_or(raw.product.symbol),
            quantity: raw.quantity,
            price: raw.quick.and_then(|q| q.last_trade),
            value: raw.market_value,
            day_gain: raw.days_gain,
            gain: raw.total_gain.filter(|_| cost_known),
        }
    }
}

#[cfg(test)]
mod tests;
