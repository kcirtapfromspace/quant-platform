//! Shows real wallets next to the play money: what they hold, and their positions on GMX. One of
//! them can be the wallet that the trading program uses, and a person connects the others. All that
//! is known of them is their public address, so this server can look and nothing else.
//!
//! The addresses tell who has how much. They are in a file of this server, are shown to those who
//! may see the dashboard, and are in no log, no monitoring figure and no alert.

mod store;

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock},
    time::Duration,
};

use anyhow::Result;
use chrono::Utc;
use serde::Serialize;
use serde_json::Value;
use tokio::{sync::Notify, time::timeout};
use tracing::warn;

use crate::{
    balances::{Exposure, Seen, SeenPosition, SeenToken},
    crypto::Side,
    error::ApiError,
    gmx::{Exit, ExitKind, Gmx, Prices},
    networks::{self, Coin, Network, State, ARBITRUM, ETH, OTHERS},
    node::{Block, Node, Wallet},
    trader::TraderView,
};
use store::{Entry, Store};

/// The wallet of the trading program. All others begin with it too, and so do the names of their
/// accounts in the history.
pub const PROGRAMS: &str = "wallet";
/// How many a person can connect. All of them are asked about once a minute.
const MOST: usize = 20;
const LONGEST_NAME: usize = 40;

const PAUSE: Duration = Duration::from_secs(60);
/// In milliseconds. After this long without an answer the dashboard says so.
const PATIENCE: i64 = 300_000;
/// Real money. Times are in milliseconds.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WalletView {
    /// Also the name of its account in the history.
    pub id: String,
    pub name: String,
    /// Where it is in the order that the person chose.
    pub place: usize,
    pub address: String,
    pub updated_at: Option<i64>,
    /// Why the values are old, if they are.
    pub problem: Option<String>,
    /// Everything below together.
    pub value: f64,
    pub holdings: Vec<Holding>,
    pub positions: Vec<WalletPosition>,
    /// The value has what is on these, and nothing else.
    pub networks: Vec<Part>,
    /// Dollars that GMX keeps for orders that are not carried out yet.
    pub waiting: f64,
    /// Missing while nobody knows which coins have a stop.
    pub exposure: Option<Exposure>,
    /// How old the prices are, by GMX's own account.
    #[serde(skip)]
    pub priced_at: i64,
    /// All of it once more, to find out what the owner moves.
    #[serde(skip)]
    pub seen: Option<Seen>,
    /// The stops of coins that the trading program bought.
    #[serde(skip)]
    guards: Vec<Guard>,
}

/// Coins that the trading program sells at a price.
#[derive(Clone, Debug, PartialEq)]
struct Guard {
    id: String,
    symbol: String,
    coins: f64,
    stop: f64,
}

impl Guard {
    /// The open breakouts of the trader's report. None if it says something that is not understood.
    fn read(report: &Value) -> Option<Vec<Self>> {
        let Some(moments) = report["moments"].as_array() else {
            return Some(Vec::new());
        };
        let open = moments.iter().filter(|moment| moment["state"] == "open");
        open.map(|moment| {
            let symbol = moment["symbol"].as_str()?;
            Some(Self {
                id: format!("{symbol}-{}", moment["hour"].as_i64()?),
                symbol: symbol.into(),
                coins: moment["paid"].as_f64()? / moment["entry"].as_f64()?,
                stop: moment["stop"].as_f64()?,
            })
        })
        .collect()
    }
}

/// A network, and whether it is in the value.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Part {
    pub key: &'static str,
    pub name: &'static str,
    pub state: State,
}

impl WalletView {
    /// Adds what is known about stops: those of positions wait at GMX, and those of coins are with
    /// the program that trades the wallet. `trader` is missing for a wallet that nothing trades.
    pub fn with_risk(mut self, trader: Option<&TraderView>) -> Self {
        let guards = match trader {
            None => Some(Vec::new()),
            Some(trader) => (trader.report.as_ref())
                .filter(|_| trader.silence.is_none())
                .and_then(Guard::read),
        };
        if let (Some(guards), Some(_)) = (guards, self.updated_at) {
            self.exposure = Some(self.expose(&guards));
            self.guards = guards;
        }
        self
    }

    fn expose(&self, guards: &[Guard]) -> Exposure {
        let mut exposure = Exposure::default();
        let mut coins: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
        for held in &self.holdings {
            if !held.coin.dollar {
                let (amount, value) = coins.entry(held.coin.symbol).or_default();
                *amount += held.amount;
                *value += held.value;
            }
        }
        for (symbol, (amount, value)) in coins {
            let price = value / amount;
            let mut open = amount;
            for guard in guards.iter().filter(|guard| guard.symbol == symbol) {
                let guarded = guard.coins.min(open);
                open -= guarded;
                let lost = guarded * (price - guard.stop);
                exposure.add(Side::Long, guarded * price, Some(lost));
            }
            exposure.add(Side::Long, open * price, None);
        }
        for position in &self.positions {
            let coins = position.size / position.entry_price;
            let mut open = 1.0;
            for stop in position.stops() {
                let part = stop.share.min(open);
                open -= part;
                let fall = match position.side {
                    Side::Long => position.price - stop.price,
                    Side::Short => stop.price - position.price,
                };
                // GMX takes no more than what is in the position.
                let lost = part * (coins * fall).min(position.value);
                exposure.add(position.side, part * coins * position.price, Some(lost));
            }
            exposure.add(position.side, open * coins * position.price, None);
        }
        exposure
    }

    /// The price of every stop, by the id of its position.
    pub fn stops(&self) -> Vec<(String, f64)> {
        let positions = (self.positions.iter())
            .filter_map(|position| Some((position.id.clone(), position.stops().next()?.price)));
        let coins = self.guards.iter().map(|g| (g.id.clone(), g.stop));
        positions.chain(coins).collect()
    }
}

impl WalletPosition {
    fn stops(&self) -> impl Iterator<Item = &Exit> {
        (self.exits.iter()).filter(|exit| exit.kind == ExitKind::Stop)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Holding {
    pub symbol: &'static str,
    /// The key of the network that it is on.
    pub network: &'static str,
    pub amount: f64,
    pub price: f64,
    /// Over 24 hours, as a fraction.
    pub day_change: Option<f64>,
    pub value: f64,
    #[serde(skip)]
    coin: &'static Coin,
}

/// Without funding, borrowing and the fee of closing it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WalletPosition {
    pub id: String,
    pub symbol: String,
    pub side: Side,
    pub size: f64,
    pub entry_price: f64,
    pub price: f64,
    /// The collateral and the gain.
    pub value: f64,
    pub gain: f64,
    /// When it was opened, or added to for the last time.
    pub opened_at: i64,
    /// What waits at GMX to close it.
    pub exits: Vec<Exit>,
}

// ── Looking ───────────────────────────────────────────────────────────────────

/// What there is of a token, also when it is nothing.
#[derive(Clone, Debug)]
struct Found {
    symbol: &'static str,
    coin: &'static Coin,
    amount: f64,
}

/// Asks for ETH and for every token of a network in one question.
async fn count(node: &Node, network: &Network, wallet: &Wallet, at: &Block) -> Result<Vec<Found>> {
    let tokens = network.tokens.iter().map(|t| (t.address, t.decimals));
    let amounts = node.balances(wallet, tokens, at).await?;
    let ether = std::iter::once((ETH.symbol, &ETH));
    let tokens = ether.chain(network.tokens.iter().map(|t| (t.symbol, t.coin)));
    let found = tokens.zip(amounts).map(|((symbol, coin), amount)| Found {
        symbol,
        coin,
        amount,
    });
    Ok(found.collect())
}

/// What is the same for all wallets that are looked at together.
struct Round {
    prices: Prices,
    changes: HashMap<String, f64>,
    /// Of Arbitrum. All of a wallet is looked at in one block, so money on its way into a position
    /// is not missing.
    block: Block,
}

/// A network that is on, next to Arbitrum.
struct Further {
    network: &'static Network,
    node: Node,
}

struct Watched {
    id: String,
    wallet: Wallet,
    name: RwLock<String>,
    started: i64,
    view: RwLock<Option<WalletView>>,
    /// The last answers of the further networks, and when they came.
    answers: Mutex<HashMap<&'static str, (i64, Vec<Found>)>>,
}

impl Watched {
    fn new(id: String, wallet: Wallet, name: String) -> Self {
        Self {
            id,
            wallet,
            name: RwLock::new(name),
            started: now(),
            view: RwLock::default(),
            answers: Mutex::default(),
        }
    }

    fn view(&self, place: usize, further: &[Further]) -> WalletView {
        let view = self.view.read().unwrap_or_else(PoisonError::into_inner);
        let mut view = view.clone().unwrap_or_else(|| self.empty(further));
        view.name = (self.name.read().unwrap_or_else(PoisonError::into_inner)).clone();
        view.place = place;
        if now() - view.updated_at.unwrap_or(self.started) > PATIENCE {
            view.problem = Some("The Arbitrum node or GMX does not answer".into());
        }
        view
    }

    fn empty(&self, further: &[Further]) -> WalletView {
        WalletView {
            id: self.id.clone(),
            name: String::new(),
            place: 0,
            address: self.wallet.to_string(),
            updated_at: None,
            problem: None,
            value: 0.0,
            holdings: Vec::new(),
            positions: Vec::new(),
            networks: parts(further, |_| State::Counted),
            waiting: 0.0,
            exposure: None,
            priced_at: 0,
            seen: None,
            guards: Vec::new(),
        }
    }

    async fn look(&self, gmx: &Gmx, further: &[Further], round: &Round) -> Result<()> {
        let mut found = vec![(
            &ARBITRUM,
            count(&gmx.node, &ARBITRUM, &self.wallet, &round.block).await?,
        )];
        // Whether all of it is from now. The history gets no line with anything older.
        let mut whole = true;
        for Further { network, node } in further {
            let answer = count(node, network, &self.wallet, &Block::newest()).await;
            let mut answers = self.answers.lock().unwrap_or_else(PoisonError::into_inner);
            match answer {
                Ok(answer) => {
                    answers.insert(network.key, (now(), answer));
                }
                Err(_) => whole = false,
            }
            // One question without an answer is no news.
            if let Some((_, answer)) = answers
                .get(network.key)
                .filter(|(at, _)| now() - at < PATIENCE)
            {
                found.push((network, answer.clone()));
            }
        }
        let state = |network: &Network| match found.iter().any(|(one, _)| one.key == network.key) {
            true => State::Counted,
            false => State::Silent,
        };
        let networks = parts(further, state);
        let mut holdings = Vec::new();
        let mut seen = Seen::default();
        for (network, found) in &found {
            for Found {
                symbol,
                coin,
                amount,
            } in found
            {
                let amount = *amount;
                // A coin that is not there must not need a price either.
                let price = match round.prices.of_token(coin.address, coin.decimals) {
                    Ok(price) => price,
                    Err(_) if amount <= 0.0 => 0.0,
                    Err(error) => return Err(error),
                };
                seen.tokens.push(SeenToken {
                    name: match network.key == ARBITRUM.key {
                        true => (*symbol).into(),
                        false => format!("{symbol} on {}", network.name),
                    },
                    amount,
                    price,
                });
                let value = amount * price;
                // Remains of less than a cent are not worth a line.
                if value >= 0.01 {
                    holdings.push(Holding {
                        symbol,
                        network: network.key,
                        amount,
                        price,
                        day_change: round.changes.get(coin.symbol).copied(),
                        value,
                        coin,
                    });
                }
            }
        }
        holdings.sort_by(|a, b| b.value.total_cmp(&a.value));
        let at_gmx = gmx.owned(&self.wallet, &round.prices, &round.block).await?;
        let mut positions = Vec::new();
        for owned in at_gmx.positions {
            seen.positions.push(SeenPosition {
                id: owned.id.clone(),
                long: owned.long,
                size: owned.size,
                entry: owned.entry_price,
                price: owned.price,
                deposit: owned.deposit,
                deposit_price: owned.deposit_price,
            });
            positions.push(WalletPosition {
                id: owned.id,
                symbol: owned.symbol,
                side: if owned.long { Side::Long } else { Side::Short },
                size: owned.size,
                entry_price: owned.entry_price,
                price: owned.price,
                value: owned.deposit * owned.deposit_price + owned.gain,
                gain: owned.gain,
                opened_at: owned.opened_at,
                exits: owned.exits,
            });
        }
        seen.waiting = at_gmx.waiting;
        let view = WalletView {
            updated_at: Some(now()),
            value: holdings.iter().map(|h| h.value).sum::<f64>()
                + positions.iter().map(|p| p.value).sum::<f64>()
                + at_gmx.waiting,
            holdings,
            positions,
            networks,
            waiting: at_gmx.waiting,
            priced_at: round.prices.measured_at()?,
            seen: whole.then_some(seen),
            ..self.empty(further)
        };
        *self.view.write().unwrap_or_else(PoisonError::into_inner) = Some(view);
        Ok(())
    }
}

/// Every network that this server knows. `state` tells about those that are on.
fn parts(further: &[Further], state: impl Fn(&Network) -> State) -> Vec<Part> {
    let part = |network: &'static Network, state| Part {
        key: network.key,
        name: network.name,
        state,
    };
    let others = OTHERS.iter().map(|network| {
        let on = further.iter().any(|one| one.network.key == network.key);
        part(network, if on { state(network) } else { State::Off })
    });
    std::iter::once(part(&ARBITRUM, state(&ARBITRUM)))
        .chain(others)
        .collect()
}

fn now() -> i64 {
    Utc::now().timestamp_millis()
}

// ── The list ──────────────────────────────────────────────────────────────────

/// All wallets of this server, in the order that the person chose.
pub struct Wallets {
    store: Mutex<Store>,
    watched: RwLock<Vec<Arc<Watched>>>,
    further: Vec<Further>,
    /// A new wallet is looked at without waiting for the minute.
    new: Notify,
}

fn refused(reason: impl Into<String>) -> ApiError {
    ApiError::Refused(reason.into())
}

fn proper(name: &str) -> Result<String, ApiError> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > LONGEST_NAME || name.contains(char::is_control) {
        return Err(refused(format!(
            "A name has 1 to {LONGEST_NAME} letters or digits"
        )));
    }
    Ok(name.into())
}

impl Wallets {
    /// `programs` is the wallet that the trading program uses. It is on the list too.
    pub fn open(path: &Path, programs: Option<Wallet>, on: &[networks::On]) -> Result<Self> {
        let store = Store::open(path)?;
        let is_listed = |entry: &Entry| entry.id == PROGRAMS;
        if programs.is_some() && !store.all()?.iter().any(is_listed) {
            store.add(&Entry {
                id: PROGRAMS.into(),
                address: None,
                name: "Trading wallet".into(),
            })?;
        }
        let mut watched = Vec::new();
        for Entry { id, address, name } in store.all()? {
            // The address of the program's wallet is a setting, so it is not in the file.
            // Nor is it listed twice, if it was connected before it became the program's.
            let address = if id == PROGRAMS {
                programs.clone()
            } else {
                address.filter(|address| programs.as_ref() != Some(address))
            };
            if let Some(address) = address {
                watched.push(Arc::new(Watched::new(id, address, name)));
            }
        }
        let further = on.iter().map(|on| {
            Ok(Further {
                network: on.network,
                node: on.node()?,
            })
        });
        Ok(Self {
            store: Mutex::new(store),
            watched: RwLock::new(watched),
            further: further.collect::<Result<_>>()?,
            new: Notify::new(),
        })
    }

    fn list(&self) -> Vec<Arc<Watched>> {
        let watched = self.watched.read().unwrap_or_else(PoisonError::into_inner);
        watched.clone()
    }

    fn change_list(&self, change: impl FnOnce(&mut Vec<Arc<Watched>>)) {
        change(&mut self.watched.write().unwrap_or_else(PoisonError::into_inner));
    }

    fn store(&self) -> MutexGuard<'_, Store> {
        self.store.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The program's wallet, and then the ones that the person connected.
    pub fn views(&self) -> (Option<WalletView>, Vec<WalletView>) {
        let views = self.list().into_iter().enumerate();
        let views = views.map(|(place, one)| one.view(place, &self.further));
        let (mut programs, others): (Vec<_>, _) = views.partition(|view| view.id == PROGRAMS);
        (programs.pop(), others)
    }

    /// Looks at every wallet once a minute, for as long as the server runs.
    pub async fn watch(&self, gmx: &Gmx) {
        let mut told = false;
        loop {
            match self.look(gmx).await {
                Ok(()) => told = false,
                Err(error) if !told => {
                    warn!("no news of a wallet: {error:#}");
                    told = true;
                }
                Err(_) => {}
            }
            // Whether the time is over or somebody connected a wallet: look again.
            let _ = timeout(PAUSE, self.new.notified()).await;
        }
    }

    async fn look(&self, gmx: &Gmx) -> Result<()> {
        let mut list = self.list();
        if list.is_empty() {
            return Ok(());
        }
        let round = Round {
            prices: gmx.prices().await?,
            // They are for looking at only.
            changes: gmx.day_changes().await.unwrap_or_default(),
            block: gmx.node.block().await?,
        };
        // A new wallet is empty until it is looked at, so it comes first.
        list.sort_by_key(|one| {
            let view = one.view.read().unwrap_or_else(PoisonError::into_inner);
            view.is_some()
        });
        let mut trouble = Ok(());
        for one in list {
            // Trouble with one of them is no reason to leave the others alone.
            trouble = one.look(gmx, &self.further, &round).await.and(trouble);
        }
        trouble
    }

    /// Adds a wallet to look at.
    pub fn connect(&self, address: &str, name: &str) -> Result<(), ApiError> {
        let wallet = Wallet::checked(address).map_err(|error| {
            // Without what was pasted: it can be a key.
            refused(format!(
                "It cannot be connected: {error}. Never paste a key or a recovery phrase"
            ))
        })?;
        let store = self.store();
        let list = self.list();
        if let Some(same) = list.iter().find(|one| one.wallet == wallet) {
            let name = same.name.read().unwrap_or_else(PoisonError::into_inner);
            return Err(refused(format!("You already have this wallet, as {name}")));
        }
        if list.iter().filter(|one| one.id != PROGRAMS).count() >= MOST {
            return Err(refused(format!("You can connect at most {MOST} wallets")));
        }
        let name = proper(name)?;
        let id = store.earlier(&wallet)?;
        let entry = Entry {
            id: id.unwrap_or_else(|| format!("{PROGRAMS}-{}", now())),
            address: Some(wallet.clone()),
            name: name.clone(),
        };
        store.add(&entry)?;
        self.change_list(|list| list.push(Arc::new(Watched::new(entry.id, wallet, name))));
        self.new.notify_one();
        Ok(())
    }

    pub fn has(&self, id: &str) -> bool {
        self.list().iter().any(|one| one.id == id)
    }

    fn known(&self, id: &str) -> Result<Arc<Watched>, ApiError> {
        let found = self.list().into_iter().find(|one| one.id == id);
        found.ok_or_else(|| ApiError::NotFound("There is no such wallet".into()))
    }

    pub fn rename(&self, id: &str, name: &str) -> Result<(), ApiError> {
        let (one, name) = (self.known(id)?, proper(name)?);
        self.store().rename(id, &name)?;
        *one.name.write().unwrap_or_else(PoisonError::into_inner) = name;
        Ok(())
    }

    /// `ids` has every wallet, in the new order.
    pub fn arrange(&self, ids: &[String]) -> Result<(), ApiError> {
        let mut store = self.store();
        let mut list = self.list();
        let place = |one: &Arc<Watched>| ids.iter().position(|id| *id == one.id);
        if ids.len() != list.len() || !list.iter().all(|one| place(one).is_some()) {
            return Err(refused("The list has changed. Load the page again"));
        }
        list.sort_by_key(place);
        store.arrange(ids)?;
        self.change_list(|old| *old = list);
        Ok(())
    }

    /// Takes a wallet off the list. Its history is the matter of the caller.
    pub fn remove(&self, id: &str, keep_history: bool) -> Result<(), ApiError> {
        if id == PROGRAMS {
            return Err(refused(
                "The trading program uses this wallet, so it stays on the list",
            ));
        }
        let store = self.store();
        self.known(id)?;
        store.remove(id, keep_history.then(now))?;
        self.change_list(|list| list.retain(|one| one.id != id));
        Ok(())
    }
}
