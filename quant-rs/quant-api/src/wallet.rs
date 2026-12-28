//! Shows a real wallet on Arbitrum next to the paper account: what it holds and its positions on
//! GMX. It knows the public address only, so it can look and nothing else.

use std::{
    collections::BTreeMap,
    sync::{PoisonError, RwLock},
    time::Duration,
};

use anyhow::Result;
use chrono::Utc;
use serde::Serialize;
use serde_json::Value;
use tokio::time::sleep;
use tracing::warn;

use crate::{
    balances::{Exposure, Seen, SeenPosition, SeenToken},
    crypto::Side,
    gmx::{Exit, ExitKind, Gmx, Wallet},
    trader::TraderView,
};

const PAUSE: Duration = Duration::from_secs(60);
/// In milliseconds. After this long without an answer the dashboard says so.
const PATIENCE: i64 = 300_000;
const ETHER: &str = "82aF49447D8a07e3bd95BD0d56f35241523fBab1";
/// The ones that are worth a dollar, so they are no bet on anything.
const DOLLARS: [&str; 3] = ["USDC", "USDC.e", "USDT"];
const TOKENS: [(&str, &str, i32); 6] = [
    ("USDC", "af88d065e77c8cC2239327C5EDb3A432268e5831", 6),
    ("USDC.e", "FF970A61A04b1cA14834A43f5dE4533eBDDB5CC8", 6),
    ("USDT", "Fd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9", 6),
    ("WETH", ETHER, 18),
    ("WBTC", "2f2a2543B76A4166549F7aaB2e75Bef0aefC5B0f", 8),
    ("ARB", "912CE59144191C1204E64559FE8253a0e49E6548", 18),
];

/// Real money. Times are in milliseconds.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WalletView {
    pub address: String,
    pub updated_at: Option<i64>,
    /// Why the values are old, if they are.
    pub problem: Option<String>,
    /// Everything below together.
    pub value: f64,
    pub holdings: Vec<Holding>,
    pub positions: Vec<WalletPosition>,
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

/// The coin that a token stands for.
fn coin(token: &str) -> &str {
    match token {
        "WBTC" => "BTC",
        "WETH" => "ETH",
        other => other,
    }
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
            if !DOLLARS.contains(&held.symbol) {
                let (amount, value) = coins.entry(coin(held.symbol)).or_default();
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
    pub amount: f64,
    pub value: f64,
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

pub struct Watcher {
    wallet: Wallet,
    started: i64,
    view: RwLock<WalletView>,
}

impl Watcher {
    pub fn new(wallet: Wallet) -> Self {
        let view = WalletView {
            address: wallet.to_string(),
            updated_at: None,
            problem: None,
            value: 0.0,
            holdings: Vec::new(),
            positions: Vec::new(),
            waiting: 0.0,
            exposure: None,
            priced_at: 0,
            seen: None,
            guards: Vec::new(),
        };
        Self {
            wallet,
            started: Utc::now().timestamp_millis(),
            view: RwLock::new(view),
        }
    }

    pub fn view(&self) -> WalletView {
        let view = self.view.read().unwrap_or_else(PoisonError::into_inner);
        let mut view = view.clone();
        let last = view.updated_at.unwrap_or(self.started);
        if Utc::now().timestamp_millis() - last > PATIENCE {
            view.problem = Some("The Arbitrum node or GMX does not answer".into());
        }
        view
    }

    /// Looks at the wallet once a minute, for as long as the server runs.
    pub async fn watch(&self, gmx: &Gmx) {
        let mut told = false;
        loop {
            match self.look(gmx).await {
                Ok(view) => {
                    *self.view.write().unwrap_or_else(PoisonError::into_inner) = view;
                    told = false;
                }
                Err(error) if !told => {
                    warn!("no news of the wallet: {error:#}");
                    told = true;
                }
                Err(_) => {}
            }
            sleep(PAUSE).await;
        }
    }

    async fn look(&self, gmx: &Gmx) -> Result<WalletView> {
        let prices = gmx.prices().await?;
        // All of it at one block, so money on its way into a position is not missing.
        let block = gmx.block().await?;
        let mut found = vec![("ETH", ETHER, 18, gmx.ether(&self.wallet, &block).await?)];
        for (symbol, token, decimals) in TOKENS {
            let amount = gmx.balance(&self.wallet, token, decimals, &block).await?;
            found.push((symbol, token, decimals, amount));
        }
        let mut holdings = Vec::new();
        let mut seen = Seen::default();
        for (symbol, token, decimals, amount) in found {
            // A coin that is not there must not need a price either.
            let price = match prices.of_token(token, decimals) {
                Ok(price) => price,
                Err(_) if amount <= 0.0 => 0.0,
                Err(error) => return Err(error),
            };
            seen.tokens.push(SeenToken {
                name: symbol.into(),
                amount,
                price,
            });
            let value = amount * price;
            // Remains of less than a cent are not worth a line.
            if value >= 0.01 {
                holdings.push(Holding {
                    symbol,
                    amount,
                    value,
                });
            }
        }
        holdings.sort_by(|a, b| b.value.total_cmp(&a.value));
        let at_gmx = gmx.owned(&self.wallet, &prices, &block).await?;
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
        Ok(WalletView {
            address: self.wallet.to_string(),
            updated_at: Some(Utc::now().timestamp_millis()),
            problem: None,
            value: holdings.iter().map(|h| h.value).sum::<f64>()
                + positions.iter().map(|p| p.value).sum::<f64>()
                + at_gmx.waiting,
            holdings,
            positions,
            waiting: at_gmx.waiting,
            exposure: None,
            priced_at: prices.measured_at()?,
            seen: Some(seen),
            guards: Vec::new(),
        })
    }
}
