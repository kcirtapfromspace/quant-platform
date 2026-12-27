//! Shows a real wallet on Arbitrum next to the paper account: what it holds and its positions on
//! GMX. It knows the public address only, so it can look and nothing else.

use std::{
    sync::{PoisonError, RwLock},
    time::Duration,
};

use anyhow::Result;
use chrono::Utc;
use serde::Serialize;
use tokio::time::sleep;
use tracing::warn;

use crate::{
    crypto::Side,
    gmx::{Gmx, Wallet},
};

const PAUSE: Duration = Duration::from_secs(60);
/// In milliseconds. After this long without an answer the dashboard says so.
const PATIENCE: i64 = 300_000;
const ETHER: &str = "82aF49447D8a07e3bd95BD0d56f35241523fBab1";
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
    pub symbol: String,
    pub side: Side,
    pub size: f64,
    pub entry_price: f64,
    pub price: f64,
    /// The collateral and the gain.
    pub value: f64,
    pub gain: f64,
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
        let mut found = vec![("ETH", ETHER, 18, gmx.ether(&self.wallet).await?)];
        for (symbol, token, decimals) in TOKENS {
            let amount = gmx.balance(&self.wallet, token, decimals).await?;
            found.push((symbol, token, decimals, amount));
        }
        let mut holdings = Vec::new();
        for (symbol, token, decimals, amount) in found {
            // A coin that is not there must not need a price either.
            if amount <= 0.0 {
                continue;
            }
            let value = amount * prices.of_token(token, decimals)?;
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
        let positions = gmx.positions(&self.wallet, &prices).await?;
        let positions: Vec<WalletPosition> = positions
            .into_iter()
            .map(|p| WalletPosition {
                symbol: p.symbol,
                side: if p.long { Side::Long } else { Side::Short },
                size: p.size,
                entry_price: p.entry_price,
                price: p.price,
                value: p.collateral + p.gain,
                gain: p.gain,
            })
            .collect();
        Ok(WalletView {
            address: self.wallet.to_string(),
            updated_at: Some(Utc::now().timestamp_millis()),
            problem: None,
            value: holdings.iter().map(|h| h.value).sum::<f64>()
                + positions.iter().map(|p| p.value).sum::<f64>(),
            holdings,
            positions,
        })
    }
}
