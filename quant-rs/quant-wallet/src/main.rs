//! `quant-wallet` — trades one real wallet on Arbitrum.
//!
//! It holds the wallet's private key, so it is a program of its own, does little, and runs where
//! nobody else gets in. Every hour it asks one fixed rule how much of the wallet belongs in BTC and
//! in ETH, and swaps the difference on Uniswap for dollars or back. It also buys a breakout of one
//! of the two when the owner says so, and sells it at its stop. It takes no loans, and has no
//! function that sends money to another address.
//!
//! The owner may have positions on GMX, opened by hand. The program can make them smaller or safer
//! when the owner says so. If the owner allows it, the rule also bets on falling prices there, with
//! positions of its own that have as many dollars behind them as they are large.
//!
//! Without `--live` it only watches and says what it would do.

mod book;
mod chain;
mod gmx;
mod prices;
mod server;
mod trader;
mod uniswap;

use std::{path::PathBuf, sync::Arc};

use anyhow::{ensure, Context, Result};
use clap::Parser;
use k256::ecdsa::SigningKey;
use tokio::{
    net::TcpListener,
    signal::unix::{signal, SignalKind},
};
use tracing::info;

#[derive(Parser)]
#[command(name = "quant-wallet", version, about)]
struct Cli {
    /// File with the private key: 64 digits.
    #[arg(long, env = "WALLET_KEY_FILE", default_value = "/key/private-key")]
    key_file: PathBuf,

    /// File with the wallet's address. A key of another wallet is refused.
    #[arg(long, env = "WALLET_ADDRESS_FILE", default_value = "/key/address")]
    address_file: PathBuf,

    /// File with the token that the dashboard's server sends.
    #[arg(long, env = "WALLET_TOKEN_FILE", default_value = "/token/token")]
    token_file: PathBuf,

    /// What it has to remember.
    #[arg(long, env = "WALLET_DB_PATH", default_value = "/state/wallet.db")]
    db: PathBuf,

    /// Really trade.
    #[arg(long, env = "WALLET_LIVE")]
    live: bool,

    /// It sells everything and stops when the wallet is this far below its highest value.
    #[arg(long, env = "WALLET_LOSS_LIMIT", default_value = "0.25")]
    loss_limit: f64,

    /// Dollars that may go into a coin at once.
    #[arg(long, env = "WALLET_MOST_PER_BUY", default_value = "60")]
    most_per_buy: f64,

    /// Dollars that may go into coins within 24 hours.
    #[arg(long, env = "WALLET_MOST_PER_DAY", default_value = "100")]
    most_per_day: f64,

    #[arg(long, env = "WALLET_PORT", default_value = "8081")]
    port: u16,

    #[arg(long, env = "WALLET_METRICS_PORT", default_value = "9464")]
    metrics_port: u16,

    /// An Arbitrum node.
    #[arg(
        long,
        env = "ARBITRUM_RPC_URL",
        hide_env_values = true,
        default_value = "https://arb1.arbitrum.io/rpc"
    )]
    node: String,

    #[arg(long, env = "COINBASE_URL", default_value = prices::COINBASE)]
    coinbase: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let filter = tracing_subscriber::EnvFilter::try_from_default_env();
    tracing_subscriber::fmt()
        .with_env_filter(filter.unwrap_or_else(|_| "info".into()))
        .with_target(false)
        .init();

    ensure!(
        cli.loss_limit > 0.0 && cli.loss_limit < 1.0,
        "the loss limit is a share between 0 and 1"
    );
    let key = read_key(&std::fs::read_to_string(&cli.key_file).context("the file of the key")?)?;
    let address = std::fs::read_to_string(&cli.address_file).context("the file of the address")?;
    ensure!(
        chain::address_of(&key).to_string() == address.trim().to_lowercase(),
        "the key belongs to another wallet"
    );
    let token = std::fs::read_to_string(&cli.token_file).context("the file of the token")?;
    let token = token.trim();
    ensure!(token.len() >= 32, "the token is too short");

    let node = chain::Node::new(cli.node)?;
    trader::check_chain(&node).await?;
    let limits = trader::Limits {
        loss: cli.loss_limit,
        buy: cli.most_per_buy,
        buys_a_day: cli.most_per_day,
    };
    let book = book::Book::open(&cli.db)?;
    let coinbase = prices::Coinbase::new(cli.coinbase)?;
    let trader = trader::Trader::new(node, coinbase, key, limits, cli.live, book);
    let trader = Arc::new(trader);
    match cli.live {
        true => info!("trades the wallet {}, with real money", trader.me),
        false => info!("watches the wallet {} and signs nothing", trader.me),
    }

    let dashboard = TcpListener::bind(("0.0.0.0", cli.port)).await?;
    let monitoring = TcpListener::bind(("0.0.0.0", cli.metrics_port)).await?;
    // The first program of a container is only told to end, and has to listen for it. It may end at
    // any moment: what it sent is in its book.
    let mut end = signal(SignalKind::terminate())?;
    tokio::select! {
        _ = trader.run() => Ok(()),
        _ = end.recv() => {
            info!("ends, because it was told to");
            Ok(())
        }
        end = axum::serve(dashboard, server::app(trader.clone(), token)) => Ok(end?),
        end = axum::serve(monitoring, server::metrics(trader.clone())) => Ok(end?),
    }
}

/// Its errors never repeat what they were given.
fn read_key(text: &str) -> Result<SigningKey> {
    let bytes = chain::from_hex(text.trim());
    let key = bytes
        .ok()
        .and_then(|bytes| SigningKey::from_slice(&bytes).ok());
    key.context("the file of the key has no private key in it")
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_broken_key_is_not_repeated() {
        let broken = format!("0x{}", "f".repeat(64));
        let error = format!("{:#}", super::read_key(&broken).unwrap_err());
        assert!(!error.contains("fff"));
        assert!(super::read_key("").is_err());
    }
}
