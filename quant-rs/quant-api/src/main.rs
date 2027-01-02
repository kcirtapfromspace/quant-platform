//! `quant-api` binary — start the REST + WebSocket API server.
//!
//! ```
//! quant-api --db market.ddb --port 8080
//! quant-api --db market.ddb --oms-db quant_oms.db --port 8080
//! ```
//!
//! `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` of a paper account add that account and live prices.

use anyhow::Context;
use clap::{Parser, ValueEnum};
use tracing_subscriber::EnvFilter;

/// Where something comes from that this server may ask another one for.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Source {
    Off,
    /// From there itself, without a proxy.
    Direct,
}

#[derive(Parser)]
#[command(
    name = "quant-api",
    version,
    about = "Quant REST + WebSocket API server"
)]
struct Cli {
    /// Path to the DuckDB market data file.
    #[arg(long, env = "QUANT_DB_PATH", default_value = "/data/quant.duckdb")]
    db: String,

    /// Path to the SQLite OMS state file (enables order/position endpoints).
    #[arg(long, env = "OMS_DB_PATH")]
    oms_db: Option<String>,

    /// Port to listen on.
    #[arg(long, env = "PORT", default_value = "8080")]
    port: u16,

    /// Prometheus textfile written by `quant run once`.
    #[arg(long, env = "METRICS_PATH", default_value = "/data/metrics.prom")]
    metrics_file: String,

    /// Directory containing backtest result sub-folders.
    #[arg(
        long,
        env = "BACKTEST_RESULTS_DIR",
        default_value = "/data/backtest-results"
    )]
    backtest_results_dir: String,

    /// Port for the monitoring figures at /metrics. They need no key; without a port there are none.
    #[arg(long, env = "QUANT_METRICS_PORT")]
    metrics_port: Option<u16>,

    /// SQLite file of the paper account for crypto. Without it there is no such account.
    #[arg(long, env = "CRYPTO_DB_PATH")]
    crypto_db: Option<std::path::PathBuf>,

    /// Dollars in a new paper account for crypto.
    #[arg(long, env = "CRYPTO_START", default_value = "25000")]
    crypto_start: f64,

    /// The highest leverage that the paper account for crypto allows.
    #[arg(long, env = "CRYPTO_MAX_LEVERAGE", default_value = "3")]
    crypto_max_leverage: f64,

    /// Dollars of play money for each crypto strategy that trades on its own. 0 means none does.
    #[arg(long, env = "CRYPTO_STRATEGY_START", default_value = "5000")]
    crypto_strategy_start: f64,

    /// A crypto strategy sells everything and stops when it is this far below its highest value.
    #[arg(long, env = "CRYPTO_STRATEGY_LOSS_LIMIT", default_value = "0.25")]
    crypto_strategy_loss_limit: f64,

    /// Public address of a real wallet to show next to that account. Nothing here can use its money.
    #[arg(long, env = "CRYPTO_WALLET", hide_env_values = true)]
    crypto_wallet: Option<String>,

    /// Networks on which wallets are looked at next to Arbitrum: "ethereum", "base", or both with a
    /// comma. The gateway for crypto traffic has to let the public nodes of `networks.rs` through.
    #[arg(long, env = "CRYPTO_NETWORKS", value_delimiter = ',')]
    crypto_networks: Vec<String>,

    /// Where the program that trades this wallet answers. It has the key, and this server has not.
    #[arg(long, env = "WALLET_TRADER_URL")]
    wallet_trader: Option<String>,

    /// Address of an Arbitrum node. The default is Arbitrum's public one.
    #[arg(long, env = "ARBITRUM_RPC_URL", hide_env_values = true)]
    arbitrum_rpc: Option<String>,

    /// "direct" starts the paper account at dYdX's prices, which asks dYdX directly and never through a
    /// proxy. Its file is dydx.db, next to the one of the paper account for crypto.
    #[arg(long, env = "DYDX_MARKET_DATA", value_enum, default_value = "off")]
    dydx_market_data: Source,

    /// Dollars of play money in a new account at dYdX's prices.
    #[arg(long, env = "DYDX_START", default_value = "5000")]
    dydx_start: f64,

    /// The highest leverage that the account at dYdX's prices allows.
    #[arg(long, env = "DYDX_MAX_LEVERAGE", default_value = "10")]
    dydx_max_leverage: f64,

    /// "direct" shows what people bet at Polymarket that BTC and ETH will reach. It is asked directly
    /// and never through a proxy.
    #[arg(long, env = "CROWD_ODDS", value_enum, default_value = "off")]
    crowd_odds: Source,

    /// Enable verbose (DEBUG) logging.
    #[arg(long)]
    verbose: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    let level = if cli.verbose { "debug" } else { "info" };
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level)),
        )
        .with_target(false)
        .init();

    let state = quant_api::AppState::new_with_key(
        cli.db,
        cli.oms_db,
        cli.metrics_file,
        cli.backtest_results_dir,
        std::env::var("QUANT_API_KEY").ok(),
    );

    match quant_api::alpaca::Alpaca::from_env()? {
        Some(alpaca) => quant_api::live::start(state.clone(), alpaca),
        None => tracing::info!("no Alpaca key: the paper account and live prices stay empty"),
    }

    if cli.dydx_market_data == Source::Direct {
        let path = cli.crypto_db.as_ref();
        let path =
            path.context("DYDX_MARKET_DATA needs CRYPTO_DB_PATH, to know where its file goes")?;
        quant_api::dydx::start(
            state.clone(),
            quant_api::dydx::Indexer::new(None, None)?,
            &path.with_file_name("dydx.db"),
            quant_api::dydx::Settings {
                start: cli.dydx_start,
                max_leverage: cli.dydx_max_leverage,
            },
        )?;
    }
    if cli.crowd_odds == Source::Direct {
        quant_api::crowd::start(&state.crowd)?;
    }
    let history = (cli.crypto_db.as_ref()).map(|path| path.with_file_name("history.db"));
    let forecasts = (cli.crypto_db.as_ref()).map(|path| path.with_file_name("forecasts.db"));
    if let Some(path) = cli.crypto_db {
        // Read here and not by clap, whose errors repeat what they were given: a private key put
        // here by mistake would be in the log.
        let wallet = cli.crypto_wallet.filter(|address| !address.is_empty());
        let wallet = wallet.map(|address| address.parse()).transpose()?;
        let settings = quant_api::crypto::Settings {
            start: cli.crypto_start,
            max_leverage: cli.crypto_max_leverage,
            wallet,
            networks: (cli.crypto_networks.iter())
                .filter(|key| !key.is_empty())
                .map(|key| quant_api::networks::On::read(key.trim()))
                .collect::<anyhow::Result<_>>()?,
            strategies: (cli.crypto_strategy_start != 0.0).then_some(
                quant_api::crypto::StrategySettings {
                    start: cli.crypto_strategy_start,
                    loss_limit: cli.crypto_strategy_loss_limit,
                    history: None,
                },
            ),
        };
        let gmx = quant_api::gmx::Gmx::new(None, cli.arbitrum_rpc)?;
        let trader = cli.wallet_trader.map(|address| {
            let token = std::env::var("WALLET_TRADER_TOKEN").unwrap_or_default();
            quant_api::trader::Trader::new(address, token)
        });
        quant_api::crypto::start(state.clone(), gmx, &path, settings, trader.transpose()?)?;
    }

    if let Some(path) = &history {
        // The accounts matter more than their history, so they go on without it.
        if let Err(error) = quant_api::balances::start(state.clone(), path) {
            tracing::error!("the crypto accounts have no history: {error:#}");
        }
    }
    if let Some(path) = &forecasts {
        if let Err(error) = quant_api::forecasts::start(state.clone(), path) {
            tracing::error!("no forecasts are written down: {error:#}");
        }
    }

    let api = quant_api::serve(state.clone(), cli.port);
    match cli.metrics_port {
        Some(port) => {
            tokio::try_join!(api, quant_api::live::serve_metrics(state, port)).map(|_| ())
        }
        None => api.await,
    }
}
