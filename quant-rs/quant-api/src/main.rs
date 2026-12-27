//! `quant-api` binary — start the REST + WebSocket API server.
//!
//! ```
//! quant-api --db market.ddb --port 8080
//! quant-api --db market.ddb --oms-db quant_oms.db --port 8080
//! ```
//!
//! `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` of a paper account add that account and live prices.

use clap::Parser;
use tracing_subscriber::EnvFilter;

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

    let api = quant_api::serve(state.clone(), cli.port);
    match cli.metrics_port {
        Some(port) => {
            tokio::try_join!(api, quant_api::live::serve_metrics(state, port)).map(|_| ())
        }
        None => api.await,
    }
}
