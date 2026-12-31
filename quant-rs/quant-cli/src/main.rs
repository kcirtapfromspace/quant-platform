//! Quant Infrastructure CLI
//!
//! Replaces the Python `quant-ingest` and `quant-run` entry points.
//!
//! # Subcommands
//!
//! ```
//! quant ingest run    --db <path> [--mode full] [--start YYYY-MM-DD] [--symbols A,B]
//! quant ingest refresh --db <path> [--symbols A,B]
//! quant ingest status --db <path>
//! quant run once      --db <path> [--cash 1000000] [--optimizer risk_parity] [--signals momentum,mean_reversion,trend]
//! quant run loop      --db <path> --schedule 16:05 [--cash 1000000] [--optimizer risk_parity] [--oms-db ./quant_oms.db]
//! quant run status    [--oms-db ./quant_oms.db]
//! quant backtest      --db <path> --symbol AAPL [--start YYYY-MM-DD] [--end YYYY-MM-DD]
//! quant wf            --db <path> [--is-days 90] [--oos-days 30] [--n-folds 64]
//! quant serve         --db <path> [--oms-db ./quant_oms.db] [--port 8080]
//! quant record        --out <folder>
//! ```

// Link the LLVM coverage hooks only into the recovery workload's libtest binary.
#[cfg(all(
    test,
    target_os = "linux",
    target_arch = "x86_64",
    feature = "antithesis-coverage"
))]
use antithesis_instrumentation as _;

mod cmd_backtest;
mod cmd_benchmark;
mod cmd_ingest;
mod cmd_record;
mod cmd_run;
mod cmd_serve;
mod cmd_wf;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "quant", version, about = "Quant Infrastructure CLI")]
struct Cli {
    /// Enable verbose (DEBUG) logging.
    #[arg(long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Market data ingestion commands.
    Ingest {
        #[command(subcommand)]
        action: IngestAction,
    },
    /// Strategy runner commands.
    Run {
        #[command(subcommand)]
        action: RunAction,
    },
    /// Backtesting commands.
    Backtest(cmd_backtest::BacktestArgs),
    /// OOS benchmark suite.
    Benchmark {
        #[command(subcommand)]
        suite: BenchmarkSuite,
    },
    /// Record dYdX's public order book and trades of BTC and ETH until stopped.
    Record(cmd_record::RecordArgs),
    /// HTTP status server for k8s deployments.
    Serve(cmd_serve::ServeArgs),
    /// Real-data expanding walk-forward backtest for CRO gate validation.
    Wf(cmd_wf::WfArgs),
}

#[derive(Subcommand)]
pub enum BenchmarkSuite {
    /// QUA-68: Bayesian vs EMA AdaptiveSignalCombiner walk-forward benchmark.
    Qua68(cmd_benchmark::BenchmarkQua68Args),
    /// QUA-92: Vol regime sleeve — PF gap closure attempt (5-sleeve ensemble).
    Qua92(cmd_benchmark::BenchmarkQua92Args),
    /// QUA-122: Real-data expanding walk-forward backtest for CRO gate validation.
    RealWf(Box<cmd_wf::WfArgs>),
}

#[derive(Subcommand)]
pub enum IngestAction {
    /// Fetch and store OHLCV data.
    Run(cmd_ingest::IngestRunArgs),
    /// Fetch the whole history again and replace the store. Run this one daily.
    Refresh(cmd_ingest::IngestRefreshArgs),
    /// Show database coverage summary.
    Status(cmd_ingest::IngestStatusArgs),
}

#[derive(Subcommand)]
pub enum RunAction {
    /// Execute a single strategy cycle and exit.
    Once(cmd_run::RunOnceArgs),
    /// Run the strategy as a daily rebalance daemon (loops forever).
    Loop(cmd_run::RunLoopArgs),
    /// Print the current OMS positions and unrealized PnL.
    Status(cmd_run::RunStatusArgs),
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    let level = if cli.verbose { "debug" } else { "info" };
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level)),
        )
        .with_target(false)
        .init();

    match cli.command {
        Commands::Ingest { action } => match action {
            IngestAction::Run(args) => cmd_ingest::run_ingest(args),
            IngestAction::Refresh(args) => cmd_ingest::run_refresh(args),
            IngestAction::Status(args) => cmd_ingest::run_status(args),
        },
        Commands::Run { action } => match action {
            RunAction::Once(args) => cmd_run::run_once(args),
            RunAction::Loop(args) => cmd_run::run_loop(args),
            RunAction::Status(args) => cmd_run::run_status(args),
        },
        Commands::Backtest(args) => cmd_backtest::run_backtest_cmd(args),
        Commands::Benchmark { suite } => match suite {
            BenchmarkSuite::Qua68(args) => cmd_benchmark::run_benchmark_qua68(args),
            BenchmarkSuite::Qua92(args) => cmd_benchmark::run_benchmark_qua92(args),
            BenchmarkSuite::RealWf(args) => cmd_wf::run_wf(*args),
        },
        Commands::Record(args) => cmd_record::run_record(args),
        Commands::Serve(args) => cmd_serve::run_serve(args),
        Commands::Wf(args) => cmd_wf::run_wf(args),
    }
}
