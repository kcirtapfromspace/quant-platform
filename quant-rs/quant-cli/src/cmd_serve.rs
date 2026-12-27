//! `quant serve` — Axum REST + WebSocket API server.
//!
//! Exposes the quant engine over HTTP for the frontend dashboard.
//! Delegates all routing and serving to the `quant-api` library crate.

use clap::Args;

#[derive(Args)]
pub struct ServeArgs {
    /// Path to the DuckDB market data file.
    #[arg(long)]
    pub db: String,

    /// Path to the SQLite OMS state file (enables order/position endpoints).
    #[arg(long, default_value = "./quant_oms.db")]
    pub oms_db: String,

    /// Interface to listen on. Set to 127.0.0.1 for a local-only review.
    #[arg(long, default_value = "0.0.0.0")]
    pub bind: std::net::IpAddr,

    /// Port to listen on.
    #[arg(long, default_value = "8080")]
    pub port: u16,

    /// Prometheus textfile written by `quant run once`.
    #[arg(long, default_value = "/tmp/quant_paper_metrics.prom")]
    pub metrics_file: String,

    /// Directory containing per-run backtest result sub-folders.
    #[arg(long, default_value = "./backtest-results")]
    pub backtest_results_dir: String,
}

pub fn run_serve(args: ServeArgs) -> anyhow::Result<()> {
    // CRO Finding 1: refuse to start without an API key.
    let api_key = std::env::var("QUANT_API_KEY").unwrap_or_else(|_| {
        eprintln!(
            "ERROR: QUANT_API_KEY environment variable is not set.\n\
             quant serve refuses to start without authentication configured."
        );
        std::process::exit(1);
    });

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async move {
            let addr = (args.bind, args.port).into();
            let state = app_state(args, api_key);
            quant_api::serve_at(state, addr).await
        })
}

fn app_state(args: ServeArgs, api_key: String) -> std::sync::Arc<quant_api::AppState> {
    // The runner may publish its first snapshot after the API starts.
    // Read-only request handlers resolve the configured path afresh.
    quant_api::AppState::new_with_key(
        args.db,
        Some(args.oms_db),
        args.metrics_file,
        args.backtest_results_dir,
        Some(api_key),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_configured_oms_path_before_the_first_runner_cycle() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("future-ledger.sqlite");
        let path = missing.to_str().unwrap();
        let state = app_state(
            ServeArgs {
                db: ":memory:".into(),
                oms_db: path.into(),
                metrics_file: "metrics.prom".into(),
                backtest_results_dir: "results".into(),
                port: 0,
                bind: std::net::Ipv4Addr::LOCALHOST.into(),
            },
            "test".into(),
        );
        assert_eq!(state.oms_db_path.as_deref(), Some(path));
        assert!(!missing.exists());
    }
}
