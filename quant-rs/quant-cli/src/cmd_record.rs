//! `quant record` — records Coinbase's public order book and trades for BTC and ETH.

use std::path::PathBuf;

use clap::Args;

#[derive(Args)]
pub struct RecordArgs {
    /// Folder for the recording. It grows by about 10 GB a month.
    #[arg(long)]
    pub out: PathBuf,
}

pub fn run_record(args: RecordArgs) -> anyhow::Result<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let ended = runtime.block_on(quant_recorder::run(&args.out));
    // A hanging disk must not keep a broken recorder from ending, or it would never start again.
    runtime.shutdown_timeout(std::time::Duration::from_secs(5));
    ended
}
