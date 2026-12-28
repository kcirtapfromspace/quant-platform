# What the Rust checks establish

The checks cover decision rules, settlement arithmetic, bounded examples of portfolio optimization and simulated recovery. The evidence applies to the code, inputs and assumptions below. The rest of the service, data quality and future returns remain outside the proofs. See the [paper operations guide](PAPER.md) and the [paired historical comparison](study/README.md).

## Run the checks

From `quant-rs`, the regular test suite includes the optimizer reference searches, the 270 model-derived reconciliation decisions, and a simulated multi-session CLI and API test. Use the [pinned Rust toolchain](../rust-toolchain.toml).

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

For the complete run, use a [supported Kani host](https://model-checking.github.io/kani/install-guide.html) with Rustup, Python 3.10+, Node 22.12+, Java 17 or 21, curl and unzip. Kani and Verus each install a separate compiler. Run the setup once in a dedicated environment. The Verus installer checks the SHA-256 of the [pinned release](https://github.com/verus-lang/verus/releases/tag/release/0.2026.12.20.7c69201) for macOS or Linux on ARM64 or x86-64. Older Linux distributions may lack the required libc. The runner image below handles this on Debian bookworm ARM64.

```sh
cargo install kani-verifier --locked --version '=0.69.0'
cargo kani setup
tools="$(mktemp -d)"
bash verification/verus/install.sh "$tools/verus"
export VERUS_BIN="$tools/verus/distribution/verus"
export TLA2TOOLS_JAR="$tools/tla2tools.jar"
curl -fLsS https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar -o "$TLA2TOOLS_JAR" &&
bash verification/verify.sh
```

The [driver](verify.sh) checks the [published TLC jar digest](https://api.github.com/repos/tlaplus/tlaplus/releases/tags/v1.8.0) before invoking Java. It runs Verus, both TLA+ models and their negative controls. It requires the exact reconciliation totals from the Rust test, exercises the [Antithesis SDK and process crash tests](antithesis/README.md), then rebuilds all Kani harnesses. Run `bash verification/prove.sh` for Kani alone or `python3 -B verification/verus/check.py --self-test` for settlement. Set `KANI_JOBS=1` on a memory-constrained machine. The three-asset harness can take several minutes and several GiB on its own.

### Activating the gate

The [Rust CI job](../../.nerudo/workflows/ci.yml) in this checkout runs the complete driver after the workspace tests. It runs from source in a fresh VM and requires no Antithesis account or broker credentials. A [separate check in the sealed CI directory](../../.nerudo/ci/verify.py) creates a new output directory, checks the source manifest and requires evidence from each stage. An early successful exit without the reports fails this job. Reproduce that job step from `quant-rs` with `python3 -I ../.nerudo/ci/verify.py`. The full 480-setting campaign and x86-64 container smoke checks are separate release checks.

Only the Kani invocation uses `CARGO_PROFILE_DEV_OPT_LEVEL=0`. In a Linux ARM64 comparison at level 1, three harnesses with 12 distinct cover sites generated 18 cover entries. The six extra copies occurred on paths where the conditions could not hold. Level 0 gave one reachable check for each site. Both builds kept all safety assertions enabled. These are source-level checks. The optimized production executable remains outside this guarantee.

Before enabling this workflow, a runner owner builds the [checks image](../../.nerudo/ci/Dockerfile) on the runner Mac and pins its new digest to the `quant-ci` runner. Leave the deploy runner on its bookworm target. The arm64 checks image carries the [Kani Linux bundle](https://github.com/model-checking/kani/releases/tag/kani-0.69.0), verifier toolchains and TLC jar. A private loader and libraries serve only the Verus launcher and Z3. The workflow and image definition are [sealed](../../nerudo.toml), so landing their changes requires a maintainer passkey. A local pass establishes no remote CI status.

```sh
# Run at the repository root
container build --platform linux/arm64 --target checks -t quant-ci:2026-12-27 .nerudo/ci
```

## Settlement proofs

[The same Rust file](../quant-oms/src/settlement.rs) is compiled into `quant-oms` and checked directly by Verus. Conditional attributes add contracts during verification. The [checker](verus/check.py) requires the pinned verifier commit, release profile, entire input file and named function inventory. It invokes Verus with `--no-cheating` and `--no-external-by-default`.

| Checked operation | Guarantee for unsigned 128-bit inputs in the same exact unit |
| --- | --- |
| Net amount | A buy adds the fee. A sale subtracts it. Reject overflow or a sale fee greater than gross. |
| Cash posting | Debit exactly the net on a buy and credit it on a sale. Reject overdraft and overflow. |
| Rounding | Accept a rounded value if and only if it stays within the supplied integer error budget and preserves whether the amount increased, decreased or stayed unchanged. |
| Cumulative fill | Accept exactly when the prior quantity is at most the report and the report at most the order. The difference is zero exactly on an unchanged quantity. |
| Incremental fill | Accept exactly a positive increment within the remaining amount. The total strictly increases without overflow. |

Three proofs connect these operations. Cash is conserved across any finite history satisfying the exact posting equations in one common unit. For one fill in a common unit, the combined error is bounded by the sum of the two rounding budgets. Extending an order's history preserves the cumulative quantity equation. Two recursive specifications also have termination checks. This accounts for ten verified checks. Eleven temporary mutations must fail a postcondition. A compiler error or missing solver cannot satisfy a negative control.

The [binary64 adapter](../quant-oms/src/accounting.rs) aligns finite nonnegative inputs to integer multiples of a shared power of two for each operation. It rejects exponent spreads above 74 bits. It checks conversion back against the original floating-point operation. The net and balance each use the existing $0.0000001 exposure tolerance as a separate upper bound on rounding. For example, adding $1.50 to $2⁵² in binary64 changes the balance by $2.00. Even an independent integer calculation would agree after rounding to binary64. The guard measures the discrepancy in integer units before accepting the rounded result, so this case fails.

When quantities round-trip exactly at or below 2⁵² nanoshare ticks, the callback sums those ticks directly. Binary quantity operations use a rounding budget strictly smaller than half a tick. Unit tests exercise subnormals, machine limits, cost direction, decimal boundaries and every finite binary64 exponent. The [execution path](../quant-cli/src/cmd_run/execution.rs) also keeps the original funding checks and uses the broker's confirmed cash for externally reported executions.

The integer history theorem does not establish exact conservation across rounded floating-point sessions. The adapters, price multiplication, external reports, database transactions, operating system and solver are outside that theorem. Process tests and SQLite rollback tests supply separate evidence for the implementation.

## Proof map

The source of each claim is the assertion and its explicit input domain. The current set contains 17 named Kani harnesses and 58 reachability checks. All use actual Rust code without function replacements.

| Scope | Claims and bounds |
| --- | --- |
| [Risk and funding](../quant-risk/src/proofs.rs) · 7 | Arbitrary floating-point bit patterns for invalid equity inputs, nondecreasing peaks, latching, settled buying power, bounded sales and strictly decreasing cash reservations. One exact drawdown comparison fixes the peak at 1,024 and admits every 16-bit unsigned mark and every floating-point threshold. |
| [Walk-forward windows](../quant-backtest/src/walkforward/proofs.rs) · 3 | Reject invalid window lengths. Check positive adjacent windows with 8-bit parameters and both training modes. Check arbitrary platform-sized history lengths with the default 90/30 schedule and 64-fold limit. |
| [Replay inputs](../quant-backtest/src/portfolio.rs) · 2 | Arbitrary platform-sized replay bounds. For six bars and one to three names, the policy sees earlier returns and the last closed signal only. Does not establish upstream timestamp accuracy. |
| [Portfolio gates](../quant-portfolio/src/optimizer.rs) · 2 | Feasibility for one to 16 assets and bounds in sixteenths. For arbitrary pairs of floating-point weights, acceptance implies finite long-only weights within a 75% cap and the budget tolerance. |
| [Cost-aware optimizer](../quant-portfolio/src/optimizer/mean_variance.rs) · 2 | For active risk, compare the solver with the analytic optimum for 1,024 combinations of forecasts and costs on a fixed two-asset diagonal problem. For total risk, check the public API on one singular three-asset covariance with an overweight starting holding, asymmetric costs and a 25% cash floor. Compare the exact answer with all 13,025 admissible portfolios on a grid in sixty-fourths. |
| [Close reversion](../quant-signals/src/lib.rs) · 1 | Every floating-point close against fixed symmetric bands of 96, 100 and 104. Check the piecewise score, magnitude and bounds. |

The [ordinary optimizer tests](../quant-portfolio/tests/mean_variance.rs) add independent integer searches, analytical examples, constraint failures and a numerical reference. They do not prove global convergence for arbitrary dimensions, inputs or compiler targets.

## Why the examples matter

- The old drawdown calculation could approve a nonfinite peak. With a peak of positive infinity and current equity 100, the comparison saw a NaN. The new guard rejects that input. The test and the proof both exercise this case.
- At equal marginal utility the solver could sell a capped holding and repeatedly buy it back during optimization. Choosing cash first on exact ties gives the grid optimum of 37.5%, 25%, 12.5% and 25% cash. These are internal optimization steps. No broker orders were placed.
- [Order recovery](orders/README.md) checks two sessions and two orders per batch, including crashes before and after submission. A projection from the model is checked against real Rust reconciliation and a temporary SQLite ledger for 270 observations. [Batch funding](funds/README.md) checks bounded fills, fee reservations and settlement. The models explore 7,939 and 1,647 distinct states respectively. Their 11 injected faults must produce counterexamples. A failed settlement can block indefinitely.

## Inspecting a run

The combined driver prints a new `assurance.*` directory under `${CARGO_TARGET_DIR:-target}/verification`. It contains the Verus report, model and recovery logs, Antithesis events, a `kani` subdirectory and an input manifest. Only a zero exit with the completion line counts as success. The standalone Kani command creates a `run.*` directory under the same parent. Set `RUN` below to the directory containing `kani.json` and run from `quant-rs`.

```sh
node verification/check-kani.mjs "$RUN/kani.json"
node verification/test-report.mjs "$RUN/kani.json"
shasum -a 256 -c "$RUN/sources.sha256"
```

The [report checker](check-kani.mjs) requires the named proofs, a complete unfiltered run, enabled safety checks, consistent totals and every requested cover case. It checks that guards on unsupported operations succeeded. Unreachable compiler or library panic checks are recorded separately. Thirteen altered copies test rejection of missing results, disabled checks and inconsistent evidence. Source hashes cover workspace Rust sources, manifests, lockfile and verification scripts. They identify the inputs and detect changes during the run. They do not authenticate who produced the report or extend the proof to all hashed files.
