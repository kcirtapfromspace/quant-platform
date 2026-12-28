# Reproducing a lost acknowledgement

A successful HTTP submission and a durable local acknowledgement can be separated by a process crash. The question is whether recovery submits the same trade twice, applies an execution twice, or accepts an inconsistent snapshot.

The [fault driver](../../quant-cli/src/cmd_run/recovery_cases/faults.rs) reopens a real SQLite ledger and calls the normal rebalance code. Prices come from a temporary DuckDB database. An in-process broker double records each simulated submission in a separate synced journal before acknowledging it. No API keys, market feed or broker connection are needed.

## Run on a development machine

From `quant-rs`, use the workspace Rust toolchain and Python 3.10 or later. The [Rust SDK](https://antithesis.com/docs/reference/sdk/rust/) is pinned to 0.4.0 in its own Cargo workspace. The driver looks up the exact libtest executable in Cargo's JSON output. It clears the child's environment, passes a decimal seed, and selects exactly one recovery test. The child cannot pick up broker credentials from the parent.

```sh
cargo test --manifest-path verification/antithesis/Cargo.toml --locked
python3 -B verification/antithesis/check.py
python3 -B verification/antithesis/check.py --seed 18446744073709551615
report="$(mktemp -d)/campaign.json"
python3 -B verification/antithesis/check.py --all --jobs 3 --report "$report"
python3 -B verification/antithesis/audit.py --all --self-test "$report"
```

Each run starts three scenarios in a seed-dependent order. The parent waits for a specific execution boundary, confirms that a second writer cannot take the lock, kills the child with SIGKILL on Unix and reopens the ledger. A restart must be able to take the lock again. The witness includes all three individual outcomes before the total.

| Submissions accepted before losing the writer | Interruption and expected outcome | Process kills | Total simulated submissions including subsequent sessions |
| --- | --- | ---: | ---: |
| 0 | The intent is durable. Missing broker history keeps future trading blocked. | 1 | 0 |
| 1 | An execution arrives before the missing acknowledgement. Duplicate callbacks before and after the terminal poll must leave one execution row. The next session orders only confirmed residual quantities. | 1 | 3 |
| 2 | The second acknowledgement is lost. A second interruption occurs after reading reports and before accepting the position snapshot. | 2 | 3 |

Each eligible case tests a missing record, an invalid ID, open orders, a mismatched holding, a price beyond the limit and a nonterminal report. Repeated terminal observations must leave the same holdings and cash. The SDK requires two successful assertions per invocation. A zero-test exit, duplicate case, changed count, failed child or inconsistent seed fails verification.

The short campaign runs 12 fixed inputs followed by one SDK-selected input and its exact replay. The full campaign uses a representative seed for each of 480 combinations, then the extra SDK input and replay. The 480 combinations cover four pairs of partial sizes, cancellation or expiry for the first case with an accepted submission, five invalid-report rotations, four replay counts and three scenario rotations. This enumerates those settings only. Random order IDs, wall-clock values, scheduler interleavings, power loss and arbitrary filesystem faults remain outside this enumeration. Reports keep the input, SDK events and SHA-256 of both executables.

## Check the Linux images locally

```sh
bash verification/antithesis/container/smoke.sh
SNOUTY_CONTAINER_ENGINE=docker snouty validate verification/antithesis/container
```

The first command uses Buildx and Compose v2. Docker downloads pinned base images and build dependencies, then runs the workload with networking disabled. The script builds the local workload and configuration images, runs the singleton template twice and removes its temporary containers. The second command uses [Snouty](https://antithesis.com/docs/ai/snouty/) to check the setup signal and discover the executable template. It requires local images and a temporary directory shared with Docker. Run it against an isolated Compose project. Snouty removes the validation project's containers when it exits.

The [container build](container/Dockerfile) enables the optional Linux x86-64 instrumentation shim only for the test binary, with [LLVM coverage flags](container/coverage.toml). It requires the loader symbol, guard and PC sections, and a GNU build ID. The runtime image contains the controller, test executable and template, with no source checkout or ledger. The configuration image contains only the Compose manifest. The controller emits one setup event at startup. Each invocation obtains its input after setup so hosted exploration can choose a different schedule.

These are offline checks. A hosted evaluation requires an approved Antithesis tenant, registry upload and compute budget. No command above uploads an image or launches a hosted run. Local validation cannot establish hosted coverage, platform fault injection or deterministic hypervisor replay. See the vendor's [Compose guide](https://antithesis.com/docs/setup/docker_compose/) and [instrumentation guide](https://antithesis.com/docs/reference/sdk/rust/instrumentation/).

## Inspect saved events

The campaign runs from private copies of the two executables and checks their digests before and after the run. Each successful SDK assertion records the actual case order, the quantity and status read back from SQLite for each interrupted submission, the rejected reports in order, and the number of terminal observations. The controller and Python checker both compare this evidence to the requested settings. The count of distinct observed profiles excludes seed labels, the SDK sample and its replay.

The [offline auditor](audit.py) checks the recorded assertions and replay without executing a trade or rebuilding the project. Omit `--all` for a short campaign. Its ten negative controls exercise changed observations, dropped and duplicated evidence, incorrect settings and divergent replay. A saved report cannot establish the provenance of its own inputs or executables.
