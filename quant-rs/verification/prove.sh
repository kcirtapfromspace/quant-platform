#!/usr/bin/env bash
# Run from any directory on a Kani-supported host. A stale report cannot pass.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(cargo kani --version)
if [[ "$version" != *"Kani Rust Verifier 0.69.0 "* ]]; then
    echo "This assurance suite requires kani-verifier 0.69.0" >&2
    exit 2
fi
if (( $# == 0 )); then
    output="${CARGO_TARGET_DIR:-target}/verification"
    mkdir -p "$output"
    run=$(mktemp -d "$output/run.XXXXXXXX")
elif (( $# == 1 )); then
    run=$1
    mkdir "$run"  # Refuse to consume an existing directory or stale proof.
else
    echo "usage: bash verification/prove.sh [fresh-output-directory]" >&2
    exit 2
fi
echo "Fresh verification report will be written to $run/kani.json"
node verification/sources.mjs > "$run/sources.sha256"
# At opt-level 1 the compiler duplicates some cover sites on incompatible
# paths. Keep one check per source site and require every one to be reachable.
CARGO_PROFILE_DEV_OPT_LEVEL=0 cargo kani --force-build \
    -p quant-risk -p quant-backtest -p quant-portfolio -p quant-signals \
    -j "${KANI_JOBS:-2}" --output-format terse -Z export-json --export-json "$run/kani.json"
node verification/check-kani.mjs "$run/kani.json"
node verification/test-report.mjs "$run/kani.json"
node verification/sources.mjs | cmp - "$run/sources.sha256"
echo "Workspace input digests match $run/sources.sha256"
