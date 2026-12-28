#!/usr/bin/env bash
# Execute the formal checks, including their negative controls, without credentials.
set -euo pipefail
: "${TLA2TOOLS_JAR:?Set TLA2TOOLS_JAR to the path of the official TLC 1.8.0 jar}"
# Resolve the caller's path before changing directories.
TLA2TOOLS_JAR=$(python3 - "$TLA2TOOLS_JAR" <<'PY'
import hashlib
from pathlib import Path
import sys
jar = Path(sys.argv[1]).expanduser().resolve(strict=True)
if hashlib.sha256(jar.read_bytes()).hexdigest() != "660e7b331afbf57249801377f8352d12d953c838bf94e1dedd6b4c42bc6766c8":
    raise SystemExit("Unexpected SHA-256 for the TLC 1.8.0 jar")
print(jar)
PY
)
export TLA2TOOLS_JAR
cd "$(dirname "$0")/.."
output="${QUANT_ASSURANCE_ROOT:-${CARGO_TARGET_DIR:-target}/verification}"
mkdir -p "$output"
run=$(mktemp -d "$output/assurance.XXXXXXXX")
echo "Fresh assurance directory $run"
node verification/sources.mjs > "$run/sources.sha256"
python3 -B verification/verus/check.py --self-test --report "$run/verus.json"
python3 -B verification/orders/check.py --self-test | tee "$run/orders.log"
python3 -B verification/funds/check.py --self-test | tee "$run/funds.log"
cargo test --locked -p quant-cli --bin quant recovery_cases -- --nocapture | tee "$run/recovery.log"
grep -Fq 'Rust recovery agreed with TLC on 18 settlements and 252 blocked snapshots' "$run/recovery.log"
# This SDK has its own lockfile, outside the trading workspace.
sdk=verification/antithesis/Cargo.toml
cargo fmt --manifest-path "$sdk" -- --check
cargo clippy --manifest-path "$sdk" --locked --all-targets -- -D warnings
cargo test --manifest-path "$sdk" --locked
python3 -B verification/antithesis/check.py --report "$run/antithesis.json"
python3 -B verification/antithesis/audit.py "$run/antithesis.json" --self-test
# Keep the verification compiler and its forced rebuilds in a separate tree.
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}/proofs" bash verification/prove.sh "$run/kani"
node verification/sources.mjs | cmp - "$run/sources.sha256"
cmp "$run/kani/sources.sha256" "$run/sources.sha256"
echo "Complete assurance run with unchanged inputs at $run"
