#!/usr/bin/env python3
"""Prove the compiled settlement functions and check that broken copies fail."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "quant-oms/src/settlement.rs"
VERSION = "0.2026.12.20.7c69201"
COMMIT = "7c69201dc9760da87be2306d74fc2f281a4fbf50"
RUST = "1.100.1"
FUNCTIONS = {
    "net_amount", "post_amount", "fill_delta", "add_fill", "net_correct", "posting_correct",
    "balance", "posted", "cash_flow", "cash_conservation", "cumulative_conservation",
    "accepts_rounding", "rounding_correct", "rounded_fill_bound",
}
# Verus includes termination of the two recursive specifications.
OBLIGATIONS = 10
MUTANTS = {
    "buy fee omitted": ("Some(gross + fee)", "Some(gross)"),
    "sale fee omitted": ("Some(gross - fee)", "Some(gross)"),
    "overdraft accepted": ("if net > cash {\n            return None;",
                           "if net > cash {\n            return Some(0);"),
    "sale proceeds lost": ("Some(cash + net)", "Some(cash)"),
    "cumulative quantity reapplied": ("Some(reported - prior)", "Some(reported)"),
    "overfill accepted": ("if prior > reported || reported > requested {",
                          "if prior > reported {"),
    "prior partial discarded": ("Some(prior + added)", "Some(added)"),
    "debit rounded away": ("        rounded < before\n", "        rounded <= before\n"),
    "error limit discarded": ("if difference > tolerance {", "if difference > u128::MAX {"),
    "second rounding cost omitted": ("let budget = net_budget + post_budget;",
                                     "let budget = net_budget;"),
    "history drops commissions": ("l.gross as int }) - l.fee", "l.gross as int })"),
}


def run(source: Path, fault=None):
    command = [os.environ.get("VERUS_BIN", "verus"), "--edition=2021", "--crate-type=lib",
               "--no-cheating", "--no-external-by-default", "--output-json", str(source)]
    proc = subprocess.run(command, env={**os.environ, "RUSTUP_TOOLCHAIN": RUST},
                          capture_output=True, text=True, timeout=180)
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        raise SystemExit(f"Verus did not produce JSON for {source}\n{proc.stderr}") from error
    info = report["verus"]
    if (info["version"] != VERSION or info["commit"] != COMMIT or info["profile"] != "release"
            or not info["toolchain"].startswith(RUST + "-")):
        raise SystemExit(f"Unexpected verifier toolchain {info!r}")
    functions = {name.removeprefix("settlement::") for name in report["func-details"]
                 if name.startswith("settlement::")}
    if functions != FUNCTIONS:
        raise SystemExit(f"Unexpected proof inventory {functions ^ FUNCTIONS}")
    expected_errors = int(fault is not None)
    status = report["verification-results"]
    expected = {
        "is-verifying-entire-crate": True, "encountered-vir-error": False,
        "success": fault is None, "encountered-error": fault is not None,
        "verified": OBLIGATIONS - expected_errors, "errors": expected_errors,
    }
    if (proc.returncode != expected_errors or status != expected or
            (fault is not None and "error: postcondition not satisfied" not in proc.stderr)):
        raise SystemExit(f"Unexpected proof result for {fault or source} {status!r}\n{proc.stderr}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="also reject each mutated source")
    parser.add_argument("--report", type=Path, help="write a fresh machine-readable record")
    args = parser.parse_args()
    original = SOURCE.read_text()
    result = run(SOURCE)
    print(f"Verus {VERSION} verified {OBLIGATIONS} checks on {SOURCE.relative_to(ROOT)}")
    rejected = []
    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="settlement-") as temp:
            altered = Path(temp) / SOURCE.name
            for name, (good, bad) in MUTANTS.items():
                if original.count(good) != 1:
                    raise SystemExit(f"Stale mutation anchor for {name}")
                altered.write_text(original.replace(good, bad))
                run(altered, name)
                rejected.append(name)
                print(f"Rejected by Verus postcondition — {name}")
    if SOURCE.read_text() != original:
        raise SystemExit("Settlement source changed during verification")
    if args.report:
        with args.report.open("x") as file:
            json.dump({"source": str(SOURCE.relative_to(ROOT)),
                       "sha256": sha256(original.encode()).hexdigest(),
                       "rejected": rejected, "report": result}, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    main()
