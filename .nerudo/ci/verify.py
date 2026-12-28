#!/usr/bin/env python3
"""A successful exit from the project driver alone cannot satisfy this CI job."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile


def require(valid, message):
    if not valid:
        raise SystemExit(f"Incomplete verification job: {message}")


def inspect(root, inputs):
    runs = list(root.glob("assurance.*"))
    require(len(runs) == 1 and runs[0].is_dir() and not runs[0].is_symlink(), "expected one fresh run")
    run = runs[0]
    log = (root / "job.log").read_text().splitlines()
    require(log and log[-1] == f"Complete assurance run with unchanged inputs at {run}",
            "missing completion line")
    require((run / "sources.sha256").read_bytes() == (run / "kani/sources.sha256").read_bytes()
            == inputs, "inconsistent input manifests")
    for line in inputs.decode().splitlines():
        digest, name = line.split("  ", 1)
        require(sha256(Path(name).read_bytes()).hexdigest() == digest, f"changed source {name}")

    # The project validators check the individual contracts, named proofs, cover
    # sites and SDK event payloads. Independently require fresh, complete results.
    kani = json.loads((run / "kani/kani.json").read_text())
    summary = kani["summary"]
    require(kani["run_state"] == "COMPLETE" and summary["failed"] == 0
            and len(kani["harnesses"]) == summary["successful"] == summary["total"] >= 17
            and summary["covers_satisfied"] == summary["covers_total"] >= 58, "Kani totals")
    require(f'Verified {summary["total"]} required harnesses and {summary["covers_total"]} cover cases' in log
            and "Rejected all 13 incomplete or invalid proof reports" in log, "Kani validation")

    verus = json.loads((run / "verus.json").read_text())
    result = verus["report"]["verification-results"]
    source = Path("quant-oms/src/settlement.rs")
    require(verus["source"] == str(source) and verus["sha256"] == sha256(source.read_bytes()).hexdigest()
            and result["is-verifying-entire-crate"] is True and result["success"] is True
            and result["verified"] >= 10 and result["errors"] == 0
            and len(set(verus["rejected"])) >= 11, "settlement proof or controls")
    for name in verus["rejected"]:
        require(f"Rejected by Verus postcondition — {name}" in log, f"Verus control {name}")

    for model, states, faults in (("orders", 7939, 5), ("funds", 1647, 6)):
        lines = (run / f"{model}.log").read_text().splitlines()
        require("Model checking completed. No error has been found." in lines
                and any(s.endswith(f", {states} distinct states found, 0 states left on queue.") for s in lines)
                and len({s for s in lines if s.startswith("Injected fault detected by ")}) >= faults,
                f"TLC {model} exploration or controls")
    recovery = (run / "recovery.log").read_text()
    require("Rust recovery agreed with TLC on 18 settlements and 252 blocked snapshots" in recovery
            and "test result: ok." in recovery, "Rust reconciliation results")

    sdk = json.loads((run / "antithesis.json").read_text())
    require(sdk["settings_count"] == 12 and len(sdk["records"]) == 14
            and sdk["records"][-1] == sdk["records"][-2]
            and "Verified 12 distinct observed recovery profiles and matching SDK replay" in log
            and "Rejected 10 altered recovery reports" in log, "recovery campaign or controls")


def main():
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target")).resolve()
    target.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="verification-job.", dir=target))
    inputs = subprocess.check_output(["node", "verification/sources.mjs"])
    require(b"  verification/verify.sh\n" in inputs and b"  quant-oms/src/settlement.rs\n" in inputs,
            "missing source inventory")
    with (root / "job.log").open("x") as log:
        with subprocess.Popen(["bash", "verification/verify.sh"], stdout=subprocess.PIPE,
                              text=True, env={**os.environ, "QUANT_ASSURANCE_ROOT": str(root)}) as proc:
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
            require(proc.wait() == 0, "driver failed")
    inspect(root, inputs)
    print(f"CI evidence checks passed in {root}")


if __name__ == "__main__":
    main()
