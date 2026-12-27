"""Locate the exact libtest binary Cargo built, without globbing stale targets."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def binary(name, *args):
    output = subprocess.run(
        ["cargo", *args, "--locked", "--message-format=json-render-diagnostics"],
        cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True,
    ).stdout
    candidates = []
    for line in output.splitlines():
        event = json.loads(line)
        if event["reason"] != "compiler-artifact" or not event.get("executable"):
            continue
        if event["target"]["name"] == name and event["profile"]["test"] == (args[0] == "test"):
            candidates.append(Path(event["executable"]).resolve(strict=True))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one {name} executable, got {candidates!r}")
    return candidates[0]


def binaries(*, instrument=False):
    flags = []
    if instrument:
        flags = ["--features", "antithesis-coverage", "--target", "x86_64-unknown-linux-gnu",
                 "--config", "verification/antithesis/container/coverage.toml"]
    test = binary("quant", "test", "--no-run", "-p", "quant-cli", "--bin", "quant", *flags)
    driver = binary(
        "quant-antithesis", "build", "--release",
        "--manifest-path", "verification/antithesis/Cargo.toml",
    )
    return test, driver


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    destination.mkdir(parents=True, exist_ok=True)
    test_binary, sdk = binaries(instrument=True)
    shutil.copy(test_binary, destination / "quant-test")
    shutil.copy(sdk, destination / "quant-antithesis")
