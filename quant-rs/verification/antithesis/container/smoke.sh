#!/usr/bin/env bash
# Build both images locally. Do not upload images or submit a hosted test.
set -euo pipefail
cd "$(dirname "$0")/../../.."
folder=verification/antithesis/container
docker buildx build --load --platform linux/amd64 -f "$folder/Dockerfile" \
    --target workload -t quant-recovery:pilot .
docker buildx build --load --platform linux/amd64 -f "$folder/Dockerfile" \
    --target config -t quant-recovery-config:pilot .

python3 -B - "$folder" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

folder = Path(sys.argv[1])
sys.path.insert(0, str(folder.parent))
from check import MAX_SEED, TEST, check_events

# Compose reads this override from stdin. The hosted config stays unchanged.
startup = "/tmp/startup.jsonl"
override = f"""
services:
  recovery:
    environment:
      ANTITHESIS_SDK_LOCAL_OUTPUT: {startup}
    healthcheck:
      test: ["CMD", "grep", "-q", "antithesis_setup", "{startup}"]
      interval: 1s
      timeout: 2s
      retries: 30
"""


def compose(*args):
    command = ["docker", "compose", "-p", f"quant-recovery-{os.getpid()}",
               "-f", str(folder / "docker-compose.yaml"), "-f", "-", *args]
    return subprocess.run(command, input=override, stdout=subprocess.PIPE,
                          text=True, check=True, timeout=180).stdout


def events(log):
    raw = compose("exec", "-T", "recovery", "cat", log)
    return [json.loads(line) for line in raw.splitlines()]


try:
    compose("up", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "45")
    setup = events(startup)
    expected = {"status": "complete", "details": {"test": TEST}}
    if [e["antithesis_setup"] for e in setup if "antithesis_setup" in e] != [expected]:
        raise SystemExit("Expected one valid startup signal before running the template")
    if any("quant_fault_input" in e or e.get("antithesis_assert", {}).get("hit") for e in setup):
        raise SystemExit("Startup unexpectedly ran the recovery workload")

    template = "/opt/antithesis/test/v1/quant/singleton_driver_recovery.sh"
    runs = []
    for n in (1, 2):
        log = f"/tmp/run-{n}.jsonl"
        output = compose("exec", "-T", "-e", f"ANTITHESIS_SDK_LOCAL_OUTPUT={log}",
                         "-e", f"QUANT_FAULT_SEED={MAX_SEED}", "recovery", template)
        run = events(log)
        check_events(setup + run, output, MAX_SEED)
        if events(startup) != setup:
            raise SystemExit("Startup events changed during the recovery workload")
        runs.append((output, run))
    if runs[0] != runs[1]:
        raise SystemExit("Repeated template produced different SDK evidence")
finally:
    compose("down", "--timeout", "2")
print(f"Container smoke passed with one setup and two matching runs at seed {MAX_SEED}")
PY
