#!/usr/bin/env python3
"""Exercise the real Rust workload and inspect the SDK's offline assertions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from build import binaries

MAX_SEED = 2**64 - 1
SMOKE = [0, 1, 2, MAX_SEED, 4, 8, 256, 512, 768, 1024, 1 << 16, 2 << 16]
TEST = "cmd_run::recovery_cases::antithesis_recovery"
ASSERTIONS = {
    "Exactly one offline recovery test passes",
    "Three recovery scenarios survive four crashes with six simulated submissions",
}


def settings(seed):
    # These are the branch selectors in recovery_cases/faults.rs. A seed
    # selects one of two partial sizes at each of the two submission cuts.
    return (seed & 3, seed >> 63, (seed >> 8) % 5, (seed >> 16) & 3, (seed >> 2) % 3)


def seeds():
    dimensions = product(range(4), range(2), range(5), range(4), range(3))
    for sizes, expiry, first_fault, repeats, rotation in dimensions:
        seed = sizes | (expiry << 63) | (repeats << 16)
        seed |= ((first_fault - (seed >> 8)) % 5) << 8
        seed |= ((rotation - (seed >> 2)) % 3) << 2
        if settings(seed) != (sizes, expiry, first_fault, repeats, rotation):
            raise RuntimeError("Schedule encoding is inconsistent")
        yield seed


def expected_profile(seed):
    sizes, expiry, offset, repeats, rotation = settings(seed)
    faults = ["identity", "open", "position", "limit", "partial"]
    rejected = ",".join(faults[offset:] + faults[:offset])
    outcomes = [f"QUANT_FAULT_CASE seed={seed} accepted=0 crashes=1 posts=0"]
    for accepted in (1, 2):
        filled = 1 + ((sizes >> (accepted - 1)) & 1)
        status = "Expired" if accepted == 1 and expiry else "Cancelled"
        outcomes.append(
            f"QUANT_FAULT_CASE seed={seed} accepted={accepted} crashes={accepted} posts=3 "
            f"filled={filled} status={status} rejected={rejected} observations={2 + repeats}"
        )
    return outcomes[rotation:] + outcomes[:rotation]


def check_events(events, output, requested=None):
    inputs = [e["quant_fault_input"]["seed"] for e in events if "quant_fault_input" in e]
    if len(inputs) != 1 or not isinstance(inputs[0], str):
        raise RuntimeError(f"Expected one lossless input, received {inputs!r}")
    seed = int(inputs[0])
    if (not 0 <= seed <= MAX_SEED or inputs[0] != str(seed)
            or (requested is not None and requested != seed)):
        raise RuntimeError(f"Wrong input {seed} for replay {requested}")
    marker = f"QUANT_FAULT_OK seed={seed} cases=3 crashes=4 posts=6"
    versions = [e["antithesis_sdk"]["sdk_version"] for e in events if "antithesis_sdk" in e]
    setups = [i for i, e in enumerate(events) if "antithesis_setup" in e]
    index = next(i for i, e in enumerate(events) if "quant_fault_input" in e)
    expected = {"status": "complete", "details": {"test": TEST}}
    if (not versions or set(versions) != {"0.4.0"} or len(setups) != 1 or setups[0] >= index
            or events[setups[0]]["antithesis_setup"] != expected):
        raise RuntimeError(f"Invalid SDK initialization for {seed}")
    hits = [(i, e["antithesis_assert"]) for i, e in enumerate(events)
            if e.get("antithesis_assert", {}).get("hit") is True]
    if (len(hits) != 2 or {hit["id"] for _, hit in hits} != ASSERTIONS
            or output.splitlines() != [marker]):
        raise RuntimeError(f"Missing or duplicate recovery evidence for {seed}")
    for i, hit in hits:
        details = hit["details"]
        if (i <= index or hit["assert_type"] != "always" or hit["condition"] is not True
                or hit["must_hit"] is not True or details["seed"] != str(seed)
                or details["passed_once"] is not True or details["exit_code"] != 0
                or details["witness"] != marker or details["profile"] != expected_profile(seed)):
            raise RuntimeError(f"Failed or inconsistent assertion for {seed}: {hit!r}")
    return seed


def run(test, sdk, requested):
    with TemporaryDirectory(prefix="quant-sdk-") as scratch:
        log = Path(scratch) / "events.jsonl"
        env = {"ANTITHESIS_SDK_LOCAL_OUTPUT": str(log)}
        if requested is not None:
            env["QUANT_FAULT_SEED"] = str(requested)
        proc = subprocess.run([sdk, test], cwd=scratch, env=env,
                              capture_output=True, text=True, timeout=120)
        if proc.returncode:
            raise RuntimeError(f"Recovery failed for input {requested}\n{proc.stdout}{proc.stderr}")
        events = [json.loads(line) for line in log.read_text().splitlines()]
        seed = check_events(events, proc.stdout, requested)
        return {"seed": str(seed), "settings": settings(seed), "events": events}


def observed_profile(record):
    # Drop the seed prefix before counting. Two different seeds which actually
    # exercised the same schedule must only contribute one distinct profile.
    hit = next(e["antithesis_assert"] for e in record["events"]
               if e.get("antithesis_assert", {}).get("hit") is True)
    return tuple(line.split(" accepted=", 1)[1] for line in hit["details"]["profile"])


def schedule(args):
    if args.seed is not None:
        selected = [args.seed]
    elif args.all:
        selected = list(seeds())
        if len(set(map(settings, selected))) != 480:
            raise RuntimeError("Incomplete recovery campaign")
    else:
        # Include all individual branch values plus both u64 boundaries.
        selected = SMOKE
        if list(map(lambda values: len(set(values)), zip(*map(settings, selected)))) != [4, 2, 5, 4, 3]:
            raise RuntimeError("Incomplete smoke campaign")
    return selected


def campaign(args, test, sdk):
    selected = schedule(args)
    records = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for record in pool.map(lambda s: run(test, sdk, s), selected):
            records.append(record)
            if len(records) % 40 == 0:
                print(f"Checked {len(records)}/{len(selected)} seeded recovery runs", flush=True)
    distinct = len(set(map(observed_profile, records)))
    if distinct != len(set(map(settings, selected))):
        raise RuntimeError("Observed recovery schedules differ from requested settings")
    if args.seed is None:
        sampled = run(test, sdk, None)
        replay = run(test, sdk, int(sampled["seed"]))
        if sampled != replay:
            raise RuntimeError(f"SDK event replay diverged for {sampled['seed']}")
        records.extend([sampled, replay])
        print(f"Replayed SDK-selected input {sampled['seed']}")
    return records, distinct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--all", action="store_true", help="exercise all 480 settings combinations")
    choice.add_argument("--seed", type=int, help="replay one exact scenario input")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--report", type=Path, help="write the validated SDK events to a new file")
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed <= MAX_SEED:
        parser.error("seed must fit in an unsigned 64-bit integer")
    if args.report and args.report.exists():
        parser.error("choose an unused report path")
    # A concurrent Cargo build may replace the public target paths. Every
    # child and replay executes the same private, digest-checked pair.
    with TemporaryDirectory(prefix="quant-campaign-") as scratch:
        paths = [Path(scratch).resolve() / name for name in ("quant-test", "quant-antithesis")]
        for source, dest in zip(binaries(), paths):
            shutil.copy(source, dest)
            dest.chmod(0o500)
        digests = [sha256(p.read_bytes()).hexdigest() for p in paths]
        records, distinct = campaign(args, *paths)
        if digests != [sha256(p.read_bytes()).hexdigest() for p in paths]:
            raise RuntimeError("Workload executable changed during recovery campaign")
    if args.report:
        evidence = {
            "test_sha256": digests[0],
            "sdk_driver_sha256": digests[1],
            "settings_count": distinct,
            "records": records,
        }
        with args.report.open("x") as file:
            json.dump(evidence, file, separators=(",", ":"))
            file.write("\n")
    count = len(records)
    print(f"Recovery campaign passed {count} runs, {count*3} scenarios, {count*4} process kills, "
          f"{count*6} simulated submissions and {count*2} SDK assertions")


if __name__ == "__main__":
    main()
