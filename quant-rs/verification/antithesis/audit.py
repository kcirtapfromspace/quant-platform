#!/usr/bin/env python3
"""Re-evaluate saved SDK assertions and observed cases without Cargo or a broker."""

import argparse
import copy
import json
from pathlib import Path
import re

from check import SMOKE, check_events, observed_profile, seeds, settings


def audit(report, full=False):
    digests = [report[name] for name in ("test_sha256", "sdk_driver_sha256")]
    if len(set(digests)) != 2 or not all(re.fullmatch("[a-f0-9]{64}", d) for d in digests):
        raise RuntimeError("Missing or invalid binary digests")
    selected = list(seeds()) if full else SMOKE
    count = 480 if full else 12
    records = report["records"]
    if len(selected) != count or len(records) != count + 2 or report["settings_count"] != count:
        raise RuntimeError("Incorrect recovery campaign size")
    for i, record in enumerate(records):
        expected = selected[i] if i < count else None
        seed = record["seed"]
        marker = f"QUANT_FAULT_OK seed={seed} cases=3 crashes=4 posts=6"
        observed = check_events(record["events"], marker, expected)
        if str(observed) != seed or list(settings(observed)) != record["settings"]:
            raise RuntimeError("Stored input differs from the recorded SDK assertions")
    if len(set(map(observed_profile, records[:count]))) != count:
        raise RuntimeError("Missing observed settings")
    if records[-1] != records[-2]:
        raise RuntimeError("SDK replay differs from the recorded sample")
    return count


def negative_controls(report, full):
    # Only mutate the first record or the top-level list. Preserve the original.
    tests = ["order", "quantity", "status", "faults", "replays", "lost hit",
             "wrong settings", "duplicate case", "missing seed", "changed replay"]
    for mutation in tests:
        records = list(report["records"])
        records[0] = first = copy.deepcopy(records[0])
        hit = next(e["antithesis_assert"] for e in first["events"]
                   if e.get("antithesis_assert", {}).get("hit"))
        cases = hit["details"]["profile"]
        if mutation == "order":
            cases.reverse()
        elif mutation == "quantity":
            cases[1] = cases[1].replace("filled=1", "filled=2")
        elif mutation == "status":
            cases[1] = cases[1].replace("Cancelled", "Expired")
        elif mutation == "faults":
            cases[1] = cases[1].replace("identity,open", "open,identity")
        elif mutation == "replays":
            cases[1] = cases[1].replace("observations=2", "observations=3")
        elif mutation == "lost hit":
            hit["hit"] = False
        elif mutation == "wrong settings":
            first["settings"][0] = 3
        elif mutation == "duplicate case":
            cases[2] = cases[1]
        elif mutation == "missing seed":
            records.pop(1)
        elif mutation == "changed replay":
            records[-1] = records[1] if records[-2] == first else first
        try:
            audit({**report, "records": records}, full)
        except RuntimeError:
            continue
        raise RuntimeError(f"Accepted damaged campaign with {mutation}")
    return len(tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--all", action="store_true", help="require all 480 settings")
    parser.add_argument("--self-test", action="store_true", help="also reject altered copies")
    args = parser.parse_args()
    evidence = json.loads(args.report.read_text())
    profiles = audit(evidence, args.all)
    print(f"Verified {profiles} distinct observed recovery profiles and matching SDK replay")
    if args.self_test:
        print(f"Rejected {negative_controls(evidence, args.all)} altered recovery reports")
