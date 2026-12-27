#!/usr/bin/env python3
"""Run TLC in a temporary directory. --self-test checks five isolated faults."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parent
# Each mutation bypasses a different safeguard in a fresh copy of the model.
FAULTS = {
    "DistinctRemoteOrders": (r"/\ UniqueIds", r"/\ TRUE"),
    "AtMostOnePost": ("pc' = \"posted\"", r"""pc' \in {"posted", "send"}"""),
    "DurableBeforePost": (
        "status' = [status EXCEPT ![current] = \"pending\"]",
        "status' = status",
    ),
    "NoTradingWhileUnresolved": (
        r"\A a \in Symbols : Expected(a) = BrokerPosition(a)",
        "TRUE",
    ),
    "NoDoubleCount": (
        r"[a \in Symbols |-> Expected(a)]",
        r"[a \in Symbols |-> book[a] + Expected(a)]",
    ),
}


def recovery_cases(output, write):
    # TLC wraps long tuples and emits a row for each transition. Abort
    # leaves checking even when reconciliation would have been allowed.
    rows = re.findall(r'<<\s*("case".*?)\s*>>', output, re.S)
    if len(rows) != output.count('"case"'):
        raise SystemExit("Incomplete recovery case output")
    cases = {}
    for raw in rows:
        record = json.loads("[" + raw.replace("TRUE", "true").replace("FALSE", "false") + "]")
        _, second, a, b, observation, qty_a, qty_b, ready = record
        key = second, a, b, observation, qty_a, qty_b
        cases[key] = cases.get(key, False) or ready
    if len(cases) != 270 or sum(cases.values()) != 18:
        raise SystemExit("Unexpected coverage of recovery states")
    lines = ["second_ack\tremote_a\tremote_b\tobservation\theld_a\theld_b\tdecision"]
    for key, allowed in sorted(cases.items()):
        lines.append("\t".join(map(str, key)) + ("\tsettle" if allowed else "\tblock"))
    content = "\n".join(lines) + "\n"
    fixture = SOURCE / "recovery.tsv"
    if write:
        fixture.write_text(content)
    if content != fixture.read_text():
        raise SystemExit("Rust recovery fixture differs from TLC. Review changes before --write-cases")
    print(f"Matched {len(cases)} model observations, {sum(cases.values())} allow settlement")


def check(jar, fault=None, write=False):
    home = os.getenv("JAVA_HOME")
    java = Path(home) / "bin/java" if home else "java"
    with tempfile.TemporaryDirectory(prefix="quant-orders-") as folder:
        work = Path(folder)
        spec = "PaperOrders" if fault else "RecoveryCases"
        config = (SOURCE / "PaperOrders.cfg").read_text()
        if not fault:
            shutil.copy(SOURCE / "RecoveryCases.tla", work)
            config = config.replace("NEXT Next", "NEXT Observe")
        (work / (spec + ".cfg")).write_text(config)
        model = (SOURCE / "PaperOrders.tla").read_text(encoding="utf-8")
        if fault:
            old, new = FAULTS[fault]
            if model.count(old) != 1:
                raise SystemExit(f"Fault injection site changed for {fault}")
            model = model.replace(old, new)
        (work / "PaperOrders.tla").write_text(model, encoding="utf-8")
        run = subprocess.run(
            [java, "-XX:+UseParallelGC", "-Xmx512m", "-cp", jar, "tlc2.TLC",
             "-workers", "1", "-fp", "0", "-seed", "1", "-noGenerateSpecTE",
             "-config", spec + ".cfg", spec],
            cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if fault and run.returncode and f"Invariant {fault} is violated" in run.stdout:
            print(f"Injected fault detected by {fault}")
            return
        if fault:
            print(run.stdout, end="")
            raise SystemExit(f"Expected a counterexample for {fault}")
        if run.returncode or "Model checking completed. No error has been found." not in run.stdout:
            print(run.stdout, end="")
            raise SystemExit("TLC did not complete successfully")
        print(re.sub(r'<<\s*"case".*?>>\n?', "", run.stdout, flags=re.S), end="")
        recovery_cases(run.stdout, write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--write-cases", action="store_true", help="refresh the Rust test fixture")
    args = parser.parse_args()
    if not os.getenv("TLA2TOOLS_JAR"):
        parser.error("set TLA2TOOLS_JAR to the path of tla2tools.jar")
    tools = Path(os.environ["TLA2TOOLS_JAR"]).expanduser().resolve(strict=True)
    check(tools, write=args.write_cases)
    if args.self_test:
        for invariant in FAULTS:
            check(tools, invariant)
