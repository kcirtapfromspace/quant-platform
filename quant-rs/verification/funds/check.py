#!/usr/bin/env python3
"""Run the model and optional isolated negative controls against a local TLC jar."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parent
FAULTS = {
    "NoOverdraft": ("{Mark[i]-10, Mark[i]}", "{200}"),
    "NoOversell": ("Min(Requested[1], Initial[1])", "Requested[1]"),
    "FeesIncluded": ("Reserve(i) == Debit(Mark[i])", "Reserve(i) == Mark[i]"),
    "NoAssumedProceeds": (
        "Min(account.cash, account.power)",
        "Min(account.cash, account.power) + Credit(Existing)",
    ),
    "WithinCaps": ("Debit(account.gross - Existing)", "Debit(account.gross)"),
    "NoDoubleApplication": ("(filled[i] - applied[i])", "filled[i]"),
}


# Negating each witness must yield a counterexample without changing the actions.
WITNESSES = {
    "BuysBeforeSale": r"pending = {1} /\ filled = <<0,2,2>> /\ balance = 10",
    "FailedSale": r"settled /\ applied = <<0,2,2>> /\ savedCash = 10",
    "PartialCancellations": r"settled /\ applied = <<1,1,1>> /\ savedCash = 96",
}


def check(jar, control=None):
    home = os.getenv("JAVA_HOME")
    java = Path(home) / "bin/java" if home else "java"
    with tempfile.TemporaryDirectory(prefix="quant-funds-") as folder:
        work = Path(folder)
        config = (SOURCE / "BatchFunds.cfg").read_text(encoding="utf-8")
        model = (SOURCE / "BatchFunds.tla").read_text(encoding="utf-8")
        if control in FAULTS:
            old, new = FAULTS[control]
            if model.count(old) != 1:
                raise SystemExit(f"Fault injection site changed for {control}")
            model = model.replace(old, new)
        elif control in WITNESSES:
            body, end = model.rsplit("\n====", 1)
            model = f"{body}\n{control} == ~({WITNESSES[control]})\n===={end}"
            config += f"    {control}\n"
        (work / "BatchFunds.cfg").write_text(config, encoding="utf-8")
        (work / "BatchFunds.tla").write_text(model, encoding="utf-8")
        run = subprocess.run(
            [java, "-XX:+UseParallelGC", "-Xmx512m", "-cp", jar, "tlc2.TLC",
             "-workers", "1", "-fp", "0", "-seed", "1", "-noGenerateSpecTE",
             "-config", "BatchFunds.cfg", "BatchFunds"],
            cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if control and run.returncode and f"Invariant {control} is violated" in run.stdout:
            label = "Reached" if control in WITNESSES else "Injected fault detected by"
            print(f"{label} {control}")
            return
        print(run.stdout, end="")
        if control:
            raise SystemExit(f"Expected a counterexample for {control}")
        if run.returncode or "Model checking completed. No error has been found." not in run.stdout:
            raise SystemExit("TLC did not complete successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not os.getenv("TLA2TOOLS_JAR"):
        parser.error("set TLA2TOOLS_JAR to the path of tla2tools.jar")
    tools = Path(os.environ["TLA2TOOLS_JAR"]).expanduser().resolve(strict=True)
    check(tools)
    if args.self_test:
        for case in (*FAULTS, *WITNESSES):
            check(tools, case)
