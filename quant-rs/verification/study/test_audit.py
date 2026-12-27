"""Verify that the offline auditor refuses corrupted copies of real evidence."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile

from audit import check


def self_test(folder):
    # Require an unmodified successful run before interpreting any rejection.
    with contextlib.redirect_stdout(io.StringIO()):
        check(folder)
    trials = [
        ("missing price history", "full-attempt", ("gate", "overall_pass"), True),
        ("altered date", "market-05", ("oos_history", 1, "date"), "2018-05-11"),
        ("unreported fee", "market-05", ("oos_history", 0, "commission_fraction"), 0.0),
        ("inflated NAV", "market-05", ("oos_history", 32, "equity"), 2_000_000.0),
        ("reset drawdown", "market-05", ("aggregate", "oos_max_drawdown"), 0.0),
        ("incorrect fold", "market-05", ("folds", 1, "oos_sharpe"), 42.0),
        ("spurious gate", "market-05", ("gate", "maxdd_pass"), False),
        ("altered lower bound", "market-05", ("comparison", "percentile_95", 0), 1.0),
        ("unmatched exposure", "matched-05",
         ("comparison", "control", "oos_invested_in_date_order", 0), 0.99),
    ]
    with tempfile.TemporaryDirectory(prefix="quant-audit-") as tmp:
        copy = Path(tmp)
        for pattern in ("*.txt", "*.json", "*.csv"):
            for source in folder.glob(pattern):
                shutil.copyfile(source, copy / source.name)
        for label, report, path, wrong in trials:
            file = copy / (report + ".json")
            original = file.read_bytes()
            altered = json.loads(original)
            target = altered
            for part in path[:-1]:
                target = target[part]
            if target[path[-1]] == wrong:
                raise RuntimeError("fault injection ineffective for " + label)
            target[path[-1]] = wrong
            file.write_text(json.dumps(altered))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    check(copy)
            except ValueError:
                print("Rejected", label)
            else:
                raise RuntimeError("audit accepted " + label)
            finally:
                file.write_bytes(original)
    print("Rejected all", len(trials), "altered reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    self_test(parser.parse_args().folder)
