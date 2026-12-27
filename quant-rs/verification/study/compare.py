#!/usr/bin/env python3
"""Re-evaluate a fixed set of policies on the December review's read-only panel."""

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

ROSTER = Path(__file__).with_name("qua85.txt")
MISSING = {"AMD", "CCI"}
ROSTER_SHA = "e4213aa1f2699ecc7b9d542408415af2182b4fa08050894e20de2b7b44881d41"
DATA_SHA = "788c05ce07defc1d4501cd50981284037d7b960700e611da9b386c4715e0a779"
SOURCE = "512257498a0b64c932f933db9dcb315b70a06193:quant/scripts/run_signal_expansion_backtest.py"
BASE = "momentum,trend"
CLOSE = "momentum,bollinger,trend"
PROXY = "momentum,mean_reversion,trend"
MATCH = ("--control-optimizer", "risk_parity", "--match-control-exposure")
TRIALS = (
    ("market", CLOSE, ("--control-optimizer", "risk_parity")),
    ("matched", CLOSE, MATCH),
    ("ablation", CLOSE, ("--control-signals", BASE)),
    ("legacy", PROXY, ("--control-signals", BASE)),
    ("standalone", "bollinger", MATCH),
)
COMMON = ("--start", "2018-01-01", "--end", "2025-12-31", "--is-days", "90",
          "--oos-days", "30", "--step-days", "30", "--n-folds", "64",
          "--rebalance-every", "21", "--initial-capital", "1000000",
          "--lookback-days", "252", "--forecast-horizon", "21", "--forecast-bps", "40",
          "--risk-aversion", "20", "--risk-model", "total", "--block-bars", "21",
          "--optimizer", "mean_variance")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(x, y):
    require(math.isfinite(x) and math.isfinite(y)
            and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-11), f"inconsistent {x} and {y}")


def check_database(db):
    require(not Path(str(db) + ".wal").exists(), "expected a closed DuckDB snapshot")
    require(hashlib.sha256(db.read_bytes()).hexdigest() == DATA_SHA, "expected the reviewed DuckDB snapshot")


def verify(doc, bps):
    """Independently recheck dates, fee identity, NAV, risk and paired arithmetic."""
    path, agg, paired = doc["oos_history"], doc["aggregate"], doc["comparison"]
    control = paired["control"]
    y = control["oos_net_returns_in_date_order"]
    exposure = control["oos_invested_in_date_order"]
    require(len(path) == len(y) == len(exposure) == 1920, "incomplete paths")
    require(doc["data"]["n_symbols"] == 48 and not doc["data"]["missing_symbols"],
            "universe changed")
    dates = [datetime.date.fromisoformat(v["date"]) for v in path]
    require(dates == sorted(set(dates)), "nonunique or unordered OOS dates")
    nav = peak = 1_000_000
    maxdd = 0
    xs = []
    for i, row in enumerate(path):
        r = row["net_return"]
        require(-1 < r and -1 < y[i] and 0 <= exposure[i] <= 1.000000001
                and 0 <= row["turnover"] <= 1.000000001, "invalid returns, exposure or turnover")
        xs.append(r)
        nav *= 1 + r
        peak = max(peak, nav)
        dd = 1 - nav / peak
        maxdd = max(maxdd, dd)
        same(nav, row["equity"])
        same(dd, row["drawdown"])
        same(row["commission_fraction"], 2 * bps / 10000 * row["turnover"])
        require(0 <= row["invested"] <= 1.000000001 and row["fold"] == i // 30,
                "invalid allocation or fold")
        if i % 21:
            same(row["turnover"], 0)
        elif doc["matched_control_exposure_at_rebalance"]:
            same(row["invested"], exposure[i])
    count = sum(row["turnover"] > 0 for row in path)
    require(count == agg["n_rebalances"], "incorrect rebalance count")
    total = math.fsum(row["turnover"] for row in path)
    same(total / count, agg["avg_turnover"])
    same(2 * total, agg["traded_notional_nav_units"])
    same(2 * total * bps / 10000, agg["sum_commission_fractions"])
    same(maxdd, agg["oos_max_drawdown"])
    same(nav / 1_000_000 - 1, agg["total_return"])
    same(statistics.fmean(xs) / statistics.stdev(xs) * math.sqrt(252), agg["oos_sharpe"])
    same(statistics.fmean(x - z for x, z in zip(xs, y)), paired["mean_daily_delta"])
    same(statistics.fmean(exposure), control["mean_invested"])
    same(math.prod(1 + r for r in y) - 1, control["total_return"])
    return dates


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    a = parser.parse_args()
    require(a.jobs > 0, "positive worker count required")
    db = a.db.resolve(strict=True)
    binary = a.quant.resolve(strict=True)
    check_database(db)
    require(hashlib.sha256(ROSTER.read_bytes()).hexdigest() == ROSTER_SHA, "roster changed")
    names = ROSTER.read_text().splitlines()
    require(len(set(names)) == len(names) == 50 and MISSING <= set(names), "roster changed")
    a.out.mkdir(exist_ok=False, parents=True)
    (a.out / "roster.txt").write_bytes(ROSTER.read_bytes())
    (a.out / "aligned.txt").write_text("".join(s + "\n" for s in names if s not in MISSING))
    runs = [(bps, name, signals, control) for bps in (10, 5, 20) for name, signals, control in TRIALS]
    manifest = {
        "purpose": "exploratory net comparison, no promotion or trading authorization",
        "data_sha256": DATA_SHA, "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "roster_source": SOURCE,
        "roster_sha256": ROSTER_SHA,
        "missing": sorted(MISSING), "common_args": COMMON, "trials": runs,
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def invoke(label, roster, options):
        report = a.out / (label + ".json")
        command = [binary, "wf", "--db", db, "--universe-file", a.out / roster,
                   "--output-json", report, *COMMON, *options]
        with (a.out / (label + ".log")).open("w") as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        return proc.returncode, json.loads(report.read_text())

    code, full = invoke("full-attempt", "roster.txt", ["--require-pass"])
    require(code != 0 and full["status"] == "invalid" and not full["gate"]["overall_pass"]
            and set(full["data"]["missing_symbols"]) == MISSING, "unexpected full-roster gate")

    def trial(spec):
        bps, name, signals, control = spec
        label = f"{name}-{bps:02}"
        code, doc = invoke(label, "aligned.txt",
                           ["--commission", str(bps / 10000), "--signals", signals, *control])
        require(code == 0 and doc["status"] == "completed", "failed " + label)
        dates = verify(doc, bps)
        x, p = doc["aggregate"], doc["comparison"]
        y = p["control"]
        print(f"Verified {label}", flush=True)
        return dates, {
            "trial": name, "one_way_bps": bps, "signals": signals,
            "mean_invested": x["mean_invested"], "candidate_sharpe": x["oos_sharpe"],
            "candidate_dd": x["oos_max_drawdown"], "candidate_total": x["total_return"],
            "profit_factor": x["oos_profit_factor"], "wfe": x["wfe"],
            "subset_threshold_pass": doc["gate"]["overall_pass"],
            "control_invested": y["mean_invested"], "control_sharpe": y["oos_sharpe"],
            "control_dd": y["oos_max_drawdown"], "control_total": y["total_return"],
            "daily_diff_bp": 10000*p["mean_daily_delta"], "lower_bp": 10000*p["percentile_95"][0],
            "upper_bp": 10000*p["percentile_95"][1],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        results = list(pool.map(trial, runs))
    check_database(db)
    require(hashlib.sha256(binary.read_bytes()).hexdigest() == manifest["binary_sha256"], "binary changed")
    require(all(d == results[0][0] for d, _ in results), "inconsistent trial calendars")
    with (a.out / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0][1]))
        writer.writeheader()
        writer.writerows(row for _, row in results)
    print("Verified all paired trials. The original 50-name roster remains incomplete.")


if __name__ == "__main__":
    run()
