#!/usr/bin/env python3
"""Audit released JSON paths, percentile intervals and the CSV without market data."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from compare import (BASE, COMMON, DATA_SHA, MISSING, ROSTER_SHA, SOURCE, TRIALS,
                     require, same, verify)


def sample_indices(draws, positions):
    """Use the specified SplitMix64 sequence with the same unbiased index range."""
    mask = 2**64 - 1
    state = 20261227
    while draws:
        state = (state + 0x9E3779B97F4A7C15) & mask
        x = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        x ^= x >> 31
        if x >= 2**64 % positions:
            yield x % positions
            draws -= 1


def interval(deltas):
    """Compute block sums directly and use Python's inclusive sample quantiles."""
    block, n, reps = 21, len(deltas), 5000
    starts = n - block + 1
    full, tail = divmod(n, block)
    blocks = [math.fsum(deltas[i:i + block]) for i in range(starts)]
    partial = [math.fsum(deltas[i:i + tail]) for i in range(starts)]
    draws = sample_indices(reps * (full + bool(tail)), starts)
    means = []
    for _ in range(reps):
        value = math.fsum(blocks[next(draws)] for _ in range(full))
        if tail:
            value += partial[next(draws)]
        means.append(value / n)
    qs = statistics.quantiles(means, n=40, method="inclusive")
    return qs[0], qs[-1]


def risk(values, report, fold=False):
    nav = peak = 1
    maximum = 0
    for r in values:
        nav *= 1 + r
        peak = max(peak, nav)
        maximum = max(maximum, 1 - nav / peak)
    same(maximum, report["oos_max_drawdown"])
    if not fold:
        same(nav - 1, report["total_return"])
    same(statistics.fmean(values) * math.sqrt(252) / statistics.stdev(values), report["oos_sharpe"])
    same(math.fsum(r for r in values if r > 0) / -math.fsum(r for r in values if r < 0),
         report["oos_profit_factor"])


def verify_gate(doc):
    a = doc["aggregate"]
    require(doc["baseline_thresholds"] == {
        "max_drawdown_exclusive": .20, "min_profit_factor": 1.10,
        "min_sharpe": .60, "min_wfe": .20}, "incorrect threshold definitions")
    tests = {
        "universe_pass": (not doc["data"]["missing_symbols"], "missing symbols"),
        "folds_pass": (a["n_folds_completed"] == 64, "incomplete folds"),
        "sharpe_pass": (a["oos_sharpe"] >= .60, "OOS Sharpe"),
        "pf_pass": (a["oos_profit_factor"] >= 1.10, "OOS profit factor"),
        "maxdd_pass": (a["oos_max_drawdown"] < .20 - 1e-12, "continuous OOS drawdown"),
        "wfe_pass": (a["wfe"] >= .20, "walk-forward efficiency"),
    }
    failed = [label for ok, label in tests.values() if not ok]
    expected = {key: ok for key, (ok, _) in tests.items()}
    expected.update(overall_pass=not failed, failures=failed)
    require(expected == doc["gate"], "incorrect gate details")
    return not failed


def check(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    manifest = read("manifest")
    require(manifest["data_sha256"] == DATA_SHA, "unrecognized price snapshot")
    trials = [[bps, name, signals, list(control)] for bps in (10, 5, 20)
              for name, signals, control in TRIALS]
    require(manifest["common_args"] == list(COMMON) and manifest["trials"] == trials
            and manifest["missing"] == sorted(MISSING) and manifest["roster_source"] == SOURCE
            and manifest["roster_sha256"] == ROSTER_SHA, "unexpected manifest")
    require(hashlib.sha256((folder / "roster.txt").read_bytes()).hexdigest() == ROSTER_SHA,
            "different roster")
    roster = (folder / "roster.txt").read_text().splitlines()
    names = [s for s in roster if s not in MISSING]
    require(names == (folder / "aligned.txt").read_text().splitlines(), "dropped names changed")
    full = read("full-attempt")
    require(full["status"] == "invalid" and not full["gate"]["overall_pass"]
            and set(full["data"]["missing_symbols"]) == MISSING, "missing roster rejection")
    with (folder / "results.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    require(len(rows) == 15, "expected exactly 15 comparisons")
    saved = {(r["trial"], int(r["one_way_bps"])): r for r in rows}
    require(len(saved) == len(rows), "duplicate trial")
    calendar = None
    for bps in (5, 10, 20):
        shared_candidate = shared_control = None
        for name, signals, _ in TRIALS:
            label = f"{name}-{bps:02}"
            doc, row = read(label), saved[name, bps]
            a, p = doc["aggregate"], doc["comparison"]
            c = p["control"]
            dates = verify(doc, bps)
            require(calendar is None or calendar == dates, "trial calendars differ")
            calendar = dates
            require(doc["status"] == "completed" and doc["data"]["symbols"] == sorted(names)
                    and doc["data"]["n_bars"] == 2011 and len(doc["folds"]) == 64
                    and doc["data"]["start"] == "2018-01-02" and doc["data"]["end"] == "2025-12-31"
                    and str(dates[0]) == doc["data"]["oos_start"] == "2018-05-11"
                    and str(dates[-1]) == doc["data"]["oos_end"] == "2025-12-30"
                    and a["n_oos_bars"] == 1920 and a["n_folds_completed"] == 64,
                    "panel or calendar changed")
            config = doc["config"]
            require(config["optimizer"] == doc["strategy"] == "MeanVariance" and config["signals"] == signals
                    and config["initial_capital"] == 1_000_000
                    and row["signals"] == signals and config["commission"] == bps / 10000
                    and config["forecast"] == {"forecast_bps": 40, "forecast_horizon": 21,
                                               "risk_aversion": 20, "risk_model": "total"}
                    and config["lookback_days"] == 252 and config["is_days"] == 90
                    and config["oos_days"] == config["step_days"] == 30 and config["expanding"]
                    and config["rebalance_every"] == 21 and config["n_folds"] == 64,
                    "unexpected policy")
            drops_signal = name in {"ablation", "legacy"}
            if name in {"market", "matched", "ablation"}:
                require(shared_candidate is None or shared_candidate == doc["oos_history"],
                        "control choice altered the candidate")
                shared_candidate = doc["oos_history"]
            if drops_signal:
                require(shared_control is None or shared_control == c,
                        "identical controls have different paths")
                shared_control = c
            require(p["control_optimizer"] == ("MeanVariance" if drops_signal else "RiskParity")
                    and p["control_signals"] == (BASE if drops_signal else signals)
                    and doc["matched_control_exposure_at_rebalance"] == (name in {"matched", "standalone"}),
                    "unexpected control")
            xs = [r["net_return"] for r in doc["oos_history"]]
            ys = c["oos_net_returns_in_date_order"]
            risk(xs, a)
            risk(ys, c)
            same(statistics.fmean(r["invested"] for r in doc["oos_history"]), a["mean_invested"])
            valid = []
            for i, fold in enumerate(doc["folds"]):
                window = xs[i*30:(i+1)*30]
                require(fold["fold"] == i and fold["oos_start"] == str(dates[i*30])
                        and fold["oos_end"] == str(dates[i*30+29]), "incorrect fold bounds")
                risk(window, fold, fold=True)
                sharpe = fold["oos_sharpe"]
                if fold["is_sharpe"] > 0:
                    valid.append(sharpe / fold["is_sharpe"])
                    same(valid[-1], fold["wfe_ratio"])
                else:
                    require(fold["wfe_ratio"] is None, "undefined efficiency used")
            require(len(valid) == a["wfe_valid_folds"], "incorrect WFE sample count")
            same(statistics.fmean(valid), a["wfe"])
            same(max(f["oos_max_drawdown"] for f in doc["folds"]), a["worst_fold_drawdown"])
            require(str(verify_gate(doc)) == row["subset_threshold_pass"], "incorrect threshold result")
            require((p["block_bars"], p["sample_count"], p["repetitions"], p["seed"])
                    == (21, 1920, 5000, 20261227), "resampling plan changed")
            lo, hi = interval([x-y for x, y in zip(xs, ys)])
            same(lo, p["percentile_95"][0])
            same(hi, p["percentile_95"][1])
            for column, value in {
                "mean_invested": a["mean_invested"], "candidate_sharpe": a["oos_sharpe"],
                "candidate_dd": a["oos_max_drawdown"], "candidate_total": a["total_return"],
                "profit_factor": a["oos_profit_factor"], "wfe": a["wfe"],
                "control_invested": c["mean_invested"], "control_sharpe": c["oos_sharpe"],
                "control_dd": c["oos_max_drawdown"], "control_total": c["total_return"],
                "daily_diff_bp": 10000*p["mean_daily_delta"], "lower_bp": 10000*lo, "upper_bp": 10000*hi,
            }.items():
                same(float(row[column]), value)
            print("Audited", label)
    print("All 15 comparisons passed. AMD and CCI remain absent from the reviewed snapshot.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
