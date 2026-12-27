# Paired allocation study

Keep risk parity as the default. The close-based Bollinger candidate held a great deal of cash. Matching gross investment at each rebalance removes most of the apparent difference in drawdown. All three matched intervals include zero.

This is a historical research exercise. Its results give no authorization to route orders.

## What ran

The fixed 50-name QUA-85 roster comes from `quant/scripts/run_signal_expansion_backtest.py` at commit `512257498a0b64c932f933db9dcb315b70a06193`. The reviewed DuckDB file lacks AMD and CCI. The first command must reject that request. The program then writes a separate roster of 48 names for an explicitly incomplete follow-up. The current Rust policies differ from the previous Python study.

- The snapshot contains 2,011 aligned daily bars from 2 January 2018 through 31 December 2025. The first 90 bars supply training history. Sixty-four adjacent 30-bar test windows cover 1,920 bars from 11 May 2018 through 30 December 2025. One trailing bar is unused. Expanding training replays have a separate clock. A single portfolio carries weights, balances and its peak across all test windows.
- Each starting NAV is USD 1 million. Rebalance every 21 bars, using prior closes and up to 252 observed returns. The portfolio is long only with a 10% per-asset target cap at rebalance. Uninvested cash earns zero. Weights drift between rebalances. The candidate uses total variance, a risk-aversion coefficient of 20, and 40 basis points per unit of combined score over 21 bars. These are illustrative inputs without historical calibration.
- The return model assumes immediate execution at the previous close, an optimistic assumption because the signal includes that close. Costs apply to buys and sells. Each leg pays the stated one-way rate on absolute traded weight. The candidate also penalizes trading in its objective. The model excludes spread, impact, order minimums, partial fills, settlement delays and session halts. The paper runner has separate execution rules.
- The primary comparison uses momentum, close-based Bollinger reversion and trend. The risk-parity control is scaled to the candidate's total investment at each out-of-sample rebalance, before the next return. Each pays its own costs. They can drift apart before the next rebalance. This controls investment level, leaving different exposures to individual assets, sectors and factors.
- Each interval uses 5,000 paired moving-block resamples with seed 20261227. Draw overlapping, non-wrapping 21-bar blocks with replacement, truncate the last one, and take the 2.5th and 97.5th percentiles of the mean daily differences. The 15 comparisons are descriptive and unadjusted for multiple testing.

## Matched comparison on 48 names

The daily difference is the candidate's net return less the matched control's net return in basis points. The drawdown is the largest decline from a running high over the full test path. The final column uses only the thresholds in the application.

| Cost per side | Mean invested | Sharpe | Drawdown | Daily difference | 95% interval | Subset threshold |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5 bp | 4.45% | 0.621 | 1.69% | +0.005 | −0.125 to +0.149 | Pass |
| 10 bp | 3.44% | 0.697 | 1.27% | +0.024 | −0.082 to +0.139 | Pass |
| 20 bp | 1.72% | 0.510 | 0.70% | −0.021 | −0.069 to +0.023 | Fail |

At 10 bp the candidate returned 3.26% cumulatively against 2.78% for the matched control. Unscaled risk parity returned 258.40%, with a 31.96% drawdown and 1.054 Sharpe. Comparing the low-risk candidate directly with a fully invested portfolio confounds stock selection with cash allocation.

The subset requires complete data and all 64 folds, Sharpe at least 0.60, profit factor at least 1.10, drawdown below 20% with the implementation's tolerance, and walk-forward efficiency (WFE) at least 0.20. WFE averages test Sharpe divided by training Sharpe only for positive training Sharpe. At 10 bp the candidate has 63 such folds. Small positive denominators can inflate that measure.

| Trial | Candidate and comparator |
| --- | --- |
| `market` | Three signals versus unscaled risk parity |
| `matched` | Same candidate versus investment-matched risk parity |
| `ablation` | Same candidate versus momentum and trend using the same optimizer |
| `legacy` | Three signals with the legacy reversion proxy versus momentum and trend |
| `standalone` | Close-based Bollinger alone versus investment-matched risk parity |

At 10 bp, adding the close-based signal to momentum and trend changed the daily mean by −0.042 bp with an interval of −0.321 to +0.247 bp. For the legacy proxy the effect was +0.013 bp with an interval of −0.024 to +0.052 bp. Neither result justifies a default change.

## Reproduce

With Python 3.10 or newer, from `quant-rs`, use a closed copy of the reviewed snapshot and a new output directory. The scripts use the Python standard library. The runner verifies the exact database and roster digests and refuses to silently switch data.

```sh
cargo build --locked -p quant-cli
python3 -B verification/study/compare.py \
  --quant "${CARGO_TARGET_DIR:-target}/debug/quant" \
  --db "$HOME/.quant/universe_v2.duckdb" --out research-evidence --jobs 2
```

The following checks also work from an unpacked evidence archive without Rust or the original market database.

```sh
python3 -B verification/study/audit.py research-evidence
python3 -B verification/study/test_audit.py research-evidence
```

The auditor recomputes fee and turnover identities, equity, drawdown, Sharpe, profit factor, fold diagnostics, WFE from recorded training Sharpes, gate outcomes and confidence intervals from saved paths. It checks that changing only a control leaves the candidate path unchanged. The negative controls tamper with nine copies and require rejection. These checks cannot establish the provenance of the source prices, verify the unpublished training return path, or remove selection bias.

## Evidence needed for a product change

Resolve the missing names and verify corporate actions, delistings and dated universe membership. Record the signal, cost model, comparator and acceptance rule before evaluating a fresh period. Separate signal formation from an executable next-session price and include spreads, impact and income on idle cash. Re-evaluate at equal exposure and compare against simple cash and risk controls before a paper pilot.
