# Batch funding and settlement

From `quant-rs` with Java 21, Python 3, and [the same local TLC jar as the order checks](../orders/README.md), run

```sh
TLA2TOOLS_JAR=/path/to/tla2tools.jar python3 verification/funds/check.py --self-test
```

The script runs in temporary directories without broker access. TLC revision `52a6ba2` generated 4,031 states, found 1,647 distinct states and exhausted its queue at depth 8. Omit `--self-test` for the main safety check alone.

## What the model checks

[The execution planner](../../quant-cli/src/cmd_run/execution.rs) admits orders against settled cash, buying power and gross headroom. This model starts after sizing and the fee buffer have determined the candidate quantities and caps. The separate [paper order model](../orders/) covers crashes and retries.

- A batch starts with two inventory ticks of symbol 1 at a mark of 20. A request to sell three is clipped to two. Requests to buy two ticks of symbol 2 and three ticks of symbol 3 have limits of 20 and 30. The per-symbol cap of 60 clips the second buy to two.
- Four accounts vary opening cash, buying power and gross cap. Both buy admission orders are checked. An unfunded order is skipped. The planner cannot release headroom or spend proceeds from a requested sale.
- Each fill transfers one inventory tick. Buys pay their limit or ten money ticks less. Sales receive 10 or 20 before fees. All prices are multiples of ten, so the illustrative 10% fee is exact in integer ticks. Cash includes fees on both legs. A full two-buy reservation costs 110 ticks.
- Orders can fill in any order, fail before execution or stop after a partial fill. Outstanding obligations must stay funded. Settlement copies confirmed cash and applies only the new quantity. Repeating settlement must leave the book unchanged.

The self-test makes six independent changes. Each must fail its named invariant.

| Invariant | Deliberate fault |
| --- | --- |
| `NoOverdraft` | Allow a purchase at a price of 200 ticks, exceeding both buy limits |
| `NoOversell` | Skip the inventory clamp |
| `FeesIncluded` | Reserve principal alone |
| `NoAssumedProceeds` | Credit expected sale proceeds at admission |
| `WithinCaps` | Ignore existing exposure in gross headroom |
| `NoDoubleApplication` | Reapply the cumulative quantity on every report |

Three additional checks require reachable examples. Both buys can fill at their limits before the sale, leaving ten cash ticks. That amount also survives a failed sale. All three orders can stop after one fill each and settle with 96 cash ticks.

This bounded model assumes one reconciled batch, stable reservation marks and accurate cumulative reports. It omits market repricing, external activity, pre-sizing and scaling, floating-point rounding, broker-specific fee schedules and liveness. The exposure checks use reservation marks. The model does not certify the Rust implementation.
