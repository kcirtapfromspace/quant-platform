# Paper order recovery

This finite TLA+ model checks two sessions with two symbols each. Every order is a two-unit buy. The key is the **session and order slot**, so issuing a fresh client ID cannot hide a duplicate logical submission.

## Reproduce

Use Java 21, Python 3 and the [official TLA+ v1.8.0 release](https://github.com/tlaplus/tlaplus/releases/tag/v1.8.0). From `quant-rs`, download the jar outside the repository and check its [published SHA-256 digest](https://api.github.com/repos/tlaplus/tlaplus/releases/tags/v1.8.0) before running it.

```sh
export TLA2TOOLS_JAR="$(mktemp -d)/tla2tools.jar"
curl -fLsS https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar -o "$TLA2TOOLS_JAR" &&
printf '%s  %s\n' 660e7b331afbf57249801377f8352d12d953c838bf94e1dedd6b4c42bc6766c8 "$TLA2TOOLS_JAR" | shasum -a 256 -c - &&
python3 verification/orders/check.py --self-test
```

The checker runs TLC in temporary directories with no broker access. TLC revision `52a6ba2` generated 24,868 states, found 7,939 distinct states and exhausted the queue at depth 31. The optional self-test then injects five faults in separate copies. Each must produce the named counterexample.

| Invariant | Injected fault |
| --- | --- |
| `DistinctRemoteOrders` | Accept the same broker order ID for independent intents |
| `AtMostOnePost` | Retry immediately after an unacknowledged POST |
| `DurableBeforePost` | Skip persisting the intent |
| `NoTradingWhileUnresolved` | Accept a mismatched broker position |
| `NoDoubleCount` | Add an already reconciled balance twice |

## Correspondence and limits

- [The runner](../../quant-cli/src/cmd_run.rs) holds a single ledger lock. The model assumes successful risk and plan checks before [the SQLite session claim](../../quant-oms/src/store.rs). A crash can leave a claimed session with no orders.
- [Execution](../../quant-cli/src/cmd_run/execution.rs) saves each intent before POST. A recorded acknowledgement allows the next order in that approved batch while the first may still be open. A lost response abandons the batch. The model permits a crash before or after any durable write or POST.
- A new batch requires terminal reports matching all active intents and a matching position snapshot. Rejection, open partial fills, cancellation after a partial fill and full fills are distinct outcomes. The order statuses and position changes commit atomically.
- A pending intent with no matching broker record can block future batches indefinitely, including after a crash immediately before POST. This is a safety check. It gives no guarantee of eventual recovery or execution.
- The model allows another reconciliation attempt after a completed cycle. The runner can skip that attempt until the next session. The monotonic session claim prevents another batch for the completed session in either case.

## Comparing the model with Rust

[RecoveryCases.tla](RecoveryCases.tla) observes the successors of every first-session checking state after both POST attempts. The first order was acknowledged. The second may still be pending. A snapshot permits settlement if at least one successor reaches `ready`, even when aborting is also possible. The observer preserves the original actions and invariants.

The checker regenerates the projection in memory. It requires an exact match with [recovery.tsv](recovery.tsv), including 18 settlements and 252 blocks. After an intentional model change, review the new outcomes before using `python3 verification/orders/check.py --write-cases` to refresh that fixture.

The [Rust recovery tests](../../quant-cli/src/cmd_run/recovery_cases.rs) submit both orders to a broker double, reopen the SQLite ledger and exercise production reconciliation for every row. They check the decision, cash, applied quantities, terminal statuses and preservation of unsettled intents. Successful snapshots are reconciled again without order history. A stale empty open-order list forces the runner to check the individual reports. Unavailability is represented by a missing lookup and a bad identity by a wrong client ID.

```sh
cargo test --locked -p quant-cli recovery_cases -- --nocapture
```

The model assumes durable transactions, one writer and accurate terminal reports. It omits price, cash, risk arithmetic, fractional rounding, external orders and transport internals. The 270 observations cover a particular reconciliation boundary. A proof that all Rust executions refine the model remains open.
