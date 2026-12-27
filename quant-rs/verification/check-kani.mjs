// Only a completed run of the named production proofs counts. A successful
// command with an empty filter or unsatisfiable coverage is insufficient.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const required = new Map([
  ["quant_signals::bollinger_close_matches_piecewise_score", 6],
  ["quant_risk::proofs::invalid_peak_cannot_approve_trading", 2],
  ["quant_risk::proofs::dyadic_drawdown_matches_integer_loss", 4],
  ["quant_risk::proofs::high_water_mark_cannot_fall", 2],
  ["quant_risk::proofs::hard_stop_dominates_and_only_daily_stop_can_expire", 4],
  ["quant_risk::proofs::buys_respect_all_three_independent_limits", 2],
  ["quant_risk::proofs::reserved_debit_strictly_decreases_spendable_cash", 4],
  ["quant_risk::proofs::sells_never_exceed_inventory_or_instruction", 2],
  ["quant_backtest::portfolio::proofs::valid_replay_range_bounds_the_first_trade", 4],
  ["quant_backtest::portfolio::proofs::policy_sees_only_prior_returns_and_last_closed_signal", 2],
  ["quant_backtest::walkforward::proofs::reject_invalid_window_lengths", 4],
  ["quant_backtest::walkforward::proofs::adjacent_windows_cover_each_test_bar_once", 3],
  ["quant_backtest::walkforward::proofs::default_windows_cover_full_history_up_to_configured_limit", 2],
  ["quant_portfolio::optimizer::proofs::portfolio_bounds_match_integer_budget", 3],
  ["quant_portfolio::optimizer::proofs::portfolio_output_rejects_nonfinite_or_overweight", 5],
  ["quant_portfolio::optimizer::mean_variance::proofs::portfolio_active_solver_matches_exact_pair", 5],
  ["quant_portfolio::optimizer::mean_variance::proofs::portfolio_total_public_correlated_with_cash", 4],
]);

export function checkReport(report) {
  assert.equal(report.schema_version, "0.1.0");
  assert.equal(report.tools.kani, "0.69.0");
  assert.match(report.tools.cbmc, /^6\.11\.0\b/);
  assert.equal(report.kani_commit_dirty, false);
  assert.equal(report.outcome.kind, "COMPLETED");
  assert.equal(report.run_state, "COMPLETE");
  assert.deepEqual(report.configuration.cbmc_args, []);
  assert.deepEqual(report.enabled_unstable_features, ["export-json"]);
  assert.deepEqual(report.harness_selection.requested_filters, []);
  assert.deepEqual(report.harness_selection.unmatched_filters, []);
  assert.equal(report.harness_selection.matched_count, report.harnesses.length);
  const flags = report.configuration.checks;
  for (const key of ["memory_safety", "overflow", "unwinding", "undefined_function", "assertion_reach_checks", "assert_contracts"]) {
    assert.equal(flags[key], true, "disabled Kani check " + key);
  }
  assert.equal(flags.prove_safety_only, false);
  assert.equal(flags.ignore_global_asm, false);
  const missing = new Set(required.keys());
  const seen = new Set();
  let witnesses = 0;
  let checks = 0;
  let successes = 0;
  for (const h of report.harnesses) {
    const name = h.crate_name + "::" + h.name;
    assert(!seen.has(name), "duplicate " + name);
    seen.add(name);
    missing.delete(name);
    assert.equal(h.outcome.kind, "COMPLETED", name);
    assert.equal(h.outcome.verdict, "SUCCESS", name);
    assert.equal(h.n_failed, 0, name);
    assert.equal(h.failure_kind, "NONE", name);
    assert.deepEqual(h.failed_properties, [], name);
    assert.equal(h.n_properties, h.checks.total + h.covers.total, name);
    assert.equal(h.attributes.kind, "Proof", name);
    assert.equal(h.is_automatically_generated, false, name);
    assert.equal(h.has_refcount_caveat, false, name);
    assert.equal(h.resolved_unwind, h.attributes.unwind_value, name);
    assert.equal(h.attributes.should_panic, false, name);
    assert.deepEqual(h.attributes.stubs, [], name);
    assert.deepEqual(h.attributes.verified_stubs, [], name);
    // These are reachability guards. SUCCESS proves the unsupported operation was avoided.
    for (const guard of h.unsupported_constructs) assert.equal(guard.status, "SUCCESS", guard.id ?? name);
    assert.equal(h.warnings_truncated, 0, name);
    assert.deepEqual(h.warnings, [], name);
    assert(h.checks.success > 0, "no checked assertions in " + name);
    assert.equal(h.checks.success + h.checks.unreachable.length, h.checks.total, name);
    for (const key of ["undetermined", "error", "unknown", "other"]) {
      assert.deepEqual(h.checks[key], [], name);
      assert.deepEqual(h.covers[key], [], name);
    }
    assert.deepEqual(h.checks.failure, [], name);
    assert.deepEqual(h.covers.unsatisfiable, [], name);
    assert.deepEqual(h.covers.unreachable, [], name);
    // Unreachable compiler/library panic guards occur on validated inputs.
    for (const check of h.checks.unreachable) {
      assert(/\.panic\.\d+$/.test(check), "unreachable proof assertion " + check);
    }
    assert(h.covers.total >= (required.get(name) ?? 1), "missing cover cases in " + name);
    const expected = Array.from({ length: h.covers.total }, (_, i) => h.name + ".cover." + (i + 1));
    assert.deepEqual([...h.covers.satisfied].sort(), expected.sort(), "unmet coverage in " + name);
    witnesses += h.covers.total;
    checks += h.checks.total;
    successes += h.checks.success;
  }
  assert.equal(missing.size, 0, "missing proofs " + [...missing].join(", "));
  assert.deepEqual(report.summary, {
    total: seen.size, successful: seen.size, failed: 0,
    checks_total: checks, checks_success: successes,
    covers_total: witnesses, covers_satisfied: witnesses,
  });
  return { proofs: seen.size, witnesses };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const result = checkReport(JSON.parse(readFileSync(process.argv[2], "utf8")));
  console.log("Verified", result.proofs, "required harnesses and", result.witnesses, "cover cases");
}
