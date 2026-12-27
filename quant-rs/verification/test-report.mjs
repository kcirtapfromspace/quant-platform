// Run after a real proof pass to exercise rejection of incomplete evidence.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { checkReport } from "./check-kani.mjs";

const verified = JSON.parse(readFileSync(process.argv[2], "utf8"));
checkReport(verified);
const mutations = [
  d => { d.harnesses.pop(); d.harness_selection.matched_count--; },
  d => { d.harnesses[0].covers.satisfied.pop(); },
  d => { d.harnesses[0].outcome.verdict = "FAILURE"; },
  d => { d.configuration.checks.unwinding = false; },
  d => { d.harnesses[0].checks.success--; },
  d => { d.harnesses[0].unsupported_constructs.push({ status: "UNDETERMINED" }); },
  d => { d.harnesses[0].attributes.stubs.push("mock"); },
  d => { d.harnesses[0].covers.satisfied[0] = "copied.cover.1"; },
  d => { d.harnesses[0].checks.undetermined.push("unchecked assertion"); },
  d => { d.harnesses[0].n_properties++; },
  d => { d.harnesses[0].resolved_unwind = 1; },
  d => { d.summary.successful--; },
  d => { d.configuration.checks.ignore_global_asm = true; },
];
for (const mutate of mutations) {
  const broken = structuredClone(verified);
  mutate(broken);
  assert.throws(() => checkReport(broken), assert.AssertionError);
}
console.log("Rejected all", mutations.length, "incomplete or invalid proof reports");
