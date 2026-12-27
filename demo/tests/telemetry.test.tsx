// Run offline with node --import tsx --test tests/telemetry.test.tsx.
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { after, test } from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { paperRisk, readStrategies } from '../server/telemetry.js';
import { RiskMonitor } from '../src/pages/RiskDashboardPage.js';
import { StrategyMonitor } from '../src/pages/StrategyMonitorPage.js';
import type { StrategyState } from '../src/types.js';

const dir = mkdtempSync('.telemetry-test-');
after(() => rmSync(dir, { recursive: true, force: true }));
const sample: StrategyState = {
  strategy_key: 'momentum_us_equity', name: 'Momentum US Equity', category: 'Time-series',
  signal_confidence: 0.62, status: 'active', regime: 'bull', daily_pnl: 0, positions: 4,
};

test('schema v2 renders signals separately from actual holdings and missing P&L', () => {
  const path = dir + '/v2.json';
  writeFileSync(path, JSON.stringify({
    schema_version: 2, as_of: '2026-03-31', n_symbols: 8, portfolio_positions: 2,
    strategies: [{ ...sample, status: 'halted', daily_pnl: null, positions: null, signal_count: 4 }],
  }));
  const snapshot = readStrategies(path, [sample]);
  const html = renderToStaticMarkup(<StrategyMonitor snapshot={snapshot} />);
  assert.match(html, /Paper snapshot · 2026-03-31/);
  assert.match(html, /HALTED/);
  assert.match(html, /4 positive signals/);
  assert.match(html, /Portfolio Positions<\/span><span[^>]*>2</);
  assert.equal(html.match(/Unavailable/g)?.length, 2);
  assert.doesNotMatch(html, /\$0|SIMULATION|Regime Timeline|<button/);
});

test('legacy zero P&L and pseudo-positions never become observations', () => {
  const path = dir + '/legacy.json';
  for (const data of [[sample], { strategies: [sample] }]) {
    writeFileSync(path, JSON.stringify(data));
    const snapshot = readStrategies(path);
    assert.equal(snapshot.portfolio_positions, null);
    assert.equal(snapshot.strategies[0].daily_pnl, null);
    assert.equal(snapshot.strategies[0].positions, null);
    assert.equal(snapshot.strategies[0].signal_count, 4);
    assert.doesNotMatch(renderToStaticMarkup(<StrategyMonitor snapshot={snapshot} />), /\$0/);
  }
});

test('only an explicitly allowed missing file uses marked samples', () => {
  const path = dir + '/missing.json';
  assert.equal(readStrategies(path).source, 'unavailable');
  const snapshot = readStrategies(path, [sample]);
  assert.match(renderToStaticMarkup(<StrategyMonitor snapshot={snapshot} />), /SIMULATION/);
  for (const content of ['{', '[]', '[{}]', '{"schema_version":3,"strategies":[]}']) {
    writeFileSync(path, content);
    assert.equal(readStrategies(path, [sample]).source, 'unavailable');
  }
});

test('paper risk shows only verified position data and never infers a safe state', () => {
  const positions = [{ symbol: 'ABC', market_value: '-250' }];
  const risk = paperRisk('10000', positions);
  assert.deepEqual(risk.positionLimitUtilization, [{ symbol: 'ABC', utilization: 0.5 }]);
  for (const result of [risk, paperRisk(), paperRisk('0', positions), paperRisk('10000', [])]) {
    assert.equal(result.circuitBreakerArmed, null);
    assert.equal(result.drawdown, null);
    const html = renderToStaticMarkup(<RiskMonitor risk={result} />);
    assert.match(html, /circuit breaker status are unavailable/);
    assert.doesNotMatch(html, /SAFE|nominal|SIMULATION|Stress Scenarios|Correlation Matrix/);
    assert.equal(html.includes('ABC'), result === risk);
  }
});

test('sample risk data is labeled', () => {
  const html = renderToStaticMarkup(<RiskMonitor risk={{
    source: 'simulation', var95: 0.01, var99: 0.02, drawdown: 0.01, maxDrawdown: 0.03,
    circuitBreakerArmed: false, positionLimitUtilization: [],
  }} />);
  assert.match(html, /SIMULATION/);
  assert.doesNotMatch(html, /CIRCUIT SAFE/);
});
