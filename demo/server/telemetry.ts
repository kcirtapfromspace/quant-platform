import { readFileSync } from 'node:fs';
import type { RiskSnapshot, StrategySnapshot, StrategyState } from '../src/types.js';

const unavailable: StrategySnapshot = {
  source: 'unavailable', strategies: [], portfolio_positions: null, as_of: null,
};

function count(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

// A malformed or unreadable file must never switch a paper session to sample data.
export function readStrategies(path: string, samples?: StrategyState[]): StrategySnapshot {
  try {
    const parsed = JSON.parse(readFileSync(path, 'utf8'));
    const doc = Array.isArray(parsed) ? { strategies: parsed } : parsed;
    if (!doc || ![undefined, 1, 2].includes(doc.schema_version)
      || !Array.isArray(doc.strategies) || !doc.strategies.length) return unavailable;

    const legacy = doc.schema_version !== 2;
    const strategies: StrategyState[] = [];
    for (const row of doc.strategies) {
      if (!row || typeof row.strategy_key !== 'string' || !row.strategy_key
        || typeof row.name !== 'string' || !row.name
        || !['active', 'halted', 'paper', 'backtesting'].includes(row.status)
        || !['bull', 'bear', 'sideways'].includes(row.regime)
        || !['Time-series', 'Factor', 'Cross-sectional'].includes(row.category)
        || !Number.isFinite(row.signal_confidence)
        || row.signal_confidence < 0 || row.signal_confidence > 1
        || strategies.some(s => s.strategy_key === row.strategy_key)) return unavailable;

      // The old writer put the count of positive signals in "positions"
      // and a hard-coded zero in "daily_pnl". Neither was an observation.
      strategies.push({
        ...row,
        positions: legacy ? null : count(row.positions),
        signal_count: count(legacy ? row.signal_count ?? row.positions : row.signal_count),
        daily_pnl: Number.isFinite(row.daily_pnl) && !(legacy && row.daily_pnl === 0)
          ? row.daily_pnl : null,
      });
    }
    return {
      source: 'paper', strategies,
      portfolio_positions: legacy ? null : count(doc.portfolio_positions),
      as_of: typeof doc.as_of === 'string' ? doc.as_of
        : typeof doc.timestamp === 'string' ? doc.timestamp : null,
    };
  } catch (err) {
    return samples && (err as NodeJS.ErrnoException).code === 'ENOENT'
      ? { ...unavailable, source: 'simulation', strategies: samples }
      : unavailable;
  }
}

// An account snapshot alone supplies neither a return history nor a halt flag.
export function paperRisk(
  nav?: string,
  positions?: Array<{ symbol: string; market_value: string }>,
): RiskSnapshot {
  const missing: RiskSnapshot = {
    source: 'unavailable', var95: null, var99: null, drawdown: null,
    maxDrawdown: null, circuitBreakerArmed: null, positionLimitUtilization: null,
  };
  if (typeof nav !== 'string') return missing;
  const reference = Number(nav) * 0.05;
  // The broker adapter also returns [] on read errors. Avoid claiming zero holdings.
  if (!Number.isFinite(reference) || reference <= 0 || !Array.isArray(positions)
    || !positions.length) return missing;
  const usage = [];
  for (const p of positions) {
    if (!p || typeof p.symbol !== 'string' || !p.symbol.trim()
      || typeof p.market_value !== 'string' || !p.market_value.trim()) return missing;
    const utilization = Math.abs(Number(p.market_value)) / reference;
    if (!Number.isFinite(utilization)) return missing;
    usage.push({ symbol: p.symbol, utilization });
  }
  return {
    ...missing, source: 'paper',
    positionLimitUtilization: usage.sort((a, b) => b.utilization - a.utilization).slice(0, 10),
  };
}
