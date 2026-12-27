import { queryOptions } from '@tanstack/react-query';
import { apiGet } from './apiClient';

/** Ratios are fractions. */
export interface Period {
  gain: number;
  /** Null for less than a year. */
  yearly: number | null;
  worst_fall: number;
  /** Null for a short period, like the Sharpe ratio. */
  volatility: number | null;
  sharpe: number | null;
}

/** A play-money account that follows one strategy. */
export interface Book {
  /** What one dollar became, for each of the days. */
  values: number[];
  all: Period;
  year: Period | null;
  /** Null until there is a trading day after the one on which the strategy was written. */
  since: Period | null;
  /** Value of all trades in a year, as a multiple of the account. */
  traded_per_year: number;
  costs: number;
  invested: number;
  holdings: { symbol: string; share: number }[];
  /** Trading days until it decides again. 1 is the next one. */
  next_in: number;
  /** What it is going to trade at the next close. Null unless `next_in` is 1. */
  changes: { symbol: string; from: number; to: number }[] | null;
}

export interface Strategy {
  key: string;
  name: string;
  rule: string;
  /** Results after this day are a test. Those before it are hindsight. */
  since: string;
  /** Trading days from one decision to the next. */
  every: number;
  book: Book | null;
  /** Why there is no book. */
  problem: string | null;
}

export interface StrategyResults {
  start: string;
  as_of: string;
  /** Of each trade, as a fraction of its value. */
  cost: number;
  days: string[];
  /** Stocks without enough prices. */
  left_out: string[];
  /** The first one is what the others are compared with. */
  strategies: Strategy[];
}

export const strategiesQuery = queryOptions({
  queryKey: ['strategies'],
  queryFn: () => apiGet<StrategyResults>('/strategies/results'),
});
