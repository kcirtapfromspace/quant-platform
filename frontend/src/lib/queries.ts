import { queryOptions } from '@tanstack/react-query';
import { apiGet } from './apiClient';

/** A stock's last trade today, on the IEX exchange. */
export interface LivePrice {
  symbol: string;
  /** Trading day, as YYYY-MM-DD. */
  date: string;
  price: number;
  /** In milliseconds. */
  time: number;
  open: number;
  high: number;
  low: number;
  bid: number | null;
  ask: number | null;
  previous_date: string | null;
  previous_close: number | null;
}

/** The newest daily bar of a stock. While it has a live price, the day so far. */
export interface Quote {
  symbol: string;
  /** Trading day, as YYYY-MM-DD. */
  date: string;
  open: number;
  high: number;
  low: number;
  volume: number;
  adj_close: number;
  previous_close?: number | null;
  live?: LivePrice;
}

export interface Bar {
  /** Start of the trading day in seconds, UTC. */
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  /** Null for the day so far. */
  volume: number | null;
}

/** Directional scores from the default model, independent of any orders. */
export interface Signal {
  symbol: string;
  date?: string;
  as_of?: string;
  momentum_score: number;
  mean_reversion_score: number;
  trend_score: number;
  combined_target: number;
  /** Relative strength index, 0 to 100. */
  rsi: number | null;
}

export const signalDay = (signal: Signal) => signal.as_of ?? signal.date ?? null;

export const latestSignalDay = (signals: Signal[]) =>
  signals.reduce((latest, signal) => {
    const date = signalDay(signal);
    return date && date > latest ? date : latest;
  }, '');

/** The order program's own record. The halt can still be set when its measurements are old. */
export interface RiskSnapshot {
  circuitBreakerArmed: boolean | null;
  haltReason: 'daily' | 'drawdown' | null;
  marketSession: string | null;
  dataStatus: 'available' | 'partial' | 'unavailable' | 'invalid' | 'stale';
  /** Unreadable: the program has books, and nobody can tell what is in them. */
  source: 'oms' | 'metrics' | 'unavailable' | 'unreadable';
  /** The first day that the trading program was there to trade, and the account's value then. */
  since: string | null;
  startValue: number | null;
  /** The account's value when the program last looked. */
  lastValue: number | null;
}

export const quotesQuery = queryOptions({
  queryKey: ['quotes'],
  queryFn: () => apiGet<Quote[]>('/market/quotes'),
});

/** The dashboard asks for everything that starts with this again when the live feed is lost. */
export const LIVE = 'live';

export const livePricesQuery = queryOptions({
  queryKey: [LIVE, 'prices'],
  queryFn: () => apiGet<{ prices: LivePrice[] }>('/market/live').then(({ prices }) => prices),
});

export const signalsQuery = queryOptions({
  queryKey: ['signals'],
  queryFn: () => apiGet<Signal[]>('/signals'),
});

export const riskSnapshotQuery = queryOptions({
  queryKey: ['risk', 'snapshot'],
  queryFn: () => apiGet<RiskSnapshot>('/risk/snapshot'),
  // A halt can come at any time, independently of the daily prices.
  staleTime: 30_000,
  refetchInterval: 60_000,
});

/** Five years at once: the chart then changes its range without another request. */
export const historyQuery = (symbol: string) =>
  queryOptions({
    queryKey: ['history', symbol],
    queryFn: () => apiGet<Bar[]>(`/history/${encodeURIComponent(symbol)}?range=5y`),
  });

/** The day's change as a fraction, or null when there is no close before it. */
export function dayChange(quote: Quote): number | null {
  return quote.previous_close ? quote.adj_close / quote.previous_close - 1 : null;
}

/** The newest trading day in the data, or undefined when there is none. */
export function newestDay(quotes: Quote[]): string | undefined {
  return quotes.reduce<string | undefined>(
    (newest, { date }) => (!newest || date > newest ? date : newest),
    undefined,
  );
}
