import { queryOptions } from '@tanstack/react-query';
import { apiGet } from './apiClient';

/** The newest daily bar of a stock. */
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
}

export interface Bar {
  /** Start of the trading day in seconds, UTC. */
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

/** Scores run from -1 (sell) to 1 (buy). */
export interface Signal {
  symbol: string;
  date?: string;
  momentum_score: number;
  mean_reversion_score: number;
  trend_score: number;
  combined_target: number;
  /** Relative strength index, 0 to 100. */
  rsi: number;
}

export interface Order {
  id: string;
  symbol: string;
  side: string;
  type: string;
  quantity: number;
  limitPrice: number | null;
  fillPrice: number | null;
  status: string;
  createdAt: number;
  filledAt: number | null;
}

export interface Position {
  symbol: string;
  quantity: number;
  avg_cost: number;
  market_price: number;
  market_value: number;
  unrealized_pnl: number;
  weight: number;
}

export interface Risk {
  gross_exposure: number;
  net_exposure: number;
  unrealized_pnl: number;
  n_long: number;
  n_short: number;
  /** Null until something measures them. */
  rolling_vol_30d: number | null;
  max_drawdown: number | null;
}

export const quotesQuery = queryOptions({
  queryKey: ['quotes'],
  queryFn: () => apiGet<Quote[]>('/market/quotes'),
});

export const signalsQuery = queryOptions({
  queryKey: ['signals'],
  queryFn: () => apiGet<Signal[]>('/signals'),
});

export const ordersQuery = queryOptions({
  queryKey: ['orders'],
  queryFn: () => apiGet<Order[]>('/orders'),
});

export const positionsQuery = queryOptions({
  queryKey: ['positions'],
  queryFn: () => apiGet<{ positions: Position[] }>('/portfolio').then((p) => p.positions),
});

export const riskQuery = queryOptions({
  queryKey: ['risk'],
  queryFn: () => apiGet<Risk>('/risk'),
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
