import { queryOptions } from '@tanstack/react-query';
import { apiGet, apiPost } from './apiClient';
import type { Aim, AimWish, Side, Worth } from './crypto';
import { LIVE, type Bar } from './queries';

export interface DydxMarket {
  symbol: string;
  /** Whether dYdX trades it at the moment. */
  open: boolean;
  /** The oracle's price. Stops, funding and forced closes go by it. */
  price: number;
  /** Over 24 hours, as a fraction. */
  day_change: number | null;
  /** The best prices in the order book. */
  bid: number;
  ask: number;
  /** Longs pay shorts this part of the size in an hour. Negative: they get it. */
  funding: number;
  /** For an order that does not wait in the book, as a part of its size. */
  fee: number;
  max_leverage: number;
  /** How far the price goes on a normal day, as a fraction. */
  normal_day: number | null;
  /** Dollars in 24 hours. */
  volume: number;
  /** Dollars in open positions. */
  open_interest: number;
  /** Dollars that were traded in this hour, the one before, and a usual one of the last week. */
  hour: { began: number; so_far: number; last: number; usual: number } | null;
  /** Dollars that wait up to a distance from the middle. Null when the book ends before that. */
  depth: { within: number; bids: number | null; asks: number | null }[];
  /** Orders that are much larger than the others. Best price first. */
  large_bids: Waiting[];
  large_asks: Waiting[];
  /** Newest first. */
  prints: Print[];
}

export interface Waiting {
  price: number;
  value: number;
}

export interface Print {
  id: string;
  bought: boolean;
  price: number;
  size: number;
  /** dYdX closed somebody's position. */
  forced: boolean;
  at: number;
}

export interface DydxPosition {
  id: string;
  symbol: string;
  side: Side;
  coins: number;
  size: number;
  payment: number;
  /** Null when nothing would be left. */
  leverage: number | null;
  entry_price: number;
  price: number;
  stop: number;
  trailing: boolean;
  /** The stop is reached, and the book has too few orders to close the position. */
  stuck: boolean;
  liquidation_price: number | null;
  value: number;
  gain: number;
  /** Paid to the other side so far. Negative: it earned. */
  funding: number;
  /** Dollars that are lost at the first stop. */
  risk: number;
  target: Aim | null;
  opened_at: number;
}

export interface DydxTrade {
  id: string;
  symbol: string;
  side: Side;
  size: number;
  payment: number;
  entry_price: number;
  exit_price: number;
  gain: number;
  fees: number;
  funding: number;
  risk: number;
  closed_by: 'person' | 'stop' | 'target' | 'dydx';
  opened_at: number;
  closed_at: number;
}

export interface Dydx {
  /** Whether it is switched on. */
  active: boolean;
  updated_at: number | null;
  problem: string | null;
  /** dYdX refuses to answer this server, which does not ask any more. */
  blocked: boolean;
  /** The most that a position may lose at its stop, as a part of the account. */
  most_risk: number;
  fees_known: boolean;
  markets: DydxMarket[];
  account: Worth | null;
  positions: DydxPosition[];
  trades: DydxTrade[];
}

export interface DydxWish {
  symbol: string;
  side: Side;
  stop: number;
  trailing: boolean;
  /** What may be lost at the stop, as a part of the account. */
  risk: number;
  leverage: number;
  target?: AimWish;
}

export interface DydxPreview {
  coins: number;
  size: number;
  payment: number;
  /** The average of the orders that it takes. */
  price: number;
  /** How much worse that is than the middle of the book. */
  spread_cost: number;
  fee: number;
  funding_per_day: number;
  /** With both fees. */
  loss_at_stop: number;
  liquidation_price: number | null;
}

export const dydxQuery = queryOptions({
  queryKey: [LIVE, 'dydx'],
  queryFn: () => apiGet<Dydx>('/dydx'),
});

/** Oldest first, with the volume in dollars. The last one is not over. */
export const dydxHoursQuery = (symbol: string) =>
  queryOptions({
    queryKey: ['dydx-hours', symbol],
    queryFn: () => apiGet<Bar[]>(`/dydx/hours/${encodeURIComponent(symbol)}`),
    refetchInterval: 60_000,
  });

export const dydxDaysQuery = (symbol: string) =>
  queryOptions({
    queryKey: ['dydx-days', symbol],
    queryFn: () => apiGet<Bar[]>(`/dydx/days/${encodeURIComponent(symbol)}`),
    refetchInterval: 600_000,
  });

/** What a trade would get now. Asks again while it is shown, because prices move. */
export const dydxPreviewQuery = (wish: DydxWish) =>
  queryOptions({
    queryKey: ['dydx-preview', wish],
    queryFn: () => apiPost<DydxPreview>('/dydx/preview', wish),
    refetchInterval: 10_000,
    staleTime: 5_000,
    retry: false,
  });

/** Sending the same id twice opens one position. */
export const openDydx = (id: string, wish: DydxWish) =>
  apiPost<Dydx>('/dydx/positions', { id, ...wish });

export const closeDydx = (id: string) =>
  apiPost<Dydx>(`/dydx/positions/${encodeURIComponent(id)}/close`, {});

/** Null removes the target. */
export const setDydxTarget = (id: string, target: AimWish | null) =>
  apiPost<Dydx>(`/dydx/positions/${encodeURIComponent(id)}/target`, target);

export const dydxToCash = () => apiPost<Dydx>('/dydx/cash', {});

/** A stop that is a normal day's move away, at a round price. */
export function suggestedStop(
  price: number,
  normal_day: number | null | undefined,
  side: Side,
): number | null {
  if (normal_day == null) return null;
  const step = 10 ** Math.floor(Math.log10(price)) / 200;
  const exact = price * (1 + (side === 'long' ? -normal_day : normal_day));
  return Number((Math.round(exact / step) * step).toFixed(4));
}

export const middleOf = ({ bid, ask }: DydxMarket) => (bid + ask) / 2;
