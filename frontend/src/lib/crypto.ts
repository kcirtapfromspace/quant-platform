import { queryOptions } from '@tanstack/react-query';
import { apiGet, apiPost } from './apiClient';
import { LIVE, type Bar } from './queries';

export type Side = 'long' | 'short';

export interface Coin {
  symbol: string;
  price: number;
  /** Since midnight UTC, as a fraction. */
  day_change: number | null;
  /** Yearly cost of a position as a fraction of its size. Negative: it earns. */
  cost_long: number;
  cost_short: number;
  /** Dollars that can still be opened on GMX. */
  room_long: number;
  room_short: number;
}

export interface CryptoPosition {
  id: string;
  symbol: string;
  side: Side;
  size: number;
  payment: number;
  /** Null when nothing would be left. */
  leverage: number | null;
  entry_price: number;
  price: number;
  /** GMX's rules close the position here. Null when no price would do it. */
  liquidation_price: number | null;
  value: number;
  gain: number;
  /** Funding and borrowing so far. Negative: it earned. */
  costs: number;
  opened_at: number;
}

export interface CryptoTrade {
  id: string;
  symbol: string;
  side: Side;
  size: number;
  payment: number;
  entry_price: number;
  exit_price: number;
  gain: number;
  fees: number;
  costs: number;
  /** Closed by GMX's rules, not by you. */
  liquidated: boolean;
  opened_at: number;
  closed_at: number;
}

/** A real wallet. The server knows its public address, and no key. */
export interface Wallet {
  address: string;
  updated_at: number | null;
  /** Why the values are old, if they are. */
  problem: string | null;
  value: number;
  holdings: { symbol: string; amount: number; value: number }[];
  /** On GMX, without funding, borrowing and the fee of closing. */
  positions: {
    symbol: string;
    side: Side;
    size: number;
    entry_price: number;
    price: number;
    value: number;
    gain: number;
  }[];
}

/** The paper account for crypto. Times are in milliseconds, ratios are fractions. */
export interface Crypto {
  active: boolean;
  updated_at: number | null;
  /** Why the values are old, if they are. */
  problem: string | null;
  max_leverage: number;
  coins: Coin[];
  account: {
    start: number;
    value: number;
    cash: number;
    highest: number;
    drawdown: number;
  } | null;
  positions: CryptoPosition[];
  trades: CryptoTrade[];
  wallet: Wallet | null;
}

export interface Wish {
  symbol: string;
  side: Side;
  payment: number;
  leverage: number;
}

export interface Preview {
  size: number;
  price: number;
  impact: number;
  fee: number;
  cost_per_day: number;
  liquidation_price: number | null;
}

export const cryptoQuery = queryOptions({
  queryKey: [LIVE, 'crypto'],
  queryFn: () => apiGet<Crypto>('/crypto'),
});

const TEN_MINUTES = 600_000;

/** Daily prices, oldest first. The last day is not over. GMX tells no volume. */
export const coinHistoryQuery = (symbol: string) =>
  queryOptions({
    queryKey: ['coin-history', symbol],
    queryFn: async () => {
      const path = `/crypto/history/${encodeURIComponent(symbol)}`;
      const days = await apiGet<Omit<Bar, 'volume'>[]>(path);
      return days.map((day): Bar => ({ ...day, volume: null }));
    },
    refetchInterval: TEN_MINUTES,
  });

/** What a trade would get now. Asks again while it is shown, because prices move. */
export const previewQuery = (wish: Wish) =>
  queryOptions({
    queryKey: ['crypto-preview', wish],
    queryFn: () => apiPost<Preview>('/crypto/preview', wish),
    refetchInterval: 10_000,
    staleTime: 5_000,
    retry: false,
  });

/** Sending the same id twice opens one position. */
export const openPosition = (id: string, wish: Wish) =>
  apiPost<Crypto>('/crypto/positions', { id, ...wish });

export const closePosition = (id: string) =>
  apiPost<Crypto>(`/crypto/positions/${encodeURIComponent(id)}/close`, {});
