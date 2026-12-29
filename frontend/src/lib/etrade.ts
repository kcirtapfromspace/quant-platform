import { queryOptions } from '@tanstack/react-query';
import { answerFrom, post } from './apiClient';
import type { Balances, Range } from './balances';

/** The real accounts, or E*TRADE's sandbox with made-up ones. */
export type Place = 'real' | 'practice';

export type Kind = 'stock' | 'fund' | 'option' | 'other';

export interface Holding {
  id: number;
  /** For an option its description. */
  name: string;
  /** For an option that of its stock. */
  symbol: string;
  kind: Kind;
  option: { call: boolean; strike: number; expires: string } | null;
  /** Negative for a short position. */
  quantity: number;
  price: number | null;
  value: number | null;
  day_gain: number | null;
  /** Null also when E*TRADE does not know what the position cost. */
  gain: number | null;
  cost: number | null;
  lots: { bought: string; quantity: number; gain: number | null }[];
  /** Where a waiting order gets out of it. */
  stop: number | null;
}

export interface WaitingOrder {
  id: number;
  status: string;
  placed_at: number | null;
  symbol: string;
  is_option: boolean;
  /** E*TRADE's word, such as `SELL_CLOSE`. */
  action: string;
  quantity: number;
  filled: number;
  limit: number | null;
  stop: number | null;
  until_cancelled: boolean;
}

export interface EtradeAccount {
  id: string;
  name: string;
  /** Only the last four digits. */
  number: string;
  taxable: boolean;
  value: number | null;
  cash: number | null;
  positions: Holding[];
  /** Null when E*TRADE did not say which orders wait. */
  orders: WaitingOrder[] | null;
  problem: string | null;
}

export interface Advice {
  why: 'borrowed' | 'expires' | 'too_large' | 'losing' | 'tax_loss' | 'soon_long_term';
  account: string;
  position: number | null;
  name: string;
  text: string;
  careful: string | null;
  /** How much of the position to get out of. */
  sell: number | null;
}

export interface Etrade {
  logged_in: boolean;
  /** Without it, orders end with the preview. */
  sends_orders: boolean;
  /** The most that one order may buy for. */
  largest_buy: number;
  has_practice: boolean;
  updated_at: number | null;
  problem: string | null;
  accounts: EtradeAccount[];
  advice: Advice[];
}

export type Wish = { account: string } & (
  | { what: 'close'; position: number; quantity: number; limit: number | null }
  | { what: 'stop'; position: number; quantity: number; stop: number; keep: boolean }
  | { what: 'buy'; symbol: string; quantity: number; limit: number }
);

/** What E*TRADE says that an order would do. */
export interface Preview {
  id: string;
  good_until: number;
  order: {
    name: string;
    action: 'BUY' | 'SELL' | 'BUY_TO_COVER' | 'SELL_CLOSE' | 'BUY_CLOSE';
    quantity: number;
    limit: number | null;
    stop: number | null;
    until_cancelled: boolean;
  };
  total: number | null;
  commission: number | null;
  warnings: string[];
  can_be_sent: boolean;
}

export interface Sent {
  order: number;
  warnings: string[];
  view: Etrade;
}

export interface EtradeEvent {
  id: string;
  at: number;
  /** E*TRADE's word, such as `Bought`. */
  kind: string;
  symbol: string | null;
  quantity: number;
  price: number;
  /** Negative: money that went out. */
  amount: number;
}

/** All accounts together, by the name that the server has for them. */
export const ALL = 'all';

// A program of its own answers here (etrade-view), behind the same login as the rest.
const base = (place: Place) => (place === 'real' ? '/etrade' : '/etrade/practice');

export const etradeQuery = (place: Place) =>
  queryOptions({
    queryKey: ['etrade', place],
    queryFn: () => answerFrom<Etrade>(`${base(place)}/accounts`),
    staleTime: 30_000,
    refetchInterval: ({ state }) => (state.data?.logged_in ? 60_000 : false),
  });

export const etradeBalancesQuery = (account: string, range: Range) =>
  queryOptions({
    queryKey: ['etrade', 'balances', account, range],
    queryFn: () =>
      answerFrom<Balances>(`/etrade/balances/${encodeURIComponent(account)}?range=${range}`),
    refetchInterval: 60_000,
  });

export const etradeEventsQuery = (account: string) =>
  queryOptions({
    queryKey: ['etrade', 'events', account],
    queryFn: () => answerFrom<EtradeEvent[]>(`/etrade/events/${encodeURIComponent(account)}`),
  });

export const beginLogin = (place: Place) => post<{ url: string }>(`${base(place)}/login`, {});
export const finishLogin = (place: Place, code: string) =>
  post<Etrade>(`${base(place)}/login/finish`, { code });
export const logOut = (place: Place) => post<Etrade>(`${base(place)}/logout`, {});
export const previewOrder = (place: Place, wish: Wish) =>
  post<Preview>(`${base(place)}/orders/preview`, wish);
export const sendOrder = (place: Place, id: string) =>
  post<Sent>(`${base(place)}/orders/send`, { id });
export const cancelWaiting = (place: Place, account: string, order: number) =>
  post<Etrade>(`${base(place)}/orders/cancel`, { account, order });

/** What gets out of a position. */
export const wayOut = ({ quantity }: Holding) => (quantity > 0 ? 'Sell' : 'Buy back');

/** What of a position no order waits for. */
export function freeOf(held: Holding, orders: WaitingOrder[] | null) {
  const out = held.quantity > 0 ? ['SELL', 'SELL_CLOSE'] : ['BUY_TO_COVER', 'BUY_CLOSE'];
  const waiting = (orders ?? [])
    .filter((o) => o.symbol === held.symbol && o.is_option === (held.kind === 'option'))
    .filter((o) => out.includes(o.action))
    .reduce((sum, o) => sum + o.quantity - o.filled, 0);
  return Math.max(Math.abs(held.quantity) - waiting, 0);
}

const ACTIONS: Record<string, string> = {
  BUY: 'Buy',
  SELL: 'Sell',
  BUY_TO_COVER: 'Buy back',
  SELL_CLOSE: 'Sell',
  BUY_CLOSE: 'Buy back',
  SELL_SHORT: 'Sell short',
  BUY_OPEN: 'Buy',
  SELL_OPEN: 'Sell to open',
};
export const actionOf = (action: string) => ACTIONS[action] ?? action;
