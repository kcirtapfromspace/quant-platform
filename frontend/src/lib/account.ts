import { queryOptions, useMutation, useQueryClient, type QueryKey } from '@tanstack/react-query';
import { apiGet, apiPost } from './apiClient';
import { LIVE } from './queries';

export interface Position {
  symbol: string;
  /** Negative for a short position. */
  quantity: number;
  avg_cost: number;
  market_price: number;
  market_value: number;
  unrealized_pnl: number;
  day_pnl: number;
  /** Share of the account's value. */
  weight: number;
  /** An order that closes it is waiting. */
  closing: boolean;
}

export interface Order {
  id: string;
  symbol: string;
  side: string;
  type: string;
  quantity: number;
  filledQuantity: number;
  limitPrice: number | null;
  fillPrice: number | null;
  status: string;
  /** It can still be filled, or cancelled. */
  open: boolean;
  createdAt: number;
  filledAt: number | null;
}

/** Ratios are fractions: 0.08 is 8%. */
export interface Summary {
  value: number;
  cash: number;
  buying_power: number;
  day_change: number;
  day_change_ratio: number;
  unrealized_pnl: number;
  gross_exposure: number;
  net_exposure: number;
  n_long: number;
  n_short: number;
  /** Alpaca accepts no orders for this account. */
  blocked: boolean;
  /** A person stopped trading: Alpaca refuses new orders until that is lifted. */
  stopped: boolean;
  past: {
    highest: number;
    /** Null when the account has never been worth more than now. */
    highest_on: string | null;
    drawdown: number;
    max_drawdown: number;
    volatility: number | null;
  } | null;
}

/** The paper account, as Alpaca last reported it. Times are in milliseconds. */
export interface Account {
  connected: boolean;
  updated_at: number | null;
  /** Why the values are old, if they are. */
  problem: string | null;
  market: { open: boolean; next_open: number; next_close: number } | null;
  summary: Summary | null;
  positions: Position[];
  orders: Order[];
}

export const accountQuery = queryOptions({
  queryKey: [LIVE, 'account'],
  queryFn: () => apiGet<Account>('/account'),
});

const change = (path: string) => apiPost<Account>(`/account/${path}`, {});

export const closePosition = (symbol: string) =>
  change(`positions/${encodeURIComponent(symbol)}/close`);
export const cancelOrder = (id: string) => change(`orders/${encodeURIComponent(id)}/cancel`);
export const stopTrading = () => change('stop');
export const resumeTrading = () => change('resume');

/** Runs a change, and shows the account that comes back. */
export function useAccountChange<T>(run: () => Promise<T>, shownBy: QueryKey) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: run,
    onSuccess: (account) => client.setQueryData(shownBy, account),
    // A stop can be done without everything being sold, so the page asks how it is now.
    onError: () => client.invalidateQueries({ queryKey: shownBy }),
  });
}
