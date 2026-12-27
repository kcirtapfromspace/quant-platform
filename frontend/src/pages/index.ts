import type { QueryClient } from '@tanstack/react-query';
import { code, type Code } from '../lib/loadCode';
import {
  historyQuery,
  ordersQuery,
  positionsQuery,
  quotesQuery,
  riskQuery,
  signalsQuery,
} from '../lib/queries';

/** The chart library is the largest part of the dashboard, so only a stock's page loads it. */
export const priceChart = code(() => import('../components/PriceChart'));

export interface Page {
  href: string;
  label: string;
  code: Code<object>;
  /** Fetches the data of the page. Done when its main part is there; the rest may take longer. */
  fetchData: (client: QueryClient, path: string) => Promise<unknown>;
}

const MARKETS = '/markets';
export const stockPath = (symbol: string) => `${MARKETS}/${encodeURIComponent(symbol)}`;
/** The stock in an address, or an empty text. */
export const stockAt = (path: string) =>
  path.startsWith(`${MARKETS}/`) ? decode(path.slice(MARKETS.length + 1)) : '';

function decode(text: string): string {
  try {
    return decodeURIComponent(text);
  } catch {
    return text; // Not a valid address. The page then says that there is no such stock.
  }
}

export const pages: Page[] = [
  {
    href: '/',
    label: 'Overview',
    code: code(() => import('./Overview')),
    fetchData: (client) => {
      void client.prefetchQuery(signalsQuery);
      void client.prefetchQuery(positionsQuery);
      void client.prefetchQuery(ordersQuery);
      return client.prefetchQuery(quotesQuery);
    },
  },
  {
    href: MARKETS,
    label: 'Markets',
    code: code(async () => {
      const [page] = await Promise.all([import('./Markets'), priceChart.load()]);
      return page;
    }),
    fetchData: async (client, path) => {
      void client.prefetchQuery(signalsQuery);
      const quotes = client.fetchQuery(quotesQuery);
      const symbol = stockAt(path) || (await quotes)[0]?.symbol;
      await Promise.all([quotes, symbol && client.prefetchQuery(historyQuery(symbol))]);
    },
  },
  {
    href: '/orders',
    label: 'Orders',
    code: code(() => import('./Orders')),
    fetchData: (client) => client.prefetchQuery(ordersQuery),
  },
  {
    href: '/signals',
    label: 'Signals & risk',
    code: code(() => import('./Signals')),
    fetchData: (client) =>
      Promise.all([client.prefetchQuery(signalsQuery), client.prefetchQuery(riskQuery)]),
  },
];

export const pageAt = (path: string) =>
  pages.find(({ href }) => href === path || (href === MARKETS && stockAt(path)));

/** Gets a page ready before it is opened. Opening it tries again, and says what is wrong. */
export function preparePage(client: QueryClient, path: string): Promise<unknown> {
  const page = pageAt(path);
  if (!page) return Promise.resolve();
  return Promise.allSettled([page.code.load(), page.fetchData(client, path)]);
}
