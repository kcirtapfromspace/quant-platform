import type { QueryClient } from '@tanstack/react-query';
import { accountQuery } from '../lib/account';
import { coinHistoryQuery, coinResultsQuery, cryptoQuery } from '../lib/crypto';
import { dydxHoursQuery, dydxQuery } from '../lib/dydx';
import { code, type Code } from '../lib/loadCode';
import { historyQuery, quotesQuery, riskSnapshotQuery, signalsQuery } from '../lib/queries';
import { strategiesQuery } from '../lib/strategies';

export interface Page {
  href: string;
  label: string;
  code: Code<object>;
  /** Fetches the data of the page. Done when its main part is there; the rest may take longer. */
  fetchData: (client: QueryClient, path: string) => Promise<unknown>;
}

const MARKETS = '/markets';
const CRYPTO = '/crypto';
const STRATEGIES = '/strategies';
export const stockPath = (symbol: string) => `${MARKETS}/${encodeURIComponent(symbol)}`;
export const coinPath = (symbol: string) => `${CRYPTO}/${encodeURIComponent(symbol)}`;
export const strategyPath = (key: string) => `${STRATEGIES}/${encodeURIComponent(key)}`;
/** Below the page for GMX: the one for dYdX. */
export const DYDX = `${CRYPTO}/dydx`;
export const dydxPath = (symbol: string) => `${DYDX}/${encodeURIComponent(symbol)}`;
/** Below the strategies for stocks: those for coins. */
export const COIN_STRATEGIES = `${STRATEGIES}/crypto`;
export const coinStrategyPath = (key: string) => `${COIN_STRATEGIES}/${encodeURIComponent(key)}`;
/** The stock in an address, or an empty text. */
export const stockAt = (path: string) => partAfter(MARKETS, path);
/** The coin in an address, or an empty text. */
export const coinAt = (path: string) => partAfter(CRYPTO, path);
export const isDydx = (path: string) => path === DYDX || path.startsWith(`${DYDX}/`);
/** The coin in an address of the page for dYdX, or an empty text. */
export const dydxCoinAt = (path: string) => partAfter(DYDX, path);
export const isCoinStrategies = (path: string) =>
  path === COIN_STRATEGIES || path.startsWith(`${COIN_STRATEGIES}/`);
/** The strategy for coins in an address, or an empty text. */
export const coinStrategyAt = (path: string) => partAfter(COIN_STRATEGIES, path);
/** The strategy in an address, or an empty text. */
export const strategyAt = (path: string) => partAfter(STRATEGIES, path);

const partAfter = (page: string, path: string) =>
  path.startsWith(`${page}/`) ? decode(path.slice(page.length + 1)) : '';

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
      void client.prefetchQuery(accountQuery);
      void client.prefetchQuery(riskSnapshotQuery);
      return client.prefetchQuery(quotesQuery);
    },
  },
  {
    href: MARKETS,
    label: 'Markets',
    code: code(() => import('./Markets')),
    fetchData: async (client, path) => {
      void client.prefetchQuery(signalsQuery);
      const quotes = client.fetchQuery(quotesQuery);
      const symbol = stockAt(path) || (await quotes)[0]?.symbol;
      await Promise.all([quotes, symbol && client.prefetchQuery(historyQuery(symbol))]);
    },
  },
  {
    href: CRYPTO,
    label: 'Crypto',
    code: code(() => import('./Crypto')),
    fetchData: async (client, path) => {
      if (isDydx(path)) {
        const { markets } = await client.fetchQuery(dydxQuery);
        const symbol = dydxCoinAt(path) || markets[0]?.symbol;
        const known = markets.some((market) => market.symbol === symbol);
        if (symbol && known) await client.prefetchQuery(dydxHoursQuery(symbol));
        return;
      }
      const crypto = await client.fetchQuery(cryptoQuery);
      const symbol = coinAt(path) || crypto.coins[0]?.symbol;
      const known = crypto.coins.some((coin) => coin.symbol === symbol);
      if (symbol && known) await client.prefetchQuery(coinHistoryQuery(symbol));
    },
  },
  {
    href: STRATEGIES,
    label: 'Strategies',
    code: code(() => import('./Strategies')),
    fetchData: (client, path) =>
      isCoinStrategies(path)
        ? Promise.all([client.prefetchQuery(cryptoQuery), client.prefetchQuery(coinResultsQuery)])
        : client.prefetchQuery(strategiesQuery),
  },
  {
    href: '/orders',
    label: 'Orders',
    code: code(() => import('./Orders')),
    fetchData: (client) => client.prefetchQuery(accountQuery),
  },
  {
    href: '/signals',
    label: 'Signals & risk',
    code: code(() => import('./Signals')),
    fetchData: (client) => {
      void client.prefetchQuery(riskSnapshotQuery);
      return Promise.all([client.prefetchQuery(signalsQuery), client.prefetchQuery(accountQuery)]);
    },
  },
];

export const pageAt = (path: string) =>
  pages.find(
    ({ href }) =>
      href === path ||
      (href === MARKETS && stockAt(path)) ||
      (href === CRYPTO && coinAt(path)) ||
      (href === STRATEGIES && strategyAt(path)),
  );

/** Gets a page ready before it is opened. Opening it tries again, and says what is wrong. */
export function preparePage(client: QueryClient, path: string): Promise<unknown> {
  const page = pageAt(path);
  if (!page) return Promise.resolve();
  return Promise.allSettled([page.code.load(), page.fetchData(client, path)]);
}
