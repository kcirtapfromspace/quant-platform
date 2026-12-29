import type { QueryClient } from '@tanstack/react-query';
import { accountQuery } from '../lib/account';
import { DYDX, PLAY, usualAccount } from '../lib/accounts';
import { balancesQuery, FIRST_RANGE, stopsQuery } from '../lib/balances';
import { coinResultsQuery, cryptoQuery, strategyTradesQuery } from '../lib/crypto';
import { dydxQuery } from '../lib/dydx';
import { etradeQuery } from '../lib/etrade';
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
/** The one page for crypto, with one account or all of a kind chosen, and with a coin or without. */
export const cryptoPath = (account: string, symbol?: string) =>
  [CRYPTO, account, symbol].filter(Boolean).join('/');
/** Its chart, with what an account has of the coin. */
export const coinPath = (symbol: string, account = PLAY) => `${cryptoPath(account, symbol)}#chart`;
export const strategyPath = (key: string) => `${STRATEGIES}/${encodeURIComponent(key)}`;
/** Below the strategies for stocks: those for coins. */
export const COIN_STRATEGIES = `${STRATEGIES}/crypto`;
export const coinStrategyPath = (key: string) => `${COIN_STRATEGIES}/${encodeURIComponent(key)}`;
/** The stock in an address, or an empty text. */
export const stockAt = (path: string) => partAfter(MARKETS, path);
/** The account and the coin in an address of the page for crypto. */
export function cryptoPlace(path: string): { account?: string; symbol?: string } {
  const parts = partAfter(CRYPTO, path).split('/').filter(Boolean);
  // The names of accounts have small letters, and those of coins large ones.
  const symbol = parts.find((part) => part === part.toUpperCase());
  const account = parts.find((part) => part !== symbol);
  // An address with only a coin is from before the accounts had one, when it was for play money.
  return { account: account ?? (symbol && PLAY), symbol };
}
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
      void client.prefetchQuery(etradeQuery('real'));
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
      const { account } = cryptoPlace(path);
      void client.prefetchQuery(stopsQuery);
      void client.prefetchQuery(strategyTradesQuery);
      const balances = (of: string) => client.prefetchQuery(balancesQuery(of, FIRST_RANGE));
      const dydx = client.prefetchQuery(dydxQuery);
      const crypto = client.fetchQuery(cryptoQuery);
      await Promise.all([
        account ? balances(account) : crypto.then((crypto) => balances(usualAccount(crypto))),
        crypto,
        // Every other account can be shown without it.
        account === DYDX && dydx,
      ]);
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
      (href === CRYPTO && partAfter(CRYPTO, path)) ||
      (href === STRATEGIES && strategyAt(path)),
  );

/** Gets a page ready before it is opened. Opening it tries again, and says what is wrong. */
export function preparePage(client: QueryClient, path: string): Promise<unknown> {
  const page = pageAt(path);
  if (!page) return Promise.resolve();
  return Promise.allSettled([page.code.load(), page.fetchData(client, path)]);
}
