import { queryOptions } from '@tanstack/react-query';
import { apiGet, apiPost } from './apiClient';
import { LIVE, type Bar } from './queries';
import type { Period } from './strategies';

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

/** A real wallet. This server knows its public address, and no key. */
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

/** What the program that trades the real wallet reports. Shares are of the wallet's value. */
export interface WalletReport {
  /** Without this it only watches. */
  live: boolean;
  updated_at: number | null;
  /** Why it cannot do what it should. */
  problem: string | null;
  /** The first value, with what was put in or taken out since. */
  start: number;
  started_at: number | null;
  value: number;
  highest: number;
  drawdown: number;
  loss_limit: number;
  /** Dollars that may go into coins within 24 hours. */
  buys_a_day: number;
  stopped: { at: number; by: 'person' | 'loss' } | null;
  /** The last finished day that it has decided with. */
  decided: string | null;
  targets: { symbol: string; share: number }[];
  held: { symbol: string; share: number }[];
  /** Newest first. */
  orders: {
    at: number;
    symbol: string;
    bought: boolean;
    value: number;
    price: number;
    fee: number;
    hash: string;
  }[];
  fees: number;
  busy: boolean;
  /** Stopped, and everything is sold. */
  in_cash: boolean;
  /** Newest first. Missing, like the limits, when the program is of a version without them. */
  moments?: WalletMoment[];
  /** In dollars: what a moment may lose at its stop, and how much it can buy for. */
  moment_limits?: { risk: number; most: number; least: number };
}

/** A breakout that the real wallet was told to buy. */
export interface WalletMoment {
  symbol: string;
  /** The end of the hour in which the price broke out. */
  hour: number;
  asked_at: number;
  state: 'asked' | 'open' | 'closed' | 'dropped';
  /** Why nothing was bought, or why there is no result. */
  why: string | null;
  paid: number | null;
  entry: number | null;
  stop: number | null;
  /** Since when the stop is hit. */
  hit_at: number | null;
  risk: number | null;
  /** In dollars, after the fees so far. */
  gain: number | null;
  /** A multiple of the risk. */
  result: number | null;
  closed_at: number | null;
}

export interface Trader {
  /** Why nothing new is known, if so. */
  silence: string | null;
  report: WalletReport | null;
}

export interface Worth {
  start: number;
  value: number;
  cash: number;
  highest: number;
  drawdown: number;
}

/** A strategy that trades on its own, with its own play money. */
export interface CoinStrategy {
  key: string;
  name: string;
  rule: string;
  /** What is known from past prices, for those that have no results to compare. */
  tested: string | null;
  since: string;
  every: 'day' | 'hour';
  account: Worth | null;
  /** The part of the value that is out of the strategy's reach. */
  saved: number;
  network_fees: number;
  positions: CryptoPosition[];
  /** Newest first. A sale has a negative size. */
  orders: {
    at: number;
    symbol: string;
    size: number;
    price: number;
    fee: number;
    network_fee: number;
  }[];
  /** Share of its money that it wants in each coin. Negative: a bet on a falling price. */
  targets: { symbol: string; share: number }[];
  /** The last finished day that it has decided with, or the end of the last hour. */
  decided: string | null;
  stopped: { at: number; by: 'person' | 'loss' } | null;
  /** Why it could not do what it should. */
  problem: string | null;
  /** Only for the strategy that asks before it opens a position. */
  moments?: Moments;
}

/** A price left its range, and a person can take part or not. Results are multiples of the risk. */
export interface Moment {
  id: string;
  symbol: string;
  side: Side;
  /** The end of the hour in which it happened, and the price then. */
  at: number;
  price: number;
  /** How far the price goes on a normal day, as a fraction. */
  day: number;
  ends_at: number;
  state: 'waiting' | 'taken' | 'skipped' | 'missed';
  /** What taking it would do now, in dollars. */
  offer: { price: number; stop: number; size: number; payment: number; risk: number } | null;
  taken: {
    entry: number;
    stop: number;
    risk: number;
    result: number | null;
    closed_at: number | null;
  } | null;
  /** What the rule made of it without a person, once that is over. */
  shadow: number | null;
}

/** Moments with the same answer, by what the rule made of them. */
export interface MomentGroup {
  count: number;
  finished: number;
  won: number;
  mean: number | null;
}

export interface Moments {
  waiting: Moment[];
  /** Newest first. */
  past: Moment[];
  taken: MomentGroup;
  skipped: MomentGroup;
  missed: MomentGroup;
  /** What the positions really brought, on average. */
  result: number | null;
}

/** The paper account for crypto. Times are in milliseconds, ratios are fractions. */
export interface Crypto {
  active: boolean;
  updated_at: number | null;
  /** Why the values are old, if they are. */
  problem: string | null;
  max_leverage: number;
  coins: Coin[];
  account: Worth | null;
  positions: CryptoPosition[];
  trades: CryptoTrade[];
  wallet: Wallet | null;
  /** The program that trades this wallet, if there is one. */
  trader: Trader | null;
  strategies: CoinStrategy[];
  /** A strategy stops when it is this far below its highest value. */
  loss_limit: number | null;
}

/** What a rule for coins would have done with one dollar. */
export interface CoinBook {
  values: number[];
  all: Period;
  year: Period | null;
  since: Period | null;
  traded_per_year: number;
  trades_per_year: number;
  invested: number;
  saved: number;
}

export interface CoinResults {
  start: string;
  as_of: string;
  cost: number;
  long_cost: number;
  saved: number;
  days: string[];
  /** The first one is what the others are compared with. */
  strategies: { key: string; name: string; since: string; book: CoinBook }[];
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

/** Finished hours on Coinbase, oldest first. */
export const coinHoursQuery = (symbol: string) =>
  queryOptions({
    queryKey: ['coin-hours', symbol],
    queryFn: () => apiGet<Bar[]>(`/crypto/hours/${encodeURIComponent(symbol)}`),
    refetchInterval: 60_000,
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

const strategy = (key: string, act: 'stop' | 'resume') =>
  apiPost<Crypto>(`/crypto/strategies/${encodeURIComponent(key)}/${act}`, {});
export const stopStrategy = (key: string) => strategy(key, 'stop');
export const resumeStrategy = (key: string) => strategy(key, 'resume');
const answer = (id: string, act: 'take' | 'skip' | 'wallet') =>
  apiPost<Crypto>(`/crypto/moments/${encodeURIComponent(id)}/${act}`, {});
/** Opens a position of play money with its stop. Doing it twice opens one. */
export const takeMoment = (id: string) => answer(id, 'take');
export const skipMoment = (id: string) => answer(id, 'skip');
/** Buys with real money, whatever was done with play money. Doing it twice buys once. */
export const buyMomentWithWallet = (id: string) => answer(id, 'wallet');
/** Stops every strategy and closes every position of the paper accounts. */
export const everythingToCash = () => apiPost<Crypto>('/crypto/cash', {});

/** Sells every coin of the real wallet. */
export const walletToCash = () => apiPost<Crypto>('/crypto/wallet/cash', {});
export const resumeWallet = () => apiPost<Crypto>('/crypto/wallet/resume', {});

/** Changes once a day. The server works it out again when a day is over. */
export const coinResultsQuery = queryOptions({
  queryKey: ['coin-results'],
  queryFn: () => apiGet<CoinResults>('/crypto/strategies/results'),
  refetchInterval: TEN_MINUTES,
});
