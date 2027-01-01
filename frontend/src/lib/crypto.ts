import { queryOptions } from '@tanstack/react-query';
import { apiGet, apiPost } from './apiClient';
import { LIVE, type Bar } from './queries';
import type { Period } from './strategies';

export type Side = 'long' | 'short';

/** What an account has in the market, and what of it can be lost. All in dollars. */
export interface Exposure {
  long: number;
  short: number;
  /** How much less it is worth if the price goes to every stop. */
  at_stops: number;
  /** In coins and positions without a stop. Nothing says how much of it can be lost. */
  without_stop: number;
}

/** What happens when the price reaches a target. */
export type Then = 'show' | 'half' | 'all';

/** The prices between which a person wants to get out with a gain. */
export interface AimWish {
  from: number;
  to: number;
  then: Then;
}

export interface Aim extends AimWish {
  /** `from` is the edge that the price reaches first. It acts there, and only once. */
  reached_at: number | null;
}

/** Where the rule of a strategy gets out at its next decision. */
export interface WayOut {
  price: number;
  /** Whether it gets out below this price, and not above it. */
  below: boolean;
  at: number;
}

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
  /** What its coins cost now. */
  in_market: number;
  stop: number | null;
  lost_at_stop: number | null;
  /** Whether the stop follows the price. */
  trailing: boolean;
  /** Only a person sets one. */
  target: Aim | null;
  /** Only for strategies, where it can be worked out exactly. */
  way_out: WayOut | null;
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
  closed_by: 'person' | 'stop' | 'target' | 'rule' | 'gmx';
  opened_at: number;
  closed_at: number;
}

/** A real wallet. This server knows its public address, and no key. */
export interface Wallet {
  /** `wallet` for the one that the trading program uses. */
  id: string;
  name: string;
  /** Where it is in the order that the person chose. */
  place: number;
  address: string;
  updated_at: number | null;
  /** Why the values are old, if they are. */
  problem: string | null;
  value: number;
  holdings: Holding[];
  /** On GMX, without funding, borrowing and the fee of closing. */
  positions: {
    id: string;
    symbol: string;
    side: Side;
    size: number;
    entry_price: number;
    price: number;
    value: number;
    gain: number;
    /** When it was opened, or added to for the last time. */
    opened_at: number;
    /** The orders that wait at GMX to close it, or a part of it. */
    exits: { kind: 'stop' | 'target'; price: number; share: number }[];
  }[];
  networks: Network[];
  /** Dollars that GMX keeps for orders that are not carried out yet. */
  waiting: number;
  /** Null while nobody knows which coins have a stop. */
  exposure: Exposure | null;
}

export interface Holding {
  symbol: string;
  /** The key of its network. */
  network: string;
  amount: number;
  price: number;
  /** Over 24 hours, as a fraction. */
  day_change: number | null;
  value: number;
}

export interface Network {
  key: string;
  name: string;
  state: 'counted' | 'silent' | 'off';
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
  /**
   * Whether the rule may open shorts on GMX. Missing when the program is of a version that cannot.
   */
  may_bet?: boolean;
  /**
   * How many times as large as the wallet its positions may be together. Missing when the program is
   * of a version that borrows nothing.
   */
  leverage?: number;
  /** The end of the last hour that it has decided with. */
  decided: string | null;
  /** Negative for a short. Without what is borrowed. */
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
  /**
   * The positions on GMX in the coins that the program knows. Null until it has looked.
   * All of this is missing when the program is of a version that cannot change them.
   */
  positions?: WalletPosition[] | null;
  /** How many more there are, in other coins or markets. */
  other_positions?: number;
  /** Why it cannot see or change them. */
  positions_problem?: string | null;
  /** In dollars: what an order puts aside for GMX's keepers. */
  order_fee?: number | null;
  /** Newest first. */
  changes?: WalletChange[];
}

/** A position on GMX. All in dollars. */
export interface WalletPosition {
  /** GMX's name for it. */
  key: string;
  /** The rule opened it and closes it again. All others are the owner's, opened by hand. */
  by_rule?: boolean;
  /** And the rule has borrowed something for it. Missing when the program is of an older version. */
  borrows?: boolean;
  symbol: string;
  long: boolean;
  size: number;
  /**
   * When it was opened, or added to for the last time: GMX keeps no other. In milliseconds. The
   * entry is the mean of all that was added.
   */
  entered_at: number;
  entry: number;
  price: number;
  /** After all costs, also those of closing it. */
  gain: number;
  costs: number;
  /** What it pays when all of it is closed now. */
  brings: number;
  /** Coins that it stands for, and how much more it pays when the price is a dollar higher. */
  tokens: number;
  per_dollar: number;
  /** GMX closes it here. */
  liquidation: number | null;
  orders: WalletOrder[];
  /** How far the price goes on a normal day, as a fraction, and the stop that follows from it. */
  normal_day: number | null;
  sensible_stop: number | null;
}

/** An order that waits at GMX. */
export interface WalletOrder {
  kind: 'stop' | 'take_profit' | 'close';
  price: number;
  /** The part of the position that it closes. */
  share: number;
  /** GMX tried it, and could not. */
  frozen: boolean;
  /** The price that GMX gives it within seconds. */
  becomes: number | null;
  /** GMX removes it within seconds. */
  leaves: boolean;
}

export type PositionChange =
  'stop' | 'take_profit' | 'close' | 'remove_stop' | 'remove_take_profit';

/** What the owner or the rule wanted of a position on GMX. */
export interface WalletChange {
  id: number;
  position: string;
  symbol: string;
  long: boolean;
  /** Only the rule opens positions. */
  change: PositionChange | 'open';
  by_rule?: boolean;
  /** The price, or the part to close, or the dollars to open it with. */
  amount: number | null;
  /** In dollars, of what it opens. Missing when the program is of a version that borrows nothing. */
  size?: number | null;
  at: number;
  state: 'asked' | 'placed' | 'done' | 'ended' | 'failed';
  why: string | null;
  /** Dollars that GMX paid for it. */
  paid: number | null;
  ended_at: number | null;
  /** GMX does not have its order any more, and it is not known yet what became of it. */
  gone?: boolean;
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
  exposure: Exposure;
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
  orders: CoinOrder[];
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

/** Orders are newest first. A sale has a negative size. */
export interface CoinOrder {
  at: number;
  symbol: string;
  size: number;
  price: number;
  fee: number;
  network_fee: number;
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
  /** Wallets that a person connected, only to look at them. */
  wallets: Wallet[];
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
  stop?: number;
  trailing?: boolean;
  target?: AimWish;
}

export interface Preview {
  size: number;
  price: number;
  impact: number;
  fee: number;
  cost_per_day: number;
  liquidation_price: number | null;
  /** With both fees. */
  loss_at_stop: number | null;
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

/** A stop can only move closer to the price. */
export const setStop = (id: string, stop: number, trailing: boolean) =>
  apiPost<Crypto>(`/crypto/positions/${encodeURIComponent(id)}/stop`, { stop, trailing });

/** Null removes the target. */
export const setTarget = (id: string, target: AimWish | null) =>
  apiPost<Crypto>(`/crypto/positions/${encodeURIComponent(id)}/target`, target);

/** What the strategies have traded, by their key. */
export const strategyTradesQuery = queryOptions({
  queryKey: ['crypto-strategy-trades'],
  queryFn: () =>
    apiGet<Record<string, { orders: CoinOrder[]; trades: CryptoTrade[] }>>(
      '/crypto/strategies/trades',
    ),
  refetchInterval: 60_000,
});

/** Adds a wallet to look at. */
export const connectWallet = (address: string, name: string) =>
  apiPost<Crypto>('/crypto/wallets', { address, name });
export const renameWallet = (id: string, name: string) =>
  apiPost<Crypto>(`/crypto/wallets/${encodeURIComponent(id)}/name`, { name });
/** `ids` has every wallet. */
export const arrangeWallets = (ids: string[]) =>
  apiPost<Crypto>('/crypto/wallets/order', { ids });
export const removeWallet = (id: string, keep_history: boolean) =>
  apiPost<Crypto>(`/crypto/wallets/${encodeURIComponent(id)}/remove`, { keep_history });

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
/** `amount` is a price in dollars, or the part to close. The wallet's program checks all of it. */
export const changeWalletPosition = (key: string, change: PositionChange, amount?: number) =>
  apiPost<Crypto>(`/crypto/wallet/positions/${encodeURIComponent(key)}`, { change, amount });
export const resumeWallet = () => apiPost<Crypto>('/crypto/wallet/resume', {});
/** Lets the wallet's rule open shorts on GMX, or makes it close those that it has. */
export const allowShorts = (allowed: boolean) =>
  apiPost<Crypto>('/crypto/wallet/bets', { allowed });
/** From 1, with nothing borrowed, to 25. */
export const setLeverage = (times: number) =>
  apiPost<Crypto>('/crypto/wallet/leverage', { times });

/** Changes once a day. The server works it out again when a day is over. */
export const coinResultsQuery = queryOptions({
  queryKey: ['coin-results'],
  queryFn: () => apiGet<CoinResults>('/crypto/strategies/results'),
  refetchInterval: TEN_MINUTES,
});
