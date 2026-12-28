import type { Steps } from './balances';
import type {
  Aim,
  CoinOrder,
  CoinStrategy,
  Crypto,
  CryptoPosition,
  CryptoTrade,
  Exposure,
  Side,
  Trader,
  Wallet,
  WayOut,
  Worth,
} from './crypto';
import type { Dydx, DydxPosition, DydxTrade } from './dydx';

/** All real wallets together, and all accounts with play money together. Never both. */
export const REAL = 'real';
export const PLAY = 'play';
/** The wallet that the trading program uses. */
export const WALLET = 'wallet';
export const GMX = 'gmx';
export const DYDX = 'dydx';

/** One place where money is, real or not. */
export interface Account {
  key: string;
  name: string;
  /** For the marks in a chart. */
  short: string;
  real: boolean;
  /** Null when it is not known. */
  value: number | null;
  exposure: Exposure | null;
  /** How old the value is. */
  at: number | null;
  /** Why there is no account, if the server has none. */
  off?: string;
  wallet?: Wallet;
  strategy?: CoinStrategy;
  worth?: Worth;
}

export interface Accounts {
  real: Account[];
  play: Account[];
}

const walletAccount = (wallet: Wallet): Account => ({
  key: wallet.id,
  name: wallet.name,
  short: wallet.name,
  real: true,
  value: wallet.updated_at === null ? null : wallet.value,
  exposure: wallet.exposure,
  at: wallet.updated_at,
  wallet,
});

/** Every account of this server. `dydx` is missing until it has answered. */
export function accountsOf(crypto: Crypto, dydx?: Dydx): Accounts {
  const wallets = [...(crypto.wallet ? [crypto.wallet] : []), ...crypto.wallets];
  const play: Account[] = [];
  const add = (of: Pick<Account, 'key' | 'name' | 'short'>, worth: Worth | null, at: number | null) =>
    play.push({
      ...of,
      real: false,
      value: worth?.value ?? null,
      exposure: worth?.exposure ?? null,
      at,
      worth: worth ?? undefined,
    });
  if (crypto.active) {
    const name = { name: 'By hand, GMX’s prices', short: 'By hand, GMX' };
    add({ key: GMX, ...name }, crypto.account, crypto.updated_at);
  }
  if (crypto.active || dydx?.active) {
    const name = { name: 'By hand, dYdX’s prices', short: 'By hand, dYdX' };
    add({ key: DYDX, ...name }, dydx?.account ?? null, dydx?.updated_at ?? null);
    if (dydx && !dydx.active) play.at(-1)!.off = 'Off';
  }
  for (const strategy of crypto.strategies) {
    const { key, name, account } = strategy;
    add({ key, name, short: name }, account, crypto.updated_at);
    play.at(-1)!.strategy = strategy;
  }
  return {
    real: wallets.toSorted((a, b) => a.place - b.place).map(walletAccount),
    play,
  };
}

/** What is shown when nobody has chosen: real money, if there is some. */
export const usualAccount = ({ wallet, wallets }: Crypto) => wallet?.id ?? wallets[0]?.id ?? PLAY;

/** What several accounts are worth together, of those whose value is known. */
export function together(accounts: Account[]) {
  const known = accounts.filter(({ value }) => value !== null);
  const exposures = known.map(({ exposure }) => exposure);
  const sum = (part: keyof Exposure) =>
    exposures.reduce((total, exposure) => total + (exposure?.[part] ?? 0), 0);
  return {
    value: known.length ? known.reduce((total, { value }) => total + value!, 0) : null,
    exposure: exposures.includes(null)
      ? null
      : {
          long: sum('long'),
          short: sum('short'),
          at_stops: sum('at_stops'),
          without_stop: sum('without_stop'),
        },
    at: known.length ? Math.min(...known.map(({ at }) => at ?? 0)) : null,
  };
}

// ── Positions ─────────────────────────────────────────────────────────────────

export interface Stop {
  price: number;
  /** The part of the position that it closes. */
  share: number;
  /** When it got to which price, oldest first, as far as somebody wrote it down. */
  steps: [at: number, price: number][];
}

/** Two prices, which are the same for an order that waits at one price. */
export type Target = Pick<Aim, 'from' | 'to'> & Partial<Aim> & { share?: number };

/** An open position of any account. */
export interface Position {
  key: string;
  account: Account;
  symbol: string;
  side: Side;
  /** Null for coins that belong to the account, and when nothing would be left. */
  leverage: number | null;
  size: number;
  entry: number;
  price: number;
  gain: number;
  stops: Stop[];
  trailing: boolean;
  targets: Target[];
  /** Only for strategies. */
  wayOut: WayOut | null;
  /** The exchange closes it here. */
  limit: number | null;
  openedAt: number;
  /** Whether the trading program knows it, so that its list has the buttons for it. */
  listed?: boolean;
  /** What a person can change of it here. */
  hand?: { at: 'gmx'; of: CryptoPosition } | { at: 'dydx'; of: DydxPosition };
}

const key = (account: Account, id: string) => `${account.key} ${id}`;
const byHand = { gmx: 'gmx', dydx: 'dydx' } as const;

function ofGmx(account: Account, of: CryptoPosition, steps?: Stop['steps']): Position {
  return {
    key: key(account, of.id),
    account,
    symbol: of.symbol,
    side: of.side,
    leverage: of.leverage,
    size: of.size,
    entry: of.entry_price,
    price: of.price,
    gain: of.gain,
    stops: of.stop === null ? [] : [{ price: of.stop, share: 1, steps: steps ?? [] }],
    trailing: of.trailing,
    targets: of.target ? [of.target] : [],
    wayOut: of.way_out,
    limit: of.liquidation_price,
    openedAt: of.opened_at,
    hand: account.key === GMX ? { at: byHand.gmx, of } : undefined,
  };
}

function ofDydx(account: Account, of: DydxPosition, steps?: Stop['steps']): Position {
  return {
    key: key(account, of.id),
    account,
    symbol: of.symbol,
    side: of.side,
    leverage: of.leverage,
    size: of.size,
    entry: of.entry_price,
    price: of.price,
    gain: of.gain,
    stops: [{ price: of.stop, share: 1, steps: steps ?? [] }],
    trailing: of.trailing,
    targets: of.target ? [of.target] : [],
    wayOut: null,
    limit: of.liquidation_price,
    openedAt: of.opened_at,
    hand: { at: byHand.dydx, of },
  };
}

function ofWallet(
  account: Account,
  wallet: Wallet,
  coins: Crypto['coins'],
  trader: Trader | null,
  steps: Steps[string] = {},
): Position[] {
  const atGmx = wallet.positions.map((of): Position => {
    // GMX tells the same position to the trading program, which also knows where GMX closes it.
    const same = trader?.report?.positions?.find(
      ({ symbol, long, entry }) =>
        symbol === of.symbol &&
        long === (of.side === 'long') &&
        Math.abs(entry / of.entry_price - 1) < 0.001,
    );
    const exits = (kind: 'stop' | 'target') => of.exits.filter((exit) => exit.kind === kind);
    return {
      key: key(account, of.id),
      account,
      symbol: of.symbol,
      side: of.side,
      leverage: of.value > 0 ? of.size / of.value : null,
      size: of.size,
      entry: of.entry_price,
      price: of.price,
      gain: of.gain,
      stops: exits('stop').map(({ price, share }, i) => ({
        price,
        share,
        // Only the first of them is written down.
        steps: i === 0 ? (steps[of.id] ?? []) : [],
      })),
      trailing: false,
      targets: exits('target').map(({ price, share }) => ({ from: price, to: price, share })),
      wayOut: null,
      limit: same?.liquidation ?? null,
      openedAt: of.opened_at,
      listed: same !== undefined,
    };
  });
  const bought = (trader?.report?.moments ?? []).flatMap((m): Position[] => {
    if (m.state !== 'open' || !m.paid || !m.entry || !m.stop) return [];
    const id = `${m.symbol}-${m.hour}`;
    return [
      {
        key: key(account, id),
        account,
        symbol: m.symbol,
        side: 'long',
        leverage: null,
        size: m.paid,
        entry: m.entry,
        price: coins.find(({ symbol }) => symbol === m.symbol)?.price ?? m.entry,
        gain: m.gain ?? 0,
        stops: [{ price: m.stop, share: 1, steps: steps[id] ?? [] }],
        trailing: true,
        targets: [],
        wayOut: null,
        limit: null,
        openedAt: m.asked_at,
      },
    ];
  });
  return [...atGmx, ...bought];
}

/** The open positions of some accounts. */
export function positionsOf(
  accounts: Account[],
  crypto: Crypto,
  dydx?: Dydx,
  steps: Steps = {},
): Position[] {
  return accounts.flatMap((account) => {
    const own = steps[account.key];
    if (account.wallet) {
      const trader = account.key === WALLET ? crypto.trader : null;
      return ofWallet(account, account.wallet, crypto.coins, trader, own);
    }
    if (account.key === DYDX) {
      return (dydx?.positions ?? []).map((of) => ofDydx(account, of, own?.[of.id]));
    }
    const positions = account.strategy?.positions ?? crypto.positions;
    return positions.map((of) => ofGmx(account, of, own?.[of.id]));
  });
}

// ── What is over ──────────────────────────────────────────────────────────────

/** A position that was closed, or a part of one. */
export interface Trade {
  key: string;
  account: Account;
  symbol: string;
  side: Side;
  size: number;
  entry: number;
  exit: number;
  fees: number;
  /** Paid for holding it. Negative: it earned. */
  costs: number;
  gain: number;
  /** A multiple of what was at risk, where that is known. */
  result: number | null;
  closedBy: CryptoTrade['closed_by'] | DydxTrade['closed_by'];
  openedAt: number;
  closedAt: number;
}

export interface Order {
  key: string;
  account: Account;
  at: number;
  symbol: string;
  /** Dollars. Negative for a sale. */
  size: number;
  price: number;
  fee: number;
  networkFee: number | null;
  /** Of the transaction, for real money. */
  hash?: string;
}

/** What the server sends about the strategies on its own, because it is much. */
export type Records = Record<string, { orders: CoinOrder[]; trades: CryptoTrade[] }>;

export function tradesOf(
  accounts: Account[],
  crypto: Crypto,
  dydx?: Dydx,
  records: Records = {},
): Trade[] {
  return accounts.flatMap((account): Trade[] => {
    const common = (t: CryptoTrade | DydxTrade) => ({
      key: `${key(account, t.id)} ${t.closed_at}`,
      account,
      symbol: t.symbol,
      side: t.side,
      size: t.size,
      entry: t.entry_price,
      exit: t.exit_price,
      fees: t.fees,
      gain: t.gain,
      closedBy: t.closed_by,
      openedAt: t.opened_at,
      closedAt: t.closed_at,
    });
    if (account.real) return [];
    if (account.key === DYDX) {
      return (dydx?.trades ?? []).map((t) => ({
        ...common(t),
        costs: t.funding,
        result: t.risk > 0 ? t.gain / t.risk : null,
      }));
    }
    const trades = account.strategy ? records[account.key]?.trades : crypto.trades;
    return (trades ?? []).map((t) => ({ ...common(t), costs: t.costs, result: null }));
  });
}

export function ordersOf(accounts: Account[], crypto: Crypto, records: Records = {}): Order[] {
  return accounts.flatMap((account): Order[] => {
    if (account.strategy) {
      const orders = records[account.key]?.orders ?? account.strategy.orders;
      return orders.map((o) => ({
        key: `${key(account, o.symbol)} ${o.at} ${o.size}`,
        account,
        at: o.at,
        symbol: o.symbol,
        size: o.size,
        price: o.price,
        fee: o.fee,
        networkFee: o.network_fee,
      }));
    }
    if (account.key !== WALLET) return [];
    return (crypto.trader?.report?.orders ?? []).map((o) => ({
      key: o.hash,
      account,
      at: o.at,
      symbol: o.symbol,
      size: o.bought ? o.value : -o.value,
      price: o.price,
      fee: 0,
      networkFee: o.fee,
      hash: o.hash,
    }));
  });
}
