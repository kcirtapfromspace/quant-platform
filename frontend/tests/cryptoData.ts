import type { Page, WebSocketRoute } from '@playwright/test';
import type { Records } from '../src/lib/accounts';
import type { Balances, Point, Range, Steps } from '../src/lib/balances';
import type {
  Coin,
  CoinStrategy,
  Crypto,
  CryptoPosition,
  CryptoTrade,
  Exposure,
  Preview,
  Trader,
  Wallet,
} from '../src/lib/crypto';
import type { Dydx, DydxMarket, DydxPosition, DydxPreview, DydxTrade } from '../src/lib/dydx';
import type { Bar } from '../src/lib/queries';

// All of this is made up: the accounts, the addresses, the prices and the trades.

export const MINUTE = 60_000;
export const HOUR = 60 * MINUTE;
export const DAY = 24 * HOUR;
export const NOW = Date.UTC(2026, 11, 28, 7, 20);
const THIS_HOUR = Date.UTC(2026, 11, 28, 7);

/** The same numbers every time, between -1 and 1. */
function noise(seed: number) {
  let state = seed;
  return () => {
    state = (state * 48_271) % 2_147_483_647;
    return (state / 2_147_483_647) * 2 - 1;
  };
}

/** Prices that wander, and end at `now`. */
function bars(seed: number, count: number, step: number, last: number, now: number): Bar[] {
  const next = noise(seed);
  const swing = step === DAY ? 0.03 : 0.006;
  const closes = [now];
  while (closes.length <= count) closes.push(closes.at(-1)! * (1 + next() * swing));
  closes.reverse();
  return closes.slice(1).map((close, i) => {
    const open = closes[i]!;
    return {
      time: (last - (count - 1 - i) * step) / 1000,
      open,
      high: Math.max(open, close) * (1 + Math.abs(next()) * swing * 0.4),
      low: Math.min(open, close) * (1 - Math.abs(next()) * swing * 0.4),
      close,
      volume: 20_000 + Math.abs(next()) * 60_000,
    };
  });
}

const PRICES: Record<string, number> = { BTC: 48_000, ETH: 1_500, SOL: 60 };
const seeds: Record<string, number> = { BTC: 11, ETH: 77, SOL: 5 };
export const hoursOf = (symbol: string) =>
  bars(seeds[symbol] ?? 1, 720, HOUR, THIS_HOUR - HOUR, PRICES[symbol] ?? 10);
const daysOf = (symbol: string) =>
  bars(seeds[symbol] ?? 1, 900, DAY, Math.floor(NOW / DAY) * DAY, PRICES[symbol] ?? 10);

export const NOTHING: Exposure = { long: 0, short: 0, at_stops: 0, without_stop: 0 };
const coin = (symbol: string, day_change: number): Coin => ({
  symbol,
  price: PRICES[symbol]!,
  day_change,
  cost_long: 0.11,
  cost_short: -0.02,
  room_long: 4e7,
  room_short: 4e7,
});

// ── Play money at GMX's prices ────────────────────────────────────────────────

export const HAND: CryptoPosition = {
  id: 'pos-eth-long',
  symbol: 'ETH',
  side: 'long',
  size: 3_000,
  payment: 1_000,
  leverage: 2.9,
  entry_price: 1_478,
  price: 1_500,
  liquidation_price: 1_002,
  value: 1_041.2,
  gain: 41.2,
  costs: 0.6,
  in_market: 3_044,
  stop: 1_465,
  lost_at_stop: 74,
  trailing: true,
  target: { from: 1_530, to: 1_550, then: 'half', reached_at: null },
  way_out: null,
  opened_at: NOW - 3 * DAY,
};

const trade = (id: string, more: Partial<CryptoTrade> = {}): CryptoTrade => ({
  id,
  symbol: 'ETH',
  side: 'short',
  size: 2_000,
  payment: 1_000,
  entry_price: 1_520,
  exit_price: 1_489,
  gain: 37.2,
  fees: 2.4,
  costs: -0.4,
  closed_by: 'person',
  opened_at: NOW - 6 * DAY,
  closed_at: NOW - 5 * DAY,
  ...more,
});

const worth = (value: number, cash: number, exposure: Partial<Exposure>) => ({
  start: 5_000,
  value,
  cash,
  highest: Math.max(value, 5_000) * 1.01,
  drawdown: 0.01,
  exposure: { ...NOTHING, ...exposure },
});

const strategy = (key: string, name: string, more: Partial<CoinStrategy> = {}): CoinStrategy => ({
  key,
  name,
  rule: `The rule of ${name}.`,
  tested: null,
  since: '2026-12-20',
  every: 'day',
  account: worth(5_032, 5_032, {}),
  saved: 0,
  network_fees: 1.2,
  positions: [],
  orders: [],
  targets: [],
  decided: '2026-12-27',
  stopped: null,
  problem: null,
  ...more,
});

const NONE = { count: 0, finished: 0, won: 0, mean: null };
export const STRATEGIES: CoinStrategy[] = [
  strategy('breakout', 'Breakout', {
    account: worth(5_061, 4_300, { long: 762, without_stop: 762 }),
    positions: [
      {
        ...HAND,
        id: 'breakout-ETH-1',
        size: 740,
        payment: 740,
        leverage: 1,
        entry_price: 1_458,
        liquidation_price: null,
        gain: 21.3,
        in_market: 762,
        stop: null,
        lost_at_stop: null,
        trailing: false,
        target: null,
        way_out: { price: 1_442, below: true, at: Date.UTC(2026, 11, 29) },
        opened_at: NOW - 12 * DAY,
      },
    ],
  }),
  strategy('wave', 'Wave', {
    every: 'hour',
    account: worth(4_978, 4_200, { short: 1_490, at_stops: 38 }),
    positions: [
      {
        ...HAND,
        id: 'wave-ETH-1',
        side: 'short',
        size: 1_500,
        payment: 500,
        entry_price: 1_512,
        liquidation_price: 1_980,
        gain: 11.9,
        in_market: 1_490,
        stop: 1_536,
        lost_at_stop: 38,
        trailing: true,
        target: null,
        way_out: null,
        opened_at: NOW - 30 * HOUR,
      },
    ],
  }),
  strategy('slow', 'Slow trend', { stopped: { at: NOW - DAY, by: 'person' } }),
  strategy('moments', 'Your moments', {
    every: 'hour',
    moments: { waiting: [], past: [], taken: NONE, skipped: NONE, missed: NONE, result: null },
  }),
];

export const RECORDS: Records = {
  wave: {
    orders: [
      { at: NOW - 30 * HOUR, symbol: 'ETH', size: -1_500, price: 1_512, fee: 0.9, network_fee: 0.1 },
      { at: NOW - 40 * HOUR, symbol: 'ETH', size: -1_010, price: 1_490, fee: 0.6, network_fee: 0.1 },
      { at: NOW - 52 * HOUR, symbol: 'ETH', size: 1_000, price: 1_474, fee: 0.6, network_fee: 0.1 },
    ],
    trades: [
      trade('wave-ETH-0', {
        side: 'long',
        size: 1_000,
        entry_price: 1_474,
        exit_price: 1_490,
        gain: 9.1,
        closed_by: 'rule',
        opened_at: NOW - 52 * HOUR,
        closed_at: NOW - 40 * HOUR,
      }),
    ],
  },
};

// ── The real wallets ──────────────────────────────────────────────────────────

const holding = (symbol: string, network: string, amount: number, price: number, change: number) => ({
  symbol,
  network,
  amount,
  price,
  day_change: change,
  value: amount * price,
});

const NETWORKS: Wallet['networks'] = [
  { key: 'arbitrum', name: 'Arbitrum', state: 'counted' },
  { key: 'ethereum', name: 'Ethereum', state: 'off' },
  { key: 'base', name: 'Base', state: 'off' },
];

export const TRADING_WALLET: Wallet = {
  id: 'wallet',
  name: 'Trading wallet',
  place: 0,
  address: '0x1111111111111111111111111111111111112222',
  updated_at: NOW - 20_000,
  problem: null,
  value: 834.5,
  holdings: [
    holding('USDC', 'arbitrum', 412.3, 1, 0.0001),
    holding('ETH', 'arbitrum', 0.118, 1_500, -0.021),
    holding('WBTC', 'arbitrum', 0.0021, 48_000, 0.0125),
  ],
  positions: [
    {
      id: '0xaa',
      symbol: 'ETH',
      side: 'long',
      size: 450,
      entry_price: 1_471,
      price: 1_500,
      value: 144.4,
      gain: 8.9,
      opened_at: NOW - 2 * DAY,
      exits: [
        { kind: 'stop', price: 1_452, share: 1 },
        { kind: 'target', price: 1_560, share: 1 },
      ],
    },
  ],
  networks: NETWORKS,
  waiting: 0,
  exposure: { long: 737, short: 0, at_stops: 21.3, without_stop: 100.8 },
};

export const SAVINGS: Wallet = {
  ...TRADING_WALLET,
  id: 'wallet-1798000000000',
  name: 'Savings',
  place: 1,
  address: '0x3333333333333333333333333333333333334444',
  value: 5_310,
  holdings: [
    holding('ETH', 'arbitrum', 2.2, 1_500, -0.021),
    holding('USDC', 'arbitrum', 2_010, 1, 0.0001),
  ],
  positions: [],
  exposure: { long: 3_300, short: 0, at_stops: 0, without_stop: 3_300 },
};

export const TRADER: Trader = {
  silence: null,
  report: {
    live: true,
    updated_at: NOW - 10_000,
    problem: null,
    start: 800,
    started_at: NOW - 9 * DAY,
    value: 834.5,
    highest: 841,
    drawdown: 0.0077,
    loss_limit: 0.25,
    buys_a_day: 100,
    stopped: null,
    decided: '2026-12-27T05:00:00Z',
    targets: [
      { symbol: 'BTC', share: 0.12 },
      { symbol: 'ETH', share: 0.21 },
    ],
    held: [],
    orders: [
      {
        at: NOW - 31 * HOUR,
        symbol: 'BTC',
        bought: true,
        value: 100.4,
        price: 47_310,
        fee: 0.02,
        hash: '0xabc',
      },
    ],
    fees: 0.05,
    busy: false,
    in_cash: false,
    moments: [],
    moment_limits: { risk: 8, most: 200, least: 5 },
    order_fee: 0.48,
    other_positions: 0,
    positions_problem: null,
    positions: [
      {
        key: '0xaa',
        symbol: 'ETH',
        long: true,
        size: 450,
        entered_at: NOW - 2 * DAY,
        entry: 1_471,
        price: 1_500,
        gain: 8.1,
        costs: 0.3,
        brings: 143.6,
        tokens: 0.306,
        per_dollar: 0.306,
        liquidation: 1_043,
        orders: [
          { kind: 'stop', price: 1_452, share: 1, frozen: false, becomes: null, leaves: false },
          { kind: 'take_profit', price: 1_560, share: 1, frozen: false, becomes: null, leaves: false },
        ],
        normal_day: 0.034,
        sensible_stop: 1_449,
      },
    ],
    changes: [],
  },
};

export const CRYPTO: Crypto = {
  active: true,
  updated_at: NOW - 5_000,
  problem: null,
  max_leverage: 3,
  coins: [coin('BTC', 0.0125), coin('ETH', -0.021), coin('SOL', 0.034)],
  account: {
    ...worth(25_078.4, 24_037.2, { long: 3_044, at_stops: 74 }),
    start: 25_000,
    highest: 25_100,
  },
  positions: [HAND],
  trades: [trade('old-eth-short')],
  wallet: TRADING_WALLET,
  wallets: [SAVINGS],
  trader: TRADER,
  strategies: STRATEGIES,
  loss_limit: 0.25,
};

export const PREVIEW: Preview = {
  size: 1_000,
  price: 1_500.4,
  impact: -0.1,
  fee: 0.6,
  cost_per_day: 0.3,
  liquidation_price: null,
  loss_at_stop: 31.2,
};

// ── Play money at dYdX's prices ───────────────────────────────────────────────

const market = (symbol: string, more: Partial<DydxMarket> = {}): DydxMarket => {
  const price = PRICES[symbol]!;
  return {
    symbol,
    open: true,
    price,
    day_change: -0.0241,
    bid: price * 0.9998,
    ask: price * 1.0002,
    funding: 0.0001,
    fee: 0.0005,
    max_leverage: 10,
    normal_day: 0.03,
    volume: 2_700_000,
    open_interest: 12_300_000,
    hour: { began: THIS_HOUR, so_far: 90_000, last: 15_000, usual: 30_000 },
    depth: [
      { within: 0.01, bids: 3_000_000, asks: 1_000_000 },
      { within: 0.02, bids: 4_000_000, asks: null },
    ],
    large_bids: [{ price: price * 0.98, value: 28_200_000 }],
    large_asks: [{ price: price * 1.03, value: 29_500_000 }],
    prints: [{ id: 'a', bought: true, price, size: 1, forced: false, at: NOW - MINUTE }],
    ...more,
  };
};

export const AT_DYDX: DydxPosition = {
  id: 'dydx-eth-long',
  symbol: 'ETH',
  side: 'long',
  coins: 1.33,
  size: 2_000,
  payment: 400,
  leverage: 4.9,
  entry_price: 1_488,
  price: 1_500,
  stop: 1_457,
  trailing: false,
  stuck: false,
  liquidation_price: 1_212,
  value: 414.9,
  gain: 14.9,
  funding: 0.4,
  risk: 42.6,
  target: { from: 1_555, to: 1_580, then: 'all', reached_at: null },
  opened_at: NOW - 26 * HOUR,
};

const dydxTrade: DydxTrade = {
  id: 'dydx-eth-old',
  symbol: 'ETH',
  side: 'long',
  size: 1_500,
  payment: 500,
  entry_price: 1_520,
  exit_price: 1_498,
  gain: -24,
  fees: 1.5,
  funding: 0.1,
  risk: 24,
  closed_by: 'stop',
  opened_at: NOW - 4.5 * DAY,
  closed_at: NOW - 4 * DAY,
};

export const DYDX: Dydx = {
  active: true,
  updated_at: NOW - 3_000,
  problem: null,
  blocked: false,
  most_risk: 0.05,
  fees_known: true,
  markets: [market('BTC'), market('ETH'), market('SOL', { max_leverage: 5 })],
  account: worth(4_990.9, 4_576, { long: 1_995, at_stops: 57.4 }),
  positions: [AT_DYDX],
  trades: [dydxTrade],
};

export const DYDX_PREVIEW: DydxPreview = {
  coins: 1,
  size: 1_503,
  payment: 501,
  price: 1_503,
  spread_cost: 0.75,
  fee: 0.75,
  funding_per_day: 3.6,
  loss_at_stop: 49.95,
  liquidation_price: 1_014.5,
};

/** A stop that followed the price has steps. The others stayed where they were. */
export const STOPS: Steps = {
  gmx: {
    [HAND.id]: [
      [NOW - 3 * DAY, 1_440],
      [NOW - 2 * DAY, 1_449],
      [NOW - 20 * HOUR, 1_465],
    ],
  },
  dydx: { [AT_DYDX.id]: [[NOW - 26 * HOUR, 1_457]] },
  wave: {
    'wave-ETH-1': [
      [NOW - 30 * HOUR, 1_550],
      [NOW - 8 * HOUR, 1_536],
    ],
  },
  wallet: { '0xaa': [[NOW - 2 * DAY, 1_452]] },
};

// ── What was written down ─────────────────────────────────────────────────────

const spans: Record<Range, [number, number]> = {
  day: [DAY, 5 * MINUTE],
  week: [7 * DAY, 20 * MINUTE],
  month: [30 * DAY, 90 * MINUTE],
  all: [40 * DAY, 2 * HOUR],
};

interface Told {
  value: number;
  exposure: Exposure;
  /** When the first line was written. */
  since?: number;
  moves?: Balances['moves'];
  /** Nothing was written between these. */
  hole?: [number, number];
  /** Worked out before this time. */
  worked?: number;
}

export function balances(range: Range, told: Told): Balances {
  const { value, exposure, since = NOW - 5 * DAY, moves = [], hole, worked } = told;
  const [span, step] = spans[range];
  const next = noise(Math.round(value));
  const points: Point[] = [];
  let level = value;
  let after: Point | undefined;
  for (let at = NOW - 3 * MINUTE; at >= NOW - span && at >= (worked ?? since); at -= step) {
    if (hole && at > hole[0] && at < hole[1]) {
      if (after) after.gap = true;
      continue;
    }
    // The risk grew when positions were opened, about two days ago.
    const part = at > NOW - 2 * DAY ? 1 : at > NOW - 3.4 * DAY ? 0.45 : 0;
    const of = (dollars: number) => dollars * part * (1 + 0.04 * Math.sin(at / (5 * HOUR)));
    after = {
      at,
      value: level,
      exposure:
        at < since
          ? NOTHING
          : {
              long: of(exposure.long),
              short: of(exposure.short),
              at_stops: of(exposure.at_stops),
              without_stop: of(exposure.without_stop),
            },
      worked_out: at < since,
      gap: false,
    };
    points.unshift(after);
    level *= 1 + next() * 0.0016 * (part + 0.15);
    level -= moves.reduce((sum, m) => (m.at <= at && m.at > at - step ? sum + m.amount : sum), 0);
  }
  const by = (better: (a: number, b: number) => boolean) =>
    points.reduce((best, point) => (better(point.value, best.value) ? point : best), points[0]!);
  const [first] = points;
  const top = by((a, b) => a > b);
  const low = by((a, b) => a < b);
  return {
    since,
    step,
    points,
    highest: first ? { at: top.at, value: top.value } : null,
    lowest: first ? { at: low.at, value: low.value } : null,
    moves: moves.filter(({ at }) => at >= (first?.at ?? 0)),
  };
}

const sumOf = (exposures: Exposure[]): Exposure =>
  exposures.reduce((sum, one) => ({
    long: sum.long + one.long,
    short: sum.short + one.short,
    at_stops: sum.at_stops + one.at_stops,
    without_stop: sum.without_stop + one.without_stop,
  }));

const playAccounts = [CRYPTO, DYDX, ...STRATEGIES].map(({ account }) => account!);
const BOOKS: Record<string, Told> = {
  wallet: {
    value: 834.5,
    exposure: TRADING_WALLET.exposure!,
    moves: [{ at: NOW - 2.6 * DAY, amount: 200 }],
  },
  [SAVINGS.id]: { value: 5_310, exposure: SAVINGS.exposure!, since: NOW - 2.2 * DAY },
  real: {
    value: 6_144.5,
    exposure: sumOf([TRADING_WALLET.exposure!, SAVINGS.exposure!]),
    since: NOW - 2.2 * DAY,
  },
  gmx: { value: 25_078.4, exposure: CRYPTO.account!.exposure, worked: NOW - 6.5 * DAY },
  dydx: { value: 4_990.9, exposure: DYDX.account!.exposure },
  play: {
    value: playAccounts.reduce((sum, account) => sum + account.value, 0),
    exposure: sumOf(playAccounts.map(({ exposure }) => exposure)),
    hole: [NOW - 1.5 * DAY, NOW - 1.1 * DAY],
  },
  ...Object.fromEntries(
    STRATEGIES.map(({ key, account }) => [
      key,
      { value: account!.value, exposure: account!.exposure },
    ]),
  ),
};

// ── The server ────────────────────────────────────────────────────────────────

type Reply = { status?: number; json: object | null };
export type Answer = object | ((body: Record<string, unknown>) => Reply);

/** Opens a page that gets its answers from here, and keeps what it sends. */
export async function openCrypto(page: Page, path: string, answers: Record<string, Answer> = {}) {
  const sent: { path: string; body: Record<string, unknown> }[] = [];
  const asked: string[] = [];
  const feeds: WebSocketRoute[] = [];
  const usual: Record<string, Answer> = {
    '/crypto': CRYPTO,
    '/crypto/preview': PREVIEW,
    '/crypto/stops': STOPS,
    '/crypto/odds': [],
    '/crypto/strategies/trades': RECORDS,
    '/dydx': DYDX,
    '/dydx/preview': DYDX_PREVIEW,
  };
  await page.clock.install({ time: NOW });
  await page.addInitScript(() => localStorage.setItem('quant-api-key', 'test-key'));
  await page.routeWebSocket('**/ws', (feed) => void feeds.push(feed));
  await page.route('**/api/v1/**', (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname.replace('/api/v1', '');
    const body = (request.postDataJSON() ?? {}) as Record<string, unknown>;
    asked.push(path);
    if (request.method() === 'POST') sent.push({ path, body });
    const [, , kind, symbol] = path.split('/');
    let answer = answers[path] ?? usual[path];
    if (!answer && kind === 'hours') answer = hoursOf(symbol!);
    if (!answer && (kind === 'history' || kind === 'days')) answer = daysOf(symbol!);
    const book = kind === 'balances' && BOOKS[symbol!];
    if (!answer && book) answer = balances(url.searchParams.get('range') as Range, book);
    if (!answer) return route.fulfill({ status: 404, json: { error: `no answer for ${path}` } });
    return route.fulfill(typeof answer === 'function' ? answer(body) : { json: answer });
  });
  await page.goto(path);
  return { sent, asked, feeds };
}
