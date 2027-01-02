import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page, type WebSocketRoute } from '@playwright/test';
import type { Account, Order, Position } from '../src/lib/account';
import type { Balances } from '../src/lib/balances';
import type {
  CoinResults,
  CoinStrategy,
  Crypto,
  CryptoPosition,
  Moment,
  MomentGroup,
  Moments,
  Preview,
  Trader,
  Wallet,
  WalletChange,
  WalletMoment,
  WalletOrder,
  WalletPosition,
  WalletReport,
  Worth,
} from '../src/lib/crypto';
import type { Dydx } from '../src/lib/dydx';
import type { Odds } from '../src/lib/odds';
import type { Bar, LivePrice, Quote, RiskSnapshot, Signal } from '../src/lib/queries';
import type { Book, Strategy, StrategyResults } from '../src/lib/strategies';
import { LOGGED_OUT } from './etradeData';

const API_KEY = 'test-key';
const LAST_DAY = Date.UTC(2026, 2, 27);
const DAY = 86_400_000;

const quote = (symbol: string, change: number, close = 100): Quote => ({
  symbol,
  date: '2026-03-27',
  open: close,
  high: close + 1,
  low: close - 5,
  volume: 47_842_500,
  adj_close: close,
  previous_close: close / (1 + change),
});

const QUOTES = [
  quote('AAPL', -0.0162, 248.8),
  quote('KO', 0.0042),
  quote('MSFT', -0.0251),
  quote('NVDA', -0.0217, 167.52),
  quote('TSLA', -0.12),
  quote('XOM', 0.0336),
];

const SIGNALS: Signal[] = QUOTES.map(({ symbol, date }, i) => ({
  symbol,
  date,
  momentum_score: 1 - i * 0.4,
  mean_reversion_score: -0.1,
  trend_score: 0.5,
  combined_target: 0.9 - i * 0.35,
  rsi: 70 - i * 5,
}));

const ORDERS: Order[] = [
  {
    id: 'ord-1',
    symbol: 'AAPL',
    side: 'buy',
    type: 'limit',
    quantity: 1,
    filledQuantity: 0,
    limitPrice: 1,
    fillPrice: null,
    status: 'cancelled',
    open: false,
    createdAt: LAST_DAY + 5 * DAY,
    filledAt: null,
  },
  {
    id: 'ord-2',
    symbol: 'NVDA',
    side: 'sell',
    type: 'market',
    quantity: 12,
    filledQuantity: 12,
    limitPrice: null,
    fillPrice: 170.25,
    status: 'filled',
    open: false,
    createdAt: LAST_DAY + 3 * DAY,
    filledAt: LAST_DAY + 3 * DAY,
  },
];

const POSITIONS: Position[] = [
  {
    symbol: 'NVDA',
    quantity: 10,
    avg_cost: 150,
    market_price: 167.52,
    market_value: 1675.2,
    unrealized_pnl: 175.2,
    day_pnl: -12.5,
    weight: 0.4188,
    closing: false,
  },
];

const ACCOUNT: Account = {
  connected: true,
  updated_at: LAST_DAY,
  problem: null,
  market: {
    open: false,
    next_open: Date.UTC(2026, 2, 30, 13, 30),
    next_close: Date.UTC(2026, 2, 30, 20),
  },
  summary: {
    value: 4000,
    cash: 2324.8,
    buying_power: 8000,
    day_change: -80,
    day_change_ratio: -0.0196,
    unrealized_pnl: 175.2,
    gross_exposure: 1675.2,
    net_exposure: 1675.2,
    n_long: 1,
    n_short: 0,
    blocked: false,
    stopped: false,
    past: {
      highest: 5000,
      highest_on: '2026-03-20',
      drawdown: 0.2,
      max_drawdown: 0.25,
      volatility: null,
    },
  },
  positions: POSITIONS,
  orders: ORDERS,
};

const SNAPSHOT: RiskSnapshot = {
  circuitBreakerArmed: false,
  haltReason: null,
  marketSession: '2026-03-27',
  dataStatus: 'available',
  source: 'oms',
  since: null,
  startValue: null,
  lastValue: null,
};

const OPEN_MARKET = { ...ACCOUNT, market: { ...ACCOUNT.market!, open: true } };

const live = (symbol: string, price: number): LivePrice => ({
  symbol,
  date: '2026-03-30',
  price,
  time: Date.UTC(2026, 2, 30, 15, 4, 5),
  open: price - 1,
  high: price + 1,
  low: price - 2,
  bid: price - 0.01,
  ask: price + 0.02,
  previous_date: '2026-03-27',
  // Not the official close, which is the one to compare with.
  previous_close: 1,
});

const HISTORY: Bar[] = Array.from({ length: 500 }, (_, i) => {
  const close = 100 + 20 * Math.sin(i / 40) + i / 10;
  return {
    time: (LAST_DAY - (499 - i) * DAY) / 1000,
    open: close - 1,
    high: close + 2,
    low: close - 2,
    close,
    volume: 1_000_000 + i * 1000,
  };
});

const LONG: CryptoPosition = {
  id: 'pos-btc-long',
  symbol: 'BTC',
  side: 'long',
  size: 3000,
  payment: 1000,
  leverage: 2.94,
  entry_price: 50_000,
  price: 50_300,
  liquidation_price: 33_600,
  value: 1016.4,
  gain: 16.4,
  costs: 0.21,
  in_market: 3018,
  stop: null,
  lost_at_stop: null,
  trailing: false,
  target: null,
  way_out: null,
  opened_at: LAST_DAY,
};

const WALLET: Wallet = {
  id: 'wallet',
  name: 'Trading wallet',
  place: 0,
  networks: [{ key: 'arbitrum', name: 'Arbitrum', state: 'counted' }],
  waiting: 0,
  exposure: null,
  address: '0x1111111111111111111111111111111111112222',
  updated_at: LAST_DAY,
  problem: null,
  value: 209.01,
  holdings: [
    {
      symbol: 'USDC.e',
      network: 'arbitrum',
      amount: 9.01,
      price: 1,
      day_change: 0.0001,
      value: 9.01,
    },
  ],
  positions: [
    {
      id: 'sol-short',
      symbol: 'SOL',
      side: 'short',
      size: 300,
      entry_price: 150,
      price: 100,
      value: 200,
      gain: 100,
      opened_at: LAST_DAY - DAY,
      exits: [],
    },
  ],
};

const worth = (account: Omit<Worth, 'exposure'>): Worth => ({
  ...account,
  exposure: { long: 3018, short: 0, at_stops: 0, without_stop: 3018 },
});

const coinStrategy = (
  key: string,
  name: string,
  more: Partial<CoinStrategy> = {},
): CoinStrategy => ({
  key,
  name,
  rule: `The rule of ${name}.`,
  tested: null,
  since: '2026-03-20',
  every: 'day',
  account: worth({ start: 5000, value: 5100, cash: 4000, highest: 5200, drawdown: 0.0192 }),
  saved: 20,
  network_fees: 1.3,
  positions: [{ ...LONG, id: `${key}-BTC`, size: 1000, entry_price: 50_300, price: 50_300 }],
  orders: [
    { at: LAST_DAY, symbol: 'BTC', size: 1000, price: 50_310, fee: 0.6, network_fee: 0.13 },
    { at: LAST_DAY - DAY, symbol: 'ETH', size: -500, price: 1600, fee: 0.3, network_fee: 0.13 },
  ],
  targets: [
    { symbol: 'BTC', share: 0.2 },
    { symbol: 'ETH', share: 0 },
  ],
  decided: '2026-03-26',
  stopped: null,
  problem: null,
  ...more,
});

const COIN_STRATEGIES = [
  coinStrategy('breakout', 'Breakout'),
  coinStrategy('slow-short', 'Slow trend, both ways', {
    account: worth({ start: 5000, value: 4900, cash: 4900, highest: 5000, drawdown: 0.02 }),
    positions: [
      { ...LONG, id: 'short', side: 'short', size: 980, entry_price: 50_300, price: 50_300 },
    ],
    targets: [
      { symbol: 'BTC', share: -0.2 },
      { symbol: 'ETH', share: 0 },
    ],
  }),
];

const HOUR = DAY / 24;
/** Finished hours, the last one ending at `LAST_DAY`. */
const HOURS: Bar[] = Array.from({ length: 336 }, (_, i) => {
  const close = 50_000 + 500 * Math.sin(i / 20);
  return {
    time: (LAST_DAY - (336 - i) * HOUR) / 1000,
    open: close - 50,
    high: close + 90,
    low: close - 90,
    close,
    volume: 1e6,
  };
});

/** What the program that trades the real wallet says, in a version that knows no moments. */
const WALLET_REPORT: WalletReport = {
  live: true,
  updated_at: LAST_DAY,
  problem: null,
  start: 56,
  started_at: LAST_DAY,
  value: 57.5,
  highest: 58,
  drawdown: 0.0086,
  loss_limit: 0.25,
  buys_a_day: 100,
  stopped: null,
  decided: '2026-03-27T05:00:00Z',
  targets: [
    { symbol: 'BTC', share: 0.126 },
    { symbol: 'ETH', share: 0 },
  ],
  held: [],
  orders: [
    {
      at: LAST_DAY,
      symbol: 'BTC',
      bought: true,
      value: 7.03,
      price: 48_467,
      fee: 0.01,
      hash: '0xabc',
    },
  ],
  fees: 0.02,
  busy: false,
  in_cash: false,
};

const BOUGHT: WalletMoment = {
  symbol: 'ETH',
  hour: LAST_DAY,
  asked_at: LAST_DAY,
  state: 'open',
  why: null,
  paid: 17.25,
  entry: 1_600,
  stop: 1_552,
  hit_at: null,
  risk: 0.52,
  gain: 0.31,
  result: null,
  closed_at: null,
};
/** Opened by hand on GMX, and without a stop. */
const ON_GMX: WalletPosition = {
  key: '0xaa',
  symbol: 'ETH',
  long: true,
  size: 20,
  entered_at: LAST_DAY,
  entry: 1_600,
  price: 1_590,
  gain: -0.145,
  costs: 0.02,
  brings: 9.855,
  tokens: 0.0125,
  per_dollar: 0.0125,
  liquidation: 905,
  orders: [],
  normal_day: 0.034,
  sensible_stop: 1_545.6,
};
const STOP: WalletOrder = {
  kind: 'stop',
  price: 1_545.6,
  share: 1,
  frozen: false,
  becomes: null,
  leaves: false,
};
const CHANGED: WalletChange = {
  id: 1,
  position: ON_GMX.key,
  symbol: 'ETH',
  long: true,
  change: 'stop',
  amount: 1_545.6,
  at: LAST_DAY,
  state: 'placed',
  why: null,
  paid: null,
  ended_at: null,
};
/** The newer version, with a breakout in every state. */
const WALLET_TRADER: Trader = {
  silence: null,
  report: {
    ...WALLET_REPORT,
    moment_limits: { risk: 0.575, most: 40, least: 5 },
    order_fee: 0.48,
    other_positions: 1,
    positions_problem: null,
    positions: [ON_GMX, { ...ON_GMX, key: '0xbb', symbol: 'BTC', orders: [STOP] }],
    changes: [CHANGED, { ...CHANGED, id: 2, state: 'failed', why: 'The price is past it' }],
    moments: [
      BOUGHT,
      { ...BOUGHT, hour: LAST_DAY - HOUR, hit_at: LAST_DAY, gain: -0.6 },
      { ...BOUGHT, symbol: 'BTC', hour: LAST_DAY - DAY, state: 'closed', gain: 1.3, result: 2.5 },
      {
        ...BOUGHT,
        hour: LAST_DAY - 2 * DAY,
        state: 'dropped',
        why: 'It could not buy within ten minutes',
        paid: null,
        entry: null,
        stop: null,
        risk: null,
        gain: null,
      },
    ],
  },
};

const MOMENT: Moment = {
  id: 'BTC-1774569600',
  symbol: 'BTC',
  side: 'long',
  at: LAST_DAY,
  price: 50_250,
  day: 0.02,
  ends_at: LAST_DAY + 2 * HOUR,
  state: 'waiting',
  offer: { price: 50_300, stop: 49_294, size: 2550, payment: 850, risk: 51 },
  taken: null,
  shadow: null,
};
const NO_MOMENTS: MomentGroup = { count: 0, finished: 0, won: 0, mean: null };
const PAST: Moment[] = [
  {
    ...MOMENT,
    id: 'ETH-2',
    symbol: 'ETH',
    side: 'short',
    at: LAST_DAY - DAY,
    state: 'skipped',
    offer: null,
    shadow: 3.25,
  },
  {
    ...MOMENT,
    id: 'BTC-1',
    at: LAST_DAY - 5 * DAY,
    state: 'taken',
    offer: null,
    taken: { entry: 48_000, stop: 47_040, risk: 50, result: -1.12, closed_at: LAST_DAY - 4 * DAY },
    shadow: -1.05,
  },
];
const MOMENTS: Moments = {
  waiting: [MOMENT],
  past: PAST,
  taken: { count: 1, finished: 1, won: 0, mean: -1.05 },
  skipped: { count: 1, finished: 1, won: 1, mean: 3.25 },
  missed: NO_MOMENTS,
  result: -1.12,
};

/** The two that decide every hour. */
const hourly = (moments: Partial<Moments> = {}, more: Partial<CoinStrategy> = {}) => [
  coinStrategy('wave', 'Wave', {
    every: 'hour',
    tested: 'It grew in past prices.',
    decided: '2026-03-27T05:00:00Z',
  }),
  coinStrategy('moments', 'Your moments', {
    every: 'hour',
    tested: 'This is not proven.',
    decided: '2026-03-27T05:00:00Z',
    targets: [],
    positions: [],
    orders: [],
    moments: { ...MOMENTS, ...moments },
    ...more,
  }),
];

const CRYPTO: Crypto = {
  strategies: COIN_STRATEGIES,
  loss_limit: 0.25,
  wallet: WALLET,
  wallets: [],
  trader: null,
  active: true,
  updated_at: LAST_DAY,
  problem: null,
  max_leverage: 3,
  coins: [
    {
      symbol: 'BTC',
      price: 50_300,
      day_change: 0.0125,
      cost_long: 0.1,
      cost_short: -0.02,
      room_long: 4e7,
      room_short: 4e7,
    },
    {
      symbol: 'ETH',
      price: 1600,
      day_change: -0.004,
      cost_long: -0.17,
      cost_short: 0.22,
      room_long: 3e7,
      room_short: 3e7,
    },
  ],
  account: worth({
    start: 25_000,
    value: 25_016.4,
    cash: 24_000,
    highest: 25_100,
    drawdown: 0.0033,
  }),
  positions: [LONG],
  trades: [
    {
      id: 'old-eth-short',
      symbol: 'ETH',
      side: 'short',
      size: 4000,
      payment: 2000,
      entry_price: 1500,
      exit_price: 2230,
      gain: -2000,
      fees: 12.8,
      costs: -3.1,
      closed_by: 'gmx',
      opened_at: LAST_DAY - 5 * DAY,
      closed_at: LAST_DAY - DAY,
    },
  ],
};

const PREVIEW: Preview = {
  size: 3000,
  price: 1598.4,
  impact: -1.1,
  fee: 1.8,
  cost_per_day: -1.4,
  liquidation_price: 1071.2,
  loss_at_stop: null,
};

const STRATEGY_DAYS = Array.from({ length: 300 }, (_, i) =>
  new Date(LAST_DAY - (299 - i) * DAY).toISOString().slice(0, 10),
);

/** Its value grows by the same amount every day. */
const strategy = (
  key: string,
  name: string,
  growth: number,
  book: Partial<Book> = {},
): Strategy => {
  const values = STRATEGY_DAYS.map((_, i) => 1 + i * growth);
  const gain = values.at(-1)! - 1;
  return {
    key,
    name,
    rule: `The rule of ${name}.`,
    since: '2026-03-20',
    every: 5,
    problem: null,
    book: {
      values,
      all: { gain, yearly: gain, worst_fall: 0.1, volatility: 0.2, sharpe: 1 },
      year: { gain, yearly: gain, worst_fall: 0.1, volatility: 0.2, sharpe: 1 },
      since: { gain: 0.01, yearly: null, worst_fall: 0, volatility: null, sharpe: null },
      traded_per_year: 40,
      costs: 0.05,
      invested: 0.9,
      holdings: [
        { symbol: 'NVDA', share: 0.5 },
        { symbol: 'AAPL', share: 0.3 },
      ],
      next_in: 4,
      changes: null,
      ...book,
    },
  };
};

const STRATEGIES: StrategyResults = {
  start: STRATEGY_DAYS[0]!,
  as_of: '2026-03-27',
  cost: 0.001,
  days: STRATEGY_DAYS,
  left_out: [],
  strategies: [
    strategy('equal', 'Equal shares', 0.001),
    strategy('program', 'Trading program', 0.002, {
      next_in: 1,
      changes: [
        { symbol: 'KO', from: 0, to: 0.2 },
        { symbol: 'AAPL', from: 0.3, to: 0 },
      ],
    }),
    strategy('trend', 'Trend', 0.0005),
  ],
};

const coinResult = (key: string, name: string, growth: number) => {
  const { values, all, year, since } = strategy(key, name, growth).book!;
  const book = { values, all, year, since };
  const more = { traded_per_year: 5, trades_per_year: 165.2, invested: 0.15, saved: 0.1 };
  return { key, name, since: '2026-03-20', book: { ...book, ...more } };
};

const COIN_RESULTS: CoinResults = {
  start: STRATEGY_DAYS[0]!,
  as_of: '2026-03-27',
  cost: 0.001,
  long_cost: 0.07,
  saved: 0.25,
  days: STRATEGY_DAYS,
  strategies: [
    coinResult('hold', 'Holding both coins', 0.003),
    coinResult('breakout', 'Breakout', 0.001),
    coinResult('slow-short', 'Slow trend, both ways', 0.002),
  ],
};

const NO_DYDX: Dydx = {
  active: false,
  updated_at: null,
  problem: null,
  blocked: false,
  most_risk: 0.05,
  fees_known: false,
  markets: [],
  account: null,
  positions: [],
  trades: [],
};

const NO_BALANCES: Balances = {
  since: null,
  step: 300_000,
  points: [],
  highest: null,
  lowest: null,
  moves: [],
};

const ANSWERS: Record<string, unknown> = {
  '/crypto/strategies/results': COIN_RESULTS,
  '/strategies/results': STRATEGIES,
  '/crypto': CRYPTO,
  '/crypto/preview': PREVIEW,
  '/crypto/stops': {},
  // A server that does not ask for them.
  '/crypto/odds': null,
  '/crypto/strategies/trades': {},
  '/dydx': NO_DYDX,
  '/strategies': [],
  '/market/quotes': QUOTES,
  '/signals': SIGNALS,
  '/account': ACCOUNT,
  '/risk/snapshot': SNAPSHOT,
  '/market/live': { prices: [] },
};

interface Setup {
  /** Undefined for the GitHub login: its proxy needs no key from the page. */
  acceptedKey?: () => string | undefined;
  answers?: Record<string, unknown>;
}

/** Answers like the API, and collects the dashboard's requests and live feeds. */
async function mockApi(page: Page, { acceptedKey = () => API_KEY, answers = {} }: Setup = {}) {
  const requests: string[] = [];
  const feeds: WebSocketRoute[] = [];
  await page.routeWebSocket('**/ws', (feed) => void feeds.push(feed));
  await page.route('**/api/v1/**', (route) => {
    if (route.request().headers()['x-api-key'] !== acceptedKey()) {
      return route.fulfill({ status: 401, json: { error: 'invalid or missing X-API-Key' } });
    }
    const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
    requests.push(path);
    const answer = { ...ANSWERS, ...answers }[path];
    if (answer !== undefined) return route.fulfill({ json: answer });
    if (path.startsWith('/crypto/hours/')) return route.fulfill({ json: HOURS });
    if (path.startsWith('/crypto/balances/')) return route.fulfill({ json: NO_BALANCES });
    if (path.startsWith('/history/') || path.startsWith('/crypto/history/'))
      return route.fulfill({ json: HISTORY });
    return route.fulfill({ status: 404, json: { error: `no answer for ${path}` } });
  });
  // A program of its own. Its part of the overview has tests in etrade.spec.ts.
  await page.route('**/etrade/accounts', (route) => route.fulfill({ json: LOGGED_OUT }));
  return { requests, feeds };
}

async function open(page: Page, path = '/', setup?: Setup) {
  await page.addInitScript((key) => localStorage.setItem('quant-api-key', key), API_KEY);
  const mock = await mockApi(page, setup);
  await page.goto(path);
  return mock;
}

const headline = (page: Page) => page.getByRole('heading', { level: 1 });

/** The names under the chart, which tell what part of the days is on show. */
const daysOnShow = (page: Page) => page.locator('.chart svg > text').allTextContents();

async function pointAtChart(page: Page, share: number) {
  const { x, y, width } = (await page.getByRole('img', { name: /^Daily prices/ }).boundingBox())!;
  await page.mouse.move(x + width * share, y + 60);
}

test.describe('login', () => {
  test('asks for the API key, checks it and remembers it', async ({ page }) => {
    const { feeds } = await mockApi(page);
    await page.goto('/');

    const keyInput = page.getByLabel('API key');
    await keyInput.fill('wrong-key');
    await page.getByRole('button', { name: 'Open dashboard' }).click();
    await expect(page.getByRole('alert')).toHaveText('The API did not accept this key.');
    await expect(page.getByRole('navigation')).toBeHidden();

    await keyInput.fill(` ${API_KEY} `);
    await page.getByRole('button', { name: 'Open dashboard' }).click();
    await expect(headline(page)).toContainText('stocks rose');
    expect(feeds.length).toBeGreaterThan(0);
    for (const feed of feeds) {
      expect(feed.protocols()).toEqual(['quant', `api-key.${API_KEY}`]);
      expect(feed.url()).not.toContain(API_KEY);
    }

    await page.reload();
    await expect(headline(page)).toContainText('stocks rose');
  });

  test('asks again when the API stops accepting the key', async ({ page }) => {
    let accepted = API_KEY;
    await open(page, '/', { acceptedKey: () => accepted });
    await expect(headline(page)).toContainText('stocks rose');
    accepted = 'new-key';
    await page.getByRole('link', { name: 'KO' }).first().click();
    await expect(page.getByLabel('API key')).toBeVisible();
  });

  test('opens without a key behind the GitHub login and forgets an old key', async ({ page }) => {
    await page.addInitScript(() => localStorage.setItem('quant-api-key', 'old-key'));
    await mockApi(page);
    await page.route('**/api/v1/**', (route) =>
      route.fulfill({
        json:
          { account: ACCOUNT, live: { prices: [] } }[route.request().url().split('/').at(-1)!] ??
          [],
      }),
    );
    await page.goto('/');
    await expect(page.getByRole('navigation')).toBeVisible();
    await expect(page.getByLabel('API key')).toBeHidden();
    expect(await page.evaluate(() => localStorage.getItem('quant-api-key'))).toBeNull();
  });

  test('loads the page again when the GitHub login ends', async ({ page }) => {
    let signedIn = true;
    const { feeds } = await mockApi(page, { acceptedKey: () => (signedIn ? undefined : API_KEY) });
    await page.goto('/');
    await expect(headline(page)).toContainText('stocks rose');

    for (const feed of feeds) expect(feed.protocols()).toEqual(['quant']);

    // The real proxy answers this page load with GitHub's login. Losing the feed is enough to
    // notice: nobody has to click anything.
    signedIn = false;
    const reloaded = page.waitForEvent('framenavigated');
    await feeds.at(-1)!.close();
    await reloaded;
    await expect(page.getByLabel('API key')).toBeVisible();
  });
});

test.describe('overview', () => {
  test('sorts the stocks by how far they moved on the last day', async ({ page }) => {
    await open(page);
    await expect(headline(page)).toHaveText('2 of 6 stocks rose on Friday 27 March');
    const plot = page.getByRole('list', { name: 'Stocks by the size of their move' });
    const rows = await plot
      .locator('> li')
      .evaluateAll((items) =>
        items.map((item) => [
          item.querySelector('.stem')!.textContent,
          ...[...item.querySelectorAll('a')].map((link) => link.textContent),
        ]),
      );
    expect(rows).toEqual([
      ['+3 to +4%', 'XOM'],
      ['+2 to +3%'],
      ['+1 to +2%'],
      ['0 to +1%', 'KO'],
      ['0 to −1%'],
      ['−1 to −2%', 'AAPL'],
      ['−2 to −3%', 'NVDA', 'MSFT'],
      ['−3 to −4%'],
      ['−4 to −5%'],
      ['−5% or more', 'TSLA'],
    ]);
  });

  test('says how old the prices are', async ({ page }) => {
    await page.clock.setFixedTime(new Date('2026-03-30T12:00:00Z'));
    await open(page);
    await expect(page.getByRole('status')).toHaveText(
      /^Market closed until \d\d:\d\dPrices to 27 Mar 2026$/,
    );
    await page.clock.setFixedTime(new Date('2026-12-27T12:00:00Z'));
    await page.reload();
    await expect(page.getByRole('status')).toContainText('275 days old');
  });

  test('shows new prices from the live feed, and when the feed is lost', async ({ page }) => {
    const { feeds, requests } = await open(page);
    await expect(headline(page)).toContainText('2 of 6');
    for (const symbol of ['AAPL', 'MSFT']) {
      feeds.at(-1)!.send(JSON.stringify({ type: 'quote', data: quote(symbol, 0.01) }));
    }
    feeds.at(-1)!.send(JSON.stringify({ type: 'heartbeat' }));
    await expect(headline(page)).toContainText('4 of 6');

    const before = requests.filter((path) => path === '/signals').length;
    await feeds.at(-1)!.close();
    await expect(page.getByRole('status')).toContainText('Live updates lost');
    await expect(page.getByRole('status')).not.toContainText('Live updates lost');
    // Something may have changed meanwhile, so everything on the page is asked for again.
    await expect
      .poll(() => requests.filter((path) => path === '/signals').length)
      .toBeGreaterThan(before);
  });

  test('says so when there are no prices, positions or orders', async ({ page }) => {
    await open(page, '/', {
      answers: {
        '/market/quotes': [],
        '/signals': [],
        '/account': { ...ACCOUNT, positions: [], orders: [] },
      },
    });
    await expect(headline(page)).toHaveText('No prices yet');
    await expect(page.getByText('No open positions.')).toBeVisible();
    await expect(page.getByText('No orders yet.')).toBeVisible();
    await expect(page.getByText('about a year of prices')).toBeVisible();
  });

  test('needs two days of prices to show a move', async ({ page }) => {
    const answers = { '/market/quotes': QUOTES.map((q) => ({ ...q, previous_close: null })) };
    await open(page, '/', { answers });
    await expect(headline(page)).toHaveText('No daily moves yet');
    await page.goto('/markets/NVDA');
    await expect(page.getByText('$167.52')).toBeVisible();
  });

  test('a part that fails does not take the page down, and can be tried again', async ({
    page,
  }) => {
    let broken = true;
    await open(page);
    await page.route('**/api/v1/signals', (route) =>
      broken ? route.fulfill({ status: 500, body: 'out of memory' }) : route.fallback(),
    );
    await page.reload();
    await expect(page.getByRole('alert')).toContainText('out of memory');
    await expect(headline(page)).toContainText('stocks rose');
    broken = false;
    await page.getByRole('button', { name: 'Try again' }).click();
    await expect(page.getByText('All 6 signals')).toBeVisible();
  });
});

test.describe('markets', () => {
  test('changes the stock without loading the page again', async ({ page }) => {
    await open(page);
    await page.evaluate(() => Object.assign(window, { sameDocument: true }));
    await page.getByRole('link', { name: 'NVDA' }).first().click();
    await expect(page).toHaveURL(/\/markets\/NVDA$/);
    await expect(headline(page)).toHaveText('NVDA');
    await expect(page).toHaveTitle('NVDA – Quant');
    await expect(page.getByText('$167.52')).toBeVisible();
    await expect(page.getByRole('img', { name: /Daily prices and volume of NVDA/ })).toBeVisible();

    await page
      .getByRole('region', { name: /last close/ })
      .getByRole('link', { name: 'KO' })
      .click();
    await expect(headline(page)).toHaveText('KO');
    await page.goBack();
    await expect(headline(page)).toHaveText('NVDA');
    expect(await page.evaluate(() => 'sameDocument' in window)).toBe(true);
  });

  test('changes the period without another request', async ({ page }) => {
    const { requests } = await open(page, '/markets/NVDA');
    await expect(page.getByRole('img', { name: /NVDA/ })).toBeVisible();
    const before = requests.length;
    await page.getByText('3 months').click();
    await expect(page.getByRole('radio', { name: '3 months' })).toBeChecked();
    expect(requests.length).toBe(before);
    expect(requests.filter((path) => path === '/history/NVDA')).toHaveLength(1);
  });

  test('the chart shows the day under the pointer, and moves by hand', async ({ page }) => {
    await open(page, '/markets/NVDA');
    const reading = page.locator('.reading');
    const pointedDay = async () => Date.parse((await reading.innerText()).split('Open')[0]!);
    await expect(reading).toContainText('27 Mar 2026');
    const atFirst = await daysOnShow(page);

    await pointAtChart(page, 0.5);
    await expect(reading).not.toContainText('27 Mar 2026');
    await expect(reading).toContainText('Volume');
    const day = await pointedDay();

    // The wheel brings the days closer, around the one under the pointer.
    await page.mouse.wheel(0, -600);
    await expect.poll(() => daysOnShow(page)).not.toEqual(atFirst);
    expect(await pointedDay()).toBe(day);
    expect(await page.evaluate(() => scrollY)).toBe(0);

    // A dragged day stays under the pointer, and an earlier one takes its place.
    await page.mouse.down();
    await pointAtChart(page, 0.7);
    await page.mouse.up();
    expect(await pointedDay()).toBe(day);
    await pointAtChart(page, 0.5);
    await expect.poll(pointedDay).toBeLessThan(day);

    // Two clicks put it back.
    await pointAtChart(page, 0.5);
    await page.mouse.down({ clickCount: 1 });
    await page.mouse.up({ clickCount: 1 });
    await page.mouse.down({ clickCount: 2 });
    await page.mouse.up({ clickCount: 2 });
    await expect.poll(() => daysOnShow(page)).toEqual(atFirst);
  });

  test('the prices stretch by dragging their axis', async ({ page }) => {
    await open(page, '/markets/NVDA');
    const chart = (await page.getByRole('img', { name: /^Daily prices/ }).boundingBox())!;
    const axis = chart.x + chart.width - 20;
    const drag = async (x: number, from: number, to: number) => {
      await page.mouse.move(x, chart.y + from);
      await page.mouse.down();
      await page.mouse.move(x, chart.y + to, { steps: 5 });
      await page.mouse.up();
    };
    /** The lowest and the highest number on the axis, once the pointer covers none of them. */
    const prices = async () => {
      await page.mouse.move(0, 0);
      const numbers = await page
        .locator('.chart svg > g')
        .first()
        .locator('> text')
        .allTextContents();
      const values = numbers.map((text) => Number(text.replaceAll(',', '')));
      return { low: Math.min(...values), high: Math.max(...values) };
    };
    const span = async () => {
      const { low, high } = await prices();
      return high - low;
    };
    const days = await daysOnShow(page);
    const atFirst = await prices();
    const fits = atFirst.high - atFirst.low;

    // Up makes the chart taller, so fewer prices fit. The days stay.
    await drag(axis, 200, 80);
    await expect.poll(span).toBeLessThan(fits * 0.75);
    expect(await daysOnShow(page)).toEqual(days);

    // Now the chart also moves down, to higher prices.
    const stretched = await prices();
    await drag(chart.x + chart.width / 2, 80, 160);
    await expect.poll(async () => (await prices()).low).toBeGreaterThan(stretched.low);

    // Two clicks on the axis make the prices fit again.
    await page.mouse.dblclick(axis, chart.y + 100);
    await expect.poll(prices).toEqual(atFirst);

    // Down squeezes, and never shows a price below zero.
    await drag(axis, 40, 300);
    await expect.poll(span).toBeGreaterThan(fits * 1.5);
    expect((await prices()).low).toBeGreaterThanOrEqual(0);

    // Two clicks on the chart put everything back, and so does another period.
    await page.mouse.dblclick(chart.x + chart.width / 2, chart.y + 100);
    await expect.poll(prices).toEqual(atFirst);
    await drag(axis, 200, 80);
    await expect.poll(prices).not.toEqual(atFirst);
    await page.getByText('6 months').click();
    await page.getByText('1 year').click();
    await expect.poll(prices).toEqual(atFirst);
  });

  test('works from the keyboard', async ({ page }) => {
    await open(page, '/markets');
    await expect(headline(page)).toHaveText('AAPL');
    // The page listens a moment after it shows, which only a test is fast enough to notice.
    await expect(async () => {
      await page.keyboard.press('/');
      await expect(page.getByRole('searchbox')).toBeFocused({ timeout: 100 });
    }).toPass();
    await page.keyboard.type('ms');
    await page.keyboard.press('Enter');
    await expect(headline(page)).toHaveText('MSFT');

    await page.getByRole('searchbox').fill('');
    const list = page.getByRole('region', { name: /last close/ });
    await list.getByRole('link', { name: 'AAPL' }).focus();
    await page.keyboard.press('ArrowDown');
    await expect(list.getByRole('link', { name: 'KO' })).toBeFocused();
  });

  test('says so when there is no such stock', async ({ page }) => {
    await open(page, '/markets/NOPE');
    await expect(headline(page)).toHaveText('NOPE');
    await expect(page.getByText('There are no prices for this stock.')).toBeVisible();
  });

  test('sorts by the change', async ({ page }) => {
    await open(page, '/markets');
    const list = page.getByRole('region', { name: /last close/ });
    const first = list.getByRole('link').first();
    await list.getByRole('button', { name: 'Change' }).click();
    await expect(first).toHaveText('XOM');
    await list.getByRole('button', { name: 'Change' }).click();
    await expect(first).toHaveText('TSLA');
    await expect(list.getByRole('columnheader', { name: 'Change' })).toHaveAttribute(
      'aria-sort',
      'ascending',
    );
  });
});

test.describe('live prices', () => {
  const setup: Setup = {
    answers: {
      '/account': OPEN_MARKET,
      '/market/live': { prices: [live('NVDA', 175.9), live('KO', 99)] },
    },
  };

  test.beforeEach(({ page }) => page.clock.setFixedTime(new Date('2026-03-30T15:05:00Z')));

  test('take the place of the last close and move with the feed', async ({ page }) => {
    const { feeds } = await open(page, '/', setup);
    // The four stocks without a trade today say nothing about today.
    await expect(headline(page)).toHaveText('1 of 2 stocks are up today');
    await expect(page.getByRole('status')).toHaveText(/^Market open until \d\d:\d\dLive prices$/);
    await expect(page.getByTitle(/NVDA/)).toHaveAttribute('title', 'NVDA +5.00%, now $175.90');

    const prices = [live('KO', 101), live('XOM', 102)];
    feeds.at(-1)!.send(JSON.stringify({ type: 'prices', data: prices }));
    await expect(headline(page)).toHaveText('3 of 3 stocks are up today');
  });

  test('show on the page of a stock, and leave the chart where it is', async ({ page }) => {
    const { feeds, requests } = await open(page, '/markets/NVDA', setup);
    await expect(page.getByText('$175.90')).toBeVisible();
    await expect(
      page.getByText(
        /^Last trade at \d\d:\d\d:05 on the IEX exchange\. Bid 175\.89, ask 175\.92\.$/,
      ),
    ).toBeVisible();
    await expect(page.locator('.reading')).toContainText('30 Mar 2026');
    await expect(page.locator('.reading')).toContainText('Now 175.90');
    await expect(page.locator('.reading')).not.toContainText('Volume');
    const list = page.getByRole('region', { name: 'Stocks and their live prices' });
    await expect(list.getByRole('row', { name: /^AAPL/ })).toContainText('248.80');

    const before = requests.length;
    await pointAtChart(page, 0.3);
    await page.mouse.wheel(0, -600);
    await page.mouse.move(0, 0);
    await expect(page.locator('.reading')).toContainText('Now 175.90');
    const moved = await daysOnShow(page);
    feeds.at(-1)!.send(JSON.stringify({ type: 'prices', data: [live('NVDA', 160)] }));
    await expect(page.locator('.reading')).toContainText('Now 160.00');
    expect(await daysOnShow(page)).toEqual(moved);
    await expect(list.getByRole('row', { name: /^NVDA/ })).toContainText('−4.49%');
    expect(requests.length).toBe(before);
  });

  test('end when the official prices of the day arrive', async ({ page }) => {
    const { feeds } = await open(page, '/', setup);
    await expect(headline(page)).toContainText('up today');
    for (const { symbol } of QUOTES) {
      const data = { ...quote(symbol, 0.01), date: '2026-03-30' };
      feeds.at(-1)!.send(JSON.stringify({ type: 'quote', data }));
    }
    await expect(headline(page)).toHaveText('6 of 6 stocks rose on Monday 30 March');
    await expect(page.getByRole('status')).toContainText('Prices to 30 Mar 2026');
  });
});

test.describe('paper account', () => {
  const section = (page: Page) =>
    page.locator('section', { has: page.getByRole('heading', { name: 'Paper account' }) });

  test('shows its value and positions, and follows the feed', async ({ page }) => {
    const { feeds } = await open(page);
    const account = section(page);
    await expect(account).toContainText('$4,000.00');
    await expect(account).toContainText('−$80.00 −1.96% since the previous close');
    await expect(account).toContainText('$5,000.00 on 20 Mar 2026, now 20% lower');
    const row = account.getByRole('row', { name: /^NVDA/ });
    await expect(row).toContainText('−$12.50');
    await expect(row).toContainText('+$175.20');

    const summary = { ...ACCOUNT.summary!, value: 4100, day_change: 0.001, day_change_ratio: 0 };
    feeds.at(-1)!.send(JSON.stringify({ type: 'account', data: { ...ACCOUNT, summary } }));
    await expect(account).toContainText('$4,100.00');
    await expect(account).toContainText('No change since the previous close');
  });

  test('says when Alpaca does not answer, and keeps the last values', async ({ page }) => {
    const problem = 'Alpaca could not be reached';
    await open(page, '/', { answers: { '/account': { ...ACCOUNT, problem } } });
    await expect(page.getByRole('status')).toContainText('Alpaca does not answer');
    await expect(section(page)).toContainText('and can be wrong now. Alpaca could not be reached.');
    await expect(section(page)).toContainText('$4,000.00');
  });

  test('says when there is none, and when it is blocked', async ({ page }) => {
    const none = {
      ...ACCOUNT,
      connected: false,
      market: null,
      summary: null,
      positions: [],
      orders: [],
    };
    const { feeds } = await open(page, '/', { answers: { '/account': none } });
    await expect(section(page)).toContainText('No trading account is connected.');
    await expect(page.getByRole('status')).toHaveText(/^Prices to/);

    const summary = { ...ACCOUNT.summary!, blocked: true };
    feeds.at(-1)!.send(JSON.stringify({ type: 'account', data: { ...ACCOUNT, summary } }));
    await expect(section(page)).toContainText('Alpaca accepts no orders for this account.');
  });
});

test.describe('crypto', () => {
  /** What the page sent to a path, in order. */
  function sentTo(page: Page, end: string) {
    const bodies: Record<string, unknown>[] = [];
    page.on('request', (request) => {
      if (request.method() === 'POST' && request.url().endsWith(end)) {
        bodies.push(request.postDataJSON() as Record<string, unknown>);
      }
    });
    return bodies;
  }

  test('shows the coin, the position and why an old one was closed', async ({ page }) => {
    const { feeds } = await open(page, '/crypto/gmx');
    await expect(headline(page)).toHaveText('By hand, GMX’s prices');
    await expect(page.getByRole('heading', { level: 2, name: 'BTC' })).toBeVisible();
    await expect(page.locator('.last')).toHaveText('$50,300.00 +1.25%');
    const row = page.getByRole('region', { name: 'Open positions' }).locator('tbody tr');
    await expect(row).toContainText('Long, 2.9×');
    await expect(row).toContainText('33,600.00−33.20%');
    await expect(row).toContainText('+$16.40');
    await page.getByRole('tab', { name: 'History' }).click();
    await expect(page.getByRole('region', { name: 'Closed positions' })).toContainText(
      'GMX, too little left',
    );

    const coins = [{ ...CRYPTO.coins[0], price: 50_400 }, CRYPTO.coins[1]];
    feeds[0]!.send(JSON.stringify({ type: 'crypto', data: { ...CRYPTO, coins } }));
    await expect(page.locator('.last')).toContainText('$50,400.00');
  });

  test('tells the cost before a position is opened, and opens it once', async ({ page }) => {
    const position = { ...LONG, id: 'new', symbol: 'ETH' };
    const news = { ...CRYPTO, positions: [LONG, position] };
    await open(page, '/crypto/ETH', { answers: { '/crypto/positions': news } });
    const form = page.getByRole('form', { name: 'New ETH position' });
    const previews = sentTo(page, '/crypto/preview');
    const orders = sentTo(page, '/crypto/positions');

    await form.getByLabel('Amount in dollars').fill('1500');
    await form.getByText('2×').click();
    await expect.poll(() => previews.at(-1)).toMatchObject({ payment: 1500, leverage: 2 });
    await expect(form).toContainText('Closed by GMX at1,071.20');
    await expect(form).toContainText('Earns per day$1.40');

    await form.getByRole('button', { name: 'Open ETH long' }).click();
    await expect(form).toContainText('The position is open.');
    expect(orders).toHaveLength(1);
    expect(orders[0]).toMatchObject({ symbol: 'ETH', side: 'long', payment: 1500, leverage: 2 });
    // A second position in the same direction is not possible.
    await expect(form.getByRole('button', { name: 'Open ETH long' })).toBeDisabled();
    await expect(form).toContainText('You already have a long ETH position.');
  });

  test('says why a position was not opened, and tries again under the same id', async ({
    page,
  }) => {
    await open(page, '/crypto/ETH');
    const orders = sentTo(page, '/crypto/positions');
    const reason = 'GMX does not answer, so nothing was traded. Try again.';
    await page.route('**/api/v1/crypto/positions', (route) =>
      route.fulfill({ status: 503, json: { error: reason } }),
    );
    const button = page.getByRole('button', { name: 'Open ETH long' });
    await button.click();
    await expect(page.getByRole('form')).toContainText(reason);
    await button.click();
    await expect.poll(() => orders.length).toBe(2);
    expect(orders[0]!.id).toBe(orders[1]!.id);
  });

  test('refuses an amount above the cash without asking the server', async ({ page }) => {
    await open(page, '/crypto/ETH');
    const form = page.getByRole('form');
    const amount = form.getByLabel('Amount in dollars');
    await amount.fill('24001');
    await expect(form).toContainText('You have $24,000.00 in cash.');
    await expect(form.getByRole('button', { name: 'Open ETH long' })).toBeDisabled();
    await amount.fill('');
    await expect(form).toContainText('Put in at least $10.');
  });

  test('closes a position', async ({ page }) => {
    const closed = { ...CRYPTO, positions: [] };
    await open(page, '/crypto/gmx', {
      answers: { '/crypto/positions/pos-btc-long/close': closed },
    });
    await page.getByRole('button', { name: 'Close BTC long' }).click();
    await expect(page.getByText('No open positions.')).toBeVisible();
  });

  test('shows a real wallet apart from the paper account, with nothing to press', async ({
    page,
  }) => {
    await open(page, '/crypto');
    const wallet = page.locator('.account');
    await expect(headline(page)).toHaveText('Trading wallet');
    await expect(wallet.getByText('Real money', { exact: true })).toBeVisible();
    await expect(wallet).toContainText('0x1111…2222');
    const row = wallet.locator('tbody tr');
    await expect(row).toContainText('+$100.00');
    await expect(row.getByRole('button')).toHaveCount(0);
    await expect(page.getByRole('form')).toHaveCount(0);
    await page.getByRole('tab', { name: 'Tokens' }).click();
    await expect(row).toHaveText('USDC.eArbitrum$1.00+0.01%9.01$9.01');

    const problem = 'The Arbitrum node or GMX does not answer';
    const answers = { '/crypto': { ...CRYPTO, wallet: { ...WALLET, problem, positions: [] } } };
    await open(page, '/crypto', { answers });
    await expect(wallet).toContainText('The Arbitrum node or GMX does not answer.');
    await expect(wallet).toContainText('No open positions.');
    await open(page, '/crypto', { answers: { '/crypto': { ...CRYPTO, wallet: null } } });
    // Without a wallet there is only play money.
    await expect(headline(page)).toHaveText('All play money');
    await expect(wallet.getByText('Play money', { exact: true })).toBeVisible();
  });

  test('sells everything in the real wallet after a yes, and lets it trade again', async ({
    page,
  }) => {
    const report = WALLET_REPORT;
    const trader = (more: Partial<WalletReport>, silence: string | null = null): Crypto => ({
      ...CRYPTO,
      trader: { silence, report: { ...report, ...more } },
    });
    const stopped = trader({ stopped: { at: LAST_DAY, by: 'person' }, in_cash: true, targets: [] });
    const answers = {
      '/crypto': trader({}),
      '/crypto/wallet/cash': stopped,
      '/crypto/wallet/resume': trader({}),
    };
    await open(page, '/crypto', { answers });
    const wallet = page.locator('.account');
    await expect(wallet).toContainText('+$1.50');
    await expect(wallet).toContainText('BTC target12.6%');
    await page.getByRole('tab', { name: 'History' }).click();
    await expect(wallet).toContainText('Bought $7.03');
    await expect(wallet.getByRole('link', { name: 'Arbiscan' })).toHaveAttribute(
      'href',
      'https://arbiscan.io/tx/0xabc',
    );
    await wallet.getByRole('button', { name: 'Wallet to cash' }).click();
    await expect(page.getByRole('dialog')).toContainText('This is real money');
    await page.getByRole('dialog').getByRole('button', { name: 'Keep it running' }).click();
    await expect(wallet).toContainText('StateRuns');
    await wallet.getByRole('button', { name: 'Wallet to cash' }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Sell everything' }).click();
    await expect(wallet).toContainText('Stopped by you, in cash');
    await wallet.getByRole('button', { name: 'Trade again' }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Trade again' }).click();
    await expect(wallet).toContainText('StateRuns');

    const silence = 'The program that trades the wallet does not answer';
    const trouble = trader({ live: false, problem: 'the fee would be up to $0.90' }, silence);
    await open(page, '/crypto', { answers: { '/crypto': trouble } });
    await expect(wallet).toContainText(silence);
    await expect(wallet).toContainText('It only watches for now');
    await expect(wallet).toContainText('the fee would be up to $0.90.');
  });

  test('opens shorts only after a yes, and says which positions are its own', async ({ page }) => {
    const trader = (more: Partial<WalletReport>): Crypto => ({
      ...CRYPTO,
      trader: { silence: null, report: { ...WALLET_REPORT, ...more } },
    });
    // As many dollars behind it as it is large.
    const short = { ...ON_GMX, size: 10, long: false, by_rule: true, orders: [STOP] };
    const shorts = trader({
      may_bet: true,
      targets: [{ symbol: 'ETH', share: -0.31 }],
      positions: [short, { ...ON_GMX, key: '0xbb' }],
      changes: [
        {
          ...CHANGED,
          change: 'open',
          amount: 25.5,
          by_rule: true,
          long: false,
        },
      ],
    });
    const PATH = '/crypto/wallet/bets';
    const answers = { '/crypto': trader({ may_bet: false }), [PATH]: shorts };
    await open(page, '/crypto', { answers });
    const sent: unknown[] = [];
    page.on('request', (request) => {
      if (request.url().endsWith(PATH)) sent.push(request.postDataJSON());
    });
    const wallet = page.locator('.account');
    const dialog = page.getByRole('dialog');
    await expect(wallet).toContainText('It holds plain coins, and has no shorts.');
    await wallet.getByRole('button', { name: 'Allow shorts' }).click();
    await expect(dialog).toContainText('This is real money');
    await expect(dialog).toContainText('shorts did not pass our test');
    await dialog.getByRole('button', { name: 'Only plain coins' }).click();
    expect(sent).toEqual([]);
    await wallet.getByRole('button', { name: 'Allow shorts' }).click();
    await dialog.getByRole('button', { name: 'Allow shorts' }).click();
    await expect(wallet).toContainText('ETH targetShort 31%');
    expect(sent).toEqual([{ allowed: true }]);

    const own = page.getByRole('group', { name: 'ETH short on GMX' });
    await expect(own).toContainText('The wallet’s rule opened it');
    await expect(own.getByRole('button', { name: 'Remove the stop' })).toHaveCount(0);
    await expect(page.getByRole('group', { name: 'ETH long on GMX' })).not.toContainText('rule');
    await expect(page.getByRole('region', { name: 'Orders on GMX' })).toContainText(
      'Open for $25.50The rule',
    );
    // Only what the owner opened stays open.
    await wallet.getByRole('button', { name: 'Wallet to cash' }).click();
    await expect(dialog).toContainText('Shorts that its rule has opened on GMX are closed too');
    await expect(dialog).toContainText('does not close what you have on GMX: ETH long.');
    await dialog.getByRole('button', { name: 'Keep it running' }).click();
    await wallet.getByRole('button', { name: 'No more shorts' }).click();
    await dialog.getByRole('button', { name: 'No more shorts' }).click();
    await expect(dialog).toHaveCount(0);
    expect(sent).toEqual([{ allowed: true }, { allowed: false }]);
  });

  test('borrows only as much as its owner has chosen, and says what that did before', async ({
    page,
  }) => {
    const trader = (more: Partial<WalletReport>): Crypto => ({
      ...CRYPTO,
      trader: { silence: null, report: { ...WALLET_REPORT, may_bet: false, ...more } },
    });
    const PATH = '/crypto/wallet/leverage';
    const long = { ...ON_GMX, by_rule: true, orders: [STOP] };
    const borrowed = trader({
      leverage: 2,
      targets: [{ symbol: 'ETH', share: 0.6 }],
      positions: [long],
      changes: [
        { ...CHANGED, change: 'open', amount: 5.33, size: 43.33, by_rule: true, long: true },
      ],
    });
    const nothing = trader({ leverage: 1, positions: [] });
    await open(page, '/crypto', { answers: { '/crypto': nothing, [PATH]: borrowed } });
    const sent: unknown[] = [];
    page.on('request', (request) => {
      if (request.url().endsWith(PATH)) sent.push(request.postDataJSON());
    });
    const wallet = page.locator('.account');
    const dialog = page.getByRole('dialog');
    await expect(wallet).toContainText('only BTC and ETH, no loans.');
    await wallet.getByRole('button', { name: 'Leverage: 1x' }).click();
    await expect(dialog).toContainText('Nothing is borrowed then');
    await expect(dialog.getByRole('button', { name: 'Keep 1x' })).toBeVisible();
    await dialog.getByText('25x', { exact: true }).click();
    await expect(dialog).toContainText('25x did not pass our test');
    await expect(dialog).toContainText('a move of 1% against it is enough');
    await expect(dialog).toContainText('100% of starts, after 6 days');
    await expect(dialog).toContainText('The growth above is without that limit');
    await dialog.getByRole('button', { name: 'Change nothing' }).click();
    expect(sent).toEqual([]);
    await wallet.getByRole('button', { name: 'Leverage: 1x' }).click();
    await dialog.getByText('1.5x', { exact: true }).click();
    await expect(dialog).toContainText('but for one thing: GMX closed a small position');
    await dialog.getByText('2x', { exact: true }).click();
    await expect(dialog).toContainText('2024 to 202645%');
    await expect(dialog).toContainText('It opens shorts only if you allow them too.');
    await dialog.getByRole('button', { name: 'Set 2x' }).click();
    await expect(dialog).toHaveCount(0);
    expect(sent).toEqual([{ times: 2 }]);
    await expect(wallet.getByRole('button', { name: 'Leverage: 2x' })).toBeVisible();
    await expect(wallet).toContainText('You let its positions be 2 times as large as the wallet.');
    await expect(wallet).toContainText('ETH target120%');
    await expect(page.getByRole('region', { name: 'Orders on GMX' })).toContainText(
      'Open $43.33 with $5.33The rule',
    );
    await wallet.getByRole('button', { name: 'Wallet to cash' }).click();
    await expect(dialog).toContainText('Positions that its rule has opened on GMX are closed too');
  });

  test.describe('what people bet', () => {
    const ETH: Odds = {
      symbol: 'ETH',
      // Midnight in New York, when January is over.
      ends: Date.UTC(2027, 1, 1, 5),
      at: LAST_DAY,
      up: [{ price: 1_800, chance: 0.4 }],
      down: [
        { price: 1_500, chance: 0.5 },
        { price: 1_300, chance: 0.1 },
      ],
    };
    const BTC: Odds = {
      ...ETH,
      symbol: 'BTC',
      up: [
        { price: 50_000, chance: 0.99 },
        { price: 54_000, chance: 0.5 },
        { price: 60_000, chance: 0.2 },
      ],
      down: [{ price: 46_000, chance: 0.3 }],
    };
    const wallet = (more: Partial<WalletReport>): Crypto => ({
      ...CRYPTO,
      trader: { silence: null, report: { ...WALLET_REPORT, ...more } },
    });

    test('says how likely a position is to reach its stop and its end', async ({ page }) => {
      const long = { ...ON_GMX, by_rule: true, liquidation: 1_400, orders: [STOP] };
      const stop = { ...STOP, price: 1_800 };
      const positions = [
        long,
        { ...ON_GMX, key: '0xbb', long: false, liquidation: 1_900, orders: [stop] },
        // The price has passed this stop, and only the nearest one that works counts.
        {
          ...ON_GMX,
          key: '0xcc',
          symbol: 'BTC',
          price: 47_000,
          liquidation: null,
          orders: [
            { ...STOP, price: 47_100 },
            { ...STOP, price: 46_500 },
          ],
        },
      ];
      const answers = { '/crypto': wallet({ positions }), '/crypto/odds': [ETH, BTC] };
      await open(page, '/crypto', { answers });
      const of = (name: string) => page.getByRole('group', { name: `${name} on GMX` });
      await expect(of('ETH long')).toContainText('Chance to reach the stop by 31 Jan74%');
      await expect(of('ETH long')).toContainText('Chance to reach GMX’s limit by 31 Jan25%');
      await expect(of('ETH short')).toContainText('Chance to reach the stop by 31 Jan40%');
      // Nobody bets on a price that is so far away.
      await expect(of('ETH short')).toContainText('GMX’s limit by 31 Janbelow 40%');
      await expect(of('BTC long')).toContainText('by 31 JanIt is there now');
      await expect(of('BTC long')).not.toContainText('GMX’s limit by');
      await expect(page.getByText('the odds at Polymarket')).toContainText('The rule often closes');
    });

    test('says so when there are no odds, and nothing when nobody asks for them', async ({
      page,
    }) => {
      const answers = { '/crypto': wallet({ positions: [{ ...ON_GMX, orders: [STOP] }] }) };
      const position = page.getByRole('group', { name: 'ETH long on GMX' });
      await open(page, '/crypto', { answers: { ...answers, '/crypto/odds': [BTC] } });
      await expect(position).toContainText('Chance to reach the stopNo odds now');
      await open(page, '/crypto', { answers });
      await expect(position).toContainText('Take-profit');
      await expect(page.getByRole('main')).not.toContainText(/Chance|Polymarket/);
    });

    test('shows the chances of a new position for each leverage', async ({ page }) => {
      const answers = {
        '/crypto': wallet({ leverage: 1, may_bet: true, positions: [] }),
        '/crypto/odds': [BTC],
      };
      await open(page, '/crypto', { answers });
      await page.locator('.account').getByRole('button', { name: 'Leverage: 1x' }).click();
      const dialog = page.getByRole('dialog');
      const table = dialog.getByRole('region', { name: 'Chances of a position' });
      // Without borrowed money only shorts are on GMX. Their stop is 20% away.
      await expect(table.getByRole('row')).toHaveText([
        /Opened now.*Its stop.*GMX’s limit/,
        'BTC shortbelow 20%at 60,360below 20%at 99,695',
      ]);
      await expect(dialog).toContainText('by 31 Jan. These are the odds at Polymarket');
      await dialog.getByText('10x', { exact: true }).click();
      await expect(table.getByRole('row')).toHaveText([
        /Opened now/,
        'BTC long53%at 47,673below 30%at 45,921',
        'BTC short63%at 52,92746%at 54,679',
      ]);
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect(violations).toEqual([]);
      await page.setViewportSize({ width: 390, height: 800 });
      expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true);
      expect(await table.evaluate((box) => box.scrollWidth <= box.clientWidth)).toBe(true);
    });
  });

  test('says that it still borrows until all of that is closed', async ({ page }) => {
    const long = { ...ON_GMX, by_rule: true, borrows: true, orders: [STOP] };
    const trader = (more: Partial<WalletReport>): Crypto => ({
      ...CRYPTO,
      trader: { silence: null, report: { ...WALLET_REPORT, leverage: 1, ...more } },
    });
    const wallet = page.locator('.account');
    await open(page, '/crypto', { answers: { '/crypto': trader({ positions: [long] }) } });
    await expect(wallet).toContainText('it is closing what it still has borrowed on GMX');
    await expect(wallet).not.toContainText('no loans');
    // As much behind it as it is large is no loan.
    const own = { ...long, borrows: false };
    await open(page, '/crypto', { answers: { '/crypto': trader({ positions: [own] }) } });
    await expect(wallet).toContainText('no loans');
    // While it cannot see what it has there, nobody knows.
    for (const unseen of [{ positions: null }, { positions: [own], positions_problem: 'No answer' }]) {
      await open(page, '/crypto', { answers: { '/crypto': trader(unseen) } });
      await expect(wallet).toContainText('only BTC and ETH.');
    }
    // With leverage, the end of its shorts is not the end of its positions there.
    const both = trader({ leverage: 2, may_bet: true });
    await open(page, '/crypto', { answers: { '/crypto': both } });
    await wallet.getByRole('button', { name: 'No more shorts' }).click();
    await expect(page.getByRole('dialog')).toContainText('because of your leverage');
  });

  test.describe('a position that was opened by hand on GMX', () => {
    const PATH = '/crypto/wallet/positions/0xaa';
    const held = (position: Partial<WalletPosition>, more: Partial<WalletReport> = {}): Crypto => ({
      ...CRYPTO,
      trader: {
        silence: null,
        report: {
          ...WALLET_REPORT,
          positions: [{ ...ON_GMX, ...position }],
          other_positions: 0,
          positions_problem: null,
          order_fee: 0.48,
          changes: [],
          ...more,
        },
      },
    });
    const card = (page: Page) => page.getByRole('group', { name: 'ETH long on GMX' });
    const dialog = (page: Page) => page.getByRole('dialog');
    /** The changes that the page asks for. */
    const wishes = (page: Page) => {
      const sent: unknown[] = [];
      page.on('request', (request) => {
        if (request.url().endsWith(PATH)) sent.push(request.postDataJSON());
      });
      return sent;
    };

    test('gets a stop after a yes, with what it would lose', async ({ page }) => {
      const answers = { '/crypto': held({}), [PATH]: held({ orders: [STOP] }) };
      await open(page, '/crypto', { answers });
      const sent = wishes(page);
      await expect(card(page)).toContainText('It has no stop. You can lose all of the $9.86');
      await expect(card(page)).toContainText('GMX closes it at905.00');
      const set = card(page).getByRole('button', { name: 'Set a stop of ETH long' });
      await set.click();
      const price = dialog(page).getByLabel('Stop at, in dollars');
      await expect(price).toHaveValue('1545.60');
      await expect(dialog(page)).toContainText('one normal day’s move, 3.4%, from the entry');
      await expect(dialog(page)).toContainText('This is real money. At 1,545.60 GMX closes all');
      await expect(dialog(page)).toContainText('pays about $9.30. That is −$0.70');
      await expect(dialog(page)).toContainText('also works when this server is down');
      await expect(dialog(page)).toContainText('GMX does not promise that a stop works');
      await expect(dialog(page)).toContainText('puts $0.48 of the wallet’s ether aside');

      const yes = dialog(page).getByRole('button', { name: 'Set the stop' });
      for (const [wrong, why] of [
        ['1590', 'Type a price below 1,590.00'],
        ['', 'Type a price below 1,590.00'],
        ['900', 'GMX closes the position at about 905.00, so a stop there comes too late.'],
      ] as const) {
        await price.fill(wrong);
        await expect(dialog(page)).toContainText(why);
        await expect(yes).toBeDisabled();
      }
      await price.fill('1560');
      await price.press('Enter');
      await page.keyboard.press('Escape');
      expect(sent).toEqual([]);
      // What was typed before is forgotten.
      await set.click();
      await expect(price).toHaveValue('1545.60');
      await price.fill('1560.5');
      await yes.click();
      await expect(dialog(page)).toHaveCount(0);
      expect(sent).toEqual([{ change: 'stop', amount: 1560.5 }]);
      await expect(card(page)).toContainText('Stop1,545.60 (−$0.70)');
      await expect(card(page)).not.toContainText('It has no stop');
    });

    test('keeps its old stop until GMX has moved it', async ({ page }) => {
      const change: WalletChange = { ...CHANGED, change: 'remove_stop', amount: null };
      const { feeds } = await open(page, '/crypto', {
        answers: {
          '/crypto': held({ orders: [STOP] }),
          [PATH]: held({ orders: [{ ...STOP, becomes: 1_560 }] }),
        },
      });
      const sent = wishes(page);
      await card(page)
        .getByRole('button', { name: 'Move the stop of ETH long', exact: true })
        .click();
      await expect(dialog(page)).toContainText('Until then the old price counts');
      await dialog(page).getByLabel('Stop at, in dollars').fill('1560');
      await dialog(page).getByRole('button', { name: 'Move the stop', exact: true }).click();
      await expect(card(page)).toContainText('Stop1,545.60, soon 1,560.00');

      await card(page).getByRole('button', { name: 'Remove the stop of ETH long' }).click();
      await expect(dialog(page)).toContainText('Without a stop you can lose all of the $9.86');
      await dialog(page).getByRole('button', { name: 'Remove the stop' }).click();
      await expect(dialog(page)).toHaveCount(0);
      expect(sent).toEqual([{ change: 'stop', amount: 1560 }, { change: 'remove_stop' }]);

      const show = (data: Crypto) => feeds[0]!.send(JSON.stringify({ type: 'crypto', data }));
      show(held({ orders: [{ ...STOP, leaves: true }] }, { changes: [change] }));
      await expect(card(page)).toContainText('Stop1,545.60, is being removed');
      await expect(card(page).getByRole('status')).toHaveText('Remove the stop: this happens now.');
      await expect(card(page).getByRole('button')).toHaveCount(0);
      show(held({ orders: [{ ...STOP, share: 0.5 }] }));
      await expect(card(page)).toContainText('Stop1,545.60 for 50% of it');
      show(held({ orders: [{ ...STOP, frozen: true }] }));
      await expect(card(page)).toContainText('GMX could not carry out an order of it');
    });

    test('takes a profit, and is closed in part or whole', async ({ page }) => {
      await open(page, '/crypto', { answers: { '/crypto': held({}), [PATH]: held({}) } });
      const sent = wishes(page);
      await card(page).getByRole('button', { name: 'Set a take-profit of ETH long' }).click();
      const yes = dialog(page).getByRole('button', { name: 'Set the take-profit' });
      await expect(dialog(page)).toContainText('Type a price above 1,590.00');
      await expect(yes).toBeDisabled();
      await dialog(page).getByLabel('Take the profit at').fill('1700');
      await expect(dialog(page)).toContainText('pays about $11.23. That is +$1.23');
      await yes.click();
      await card(page).getByRole('button', { name: 'Close half ETH long' }).click();
      await expect(dialog(page)).toContainText('It closes $10.00 of the $20.00 at about 1,590.00');
      await expect(dialog(page)).toContainText('so its leverage falls');
      await dialog(page).getByRole('button', { name: 'Close 50% of it' }).click();
      await card(page).getByRole('button', { name: 'Close all ETH long' }).click();
      await expect(dialog(page)).toContainText('GMX pays about $9.86 to the wallet at 1,590.00');
      await expect(dialog(page)).toContainText('That is −$0.15 for this position');
      await page.keyboard.press('Enter');
      await expect(dialog(page)).toHaveCount(0);
      expect(sent).toEqual([
        { change: 'take_profit', amount: 1700 },
        { change: 'close', amount: 0.5 },
      ]);

      const error = 'The wallet has $0.40 of ether for fees, and this needs $1.30';
      await page.route(`**/api/v1${PATH}`, (route) =>
        route.fulfill({ status: 422, json: { error } }),
      );
      await card(page).getByRole('button', { name: 'Close all ETH long' }).click();
      await dialog(page).getByRole('button', { name: 'Close all of it' }).click();
      await expect(dialog(page).getByRole('alert')).toHaveText(error);
    });

    test('stays open when the wallet goes to cash, which the page says', async ({ page }) => {
      await open(page, '/crypto', { answers: { '/crypto': held({}) } });
      await page.getByRole('button', { name: 'Wallet to cash' }).click();
      await expect(dialog(page)).toContainText('does not close what you have on GMX: ETH long.');
      await page.keyboard.press('Escape');
      await card(page).getByRole('button', { name: 'Close all ETH long' }).click();
      await expect(dialog(page)).toContainText('Close all of ETH long on GMX?');
    });

    test('says what became of every change', async ({ page }) => {
      const why = 'GMX did not do it. The price moved too far';
      const changes: WalletChange[] = [
        { ...CHANGED, id: 5, at: LAST_DAY + 5, state: 'asked', change: 'close', amount: 0.5 },
        { ...CHANGED, id: 4, at: LAST_DAY + 4 },
        { ...CHANGED, id: 6, at: LAST_DAY + 3.5, change: 'close', amount: 1, gone: true },
        { ...CHANGED, id: 3, at: LAST_DAY + 3, state: 'ended', why: 'You changed it' },
        { ...CHANGED, id: 2, at: LAST_DAY + 2, state: 'failed', change: 'close', amount: 1, why },
        { ...CHANGED, id: 1, at: LAST_DAY + 1, state: 'done', paid: 9.12 },
      ];
      await open(page, '/crypto', { answers: { '/crypto': held({}, { changes }) } });
      const table = page.getByRole('region', { name: 'Orders on GMX' });
      await expect(table.locator('tbody tr')).toHaveText([
        /ETH longClose 50%YouIs being sent–$/,
        /ETH longStop at 1,545\.60YouWaits at GMX–$/,
        /ETH longClose allYouNot at GMX any more\. Looking up why–$/,
        /ETH longStop at 1,545\.60YouOver\. You changed it–$/,
        /ETH longClose allYou\s?Not done\. GMX did not do it\. The price moved too far–$/,
        /ETH longStop at 1,545\.60YouDone\$9\.12$/,
      ]);
    });

    test('has no buttons when the program cannot act', async ({ page }) => {
      const silent = held({});
      silent.trader!.silence = 'The program that trades the wallet does not answer';
      const { feeds } = await open(page, '/crypto', { answers: { '/crypto': held({}) } });
      const show = (data: Crypto) => feeds[0]!.send(JSON.stringify({ type: 'crypto', data }));
      const buttons = page.getByRole('button', {
        name: /stop of ETH|take-profit of ETH|^Close .*ETH/,
      });
      await expect(buttons).toHaveCount(4);
      show(held({}, { live: false }));
      await expect(buttons).toHaveCount(0);
      await expect(card(page)).toBeVisible();
      show(held({}));
      await expect(buttons).toHaveCount(4);
      show(silent);
      await expect(buttons).toHaveCount(0);
      const problem = 'GMX has replaced a contract';
      show(held({}, { positions_problem: problem, other_positions: 1 }));
      await expect(
        page.getByText(`has trouble with the positions on GMX: ${problem}.`),
      ).toBeVisible();
      await expect(page.getByText('One more position on GMX can only be changed')).toBeVisible();
      // An older program knows nothing of it, so the page shows what it can see on its own.
      show(held({}, { positions: undefined, changes: undefined, other_positions: undefined }));
      await expect(card(page)).toHaveCount(0);
      await expect(page.getByRole('region', { name: 'Open positions' })).toBeVisible();
      await expect(page.getByText('It has no stop')).toHaveCount(0);
    });
  });

  test('says when there is no account, no such coin, or no answer', async ({ page }) => {
    await open(page, '/crypto/DOGE');
    await expect(page.getByRole('heading', { name: 'DOGE cannot be traded here' })).toBeVisible();
    await open(page, '/crypto/nobody');
    await expect(headline(page)).toHaveText('There is no account at this address');
    const nothing = { ...CRYPTO, active: false, wallet: null, strategies: [] };
    await open(page, '/crypto', { answers: { '/crypto': nothing } });
    await expect(page.getByText('This server has no paper account for crypto.')).toBeVisible();
    const problem = 'GMX does not answer';
    await open(page, '/crypto/play', { answers: { '/crypto': { ...CRYPTO, problem } } });
    await expect(page.getByText('can be wrong now. GMX does not answer.')).toBeVisible();
  });
});

test.describe('strategies', () => {
  const table = (page: Page) => page.getByRole('region', { name: 'Strategies' });
  const reading = (page: Page) => page.locator('.chart .reading');

  test('compares them with equal shares, and opens one', async ({ page }) => {
    const { requests } = await open(page, '/strategies');
    await expect(page.getByText(/^1 of 2 strategies gained more than equal shares/)).toContainText(
      'since 1 Jun 2025, after costs. Measured against the ups and downs on the way, which is the Sharpe ratio, none did better.',
    );
    await expect(table(page).locator('tbody a')).toHaveText([
      'Trading program',
      'Equal shares',
      'Trend',
    ]);
    await expect(table(page).locator('tbody tr').first()).toHaveText(
      'Trading program+1.00%+59.80%+59.80%10%1.004%',
    );
    await expect(page.getByRole('heading', { level: 2 })).toHaveText('Trading program');

    await table(page).getByRole('link', { name: 'Trend' }).click();
    await expect(page).toHaveURL(/\/strategies\/trend$/);
    await expect(page).toHaveTitle('Trend – Quant');
    await expect(page.getByText('The rule of Trend.')).toBeVisible();
    await expect(page.getByRole('img', { name: /What \$10,000 became with Trend/ })).toBeVisible();
    await expect(page.getByText('It trades again in 4 trading days')).toBeVisible();
    expect(requests.filter((path) => path === '/strategies/results')).toHaveLength(1);
  });

  test('starts both lines with the same money in every period', async ({ page }) => {
    await open(page, '/strategies/program');
    await expect(reading(page)).toHaveText(
      '27 Mar 2026Trading program $15,980Equal shares $12,990',
    );
    await page.getByText('Since it was written').click();
    // From 1.584 to 1.598, and from 1.292 to 1.299.
    await expect(reading(page)).toHaveText(
      '27 Mar 2026Trading program $10,088Equal shares $10,054',
    );
    await page.getByText('Each year as a table').click();
    const years = page.getByRole('region', { name: 'Gain of each year' }).locator('tbody tr');
    // 1.426 on the last day of 2025.
    await expect(years).toHaveText([/^2026\+12\.06%/, /^2025\+42\.60%/]);
  });

  test('shows what the next trade changes', async ({ page }) => {
    await open(page, '/strategies/program');
    await expect(page.getByText('It trades at the next close.')).toBeVisible();
    const stocks = page.getByRole('region', { name: 'Stocks of Trading program' });
    await expect(stocks.locator('tbody tr')).toHaveText(['NVDA50%50%', 'AAPL30%0%', 'KO0%20%']);
    await stocks.getByRole('link', { name: 'KO' }).click();
    await expect(headline(page)).toHaveText('KO');
  });

  test('shows what the program made of the paper account', async ({ page }) => {
    const started = { ...SNAPSHOT, since: '2026-03-20', startValue: 100_000, lastValue: 101_250.5 };
    const waiting = {
      ...SNAPSHOT,
      circuitBreakerArmed: null,
      marketSession: null,
      dataStatus: 'unavailable',
      since: '2026-03-30',
    };
    await open(page, '/strategies/program', { answers: { '/risk/snapshot': started } });
    await expect(page.getByText('on its own in the paper account at Alpaca')).toContainText(
      'since 20 Mar 2026',
    );
    await expect(page.locator('.facts')).toHaveText(
      'Paper account on 27 Mar 2026$101,250.50Since the start with $100,000.00+$1,250.50',
    );
    await expect(page.getByText('No halt recorded')).toBeVisible();
    await table(page).getByRole('link', { name: 'Trend' }).click();
    await expect(page.getByText('The rule of Trend.')).toBeVisible();
    await expect(page.locator('.facts')).toHaveCount(0);

    await page.route('**/api/v1/risk/snapshot', (route) => route.fulfill({ json: waiting }));
    await page.goto('/strategies/program');
    await expect(page.getByText('It has not decided yet.')).toBeVisible();
    await expect(page.getByText('on, the first decision is still to come.')).toBeVisible();
  });

  test('says when one has no results, or does not exist', async ({ page }) => {
    const broken = { ...STRATEGIES.strategies[2]!, book: null, problem: 'a stock is missing' };
    const strategies = [...STRATEGIES.strategies.slice(0, 2), broken];
    const answers = { '/strategies/results': { ...STRATEGIES, strategies, left_out: ['ABC'] } };
    await open(page, '/strategies/trend', { answers });
    await expect(page.getByText('There are no results: a stock is missing.')).toBeVisible();
    await expect(page.getByText(/^1 of 1 strategies/)).toBeVisible();
    await expect(page.getByText(/^Left out, .*: ABC\.$/)).toBeVisible();
    await page.goto('/strategies/nope');
    await expect(headline(page)).toHaveText('There is no strategy at this address');
  });

  test('are asked for again when there are new prices', async ({ page }) => {
    const { feeds, requests } = await open(page, '/strategies');
    await expect(table(page)).toBeVisible();
    const asked = () => requests.filter((path) => path === '/strategies/results').length;
    expect(asked()).toBe(1);
    await expect(async () => {
      feeds.at(-1)!.send(JSON.stringify({ type: 'quote', data: quote('KO', 0.01) }));
      await expect.poll(asked, { timeout: 500 }).toBeGreaterThan(1);
    }).toPass();
  });
});

test.describe('crypto strategies', () => {
  const running = (page: Page) =>
    page.getByRole('region', { name: 'Strategies that trade on their own' }).locator('tbody tr');
  const dialog = (page: Page) => page.getByRole('dialog');
  const stopped = (by: 'person' | 'loss'): Crypto => ({
    ...CRYPTO,
    positions: [],
    strategies: COIN_STRATEGIES.map((s) => ({
      ...s,
      positions: [],
      stopped: { at: LAST_DAY, by },
    })),
  });

  /** Paths of the changes that the page asked for, in order. */
  function changes(page: Page) {
    const paths: string[] = [];
    page.on('request', (request) => {
      if (request.method() === 'POST') paths.push(new URL(request.url()).pathname);
    });
    return paths;
  }

  test('shows what they are worth and hold, and follows the live feed', async ({ page }) => {
    const { feeds } = await open(page, '/strategies/crypto');
    await expect(running(page)).toHaveText([
      /^Breakout\$5,100\.00\+\$100\.00BTC 19\.6%1\.9%RunsStop/,
      /^Slow trend, both ways\$4,900\.00−\$100\.00BTC −20%2%RunsStop/,
    ]);
    await expect(page.getByText('One that falls 25% below its highest value')).toBeVisible();
    await expect(page.getByText('Since the start with $10,000.00')).toBeVisible();
    feeds[0]!.send(JSON.stringify({ type: 'crypto', data: stopped('loss') }));
    await expect(running(page).first()).toContainText('Cash');
    await expect(running(page).first()).toContainText(/Lost too much, stopped 2[678] Mar 2026/);
  });

  test('compares them with holding the coins', async ({ page }) => {
    await open(page, '/strategies');
    await page.getByRole('link', { name: 'Crypto', exact: true }).last().click();
    await expect(page).toHaveURL(/\/strategies\/crypto$/);
    const results = page.getByRole('region', { name: 'Results of the crypto strategies' });
    await expect(results.locator('tbody a')).toHaveText([
      'Holding both coins',
      'Slow trend, both ways',
      'Breakout',
    ]);
    await results.getByRole('link', { name: 'Slow trend, both ways' }).click();
    await expect(page).toHaveTitle('Slow trend, both ways – Quant');
    await expect(page.locator('.chart .reading')).toHaveText(
      '27 Mar 2026Slow trend, both ways $15,980Holding both coins $18,970',
    );
    await expect(page.getByText('20% short')).toBeVisible();
    await expect(page.getByRole('region', { name: /^Orders of/ }).locator('tbody tr')).toHaveText([
      /BTCBought \$1,000\.00/,
      /ETHSold \$500\.00/,
    ]);
    await results.getByRole('link', { name: 'Holding both coins' }).click();
    await expect(page.getByText('evened out once a month')).toBeVisible();
    await expect(page.getByRole('region', { name: /^Orders of/ })).toHaveCount(0);
    await page.goto('/strategies/crypto/nope');
    await expect(headline(page)).toHaveText('There is no strategy at this address');
  });

  /** Prices that became a hundred times as high in nine years, on a rough way. */
  function nineYears(): typeof COIN_RESULTS {
    const first = Date.parse('2017-08-17');
    const days = Array.from({ length: 3400 }, (_, i) =>
      new Date(first + i * 86_400_000).toISOString().slice(0, 10),
    );
    const strategies = COIN_RESULTS.strategies.map((s, line) => ({
      ...s,
      book: {
        ...s.book,
        values: days.map((_, i) => 10 ** ((i / 3399) * (2 - line / 2) + Math.sin(i / 160) * 0.2)),
      },
    }));
    return { ...COIN_RESULTS, days, strategies };
  }

  test('the same distance in their chart is the same percentage', async ({ page }) => {
    await open(page, '/strategies/crypto', {
      answers: { '/crypto/strategies/results': nineYears() },
    });
    const at = async (number: string) =>
      (await page.locator('.chart svg').getByText(number, { exact: true }).boundingBox())!.y;
    const [low, middle, high] = [await at('$10,000'), await at('$100,000'), await at('$1,000,000')];
    expect(middle - high).toBeGreaterThan(50);
    expect(low - middle).toBeCloseTo(middle - high, 0);
  });

  test('everything goes to cash only after a yes', async ({ page }) => {
    await open(page, '/strategies/crypto', { answers: { '/crypto/cash': stopped('person') } });
    const sent = changes(page);
    const button = page.getByRole('button', { name: 'Everything to cash' });
    await button.click();
    await expect(dialog(page)).toContainText(
      'closes 2 positions of the strategies and 1 of your own',
    );
    await page.keyboard.press('Enter');
    await expect(dialog(page)).toHaveCount(0);
    expect(sent.filter((path) => path.endsWith('/cash'))).toEqual([]);
    await button.click();
    await dialog(page).getByRole('button', { name: 'Everything to cash' }).click();
    await expect(running(page).first()).toContainText('Stopped by you');
    expect(sent.filter((path) => path.endsWith('/cash'))).toEqual(['/api/v1/crypto/cash']);
  });

  test('one is stopped and resumed on its own', async ({ page }) => {
    const one = { ...CRYPTO, strategies: [stopped('person').strategies[0]!, COIN_STRATEGIES[1]!] };
    const answers = {
      '/crypto/strategies/breakout/stop': one,
      '/crypto/strategies/breakout/resume': CRYPTO,
    };
    await open(page, '/strategies/crypto', { answers });
    const sent = changes(page);
    await running(page).getByRole('button', { name: 'Stop Breakout' }).click();
    await dialog(page).getByRole('button', { name: 'Stop and sell' }).click();
    await expect(running(page).first()).toContainText('Stopped by you');
    await expect(running(page).last()).toContainText('Runs');
    await running(page).getByRole('button', { name: 'Resume Breakout' }).click();
    await dialog(page).getByRole('button', { name: 'Resume' }).click();
    await expect(running(page).first()).toContainText('Runs');
    expect(sent.filter((path) => path.includes('strategies'))).toEqual([
      '/api/v1/crypto/strategies/breakout/stop',
      '/api/v1/crypto/strategies/breakout/resume',
    ]);
  });

  test('says when a stop has not sold everything yet, and shows how it is', async ({ page }) => {
    await open(page, '/strategies/crypto');
    const error = 'Breakout is stopped, but GMX does not answer.';
    await page.route('**/api/v1/crypto/strategies/breakout/stop', (route) =>
      route.fulfill({ status: 503, json: { error } }),
    );
    await running(page).getByRole('button', { name: 'Stop Breakout' }).click();
    const held = { ...COIN_STRATEGIES[0]!, stopped: { at: LAST_DAY, by: 'person' } };
    await page.route('**/api/v1/crypto', (route) =>
      route.fulfill({ json: { ...CRYPTO, strategies: [held, COIN_STRATEGIES[1]] } }),
    );
    await dialog(page).getByRole('button', { name: 'Stop and sell' }).click();
    await expect(page.getByText(error)).toBeVisible();
    await expect(running(page).first()).toContainText('Stopped by you');
  });

  const withMoments = (...news: Parameters<typeof hourly>): Crypto => ({
    ...CRYPTO,
    strategies: [...COIN_STRATEGIES, ...hourly(...news)],
  });
  const moment = (page: Page) => page.getByRole('group', { name: 'Moment of BTC long' });

  test('the hourly ones have a page of their own, without results by day', async ({ page }) => {
    // Also while the results of the daily ones cannot be read.
    const answers = { '/crypto': withMoments(), '/crypto/strategies/results': undefined };
    await open(page, '/crypto/wave', { answers });
    await page.getByRole('link', { name: 'Its rule and its results' }).click();
    await expect(page.getByText('Wave decides every hour.')).toBeVisible();
    await expect(page).toHaveTitle('Wave – Quant');
    await expect(page.getByText('It grew in past prices.')).toBeVisible();
    await expect(
      page.getByText(/^Last decided with the prices up to 2[67] Mar 2026, /),
    ).toBeVisible();
    await expect(page.getByRole('region', { name: 'Orders of Wave' })).toBeVisible();
    await expect(page.getByText('Were your answers good?')).toHaveCount(0);
  });

  test('a moment is announced, and taken once after a yes', async ({ page }) => {
    const taken: Moment = {
      ...MOMENT,
      state: 'taken',
      offer: null,
      taken: { entry: 50_310, stop: 49_303.8, risk: 51, result: null, closed_at: null },
    };
    const position = { ...LONG, id: 'moments-BTC', size: 2550, gain: -2.5 };
    const news = withMoments({ waiting: [], past: [taken, ...PAST] }, { positions: [position] });
    const path = `/crypto/moments/${MOMENT.id}/take`;
    await open(page, '/crypto', { answers: { '/crypto': withMoments(), [path]: news } });
    const sent = changes(page);
    await page.getByRole('link', { name: 'A moment waits for your answer' }).click();
    await expect(page).toHaveURL(/\/strategies\/crypto\/moments$/);
    await expect(page.getByText('This is not proven.')).toBeVisible();
    await expect(moment(page).getByRole('img', { name: /^Hourly prices of BTC/ })).toBeVisible();
    await expect(moment(page).locator('.lines')).toHaveText(
      'Entry, about50,300.00Stop49,294.00 (−2.00%)Size$2,550.00You put in$850.00Lost at the stop$51.00',
    );
    await moment(page).getByRole('button', { name: 'Take BTC long' }).click();
    await expect(dialog(page)).toContainText('A price that jumps over the stop loses more.');
    // Pressing Enter too often takes nothing.
    await page.keyboard.press('Enter');
    await expect(dialog(page)).toHaveCount(0);
    expect(sent.filter((path) => path.includes('moments'))).toEqual([]);
    await moment(page).getByRole('button', { name: 'Take BTC long' }).click();
    await dialog(page).getByRole('button', { name: 'Take it' }).click();
    await expect(page.getByRole('heading', { name: 'BTC long: you are in' })).toBeVisible();
    await expect(moment(page).locator('.lines')).toContainText('Stop now49,303.80');
    await expect(page.getByRole('button', { name: /^Take/ })).toHaveCount(0);
    expect(sent.filter((path) => path.includes('moments'))).toEqual([`/api/v1${path}`]);
  });

  test('a moment is skipped, and the answers are compared', async ({ page }) => {
    const path = `/crypto/moments/${MOMENT.id}/skip`;
    const skipped: Moment = { ...MOMENT, state: 'skipped', offer: null };
    const news = withMoments({
      waiting: [],
      past: [skipped, ...PAST],
      skipped: { count: 2, finished: 1, won: 1, mean: 3.25 },
    });
    await open(page, '/strategies/crypto/moments', {
      answers: { '/crypto': withMoments(), [path]: news },
    });
    await moment(page).getByRole('button', { name: 'Skip BTC long' }).click();
    await dialog(page).getByRole('button', { name: 'Skip it' }).click();
    await expect(page.getByText('No moment waits for you.')).toBeVisible();
    const rows = (name: string) => page.getByRole('region', { name }).locator('tbody tr');
    await expect(rows('Moments by your answer')).toHaveText([
      'Skipped21100%+3.25',
      'Taken110%−1.05',
      'Missed00––',
    ]);
    await expect(rows('Earlier moments')).toHaveText([
      /BTCLong50,250\.00Skipped–Open$/,
      /ETHShort50,250\.00Skipped–\+3\.25$/,
      /BTCLong50,250\.00Taken−1\.12−1\.05$/,
    ]);
    await expect(page.getByText('Your own positions brought −1.12 on average')).toBeVisible();
  });

  test('the real wallet buys a moment after a yes, apart from play money', async ({ page }) => {
    const hour = Math.floor(Date.now() / HOUR) * HOUR;
    const now: Moment = { ...MOMENT, at: hour, ends_at: hour + 2 * HOUR };
    const wallet = (more: Partial<WalletReport>, m: Moment = now): Crypto => ({
      ...withMoments({ waiting: [m] }),
      trader: {
        silence: null,
        report: {
          ...WALLET_REPORT,
          moments: [],
          moment_limits: { risk: 0.575, most: 40, least: 5 },
          ...more,
        },
      },
    });
    const asked: WalletMoment = {
      symbol: 'BTC',
      hour,
      asked_at: hour,
      state: 'asked',
      why: null,
      paid: null,
      entry: null,
      stop: null,
      hit_at: null,
      risk: null,
      gain: null,
      result: null,
      closed_at: null,
    };
    const path = `/crypto/moments/${MOMENT.id}/wallet`;
    const { feeds } = await open(page, '/strategies/crypto/moments', {
      answers: { '/crypto': wallet({}), [path]: wallet({ moments: [asked] }) },
    });
    const sent = changes(page);
    const buy = moment(page).getByRole('button', { name: 'Buy with the wallet BTC' });
    await buy.click();
    await expect(dialog(page)).toContainText('This is real money. Your wallet buys BTC for about');
    // 1% of the wallet at a stop that is 2% away.
    await expect(dialog(page)).toContainText('$28.75 on Uniswap');
    await expect(dialog(page)).toContainText('loses about $0.58 and the fees');
    await expect(dialog(page)).toContainText('The rule is not proven');
    // Pressing Enter too often buys nothing.
    await page.keyboard.press('Enter');
    await expect(dialog(page)).toHaveCount(0);
    expect(sent.filter((path) => path.includes('moments'))).toEqual([]);
    await buy.click();
    await dialog(page).getByRole('button', { name: 'Buy with real money' }).click();
    await expect(moment(page)).toContainText('Your wallet: it is about to buy this.');
    await expect(buy).toHaveCount(0);
    expect(sent.filter((path) => path.includes('moments'))).toEqual([`/api/v1${path}`]);
    // Play money still waits for its own answer.
    await expect(moment(page).getByRole('button', { name: 'Take BTC long' })).toBeVisible();

    const show = (data: Crypto) => feeds[0]!.send(JSON.stringify({ type: 'crypto', data }));
    const bought = { paid: 28.75, entry: 50_310, stop: 49_303.8, risk: 0.575, gain: -0.02 };
    show(wallet({ moments: [{ ...asked, ...bought, state: 'open' }] }));
    await expect(moment(page)).toContainText(
      'Your wallet: bought for $28.75 at 50,310.00, stop now at 49,303.80.',
    );
    const why = 'The price fell back before it could buy';
    show(wallet({ moments: [{ ...asked, state: 'dropped', why }] }));
    await expect(moment(page)).toContainText(`Your wallet did not buy it. ${why}.`);
    await expect(buy).toBeVisible();
    show(wallet({ moment_limits: { risk: 0.575, most: 0.45, least: 5 } }));
    await expect(moment(page)).toContainText('Your wallet cannot buy it: $0.45 is all');
    show(wallet({ moments: [{ ...asked, ...bought, state: 'open', hour: hour - 9 * HOUR }] }));
    await expect(moment(page)).toContainText('still has an earlier breakout of BTC');

    const without: [string, Crypto][] = [
      ['only watches', wallet({ live: false })],
      ['is stopped', wallet({ stopped: { at: hour, by: 'person' } })],
      ['does not answer', { ...wallet({}), trader: { ...wallet({}).trader!, silence: 'No' } }],
      ['knows no moments', wallet({ moments: undefined, moment_limits: undefined })],
      ['would have to bet on a falling price', wallet({}, { ...now, side: 'short' })],
      ['cannot hold the coin', wallet({}, { ...now, symbol: 'SOL' })],
      ['is too late', wallet({}, { ...now, ends_at: Date.now() - 1 })],
    ];
    for (const [what, data] of without) {
      show(wallet({}));
      await expect(buy, what).toBeVisible();
      show(data);
      await expect(page.getByRole('button', { name: /^Buy with the wallet/ }), what).toHaveCount(0);
    }
  });

  test('the wallet shows the breakouts that it bought and what they brought', async ({ page }) => {
    await open(page, '/crypto', { answers: { '/crypto': { ...CRYPTO, trader: WALLET_TRADER } } });
    await expect(page.getByText('It also buys the breakouts that you tell it to')).toBeVisible();
    await page.getByRole('tab', { name: 'History' }).click();
    const table = page.getByRole('region', { name: 'Breakouts that you told the wallet to buy' });
    await expect(table.locator('tbody tr')).toHaveText([
      /ETHOpen\$17\.251,600\.001,552\.00\+\$0\.31–$/,
      /ETH.*At its stop since .*, sells\$17\.251,600\.001,552\.00−\$0\.60–$/,
      /BTCSold\$17\.251,600\.001,552\.00\+\$1\.30\+2\.50$/,
      /ETHNot bought\. It could not buy within ten minutes–––––$/,
    ]);
  });

  test('says why a moment was not taken, and forgets one that is over', async ({ page }) => {
    const { feeds } = await open(page, '/strategies/crypto/moments', {
      answers: { '/crypto': withMoments() },
    });
    const error = 'GMX does not answer, so nothing was traded.';
    await page.route('**/api/v1/crypto/moments/*/take', (route) =>
      route.fulfill({ status: 503, json: { error } }),
    );
    await moment(page).getByRole('button', { name: 'Take BTC long' }).click();
    await dialog(page).getByRole('button', { name: 'Take it' }).click();
    await expect(dialog(page).getByRole('alert')).toHaveText(error);
    const missed: Moment = { ...MOMENT, state: 'missed', offer: null };
    const data = withMoments({ waiting: [], past: [missed, ...PAST] });
    feeds[0]!.send(JSON.stringify({ type: 'crypto', data }));
    await expect(dialog(page)).toHaveCount(0);
    await expect(moment(page)).toHaveCount(0);
  });

  test('without strategies there are only the accounts by hand', async ({ page }) => {
    const answers = { '/crypto': { ...CRYPTO, strategies: [], loss_limit: null } };
    await open(page, '/crypto/play', { answers });
    await expect(page.getByRole('navigation', { name: 'Accounts' }).getByRole('link')).toHaveText([
      /^Trading wallet/,
      /^All play money/,
      /^By hand, GMX’s prices/,
      /^By hand, dYdX’s prices–Off$/,
    ]);
  });
});

test.describe('changing the paper account', () => {
  const HELD = POSITIONS[0]!;
  const WAITING: Order = { ...ORDERS[1]!, id: 'waiting', status: 'accepted', open: true };
  const STOPPED: Account = { ...ACCOUNT, summary: { ...ACCOUNT.summary!, stopped: true } };

  /** Paths of the changes that the page asked for, in order. */
  function changes(page: Page) {
    const paths: string[] = [];
    page.on('request', (request) => {
      if (request.method() === 'POST') paths.push(new URL(request.url()).pathname);
    });
    return paths;
  }

  test('a position is closed only after a yes', async ({ page }) => {
    const path = `/account/positions/${HELD.symbol}/close`;
    const after = {
      ...ACCOUNT,
      positions: [{ ...HELD, closing: true }],
      orders: [{ ...WAITING, symbol: HELD.symbol }, ...ORDERS],
    };
    await open(page, '/', { answers: { [path]: after } });
    const asked = changes(page);
    const button = page.getByRole('button', { name: `Close ${HELD.symbol}` });
    await button.click();
    const dialog = page.getByRole('dialog', { name: `Sell all 10 ${HELD.symbol}?` });
    await expect(dialog).toContainText('The market is closed, so the order waits until it opens');
    // Enter must not sell anything by accident.
    await expect(dialog.getByRole('button', { name: 'Keep it' })).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(dialog).toBeHidden();
    await expect(button).toBeFocused();
    expect(asked).toEqual([]);

    await button.click();
    await dialog.getByRole('button', { name: `Sell 10 ${HELD.symbol}` }).click();
    await expect(dialog).toBeHidden();
    const row = page.getByRole('region', { name: 'Open positions' }).locator('tbody tr');
    await expect(row).toContainText('Closing');
    await expect(button).toHaveCount(0);
    expect(asked).toEqual([`/api/v1${path}`]);
  });

  test('says why a position was not closed', async ({ page }) => {
    await open(page, '/', { answers: { '/account': { ...STOPPED, market: OPEN_MARKET.market } } });
    const reason = 'Alpaca refused this: new orders are blocked';
    await page.route('**/account/positions/*/close', (route) =>
      route.fulfill({ status: 422, json: { error: reason } }),
    );
    await page.getByRole('button', { name: `Close ${HELD.symbol}` }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toContainText('At the market price, about $1,675.20 now.');
    await expect(dialog).toContainText('Trading is stopped, so Alpaca can refuse this.');
    await dialog.getByRole('button', { name: /^Sell/ }).click();
    await expect(dialog.getByRole('alert')).toContainText(reason);
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
  });

  test('a short position is bought back', async ({ page }) => {
    const short = { ...HELD, quantity: -10, market_value: -1675.2 };
    await open(page, '/', { answers: { '/account': { ...ACCOUNT, positions: [short] } } });
    await page.getByRole('button', { name: `Close ${HELD.symbol}` }).click();
    const dialog = page.getByRole('dialog', { name: `Buy back 10 ${HELD.symbol}?` });
    await expect(dialog.getByRole('button', { name: `Buy 10 ${HELD.symbol}` })).toBeVisible();
  });

  test('trading is stopped and allowed again', async ({ page }) => {
    await open(page, '/', {
      answers: {
        '/account': { ...ACCOUNT, orders: [WAITING, ...ORDERS] },
        '/account/stop': STOPPED,
        '/account/resume': ACCOUNT,
      },
    });
    const asked = changes(page);
    await page.getByRole('button', { name: 'Stop trading' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toContainText('It also cancels the open order.');
    await dialog.getByRole('button', { name: 'Stop trading' }).click();
    await expect(page.getByText('Trading is stopped.')).toBeVisible();

    await page.getByRole('button', { name: 'Allow trading' }).click();
    await dialog.getByRole('button', { name: 'Allow trading' }).click();
    await expect(page.getByText('Trading is stopped.')).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Stop trading' })).toBeVisible();
    expect(asked).toEqual(['/api/v1/account/stop', '/api/v1/account/resume']);
  });

  test('trading can be stopped while the account cannot be read', async ({ page }) => {
    const unread: Account = { ...ACCOUNT, summary: null, positions: [], orders: [] };
    const problem = 'Alpaca could not be reached';
    await open(page, '/', { answers: { '/account': { ...unread, problem } } });
    await expect(page.getByRole('button', { name: 'Stop trading' })).toBeVisible();
    await open(page, '/', { answers: { '/account': { ...unread, connected: false } } });
    await expect(page.getByText('No trading account is connected.')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Stop trading' })).toHaveCount(0);
  });

  test('an open order is cancelled', async ({ page }) => {
    const path = `/account/orders/${WAITING.id}/cancel`;
    const answers = { '/account': { ...ACCOUNT, orders: [WAITING, ...ORDERS] }, [path]: ACCOUNT };
    await open(page, '/orders', { answers });
    const asked = changes(page);
    // Only an open order has a button.
    await expect(page.getByRole('button', { name: /^Cancel/ })).toHaveCount(1);
    await page.getByRole('button', { name: /^Cancel/ }).click();
    await expect(page.getByRole('button', { name: /^Cancel/ })).toHaveCount(0);
    expect(asked).toEqual([`/api/v1${path}`]);
  });
});

test('orders can be filtered by status', async ({ page }) => {
  await open(page, '/orders');
  const rows = page.getByRole('region', { name: 'Orders' }).locator('tbody tr');
  await expect(rows).toHaveCount(2);
  await page.getByText('Filled 1').click();
  await expect(rows).toHaveCount(1);
  await expect(rows).toContainText('$170.25');
});

test('signals and risk show what is measured and what is not', async ({ page }) => {
  await open(page, '/signals');
  const figure = (name: string) =>
    page.getByText(name, { exact: true }).locator('xpath=following-sibling::dd');
  await expect(figure('Gross exposure')).toHaveText('$1,675.20, 41.9%');
  await expect(figure('Below its highest value')).toHaveText('20%');
  await expect(figure('Largest fall so far')).toHaveText('25%');
  await expect(figure('30-day volatility')).toHaveText('Not measured yet');
  await expect(page.getByText('No halt recorded')).toBeVisible();
  await expect(page.getByText('Calculated from the prices to 27 Mar 2026')).toBeVisible();
  await expect(page.getByRole('region', { name: 'Signals' }).locator('tbody tr')).toHaveCount(6);
});

test('a missing account leaves the halt warning visible', async ({ page }) => {
  await open(page, '/', {
    answers: {
      '/account': undefined,
      '/risk/snapshot': { ...SNAPSHOT, circuitBreakerArmed: true, haltReason: 'daily' },
    },
  });
  await expect(page.getByRole('alert')).toContainText('no answer for /account');
  await expect(page.getByText('Trading halted · daily loss limit')).toBeVisible();
  await expect(page.getByText('No open positions.')).toHaveCount(0);
});

test('older signal dates and a missing RSI survive all three views', async ({ page }) => {
  const signals = SIGNALS.map((s) =>
    s.symbol === 'AAPL' ? { ...s, date: undefined, as_of: '2026-03-20', rsi: null } : s,
  );
  await open(page, '/', { answers: { '/signals': signals } });
  await expect(page.getByText('All 6 signals')).toBeVisible();
  const strongest = page.locator('.rows');
  await expect(strongest.getByRole('link', { name: 'KO' })).toBeVisible();
  await expect(strongest.getByRole('link', { name: 'AAPL' })).toHaveCount(0);
  await page.goto('/signals');
  const row = page.getByRole('row', { name: /AAPL/ });
  await expect(row).toContainText('20 Mar 2026');
  await expect(row.getByRole('cell', { name: '–', exact: true })).toBeVisible();
  await page.goto('/markets/AAPL');
  await expect(page.getByText('Default model scores · 20 Mar 2026')).toBeVisible();
  const rsi = page.getByText('RSI', { exact: true }).locator('xpath=following-sibling::dd');
  await expect(rsi).toHaveText('–');
});

test('risk distinguishes a stale halt from an unverified status', async ({ page }) => {
  await open(page, '/signals', {
    answers: {
      '/risk/snapshot': {
        ...SNAPSHOT,
        dataStatus: 'stale',
        circuitBreakerArmed: true,
        haltReason: 'drawdown',
      },
    },
  });
  await expect(page.getByText('Halt recorded · drawdown limit')).toBeVisible();
  await expect(page.getByText('Risk snapshot stale')).toBeVisible();
  await page.route('**/api/v1/risk/snapshot', (route) =>
    route.fulfill({ json: { ...SNAPSHOT, dataStatus: 'partial', circuitBreakerArmed: null } }),
  );
  await page.reload();
  await expect(page.getByText('Halt status unknown')).toBeVisible();
  await expect(page.getByText('No halt recorded')).toHaveCount(0);
});

test('books that cannot be read are not shown as a program without a halt', async ({ page }) => {
  const unreadable = {
    ...SNAPSHOT,
    circuitBreakerArmed: null,
    marketSession: null,
    dataStatus: 'unavailable',
    source: 'unreadable',
  };
  await open(page, '/signals', { answers: { '/risk/snapshot': unreadable } });
  await expect(page.getByText('the program’s books cannot be read')).toBeVisible();
});

test('a failed refresh never clears a reported halt', async ({ page }) => {
  const { feeds } = await open(page, '/', {
    answers: {
      '/risk/snapshot': { ...SNAPSHOT, circuitBreakerArmed: true, haltReason: 'daily' },
    },
  });
  await expect(page.getByText('Trading halted · daily loss limit')).toBeVisible();
  await page.route('**/api/v1/risk/snapshot', (route) => route.fulfill({ status: 503 }));
  await feeds.at(-1)!.close();
  await expect(page.getByText('Risk snapshot refresh failed')).toBeVisible({ timeout: 10_000 });
  await expect(page.getByText('Halt recorded · daily loss limit')).toBeVisible();
});

test('a partly filled order shows how many shares were filled', async ({ page }) => {
  const order = {
    ...ORDERS[1],
    status: 'partially_filled',
    open: true,
    filledQuantity: 1e-9,
    filledAt: null,
  };
  await open(page, '/orders', { answers: { '/account': { ...ACCOUNT, orders: [order] } } });
  const row = page.getByRole('row', { name: /Partially filled/ });
  await expect(row.getByRole('cell', { name: '12', exact: true })).toBeVisible();
  await expect(row.getByRole('cell', { name: '0.000000001', exact: true })).toBeVisible();
});

test('loads the page again when its code is gone, but not forever', async ({ page }) => {
  let missing = 1;
  let loads = 0;
  await open(page);
  await page.route('**/assets/Orders-*.js', (route) =>
    missing-- > 0 ? route.fulfill({ status: 404 }) : route.fallback(),
  );
  page.on('load', () => loads++);
  // A click without a pointer, which would have fetched the code before.
  const link = page.getByRole('link', { name: 'Orders', exact: true });
  await link.evaluate((element: HTMLElement) => element.click());
  await expect(headline(page)).toHaveText('Orders');
  expect(loads).toBe(1);

  await page.goto('/');
  missing = Infinity;
  await link.evaluate((element: HTMLElement) => element.click());
  await expect(page.getByRole('alert')).toContainText('could not be loaded');
  expect(loads).toBe(2);
});

test('the menu fits on a phone', async ({ page }) => {
  await open(page);
  const menu = page.getByRole('navigation', { name: 'Pages' });
  for (const width of [320, 360, 800, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    const tooWide = await menu.evaluate((element) => element.scrollWidth - element.clientWidth);
    expect(tooWide, `too wide for ${width}`).toBeLessThanOrEqual(0);
  }
});

test('an unknown address says so', async ({ page }) => {
  await open(page, '/nowhere');
  await expect(headline(page)).toHaveText('There is no page at this address');
});

test('the chosen colors stay after loading the page again', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await open(page);
  const background = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  const light = await background();
  await page.getByRole('button', { name: 'Dark colors' }).click();
  const dark = await background();
  expect(dark).not.toBe(light);
  await page.reload();
  await expect(page.getByRole('button', { name: 'Light colors' })).toBeVisible();
  expect(await background()).toBe(dark);
});

for (const colorScheme of ['light', 'dark'] as const) {
  for (const [device, width] of [
    ['desktop', 1280],
    ['phone', 360],
  ] as const) {
    test(`every page is accessible and fits, ${colorScheme}, ${device}`, async ({ page }) => {
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
      await page.setViewportSize({ width, height: 800 });
      const news: Moment = { ...MOMENT, at: Date.now(), ends_at: Date.now() + HOUR };
      const strategies = [...COIN_STRATEGIES, ...hourly({ waiting: [news] })];
      const data: Crypto = { ...CRYPTO, strategies, trader: WALLET_TRADER };
      await open(page, '/', { answers: { '/crypto': data } });
      for (const path of [
        '/',
        '/markets',
        '/markets/NVDA',
        '/crypto',
        '/crypto/play/ETH',
        '/crypto/breakout',
        '/strategies',
        '/strategies/crypto',
        '/strategies/crypto/wave',
        '/strategies/crypto/moments',
        '/orders',
        '/signals',
      ]) {
        await page.goto(path);
        await expect(page.locator('.ticker').first()).toBeAttached();
        await expect(page.locator('.loading')).toHaveCount(0);
        const { violations } = await new AxeBuilder({ page }).analyze();
        expect(violations.map(({ id, nodes }) => `${path} ${id}: ${nodes[0]?.html}`)).toEqual([]);
        const overflow = await page.evaluate(
          () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
        );
        expect(overflow, `${path} scrolls sideways`).toBe(0);
      }
      for (const [path, name] of [
        ['/', /^Close/],
        ['/', 'Stop trading'],
        ['/strategies/crypto/moments', /^Buy with the wallet/],
        ['/crypto', /^Set a stop/],
        ['/crypto', 'Close half ETH long'],
      ] as const) {
        await page.goto(path);
        await page.getByRole('button', { name }).click();
        const { violations } = await new AxeBuilder({ page }).analyze();
        expect(violations.map(({ id, nodes }) => `${name} ${id}: ${nodes[0]?.html}`)).toEqual([]);
        await page.keyboard.press('Escape');
        await expect(page.getByRole('dialog')).toHaveCount(0);
      }
    });
  }
}
