import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page, type WebSocketRoute } from '@playwright/test';
import type { Bar, Order, Position, Quote, Risk, Signal } from '../src/lib/queries';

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
    limitPrice: 1,
    fillPrice: null,
    status: 'cancelled',
    createdAt: LAST_DAY + 5 * DAY,
    filledAt: null,
  },
  {
    id: 'ord-2',
    symbol: 'NVDA',
    side: 'sell',
    type: 'market',
    quantity: 12,
    limitPrice: null,
    fillPrice: 170.25,
    status: 'filled',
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
    weight: 1,
  },
];

const RISK: Risk = {
  gross_exposure: 1675.2,
  net_exposure: 1675.2,
  unrealized_pnl: 175.2,
  n_long: 1,
  n_short: 0,
  rolling_vol_30d: null,
  max_drawdown: -0.042,
};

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

const ANSWERS: Record<string, unknown> = {
  '/strategies': [],
  '/market/quotes': QUOTES,
  '/signals': SIGNALS,
  '/orders': ORDERS,
  '/portfolio': { positions: POSITIONS },
  '/risk': RISK,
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
    if (path.startsWith('/history/')) return route.fulfill({ json: HISTORY });
    return route.fulfill({ status: 404, json: { error: `no answer for ${path}` } });
  });
  return { requests, feeds };
}

async function open(page: Page, path = '/', setup?: Setup) {
  await page.addInitScript((key) => localStorage.setItem('quant-api-key', key), API_KEY);
  const mock = await mockApi(page, setup);
  await page.goto(path);
  return mock;
}

const headline = (page: Page) => page.getByRole('heading', { level: 1 });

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
      route.fulfill({ json: route.request().url().includes('portfolio') ? { positions: [] } : [] }),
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
    await expect(page.getByRole('status')).toHaveText('Prices to 27 Mar 2026');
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

    const before = requests.filter((path) => path === '/orders').length;
    await feeds.at(-1)!.close();
    await expect(page.getByRole('status')).toContainText('Live updates lost');
    await expect(page.getByRole('status')).not.toContainText('Live updates lost');
    // Something may have changed meanwhile, so everything on the page is asked for again.
    await expect
      .poll(() => requests.filter((path) => path === '/orders').length)
      .toBeGreaterThan(before);
  });

  test('says so when there are no prices, positions or orders', async ({ page }) => {
    await open(page, '/', {
      answers: {
        '/market/quotes': [],
        '/signals': [],
        '/orders': [],
        '/portfolio': { positions: [] },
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
  await expect(figure('Max drawdown')).toHaveText('−4.2%');
  await expect(figure('30-day volatility')).toHaveText('Not measured yet');
  await expect(page.getByText('Calculated from the prices to 27 Mar 2026')).toBeVisible();
  await expect(page.getByRole('region', { name: 'Signals' }).locator('tbody tr')).toHaveCount(6);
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
      await open(page);
      for (const path of ['/', '/markets', '/markets/NVDA', '/orders', '/signals']) {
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
    });
  }
}
