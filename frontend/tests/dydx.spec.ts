import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page, type WebSocketRoute } from '@playwright/test';
import type { Crypto } from '../src/lib/crypto';
import type { Dydx, DydxMarket, DydxPosition, DydxPreview, DydxTrade } from '../src/lib/dydx';
import type { Bar } from '../src/lib/queries';

const HOUR = 3_600_000;
const NOW = Date.UTC(2026, 11, 28, 7, 20);
const THIS_HOUR = Date.UTC(2026, 11, 28, 7);

const market = (symbol: string, price: number, more: Partial<DydxMarket> = {}): DydxMarket => ({
  symbol,
  open: true,
  price,
  day_change: -0.0241,
  bid: price * 1.001,
  ask: price * 1.002,
  funding: 0.0001,
  fee: 0.0005,
  max_leverage: 10,
  normal_day: 0.03,
  volume: 2_700_000,
  open_interest: 12_300_000,
  hour: { began: THIS_HOUR, so_far: 90_000, last: 15_000, usual: 30_000 },
  depth: [
    { within: 0.001, bids: 0, asks: 0 },
    { within: 0.01, bids: 3_000_000, asks: 1_000_000 },
    { within: 0.02, bids: 4_000_000, asks: null },
  ],
  large_bids: [{ price: price * 0.98, value: 28_200_000 }],
  large_asks: [{ price: price * 1.03, value: 29_500_000 }],
  prints: [
    { id: 'b', bought: false, price, size: 2, forced: true, at: NOW - 5_000 },
    { id: 'a', bought: true, price, size: 1, forced: false, at: NOW - 60_000 },
  ],
  ...more,
});

const ACCOUNT = {
  start: 5_000,
  value: 5_000,
  cash: 5_000,
  highest: 5_000,
  drawdown: 0,
  exposure: { long: 0, short: 0, at_stops: 0, without_stop: 0 },
};

const VIEW: Dydx = {
  active: true,
  updated_at: NOW,
  problem: null,
  blocked: false,
  most_risk: 0.05,
  fees_known: true,
  markets: [market('BTC', 48_000), market('ETH', 1_500), market('SOL', 60, { max_leverage: 5 })],
  account: ACCOUNT,
  positions: [],
  trades: [],
};

const POSITION: DydxPosition = {
  id: 'eth-long-1',
  symbol: 'ETH',
  side: 'long',
  coins: 1,
  size: 1_500,
  payment: 500,
  leverage: 3,
  entry_price: 1_503,
  price: 1_500,
  stop: 1_455,
  trailing: true,
  stuck: false,
  liquidation_price: 1_014.5,
  value: 495.5,
  gain: -4.5,
  funding: 0.36,
  risk: 49.95,
  target: null,
  opened_at: NOW - HOUR,
};

const trade = (id: string, gain: number, closed_by: DydxTrade['closed_by']): DydxTrade => ({
  id,
  symbol: 'ETH',
  side: 'long',
  size: 1_500,
  payment: 500,
  entry_price: 1_503,
  exit_price: 1_503 + gain,
  gain,
  fees: 1.5,
  funding: 0,
  risk: 50,
  closed_by,
  opened_at: NOW - 5 * HOUR,
  closed_at: NOW - HOUR,
});

const HELD: Dydx = {
  ...VIEW,
  account: { ...ACCOUNT, value: 4_995.5, cash: 4_500, drawdown: 0.0009 },
  positions: [POSITION],
  trades: [trade('t1', 150, 'person'), trade('t2', -50, 'stop'), trade('t3', -250, 'dydx')],
};

const PREVIEW: DydxPreview = {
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

const HOURS: Bar[] = Array.from({ length: 300 }, (_, i) => {
  const close = 1_500 + 20 * Math.sin(i / 9);
  return {
    time: (THIS_HOUR - (299 - i) * HOUR) / 1000,
    open: close - 3,
    high: close + 6,
    low: close - 6,
    close,
    volume: 30_000,
  };
});

/** A server that has nothing but this account. */
const NO_CRYPTO: Crypto = {
  active: false,
  updated_at: null,
  problem: null,
  max_leverage: 3,
  coins: [],
  account: null,
  positions: [],
  trades: [],
  wallet: null,
  wallets: [],
  trader: null,
  strategies: [],
  loss_limit: null,
};
const NO_BALANCES = {
  since: null,
  step: 300_000,
  points: [],
  highest: null,
  lowest: null,
  moves: [],
};

type Answer = object | ((body: Record<string, unknown>) => { status?: number; json: object });

/** Answers like the API, and keeps what the page sends. */
async function open(page: Page, path: string, answers: Record<string, Answer> = {}) {
  const sent: { path: string; body: Record<string, unknown> }[] = [];
  const feeds: WebSocketRoute[] = [];
  await page.clock.install({ time: NOW });
  await page.addInitScript(() => localStorage.setItem('quant-api-key', 'test-key'));
  await page.routeWebSocket('**/ws', (feed) => void feeds.push(feed));
  await page.route('**/api/v1/**', (route) => {
    const request = route.request();
    const asked = new URL(request.url()).pathname.replace('/api/v1', '');
    const body = (request.postDataJSON() ?? {}) as Record<string, unknown>;
    if (request.method() === 'POST') sent.push({ path: asked, body });
    const bars = asked.startsWith('/dydx/hours/') || asked.startsWith('/dydx/days/');
    const usual: Record<string, Answer> = {
      '/dydx': VIEW,
      '/dydx/preview': PREVIEW,
      '/crypto': NO_CRYPTO,
      '/crypto/stops': {},
      '/crypto/odds': [],
      '/crypto/strategies/trades': {},
      '/crypto/balances/dydx': NO_BALANCES,
    };
    const answer = { ...usual, ...answers }[asked] ?? (bars ? HOURS : undefined);
    if (!answer) return route.fulfill({ status: 404, json: { error: `no answer for ${asked}` } });
    return route.fulfill(typeof answer === 'function' ? answer(body) : { json: answer });
  });
  await page.goto(path);
  return { sent, feeds };
}

const form = (page: Page) => page.getByRole('form', { name: /^New/ });
const line = (page: Page, name: string) =>
  page.locator('.lines > div', { has: page.getByText(name, { exact: true }) }).locator('dd');

test('says that it is play money, and that people in the U.S. cannot trade there', async ({
  page,
}) => {
  await open(page, '/crypto/dydx');
  await expect(page.getByText('This is play money.')).toContainText(
    'not open to people in the United States',
  );
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('By hand, dYdX’s prices');
  await expect(page.getByRole('heading', { name: 'BTC', exact: true })).toBeVisible();
  await expect(page).toHaveTitle('By hand, dYdX’s prices – Quant');
  const accounts = page.getByRole('navigation', { name: 'Accounts' });
  await expect(accounts.getByRole('link', { name: 'dYdX' })).toHaveAttribute(
    'aria-current',
    'page',
  );
  await page.getByRole('navigation', { name: 'Coins' }).getByRole('link', { name: 'ETH' }).click();
  await expect(page).toHaveURL('/crypto/dydx/ETH#chart');
  await expect(page.getByRole('heading', { name: 'ETH', exact: true })).toBeVisible();
  await expect(page.getByRole('img', { name: /^Hourly prices and volume of ETH/ })).toBeVisible();
  await page.getByText('1 year', { exact: true }).click();
  await expect(page.getByRole('img', { name: /^Daily prices and volume of ETH/ })).toBeVisible();
});

test('suggests a stop, and opens exactly what it has shown', async ({ page }) => {
  const { sent } = await open(page, '/crypto/dydx/ETH', { '/dydx/positions': HELD });
  const stop = form(page).getByLabel(/^Stop/);
  // 3% below $1,500, and above it for a short.
  await expect(stop).toHaveValue('1455');
  await form(page).getByText('Short', { exact: true }).click();
  await expect(stop).toHaveValue('1545');
  await form(page).getByText('Long', { exact: true }).click();
  await stop.fill('1470');
  await form(page)
    .getByRole('button', { name: /^Use 1,455.00/ })
    .click();
  await expect(stop).toHaveValue('1455');
  await form(page).getByText('Let the stop follow the price').click();
  await form(page).getByText('10×').click();
  await expect(line(page, 'Lost at the stop')).toHaveText('$49.95');
  await expect(line(page, 'Closed by dYdX at')).toHaveText('1,014.50');
  await expect(line(page, 'Costs per day')).toHaveText('$3.60');

  await form(page).getByRole('button', { name: 'Open ETH long' }).click();
  await expect(page.getByRole('region', { name: 'Open positions' })).toContainText('Long, 3×');
  await expect(form(page)).toContainText('You are already long ETH');
  const orders = sent.filter(({ path }) => path === '/dydx/positions');
  expect(orders).toHaveLength(1);
  const { id, ...wish } = orders[0]!.body;
  expect(id).toMatch(/^[0-9a-f-]{36}$/);
  const shown = { symbol: 'ETH', side: 'long', stop: 1_455, trailing: true, risk: 0.01 };
  expect(wish).toEqual({ ...shown, leverage: 10 });
  expect(sent.filter(({ path }) => path === '/dydx/preview').at(-1)!.body).toEqual(wish);
});

test('opens nothing without a stop, without the cash, or against a refusal', async ({ page }) => {
  let refusal = '';
  await open(page, '/crypto/dydx/ETH', {
    '/dydx/preview': ({ risk }) =>
      refusal
        ? { status: 422, json: { error: refusal } }
        : { json: { ...PREVIEW, payment: risk === 0.05 ? 7_500 : 501 } },
  });
  const button = form(page).getByRole('button', { name: 'Open ETH long' });
  await expect(button).toBeEnabled();
  const stop = form(page).getByLabel(/^Stop/);
  await stop.fill('');
  await expect(form(page)).toContainText('A position needs a stop.');
  await expect(button).toBeDisabled();
  await stop.fill('1455');
  await expect(button).toBeEnabled();
  await form(page).getByText('5%', { exact: true }).click();
  await expect(form(page)).toContainText('This needs $7,500.00, and you have $5,000.00 in cash.');
  await expect(button).toBeDisabled();
  refusal = 'dYdX would close this position at 1409.00, before your stop.';
  await form(page).getByText('10×').click();
  await expect(form(page)).toContainText(refusal);
  await expect(button).toBeDisabled();
});

test('a coin offers no more leverage than its market allows', async ({ page }) => {
  await open(page, '/crypto/dydx/SOL');
  await expect(form(page).getByText('5×')).toBeVisible();
  await expect(form(page).getByText('10×')).toHaveCount(0);
});

test('tries again after a failure without opening a second position', async ({ page }) => {
  let fails = true;
  const { sent } = await open(page, '/crypto/dydx/ETH', {
    '/dydx/positions': () =>
      fails ? { status: 503, json: { error: 'dYdX does not answer.' } } : { json: HELD },
  });
  const button = form(page).getByRole('button', { name: 'Open ETH long' });
  await button.click();
  await expect(page.getByRole('status').filter({ hasText: 'does not answer' })).toBeVisible();
  fails = false;
  await button.click();
  await expect(page.getByRole('region', { name: 'Open positions' })).toContainText('Long, 3×');
  const ids = sent.filter(({ path }) => path === '/dydx/positions').map(({ body }) => body.id);
  expect(ids).toHaveLength(2);
  expect(ids[0]).toBe(ids[1]);
});

test('shows an open position, and closes it', async ({ page }) => {
  const { sent } = await open(page, '/crypto/dydx/ETH', {
    '/dydx': HELD,
    '/dydx/positions/eth-long-1/close': VIEW,
  });
  const held = page.getByRole('region', { name: 'By hand, dYdX long ETH' });
  await expect(held).toContainText('Stop, follows the price1,455.00 (−3.00%)');
  await expect(held).toContainText('The exchange closes it at1,014.50 (−32.37%)');
  await expect(held).toContainText('Gain so far−$4.50');
  await expect(form(page).getByRole('button', { name: 'Open ETH long' })).toBeDisabled();
  await page.getByRole('button', { name: 'Close ETH long' }).click();
  await expect(form(page).getByRole('button', { name: 'Open ETH long' })).toBeEnabled();
  expect(sent.map(({ path }) => path)).toContain('/dydx/positions/eth-long-1/close');
});

test('compares each closed position with what was at risk', async ({ page }) => {
  await open(page, '/crypto/dydx', { '/dydx': HELD });
  await page.getByRole('tab', { name: 'History' }).click();
  // +3, −1 and −5.
  await expect(page.getByText('On average these brought −1.00')).toBeVisible();
  const rows = page.getByRole('region', { name: 'Closed positions' }).getByRole('row');
  await expect(rows.filter({ hasText: '+3.00' })).toContainText('You');
  await expect(rows.filter({ hasText: '−1.00' })).toContainText('The stop');
  await expect(rows.filter({ hasText: '−5.00' })).toContainText('dYdX, too little left');
});

test('brings everything to cash only after a yes', async ({ page }) => {
  const { sent } = await open(page, '/crypto/dydx', { '/dydx': HELD, '/dydx/cash': VIEW });
  await page.getByRole('button', { name: 'Everything to cash' }).click();
  const dialog = page.getByRole('dialog');
  await expect(dialog).toContainText('ETH long');
  await expect(dialog).toContainText('The accounts at GMX’s prices stay as they are.');
  await dialog.getByRole('button', { name: 'Keep them' }).click();
  expect(sent.filter(({ path }) => path === '/dydx/cash')).toHaveLength(0);
  await page.getByRole('button', { name: 'Everything to cash' }).click();
  await dialog.getByRole('button', { name: 'Close them all' }).click();
  await expect(page.getByText('No open positions.')).toBeVisible();
  expect(sent.filter(({ path }) => path === '/dydx/cash')).toHaveLength(1);
});

test('shows the order book as information and not as a signal', async ({ page }) => {
  await open(page, '/crypto/dydx/ETH');
  await expect(page.getByText('Information, not a signal')).toBeVisible();
  await expect(page.getByText('gone within seconds')).toBeVisible();
  const depth = page.getByRole('region', { name: 'Orders for ETH' }).getByRole('row');
  await expect(depth.nth(2)).toContainText('1%$3M$1M75% to buy');
  await expect(depth.nth(3)).toContainText('2%$4M–');
  await expect(page.getByText('they end before that')).toBeVisible();
  await expect(line(page, 'This hour, after 20 min')).toHaveText('$90K (3× the usual)');
  await expect(line(page, 'The hour before')).toHaveText('$15K (0.5× the usual)');
  const large = page.getByRole('region', { name: 'Large orders' }).getByRole('row');
  await expect(large.nth(1)).toContainText('To sell1,545.00+2.85%$29.5M');
  await expect(large.nth(2)).toContainText('To buy1,470.00');
  const prints = page.getByRole('region', { name: 'Latest trades' }).getByRole('row');
  await expect(prints.nth(1)).toContainText('Seller, forced');
});

test('follows the live feed', async ({ page }) => {
  const { feeds } = await open(page, '/crypto/dydx/ETH');
  await expect(page.locator('.last')).toContainText('$1,500.00');
  const markets = VIEW.markets.map((m) => (m.symbol === 'ETH' ? market('ETH', 1_650) : m));
  feeds.at(-1)!.send(JSON.stringify({ type: 'dydx', data: { ...VIEW, markets } }));
  await expect(page.locator('.last')).toContainText('$1,650.00');
  // Nobody has typed a stop, so the suggestion moves along.
  await expect(form(page).getByLabel(/^Stop/)).toHaveValue('1600');
  await form(page).getByLabel(/^Stop/).fill('1580');
  feeds.at(-1)!.send(JSON.stringify({ type: 'dydx', data: VIEW }));
  await expect(page.locator('.last')).toContainText('$1,500.00');
  await expect(form(page).getByLabel(/^Stop/)).toHaveValue('1580');
});

test('says when dYdX does not answer from here', async ({ page }) => {
  const problem = 'dYdX does not answer from here';
  await open(page, '/crypto/dydx/ETH', { '/dydx': { ...VIEW, problem, blocked: true } });
  await expect(page.getByRole('alert')).toContainText(`${problem}. These values are from`);
  await expect(page.getByRole('alert')).toContainText('stops do not work');
  await expect(form(page).getByRole('button', { name: 'Open ETH long' })).toBeDisabled();
});

test('says when a stop is reached and cannot close', async ({ page }) => {
  await open(page, '/crypto/dydx/ETH', {
    '/dydx': { ...HELD, positions: [{ ...POSITION, stuck: true }] },
  });
  await expect(page.getByRole('alert')).toContainText('too few orders to close it');
});

test('says that it is switched off, and that a coin is unknown', async ({ page }) => {
  const off = { ...VIEW, active: false, account: null, markets: [], updated_at: null };
  await open(page, '/crypto/dydx', { '/dydx': off, '/crypto': { ...NO_CRYPTO, active: true } });
  await expect(page.getByText('is switched off')).toContainText('DYDX_MARKET_DATA=direct');
  await expect(page.getByText('This is play money.')).toBeVisible();
  await expect(form(page)).toHaveCount(0);
  await page.unrouteAll();
  await open(page, '/crypto/dydx/DOGE');
  await expect(page.getByRole('heading', { name: 'DOGE cannot be traded here' })).toBeVisible();
});

for (const colorScheme of ['light', 'dark'] as const) {
  for (const width of [1280, 360]) {
    test(`is accessible and fits, ${colorScheme}, ${width} wide`, async ({ page }) => {
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
      await page.setViewportSize({ width, height: 800 });
      await open(page, '/crypto/dydx', { '/dydx': HELD });
      for (const path of ['/crypto/dydx/BTC', '/crypto/dydx/ETH']) {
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
