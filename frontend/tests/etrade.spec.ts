import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page, type Route } from '@playwright/test';
import type { Etrade } from '../src/lib/etrade';
import {
  BALANCES,
  DAY_AFTER,
  EVENTS,
  INSIDE,
  LOGGED_OUT,
  LONG,
  NOW,
  PREVIEW,
} from './etradeData';

interface Asked {
  path: string;
  body: unknown;
}

/** Answers like the program with the accounts, and collects what it was sent. */
async function open(page: Page, view: Etrade, answers: Record<string, (route: Route) => unknown> = {}) {
  const sent: Asked[] = [];
  let now = view;
  await page.clock.setFixedTime(NOW);
  await page.routeWebSocket('**/ws', () => {});
  await page.route('**/api/v1/**', (route) => {
    const path = new URL(route.request().url()).pathname;
    const lists = ['/market/quotes', '/signals', '/strategies'];
    if (lists.some((list) => path.endsWith(list))) return route.fulfill({ json: [] });
    if (path.endsWith('/market/live')) return route.fulfill({ json: { prices: [] } });
    if (path.endsWith('/account')) {
      const json = { connected: false, updated_at: null, problem: null, market: null, summary: null };
      return route.fulfill({ json: { ...json, positions: [], orders: [] } });
    }
    return route.fulfill({ status: 404, json: { error: 'not here' } });
  });
  await page.route('**/etrade/**', (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname.replace('/etrade', '');
    if (request.method() === 'POST') sent.push({ path, body: request.postDataJSON() });
    const answer = answers[path];
    if (answer) return answer(route);
    if (path.startsWith('/balances/')) return route.fulfill({ json: BALANCES });
    if (path.startsWith('/events/')) return route.fulfill({ json: EVENTS });
    if (path === '/practice/accounts') return route.fulfill({ json: { ...LOGGED_OUT, sends_orders: true } });
    if (path === '/login/finish') now = INSIDE;
    if (path === '/logout') now = { ...INSIDE, logged_in: false };
    return route.fulfill({ json: now });
  });
  await page.goto('/');
  return sent;
}

const part = (page: Page) => page.locator('#etrade');
const ON: Etrade = { ...INSIDE, sends_orders: true };

test('logs in with a code, and out again', async ({ page, context }) => {
  await context.route('https://us.etrade.com/**', (route) => route.fulfill({ body: 'WXYZ89' }));
  const sent = await open(page, LOGGED_OUT, {
    '/login': (route) => route.fulfill({ json: { url: 'https://us.etrade.com/login?token=1' } }),
  });
  const tab = context.waitForEvent('page');
  await part(page).getByRole('button', { name: 'Log in at E*TRADE' }).click();
  await (await tab).waitForURL('https://us.etrade.com/login?token=1');
  await part(page).getByLabel('Code from E*TRADE').fill('WXYZ89');
  await part(page).getByRole('button', { name: 'Show my accounts' }).click();
  await expect(part(page).getByText('$17,400.00')).toBeVisible();
  expect(sent).toEqual([
    { path: '/login', body: {} },
    { path: '/login/finish', body: { code: 'WXYZ89' } },
  ]);
  await part(page).getByRole('button', { name: 'Log out of E*TRADE' }).click();
  await expect(part(page).getByRole('button', { name: 'Log in at E*TRADE' })).toBeVisible();
  // They stay, like those of every other account here.
  await expect(part(page).getByText('$17,400.00')).toBeVisible();
});

test('keeps the accounts, their graph and their risk without a login', async ({ page }) => {
  const sent = await open(page, DAY_AFTER, {
    '/balances/all': (route) => route.fulfill({ json: LONG }),
  });
  await expect(part(page).getByText('You are logged out. This is what you held on')).toBeVisible();
  await expect(part(page).getByText('at the prices of')).toBeVisible();
  await expect(part(page).getByText('$17,400.00')).toBeVisible();
  await expect(part(page).getByText('since the previous close')).toBeVisible();
  await expect(part(page).getByText('12.3%, since')).toBeVisible();
  await expect(part(page).getByText('28.4%')).toBeVisible();
  await expect(part(page).getByRole('img', { name: /^The value of all accounts/ })).toBeVisible();
  // Worked out, written down, and worked out again.
  await expect(part(page).locator('path.chosen')).toHaveCount(3);
  await expect(part(page).locator('path.chosen.worked')).toHaveCount(2);
  await expect(part(page).getByText('The dashed parts are worked out')).toBeVisible();
  const held = part(page).getByRole('region', { name: 'Positions at E*TRADE' });
  await expect(held.getByRole('row')).toHaveCount(5);
  await expect(part(page).getByRole('button', { name: 'Cancel sell 20 VTI' })).toBeHidden();
  await expect(part(page).getByRole('button', { name: 'Log out of E*TRADE' })).toBeHidden();

  // An order needs a login, and the button leads there.
  await part(page).getByRole('button', { name: 'Sell INTC', exact: true }).click();
  await expect(page.getByRole('dialog')).toBeHidden();
  await expect(part(page).getByRole('status')).toContainText('Log in at E*TRADE first');
  await expect(part(page).getByRole('button', { name: 'Log in at E*TRADE' })).toBeFocused();
  expect(sent).toEqual([]);
});

test('says why a login did not work', async ({ page }) => {
  const error = 'E*TRADE does not accept the key';
  await open(page, LOGGED_OUT, {
    '/login': (route) => route.fulfill({ status: 422, json: { error } }),
  });
  await part(page).getByRole('button', { name: 'Log in at E*TRADE' }).click();
  await expect(part(page).getByRole('alert')).toContainText(error);
  await expect(part(page).getByLabel('Code from E*TRADE')).toBeHidden();
});

test('shows all accounts together and each on its own', async ({ page }) => {
  await open(page, INSIDE);
  const held = part(page).getByRole('region', { name: 'Positions at E*TRADE' });
  await expect(held.getByRole('row')).toHaveCount(5);
  await expect(part(page).getByRole('img', { name: /^The value of all accounts/ })).toBeVisible();
  await expect(part(page).getByText('$500.00 in')).toBeVisible();
  await part(page).getByText('Rollover IRA 7777').click();
  await expect(part(page).getByText('$5,000.00')).toBeVisible();
  await expect(held.getByRole('row')).toHaveCount(2);
  await expect(part(page).getByText('Nothing now.')).toBeVisible();
  await part(page).getByText('What happened in the last two years').click();
  await expect(part(page).getByRole('row', { name: /Bought INTC 100/ })).toBeVisible();
});

test('sells what a piece of advice names, after a preview and a yes', async ({ page }) => {
  const sold: Etrade = { ...ON, advice: [] };
  const sent = await open(page, ON, {
    '/orders/preview': (route) => route.fulfill({ json: PREVIEW }),
    '/orders/send': (route) => route.fulfill({ json: { order: 485, warnings: [], view: sold } }),
  });
  await part(page).getByRole('button', { name: 'Sell 100… INTC' }).click();
  const dialog = page.getByRole('dialog', { name: 'Sell INTC' });
  await expect(dialog.getByLabel('Shares')).toHaveValue('100');
  await dialog.getByLabel('Price for each').fill('24');
  await dialog.getByRole('button', { name: 'Check with E*TRADE' }).click();
  await expect(dialog.getByText('You have an existing open order.')).toBeVisible();
  await expect(dialog.getByRole('button', { name: 'Back' })).toBeFocused();
  expect(sent).toEqual([
    {
      path: '/orders/preview',
      body: { account: 'aaaaaaaaaaaa', what: 'close', position: 1, quantity: 100, limit: 24 },
    },
  ]);
  await dialog.getByRole('button', { name: 'Sell 100 INTC' }).click();
  await expect(dialog).toBeHidden();
  await expect(part(page).getByText('E*TRADE has the order: sell 100 INTC. Its number is 485.')).toBeVisible();
  await expect(part(page).getByText('Nothing now.')).toBeVisible();
  expect(sent[1]).toEqual({ path: '/orders/send', body: { id: 'preview-1' } });
});

test('only previews while real orders are switched off', async ({ page }) => {
  await open(page, INSIDE, {
    '/orders/preview': (route) => route.fulfill({ json: { ...PREVIEW, can_be_sent: false } }),
  });
  await part(page).getByRole('button', { name: 'Sell INTC', exact: true }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByText('Whatever the market pays').click();
  await expect(dialog.getByLabel('Price for each')).toBeHidden();
  await dialog.getByRole('button', { name: 'Check with E*TRADE' }).click();
  await expect(dialog.getByText('Sending real orders is switched off.')).toBeVisible();
  await expect(dialog.getByRole('button')).toHaveText(['Back']);
  await dialog.getByRole('button', { name: 'Back' }).click();
  // Everything is as it was.
  await expect(dialog.getByLabel('Whatever the market pays')).toBeChecked();
});

test('an unclear answer cannot be answered with a second press', async ({ page }) => {
  const error = 'E*TRADE did not say whether it took the order.';
  const sent = await open(page, ON, {
    '/orders/preview': (route) => route.fulfill({ json: PREVIEW }),
    '/orders/send': (route) => route.fulfill({ status: 422, json: { error } }),
  });
  await part(page).getByRole('button', { name: 'Sell INTC', exact: true }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('button', { name: 'Check with E*TRADE' }).click();
  await dialog.getByRole('button', { name: 'Sell 100 INTC' }).click();
  await expect(dialog.getByRole('alert')).toContainText(error);
  await expect(dialog.getByRole('button')).toHaveText(['Back']);
  expect(sent.filter(({ path }) => path === '/orders/send')).toHaveLength(1);
});

/** The accounts with the order for VTI in another state, or without it. */
const withOrder = (status?: string): Etrade => ({
  ...ON,
  accounts: ON.accounts.map((account) => ({
    ...account,
    orders: (account.orders ?? []).flatMap((order) => (status ? [{ ...order, status }] : [])),
  })),
});

test('sets a stop, buys, and cancels an order', async ({ page }) => {
  const sent = await open(page, ON, {
    '/orders/preview': (route) => route.fulfill({ json: PREVIEW }),
    '/orders/cancel': (route) => route.fulfill({ json: withOrder() }),
  });
  const dialog = page.getByRole('dialog');
  await part(page).getByRole('button', { name: 'Stop for INTC' }).click();
  await expect(dialog.getByLabel('Sell when the price falls to')).toHaveValue('21.60');
  await dialog.getByRole('button', { name: 'Check with E*TRADE' }).click();
  await expect(dialog.getByText('E*TRADE says')).toBeVisible();
  await page.keyboard.press('Escape');

  await part(page).getByText('Individual Brokerage 4290').click();
  await part(page).getByRole('button', { name: 'Buy…' }).click();
  await dialog.getByLabel('Symbol').fill('VTI');
  await dialog.getByLabel('Shares').fill('2');
  await dialog.getByLabel('Pay at most, for each').fill('330.5');
  await expect(dialog.getByText('About $661.00 of $2,000.00 in cash.')).toBeVisible();
  await dialog.getByRole('button', { name: 'Check with E*TRADE' }).click();
  await expect(dialog.getByText('E*TRADE says')).toBeVisible();
  await page.keyboard.press('Escape');

  // All of it waits for this order, so there is nothing more to sell.
  await expect(part(page).getByRole('row', { name: /^VTI/ })).toContainText('An order waits');
  await part(page).getByRole('button', { name: 'Cancel sell 20 VTI' }).click();
  await dialog.getByRole('button', { name: 'Cancel the order' }).click();
  await expect(dialog).toBeHidden();
  await expect(part(page).getByRole('status')).toHaveText('The order to sell 20 VTI is cancelled.');
  const account = 'aaaaaaaaaaaa';
  expect(sent).toEqual([
    {
      path: '/orders/preview',
      body: { account, what: 'stop', position: 1, quantity: 100, stop: 21.6, keep: true },
    },
    {
      path: '/orders/preview',
      body: { account, what: 'buy', symbol: 'VTI', quantity: 2, limit: 330.5 },
    },
    { path: '/orders/cancel', body: { account, order: 96 } },
  ]);
});

test('a stop for a part of a holding leaves the rest without one', async ({ page }) => {
  const [first, ...others] = ON.accounts;
  const part12 = {
    ...first,
    positions: first.positions.map((p) =>
      p.symbol === 'VTI' ? { ...p, stops: [{ price: 290, quantity: 12 }] } : p,
    ),
    orders: (first.orders ?? []).map((order) => ({ ...order, quantity: 12 })),
  };
  // Newer than the last point of the graph, so that the page counts for itself.
  const view = { ...ON, updated_at: NOW + 60_000, accounts: [part12, ...others] };
  const sent = await open(page, view, {
    '/orders/preview': (route) => route.fulfill({ json: PREVIEW }),
  });
  await expect(part(page).getByRole('row', { name: /^VTI/ })).toContainText('8 of 20 without');
  // All of INTC, AMD and KO, and 8 of the 20 shares of VTI.
  await expect(part(page).getByText('$7,440.00')).toBeVisible();
  await part(page).getByRole('button', { name: 'Stop for VTI' }).click();
  const dialog = page.getByRole('dialog');
  await expect(dialog.getByLabel('Shares')).toHaveValue('8');
  await dialog.getByRole('button', { name: 'Check with E*TRADE' }).click();
  await expect(dialog.getByText('E*TRADE says')).toBeVisible();
  expect(sent[0].body).toMatchObject({ what: 'stop', position: 2, quantity: 8 });
});

test('says that an order can still be done while E*TRADE cancels it', async ({ page }) => {
  await open(page, ON, {
    '/orders/cancel': (route) => route.fulfill({ json: withOrder('CANCEL_REQUESTED') }),
  });
  await part(page).getByRole('button', { name: 'Cancel sell 20 VTI' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Cancel the order' }).click();
  await expect(part(page).getByRole('status')).toContainText('It can still be done until it is gone');
  await expect(part(page).getByText('Being cancelled')).toBeVisible();
});

test('practice has a login of its own', async ({ page }) => {
  const sent = await open(page, INSIDE, {
    '/practice/login': (route) => route.fulfill({ status: 422, json: { error: 'Not today' } }),
  });
  await part(page).getByText('Practice', { exact: true }).click();
  await expect(part(page).getByText('Orders here go nowhere')).toBeVisible();
  await expect(part(page).getByText('$17,400.00')).toBeHidden();
  await part(page).getByRole('button', { name: 'Log in at E*TRADE' }).click();
  await expect(part(page).getByRole('alert')).toContainText('Not today');
  expect(sent.map(({ path }) => path)).toEqual(['/practice/login']);
});

for (const width of [1280, 360]) {
  test(`is accessible and fits without a login, ${width}`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 900 });
    await open(page, DAY_AFTER, { '/balances/all': (route) => route.fulfill({ json: LONG }) });
    await expect(part(page).getByRole('img', { name: /^The value of/ })).toBeVisible();
    const { violations } = await new AxeBuilder({ page }).analyze();
    expect(violations.map(({ id, nodes }) => [id, nodes.map((n) => n.html)])).toEqual([]);
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(wide).toBeLessThanOrEqual(0);
    await page.screenshot({ path: info.outputPath('logged-out.png'), fullPage: true });
  });
}

for (const colorScheme of ['light', 'dark'] as const) {
  for (const width of [1280, 360]) {
    test(`is accessible and fits, ${colorScheme}, ${width}`, async ({ page }, info) => {
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
      await page.setViewportSize({ width, height: 900 });
      await open(page, ON, { '/orders/preview': (route) => route.fulfill({ json: PREVIEW }) });
      await expect(part(page).getByRole('img', { name: /^The value of/ })).toBeVisible();
      const check = async (name: string) => {
        const { violations } = await new AxeBuilder({ page }).analyze();
        expect(violations.map(({ id, nodes }) => [id, nodes.map((n) => n.html)])).toEqual([]);
        const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
        expect(wide).toBeLessThanOrEqual(0);
        await page.screenshot({ path: info.outputPath(`${name}.png`), fullPage: true });
      };
      await check('accounts');
      await part(page).getByRole('button', { name: 'Sell INTC', exact: true }).click();
      await check('order');
      await page.getByRole('button', { name: 'Check with E*TRADE' }).click();
      await expect(page.getByText('E*TRADE says')).toBeVisible();
      await check('preview');
    });
  }
}
