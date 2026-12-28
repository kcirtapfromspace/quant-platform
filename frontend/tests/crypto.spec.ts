import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import type { Crypto } from '../src/lib/crypto';
import {
  AT_DYDX,
  balances,
  CRYPTO,
  DAY,
  DYDX,
  HAND,

  NOTHING,
  NOW,
  openCrypto as open,
  SAVINGS,
  STRATEGIES,
  TRADING_WALLET,
  type Answer,
} from './cryptoData';

const accounts = (page: Page) => page.getByRole('navigation', { name: 'Accounts' });
const heading = (page: Page) => page.getByRole('heading', { level: 1 });
const kind = (page: Page) => page.locator('.kind');
const value = (page: Page) => page.locator('.head > .value');
const rows = (page: Page, name = 'Open positions') =>
  page.getByRole('region', { name }).locator('tbody tr');
const dialog = (page: Page) => page.getByRole('dialog');
const form = (page: Page) => page.getByRole('form', { name: /^New/ });
const graph = (page: Page) => page.getByRole('img', { name: /^The value of/ });
const chart = (page: Page) => page.getByRole('img', { name: /^(Hourly|Daily) prices/ });
const refuse =
  (error: string, status = 422): Answer =>
  () => ({ status, json: { error } });

test.describe('the accounts', () => {
  test('are on one page, with real money and play money apart', async ({ page }) => {
    await open(page, '/crypto');
    await expect(heading(page)).toHaveText('Trading wallet');
    await expect(kind(page)).toHaveText('Real money');
    await expect(value(page)).toHaveText('$834.50');
    await expect(accounts(page).getByRole('link')).toHaveText([
      'All wallets$6,144.502 accounts',
      'Trading wallet$834.500x1111…2222, used by the program',
      'Savings$5,310.000x3333…4444',
      'All play money$50,172.306 accounts',
      'By hand, GMX’s prices$25,078.40',
      'By hand, dYdX’s prices$4,990.90',
      'Breakout$5,061.00',
      'Wave$4,978.00',
      'Slow trend$5,032.00Stopped',
      'Your moments$5,032.00',
    ]);
    // The sums have nothing of the other kind.
    await accounts(page).getByRole('link', { name: 'All wallets' }).click();
    await expect(page).toHaveURL('/crypto/real');
    await expect(kind(page)).toHaveText('Real money');
    await expect(value(page)).toHaveText('$6,144.50');
    await expect(rows(page)).toHaveCount(1);
    await accounts(page).getByRole('link', { name: 'All play money' }).click();
    await expect(kind(page)).toHaveText('Play money');
    await expect(value(page)).toHaveText('$50,172.30');
    await expect(rows(page)).toHaveCount(4);
    await expect(rows(page).filter({ hasText: 'Trading wallet' })).toHaveCount(0);
  });

  test('old addresses lead to the right place', async ({ page }) => {
    for (const [path, account, coin] of [
      ['/crypto', 'Trading wallet', 'ETH'],
      ['/crypto/BTC', 'All play money', 'BTC'],
      ['/crypto/dydx', 'By hand, dYdX’s prices', 'ETH'],
      ['/crypto/dydx/SOL', 'By hand, dYdX’s prices', 'SOL'],
    ] as const) {
      await open(page, path);
      await expect(heading(page)).toHaveText(account);
      await expect(page.locator('#chart').getByRole('heading', { level: 2 }).first()).toHaveText(
        coin,
      );
      await expect(chart(page)).toBeVisible();
      await page.unrouteAll();
    }
  });

  test('a link to a coin opens at its chart', async ({ page }) => {
    await open(page, '/crypto/ETH');
    await expect(chart(page)).toBeInViewport();
    await open(page, '/crypto');
    await expect(chart(page)).not.toBeInViewport();
  });

  test('keep the coin, the tab and the period when another one is chosen', async ({ page }) => {
    const { asked } = await open(page, '/crypto/play/SOL');
    await page.getByRole('tab', { name: 'History' }).click();
    await page.getByText('30 days', { exact: true }).first().click();
    await accounts(page).getByRole('link', { name: 'Wave' }).click();
    await expect(page).toHaveURL('/crypto/wave/SOL');
    await expect(page.getByRole('tab', { name: 'History' })).toHaveAttribute(
      'aria-selected',
      'true',
    );
    await expect(page.getByRole('radio', { name: '30 days' }).first()).toBeChecked();
    await expect(page.getByRole('heading', { level: 2, name: 'SOL' })).toBeVisible();
    expect(asked).toContain('/crypto/balances/wave');
  });

  test('follow the live feed', async ({ page }) => {
    const { feeds } = await open(page, '/crypto/gmx');
    await expect(value(page)).toHaveText('$25,078.40');
    const account = { ...CRYPTO.account!, value: 25_100.5 };
    feeds.at(-1)!.send(JSON.stringify({ type: 'crypto', data: { ...CRYPTO, account } }));
    await expect(value(page)).toHaveText('$25,100.50');
    await expect(accounts(page).getByRole('link', { name: 'All play money' })).toContainText(
      '$50,194.40',
    );
  });

  test('a strategy links to its rule, and is stopped here too', async ({ page }) => {
    const { sent } = await open(page, '/crypto/breakout', {
      '/crypto/strategies/breakout/stop': {
        ...CRYPTO,
        strategies: STRATEGIES.map((s) =>
          s.key === 'breakout' ? { ...s, stopped: { at: NOW, by: 'person' } } : s,
        ),
      },
    });
    await expect(page.getByRole('link', { name: 'Its rule and its results' })).toHaveAttribute(
      'href',
      '/strategies/crypto/breakout',
    );
    await page.getByRole('button', { name: 'Stop Breakout' }).click();
    await dialog(page).getByRole('button', { name: 'Stop and sell' }).click();
    await expect(page.getByText('Stopped by you')).toBeVisible();
    expect(sent.map(({ path }) => path)).toContain('/crypto/strategies/breakout/stop');
  });

  test('everything that is play money goes to cash after a yes', async ({ page }) => {
    const strategies = STRATEGIES.map((s) => ({ ...s, positions: [] }));
    const { sent } = await open(page, '/crypto/play', {
      '/crypto/cash': { ...CRYPTO, positions: [], strategies },
      '/dydx/cash': { ...DYDX, positions: [] },
    });
    await page.getByRole('button', { name: 'Everything to cash' }).click();
    await expect(dialog(page)).toContainText('2 positions of the strategies and 1 of your own');
    await dialog(page).getByRole('button', { name: 'Everything to cash' }).click();
    await expect(rows(page)).toHaveCount(1);
    await page.getByRole('button', { name: 'Close all at dYdX’s prices' }).click();
    await dialog(page).getByRole('button', { name: 'Close them all' }).click();
    await expect(page.getByText('No open positions.')).toBeVisible();
    expect(sent.map(({ path }) => path).filter((path) => path.endsWith('cash'))).toEqual([
      '/crypto/cash',
      '/dydx/cash',
    ]);
  });
});

test.describe('the graph of the value and the risk', () => {
  test('shows both at the time under the pointer', async ({ page }) => {
    await open(page, '/crypto/play');
    await expect(graph(page)).toBeVisible();
    for (const text of [
      /^Highest \$50,\d{3}\.\d\d$/,
      /^Lowest \$49,\d{3}\.\d\d$/,
      'Lost if the price hits every stop',
      'In positions without a stop: nothing limits this loss',
    ]) {
      await expect(graph(page).getByText(text)).toBeVisible();
    }
    const reading = page.locator('.head .reading');
    await expect(reading).toContainText('Value $50,172.30');
    await expect(reading).toContainText('Lost at the stops $169.40 (0.3%)');
    await expect(reading).toContainText('Without a stop $762.00 (1.5%)');
    const { x, y, width } = (await graph(page).boundingBox())!;
    await page.mouse.move(x + width * 0.1, y + 300);
    await expect(reading).toContainText('Lost at the stops $0.00 (0%)');
    // Nobody wrote anything down for some hours, and the line has a hole there.
    await page.mouse.move(x + width * 0.69, y + 300);
    await expect(reading).toHaveText(/nothing was written down$/);
    await page.getByText('The last values as a table').click();
    await expect(rows(page, 'Values of All play money').first()).toContainText('$50,172.30');
  });

  test('does not take money that was moved for a gain', async ({ page }) => {
    const moves = [{ at: NOW - 2 * DAY, amount: 500 }];
    const told = { value: 834.5, exposure: NOTHING, since: NOW - 20 * DAY, moves };
    const book = balances('week', told);
    const gain = 834.5 - book.points[0]!.value - 500;
    await open(page, '/crypto', { '/crypto/balances/wallet': book });
    await expect(graph(page).getByText('$500.00 in')).toBeVisible();
    const words = `${gain < 0 ? '−' : '+'}$${Math.abs(gain).toFixed(2)}`;
    await expect(page.locator('.change')).toContainText(words);
    await expect(page.locator('.change')).toContainText('in 7 days');
  });

  test('says when the writing began, and what is worked out', async ({ page }) => {
    await open(page, '/crypto/gmx');
    await expect(page.getByText(/^Written down since 2[23] Dec 2026/)).toContainText(
      'The dashed part before is worked out',
    );
    // A line of two days must not be called one of seven.
    await accounts(page).getByRole('link', { name: 'Savings' }).click();
    await expect(page.locator('.change')).toContainText('since 2');
    await expect(graph(page).getByText(/^In coins and positions without a stop/)).toBeVisible();
  });

  test('gets another period, and says when there is nothing yet', async ({ page }) => {
    const nothing = { since: null, step: 300_000, points: [], highest: null, lowest: null };
    await open(page, '/crypto/wave', { '/crypto/balances/wave': { ...nothing, moves: [] } });
    await expect(page.getByText('There is no line for this time yet.')).toBeVisible();
    await page.unrouteAll();
    await open(page, '/crypto/gmx');
    const request = page.waitForRequest(/balances\/gmx\?range=day$/);
    await page.getByText('24 hours', { exact: true }).click();
    await request;
    await expect(page.locator('.change')).toContainText('in 24 hours');
  });
});

test.describe('the positions', () => {
  test('of all accounts have their stops, targets and ways out', async ({ page }) => {
    await open(page, '/crypto/play');
    await expect(rows(page)).toHaveText([
      /^By hand, GMXETHLong, 2\.9×\$3,000\.001,478\.00now 1,500\.00\+\$41\.201,465\.00.*−2\.33%, follows1,530\.00 to 1,550\.00.*close half/,
      /^By hand, dYdXETHLong, 4\.9×\$2,000\.00.*1,457\.00−2\.87%1,555\.00 to 1,580\.00.*close all/,
      /^WaveETHShort, 2\.9×.*1,536\.00\+2\.40%, followsNo fixed target1,980\.00/,
      /^BreakoutETHLong, 1×.*NoneNo fixed targetgets out below 1,442\.00at its next decision, /,
    ]);
    // Only a person's own positions can be changed.
    for (const own of [rows(page).nth(2), rows(page).nth(3)]) {
      await expect(own.getByRole('button')).toHaveCount(0);
    }
  });

  test('of the wallet have the orders at GMX as stop and target', async ({ page }) => {
    await open(page, '/crypto');
    await expect(rows(page)).toHaveText(/^ETHLong, 3\.1×.*1,452\.00−3\.20%1,560\.00closes it/);
    await expect(rows(page).getByRole('button')).toHaveCount(0);
    await rows(page).getByRole('link', { name: 'Change ETH long on GMX' }).click();
    await expect(page.getByRole('group', { name: 'ETH long on GMX' })).toBeInViewport();
    await expect(chart(page).getByText('Target 1,560.00')).toBeVisible();
  });

  test('get a target area, which is changed and removed', async ({ page }) => {
    const path = `/crypto/positions/${HAND.id}/target`;
    const { sent } = await open(page, '/crypto/gmx', {
      [path]: ({ from }) => ({
        json: {
          ...CRYPTO,
          positions: [
            {
              ...HAND,
              target: from ? { from: 1_540, to: 1_560, then: 'all', reached_at: null } : null,
            },
          ],
        },
      }),
    });
    await page.getByRole('button', { name: /change the target$/ }).click();
    await expect(dialog(page)).toContainText('At 1,530.00 the position has about +$102.09');
    const [from, to] = [
      dialog(page).getByLabel('Target from'),
      dialog(page).getByLabel('Target to'),
    ];
    const save = dialog(page).getByRole('button', { name: 'Save the target' });
    await from.fill('1490');
    await expect(dialog(page)).toContainText('The target of a long is above 1,500.00');
    await expect(save).toBeDisabled();
    await from.fill('1540');
    await to.fill('1560');
    await dialog(page).getByText('Close all').click();
    await save.click();
    await expect(dialog(page)).toHaveCount(0);
    await expect(rows(page)).toContainText('1,540.00 to 1,560.00');
    await page.getByRole('button', { name: /change the target$/ }).click();
    await dialog(page).getByRole('button', { name: 'Remove it' }).click();
    await expect(rows(page)).toContainText('Set a target');
    expect(sent.filter((one) => one.path === path).map(({ body }) => body)).toEqual([
      { from: 1_540, to: 1_560, then: 'all' },
      {},
    ]);
  });

  test('at dYdX’s prices get a target too, and keep their stop', async ({ page }) => {
    const path = `/dydx/positions/${AT_DYDX.id}/target`;
    const { sent } = await open(page, '/crypto/dydx', { [path]: DYDX });
    await expect(page.getByRole('button', { name: /change the stop$/ })).toHaveCount(0);
    await page.getByRole('button', { name: /change the target$/ }).click();
    await dialog(page).getByLabel('Target to').fill('1600');
    await dialog(page).getByRole('button', { name: 'Save the target' }).click();
    await expect(dialog(page)).toHaveCount(0);
    expect(sent.find((one) => one.path === path)?.body).toEqual({
      from: 1_555,
      to: 1_600,
      then: 'all',
    });
  });

  test('get a stop, and say why it was refused', async ({ page }) => {
    const path = `/crypto/positions/${HAND.id}/stop`;
    const error = 'The stop can only move closer to the price.';
    const { sent } = await open(page, '/crypto/gmx', { [path]: refuse(error) });
    await page.getByRole('button', { name: /change the stop$/ }).click();
    const stop = dialog(page).getByLabel(/^Stop/);
    await expect(stop).toHaveValue('1465');
    await expect(dialog(page)).toContainText('There the position ends with about −$29.84');
    await stop.fill('1510');
    await expect(dialog(page)).toContainText('The stop of a long is below 1,500.00');
    await stop.fill('1450');
    await dialog(page).getByText('Let the stop follow the price').click();
    await dialog(page).getByRole('button', { name: 'Save the stop' }).click();
    await expect(dialog(page).getByRole('alert')).toContainText(error);
    expect(sent.find((one) => one.path === path)?.body).toEqual({ stop: 1_450, trailing: false });
  });
});

test.describe('the chart of a coin', () => {
  test('marks entries, exits, stops and targets in words and shapes', async ({ page }) => {
    await open(page, '/crypto/play/ETH');
    const marks = chart(page);
    for (const text of [
      '▲ By hand, GMX long',
      '▼ Wave short',
      '× By hand, GMX short',
      'Target 1,530.00 to 1,550.00, By hand, GMX long',
      'Stop 1,536.00, Wave short',
    ]) {
      await expect(marks.getByText(text, { exact: true })).toBeVisible();
    }
    // Twelve days old, and the chart shows seven.
    await expect(marks.getByText('← Breakout long: opened 16 Dec 2026')).toBeVisible();
    await expect(marks.locator('path.stop')).toHaveCount(3);
    await expect(marks.locator('rect.aim')).toHaveCount(2);
  });

  test('shows everything about the position that is chosen', async ({ page }) => {
    await open(page, '/crypto/play/ETH');
    const marks = chart(page);
    await page.getByText('By hand, GMX long', { exact: true }).first().click();
    await expect(marks.locator('path.stop')).toHaveCount(1);
    await expect(marks.getByText('Entry 1,478.00')).toBeVisible();
    await expect(marks.getByText('↓ The exchange closes it at 1,002.00')).toBeVisible();
    // The stop has followed the price in three steps.
    expect((await marks.locator('path.stop').getAttribute('d'))!.match(/V/g)).toHaveLength(3);
    const facts = page.getByRole('region', { name: 'By hand, GMX long ETH' });
    await expect(facts).toContainText('Stop, follows the price1,465.00 (−2.33%)');
    await page.getByText('Breakout long', { exact: true }).click();
    await expect(
      marks.getByText(/^Gets out below 1,442\.00 at its next decision, /),
    ).toBeVisible();
    await expect(page.getByRole('region', { name: 'Breakout long ETH' })).toContainText(
      'No fixed target',
    );
  });

  test('says what happened in the hour under the pointer', async ({ page }) => {
    await open(page, '/crypto/wave/ETH');
    const { x, y } = (await chart(page).locator('path.entry:not(.past)').boundingBox())!;
    await page.mouse.move(x, y + 200);
    await expect(page.locator('#chart .reading').last()).toContainText(
      'Wave short, entry 1,512.00',
    );
  });

  test('shows what was bought and sold with the real wallet', async ({ page }) => {
    await open(page, '/crypto/wallet/BTC');
    await expect(chart(page).getByText('+ Trading wallet bought')).toBeVisible();
  });

  test('shows a stop and a target before the position is open', async ({ page }) => {
    const { sent } = await open(page, '/crypto/gmx/ETH', {
      '/crypto': { ...CRYPTO, positions: [] },
      '/crypto/positions': CRYPTO,
    });
    // A suggestion is not a plan yet.
    await expect(form(page).getByLabel(/^Stop/)).toHaveValue('1455');
    await expect(chart(page).locator('path.stop')).toHaveCount(0);
    await form(page).getByText('Set a target area').click();
    await form(page).getByLabel('Target from').fill('1540');
    await form(page).getByLabel('Target to').fill('1560');
    await expect(chart(page).getByText('Target 1,540.00 to 1,560.00, New long')).toBeVisible();
    await expect(chart(page).getByText('Stop 1,455.00, New long')).toBeVisible();
    const target = { from: 1_540, to: 1_560, then: 'show' };
    const plan = { payment: 1_000, leverage: 1, stop: 1_455, trailing: false, target };
    const sentTo = (end: string) => sent.filter(({ path }) => path === end).at(-1)?.body;
    // The costs are those of the whole plan.
    await expect.poll(() => sentTo('/crypto/preview')).toMatchObject(plan);
    await expect(form(page)).toContainText('Lost at the stop$31.20');
    await form(page).getByRole('button', { name: 'Open ETH long' }).click();
    await expect(form(page)).toContainText('The position is open.');
    expect(sentTo('/crypto/positions')).toMatchObject(plan);
  });

  test('opens at the prices of the exchange that is chosen', async ({ page }) => {
    const { sent } = await open(page, '/crypto/play/BTC', { '/dydx/positions': DYDX });
    await expect(form(page).getByLabel('Amount in dollars')).toBeVisible();
    await expect(page.getByText('Information, not a signal')).toHaveCount(0);
    await form(page).getByText('dYdX', { exact: true }).click();
    // dYdX has the required stop and its order book.
    await expect(form(page).getByLabel('With a stop')).toHaveCount(0);
    await expect(page.getByText('Information, not a signal')).toBeVisible();
    await expect(page.getByRole('img', { name: /BTC from dYdX/ })).toBeVisible();
    await form(page).getByRole('button', { name: 'Open BTC long' }).click();
    await expect.poll(() => sent.map(({ path }) => path)).toContain('/dydx/positions');
    // Real money has no form.
    await accounts(page).getByRole('link', { name: 'Trading wallet' }).click();
    await expect(chart(page)).toBeVisible();
    await expect(form(page)).toHaveCount(0);
  });
});

// ── Wallets ───────────────────────────────────────────────────────────────────

const NEW = '0x5555555555555555555555555555555555556666';
const NEXT = '0x7777777777777777777777777777777777778888';

/**
 * A wallet in the browser like Rabby, which shows only its active account. It keeps every question
 * that the page asks it, and also everything that the page reads from it.
 */
async function addBrowserWallet(page: Page, active: string) {
  await page.addInitScript((active) => {
    const seen = { asked: [] as unknown[], used: [] as string[] };
    const listeners: ((addresses: string[]) => void)[] = [];
    let account = active;
    let refuses = false;
    const provider = new Proxy(
      {
        request: (question: unknown) => {
          seen.asked.push(question);
          return refuses ? Promise.reject({ code: 4001 }) : Promise.resolve([account]);
        },
        on: (_: string, listener: (addresses: string[]) => void) => void listeners.push(listener),
        removeListener: () => {},
      },
      {
        get(target, name) {
          seen.used.push(String(name));
          return target[name as keyof typeof target];
        },
      },
    );
    const info = { uuid: 'made-up', name: 'Rabby Wallet', icon: '', rdns: 'io.example' };
    const announce = () =>
      window.dispatchEvent(
        new CustomEvent('eip6963:announceProvider', { detail: { info, provider } }),
      );
    window.addEventListener('eip6963:requestProvider', announce);
    // The older way to find a wallet. The page must not use it.
    Object.assign(window, {
      ethereum: provider,
      browserWallet: {
        seen,
        change: (address: string) => {
          account = address;
          for (const listener of listeners) listener([address]);
        },
        refuse: (yes: boolean) => void (refuses = yes),
      },
    });
  }, active);
}

interface BrowserWalletWindow {
  browserWallet: {
    seen: { asked: unknown[]; used: string[] };
    change: (address: string) => void;
    refuse: (yes: boolean) => void;
  };
}
const inWallet = <T,>(page: Page, use: (wallet: BrowserWalletWindow['browserWallet']) => T) =>
  page.evaluate(`(${use.toString()})(window.browserWallet)`) as Promise<T>;

test.describe('connecting a wallet', () => {
  /** A server that keeps a list of wallets. */
  function server() {
    let crypto: Crypto = CRYPTO;
    const set = (wallets: Crypto['wallets'], more: Partial<Crypto> = {}) => {
      crypto = { ...crypto, wallets, ...more };
      return { json: crypto };
    };
    const id = 'wallet-1798000000001';
    const answers: Record<string, Answer> = {
      '/crypto': () => ({ json: crypto }),
      '/crypto/wallets': ({ address, name }) =>
        crypto.wallets.some((wallet) => wallet.address === address)
          ? { status: 409, json: { error: 'This wallet is on the list already.' } }
          : set([
              ...crypto.wallets,
              {
                ...SAVINGS,
                id: `wallet-179800000000${crypto.wallets.length}`,
                address: address as string,
                name: name as string,
                place: crypto.wallets.length + 1,
              },
            ]),
      [`/crypto/wallets/${SAVINGS.id}/name`]: ({ name }) =>
        set(crypto.wallets.map((wallet) => ({ ...wallet, name: name as string }))),
      '/crypto/wallets/order': ({ ids }) => {
        const place = (of: string) => (ids as string[]).indexOf(of);
        return set(
          crypto.wallets.map((wallet) => ({ ...wallet, place: place(wallet.id) })),
          { wallet: { ...crypto.wallet!, place: place('wallet') } },
        );
      },
      [`/crypto/wallets/${SAVINGS.id}/remove`]: () => set([]),
      [`/crypto/balances/${id}`]: balances('week', { value: 5_310, exposure: NOTHING }),
    };
    return answers;
  }

  test('asks a wallet for addresses, and for nothing else', async ({ page }) => {
    await addBrowserWallet(page, NEW);
    const { sent } = await open(page, '/crypto', server());
    await expect(heading(page)).toBeVisible();
    // Looking at the page asks the wallet nothing.
    expect(await inWallet(page, ({ seen }) => seen)).toEqual({ asked: [], used: [] });

    await page.getByRole('button', { name: 'Connect a wallet' }).click();
    await expect(dialog(page)).toContainText('never asks a wallet to sign, send or allow anything');
    const rabby = dialog(page).getByRole('button', { name: 'Rabby Wallet', exact: true });
    await inWallet(page, ({ refuse }) => refuse(true));
    await rabby.click();
    await expect(dialog(page).getByRole('alert')).toContainText('You refused it in Rabby Wallet.');
    await inWallet(page, ({ refuse }) => refuse(false));
    await rabby.click();
    const add = dialog(page).getByRole('form', { name: 'Add 0x5555…6666' });
    await add.getByLabel('Name').fill('Long term');
    await add.getByRole('button', { name: 'Add this wallet' }).click();
    await expect(dialog(page)).toContainText('0x5555…6666 is on the list, as Long term.');

    // Another account in the wallet comes here by itself, so that several are quick to add.
    await page.evaluate(
      (next) => (window as unknown as BrowserWalletWindow).browserWallet.change(next),
      NEXT,
    );
    await dialog(page)
      .getByRole('form', { name: 'Add 0x7777…8888' })
      .getByRole('button', { name: 'Add this wallet' })
      .click();
    await expect(dialog(page)).toContainText('0x7777…8888 is on the list, as Wallet 4.');
    await dialog(page).getByRole('button', { name: 'Done' }).click();
    await expect(accounts(page).getByRole('link', { name: 'Long term' })).toBeVisible();
    await expect(accounts(page).getByRole('link', { name: 'Wallet 4' })).toBeVisible();

    expect(sent.filter(({ path }) => path === '/crypto/wallets').map(({ body }) => body)).toEqual([
      { address: NEW, name: 'Long term' },
      { address: NEXT, name: 'Wallet 4' },
    ]);
    const { asked, used } = await inWallet(page, ({ seen }) => seen);
    expect(asked).toEqual([
      { method: 'eth_requestAccounts' },
      { method: 'eth_requestAccounts' },
    ]);
    expect(used.filter((name) => !['request', 'on', 'removeListener'].includes(name))).toEqual([]);
  });

  test('takes an address, and says what is wrong with it', async ({ page }) => {
    const { sent } = await open(page, '/crypto', server());
    await page.getByRole('button', { name: 'Connect a wallet' }).click();
    await expect(dialog(page)).toContainText('No wallet was found in this browser.');
    await expect(dialog(page)).toContainText('Never paste a private key');
    const add = dialog(page).getByRole('form', { name: 'Add an address' });
    await add.getByLabel('Address').fill(SAVINGS.address);
    await add.getByRole('button', { name: 'Add this wallet' }).click();
    await expect(add.getByRole('status')).toContainText('This wallet is on the list already.');
    await add.getByLabel('Address').fill(` ${NEW} `);
    await add.getByRole('button', { name: 'Add this wallet' }).click();
    await expect(add.getByRole('status')).toHaveText('Wallet 3 is on the list.');
    await expect(add.getByLabel('Address')).toHaveValue('');
    expect(sent.at(-1)!.body).toEqual({ address: NEW, name: 'Wallet 3' });
  });

  test('a wallet is only looked at, and says what is not counted', async ({ page }) => {
    await open(page, `/crypto/${SAVINGS.id}`);
    await expect(heading(page)).toHaveText('Savings');
    await expect(page.getByText('Not everything: this counts Arbitrum only.')).toContainText(
      'Ethereum and Base are not switched on.',
    );
    await expect(page.locator('.head').getByRole('button')).toHaveText([
      'Copy the address',
      'Edit Savings',
    ]);
    await expect(form(page)).toHaveCount(0);
    await page.getByRole('tab', { name: 'Tokens' }).click();
    await expect(rows(page, 'Tokens')).toHaveText([
      'ETHArbitrum$1,500.00−2.10%2.2$3,300.00',
      'USDCArbitrum$1.00+0.01%2,010$2,010.00',
    ]);
    await expect(page.getByText('Other tokens, NFTs and deposits in other apps')).toBeVisible();
    await page.getByRole('tab', { name: 'History' }).click();
    await expect(page.getByText('What a connected wallet has traded is not read.')).toBeVisible();
  });

  test('a network that does not answer is named', async ({ page }) => {
    const networks = [
      ...TRADING_WALLET.networks.slice(0, 1),
      { key: 'base', name: 'Base', state: 'silent' as const },
    ];
    await open(page, '/crypto', {
      '/crypto': { ...CRYPTO, wallet: { ...TRADING_WALLET, networks } },
    });
    await expect(page.getByText('Not everything: this counts Arbitrum only.')).toContainText(
      'Base does not answer now.',
    );
  });

  test('a wallet is renamed, moved and removed after a question', async ({ page }) => {
    const { sent } = await open(page, `/crypto/${SAVINGS.id}`, server());
    const edit = page.getByRole('button', { name: /^Edit/ });
    await edit.click();
    await dialog(page).getByLabel('Name').fill('Cold storage');
    await dialog(page).getByRole('button', { name: 'Save the name' }).click();
    await expect(heading(page)).toHaveText('Cold storage');

    await edit.click();
    await expect(dialog(page)).toContainText('Number 2 of 2');
    await dialog(page).getByRole('button', { name: 'Move up' }).click();
    await expect(dialog(page)).toContainText('Number 1 of 2');
    await expect(accounts(page).getByRole('link').nth(1)).toContainText('Cold storage');

    await dialog(page).getByRole('button', { name: 'Remove this wallet…' }).click();
    await expect(dialog(page)).toContainText('is deleted too, and cannot be brought back');
    await dialog(page).getByText('Keep it', { exact: true }).click();
    await expect(dialog(page)).toContainText('The address and the graph stay on the server.');
    await dialog(page).getByRole('button', { name: 'Remove the wallet' }).click();
    await expect(heading(page)).toHaveText('There is no account at this address');
    await expect(accounts(page).getByRole('link', { name: 'Cold storage' })).toHaveCount(0);
    expect(sent.map(({ path, body }) => [path.split('/').at(-1), body])).toEqual([
      ['name', { name: 'Cold storage' }],
      ['order', { ids: [SAVINGS.id, 'wallet'] }],
      ['remove', { keep_history: true }],
    ]);
  });

  test('the wallet of the trading program stays', async ({ page }) => {
    await open(page, '/crypto');
    await page.getByRole('button', { name: 'Edit Trading wallet' }).click();
    await expect(dialog(page)).toContainText('so it cannot be removed from the list');
    await expect(dialog(page).getByRole('button', { name: /^Remove/ })).toHaveCount(0);
  });
});

test('the tabs work with the arrow keys', async ({ page }) => {
  await open(page, '/crypto');
  await page.getByRole('tab', { name: 'Positions' }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('tab', { name: 'Tokens' })).toBeFocused();
  await expect(page.getByRole('tabpanel', { name: 'Tokens' })).toContainText('USDC');
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('ArrowLeft');
  await expect(page.getByRole('tab', { name: 'History' })).toBeFocused();
});

test('on a phone the accounts are one line with the chosen one in sight', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page, '/crypto/moments');
  const chosen = accounts(page).getByRole('link', { name: 'Your moments' });
  await expect(chosen).toBeInViewport();
  const [list, title] = [await accounts(page).boundingBox(), await heading(page).boundingBox()];
  expect(list!.height).toBeLessThan(120);
  expect(title!.y).toBeGreaterThan(list!.y + list!.height);
});

for (const colorScheme of ['light', 'dark'] as const) {
  for (const width of [1440, 1100, 360]) {
    test(`is accessible and fits, ${colorScheme}, ${width} wide`, async ({ page }) => {
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
      await page.setViewportSize({ width, height: 800 });
      await open(page, '/crypto');
      const check = async (what: string) => {
        await expect(page.locator('.loading')).toHaveCount(0);
        const { violations } = await new AxeBuilder({ page }).analyze();
        expect(violations.map(({ id, nodes }) => `${what} ${id}: ${nodes[0]?.html}`)).toEqual([]);
        const overflow = await page.evaluate(
          () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
        );
        expect(overflow, `${what} scrolls sideways`).toBe(0);
      };
      for (const path of ['/crypto', '/crypto/real', '/crypto/play/ETH', '/crypto/wave']) {
        await page.goto(path);
        await expect(chart(page)).toBeVisible();
        await check(path);
      }
      await page.goto('/crypto/play');
      await page.getByRole('tab', { name: 'History' }).click();
      await check('the history');
      await page.getByRole('tab', { name: 'Positions' }).click();
      for (const name of ['Connect a wallet', /change the stop$/, /change the target$/]) {
        await page.getByRole('button', { name }).first().click();
        await check(String(name));
        await page.keyboard.press('Escape');
        await expect(dialog(page)).toHaveCount(0);
      }
    });
  }
}
