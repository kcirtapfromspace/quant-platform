import type { Balances } from '../src/lib/balances';
import type { Etrade, EtradeEvent, Holding, Preview, Risk } from '../src/lib/etrade';

export const NOW = Date.UTC(2026, 11, 29, 17, 30);
const DAY = 86_400_000;

export const LOGGED_OUT: Etrade = {
  logged_in: false,
  sends_orders: false,
  largest_buy: 1_000,
  has_practice: true,
  updated_at: null,
  priced_at: null,
  problem: null,
  accounts: [],
  advice: [],
  risk: {},
};

const RISK: Risk = {
  since: NOW - 700 * DAY,
  highest: 21_000,
  highest_at: NOW - 200 * DAY,
  fall: 0.123,
  best_at: NOW - 200 * DAY,
  largest_fall: 0.284,
  volatility: 0.31,
};

const holding = (id: number, symbol: string, more: Partial<Holding>): Holding => ({
  id,
  name: symbol,
  symbol,
  kind: 'stock',
  option: null,
  quantity: 10,
  price: 100,
  value: 1_000,
  day_gain: 5,
  gain: 50,
  cost: 950,
  lots: [{ bought: '2025-03-04', quantity: 10, gain: 50 }],
  stops: [],
  ...more,
});

/** Made up, like everything here. */
export const INSIDE: Etrade = {
  ...LOGGED_OUT,
  logged_in: true,
  updated_at: NOW,
  accounts: [
    {
      id: 'aaaaaaaaaaaa',
      name: 'Individual Brokerage',
      number: '4290',
      taxable: true,
      value: 12_400,
      cash: 2_000,
      positions: [
        holding(1, 'INTC', { quantity: 100, price: 24, value: 2_400, gain: -1_100, cost: 3_500, day_gain: -31 }),
        holding(2, 'VTI', { kind: 'fund', quantity: 20, price: 330, value: 6_600, gain: 1_900, day_gain: 44, stops: [{ price: 290, quantity: 20 }] }),
        holding(3, 'AMD', {
          name: "AMD Jan 08 '27 $150 Call",
          kind: 'option',
          option: { call: true, strike: 150, expires: '2027-01-08' },
          quantity: 2,
          price: 7,
          value: 1_400,
          gain: null,
          cost: null,
          lots: [],
        }),
      ],
      orders: [
        {
          id: 96,
          status: 'OPEN',
          placed_at: NOW - DAY,
          symbol: 'VTI',
          is_option: false,
          action: 'SELL',
          quantity: 20,
          filled: 0,
          limit: null,
          stop: 290,
          until_cancelled: true,
        },
      ],
      problem: null,
    },
    {
      id: 'bbbbbbbbbbbb',
      name: 'Rollover IRA',
      number: '7777',
      taxable: false,
      value: 5_000,
      cash: 4_000,
      positions: [holding(4, 'KO', {})],
      orders: [],
      problem: null,
    },
  ],
  advice: [
    {
      why: 'expires',
      account: 'aaaaaaaaaaaa',
      position: 3,
      name: "AMD Jan 08 '27 $150 Call",
      text: 'This option expires in 10 days. Afterwards it is worth nothing, or turns into shares.',
      careful: null,
      sell: 2,
    },
    {
      why: 'losing',
      account: 'aaaaaaaaaaaa',
      position: 1,
      name: 'INTC',
      text: 'It is 31% below what it cost, a loss of $1,100. Sold by 31 December, the loss lowers your taxes for 2026: against gains without a limit, and up to $3,000 a year against other income.',
      careful: 'Do not buy INTC again for 30 days, in any account, or the loss does not count now.',
      sell: 100,
    },
  ],
  risk: { all: RISK, aaaaaaaaaaaa: RISK, bbbbbbbbbbbb: { ...RISK, fall: 0, volatility: null } },
};

/** The day after: E*TRADE has ended the login, and the accounts are still there. */
export const DAY_AFTER: Etrade = {
  ...INSIDE,
  logged_in: false,
  updated_at: NOW - DAY,
  priced_at: NOW - 16 * 60_000,
};

export const PREVIEW: Preview = {
  id: 'preview-1',
  good_until: NOW + 170_000,
  order: { name: 'INTC', action: 'SELL', quantity: 100, limit: 24, stop: null, until_cancelled: false },
  total: 2_399.95,
  commission: 0,
  warnings: ['You have an existing open order.'],
  can_be_sent: true,
};

export const BALANCES: Balances = {
  since: NOW - 6 * DAY,
  step: 3_600_000,
  points: Array.from({ length: 6 * 24 + 1 }, (_, i) => ({
    at: NOW - 6 * DAY + i * 3_600_000,
    value: 17_000 + 400 * Math.sin(i / 14) + (i > 70 ? 500 : 0),
    exposure: { long: 11_400, short: 0, at_stops: 800, without_stop: 4_800 },
    worked_out: false,
    gap: false,
  })),
  highest: { at: NOW - DAY, value: 17_900 },
  lowest: { at: NOW - 4 * DAY, value: 16_600 },
  moves: [{ at: NOW - 3 * DAY, amount: 500 }],
};

/** Two years of days that are worked out, a week with a login, and a day without one. */
export const LONG: Balances = {
  since: NOW - 8 * DAY,
  step: 2 * DAY,
  points: Array.from({ length: 351 }, (_, i) => {
    const at = NOW - 700 * DAY + i * 2 * DAY;
    return {
      at,
      value: 19_000 + 2_000 * Math.sin(i / 40) - i * 5,
      exposure: { long: 14_000, short: 0, at_stops: at > NOW - 9 * DAY ? 800 : 0, without_stop: 9_000 },
      worked_out: at < NOW - 8 * DAY || at > NOW - 2 * DAY,
      gap: false,
    };
  }),
  highest: { at: NOW - 570 * DAY, value: 20_680 },
  lowest: { at: NOW - 220 * DAY, value: 15_800 },
  moves: [{ at: NOW - 300 * DAY, amount: -2_500 }],
};

export const EVENTS: EtradeEvent[] = [
  { id: '1', at: NOW - 3 * DAY, kind: 'Transfer', symbol: null, quantity: 0, price: 0, amount: 500 },
  { id: '2', at: NOW - 90 * DAY, kind: 'Bought', symbol: 'INTC', quantity: 100, price: 35, amount: -3_500 },
];
