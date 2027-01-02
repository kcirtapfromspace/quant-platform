import { queryOptions } from '@tanstack/react-query';
import { apiGet } from './apiClient';

/** That a price is reached at least once. */
export interface Chance {
  price: number;
  chance: number;
}

/** What people bet that a coin reaches before the month is over. Times are in milliseconds. */
export interface Odds {
  symbol: string;
  ends: number;
  at: number;
  /** Prices above the one now, and below it. The nearest comes first. */
  up: Chance[];
  down: Chance[];
}

/** Null when the server does not ask for them. */
export const oddsQuery = queryOptions({
  queryKey: ['crypto-odds'],
  queryFn: () => apiGet<Odds[] | null>('/crypto/odds'),
  staleTime: 120_000,
  refetchInterval: 120_000,
});

/** How much of a bell curve lies beyond this many of its spreads, on both sides. */
function beyond(spreads: number) {
  const x = spreads / Math.SQRT2;
  const t = 1 / (1 + 0.5 * x);
  // Numerical Recipes, 6.2: right to seven digits.
  const series = [
    -1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398,
    1.48851587, -0.82215223, 0.17087277,
  ].reduceRight((sum, term) => sum * t + term, 0);
  return t * Math.exp(-x * x + series);
}

/** The other way round. */
function spreadsFor(chance: number) {
  let [near, far] = [0, 8];
  for (let i = 0; i < 40; i++) {
    const middle = (near + far) / 2;
    if (beyond(middle) > chance) near = middle;
    else far = middle;
  }
  return near;
}

/**
 * How likely the price is to get from `now` to `price`. A price without direction gets to one that
 * is so many spreads away with the chance `beyond`. Between two prices with known odds the spreads
 * grow evenly. Past the last one only the most that it can be is known, and `atMost` says so.
 */
export function chanceOf({ up, down }: Odds, now: number, price: number) {
  const rises = price > now;
  const known = (rises ? up : down).filter((p) => (rises ? p.price > now : p.price < now));
  const last = known.at(-1);
  if (!last) return null;
  const to = known.find((p) => (rises ? p.price >= price : p.price <= price));
  if (!to) return { chance: last.chance, atMost: true };
  const from = known[known.indexOf(to) - 1] ?? { price: now, chance: 1 };
  const way = Math.log(price / from.price) / Math.log(to.price / from.price);
  const [a, b] = [spreadsFor(from.chance), spreadsFor(to.chance)];
  return { chance: beyond(a + (b - a) * way), atMost: false };
}
