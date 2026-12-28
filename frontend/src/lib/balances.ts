import { queryOptions } from '@tanstack/react-query';
import { apiGet } from './apiClient';
import type { Exposure } from './crypto';

export type Range = 'day' | 'week' | 'month' | 'all';
/** The one that is shown until somebody chooses another. */
export const FIRST_RANGE: Range = 'week';

/** What an account was worth at one time. Times are in milliseconds. */
export interface Point {
  at: number;
  value: number;
  /** Null when nobody knew it. */
  exposure: Exposure | null;
  /** From the books of the account, and not written down at the time. */
  worked_out: boolean;
  /** Nothing is known between the point before and this one. */
  gap: boolean;
}

export interface Level {
  at: number;
  value: number;
}

export interface Balances {
  /** When the first line was written down. */
  since: number | null;
  /** About how far the points are apart. */
  step: number;
  /** Oldest first. */
  points: Point[];
  highest: Level | null;
  lowest: Level | null;
  /** Money that the owner put in. Negative: took out. */
  moves: { at: number; amount: number }[];
}

export const balancesQuery = (account: string, range: Range) =>
  queryOptions({
    queryKey: ['balances', account, range],
    queryFn: () =>
      apiGet<Balances>(`/crypto/balances/${encodeURIComponent(account)}?range=${range}`),
    refetchInterval: 60_000,
  });

/** Where the stops of positions were, by account and position: from when on, and the price. */
export type Steps = Record<string, Record<string, [at: number, price: number][]>>;

export const stopsQuery = queryOptions({
  queryKey: ['crypto-stops'],
  queryFn: () => apiGet<Steps>('/crypto/stops'),
  refetchInterval: 60_000,
});

/** What was won or lost, and that as a part of the money that was there for it. */
export function changeOf({ points, moves }: Balances, now: number) {
  const first = points[0]?.value ?? now;
  // Money that somebody puts in is no gain, and money that they take out is no loss.
  const moved = moves.reduce((sum, { amount }) => sum + amount, 0);
  const added = moves.reduce((sum, { amount }) => sum + Math.max(amount, 0), 0);
  const gain = now - first - moved;
  return { gain, share: first + added > 0 ? gain / (first + added) : null };
}

const MOST_SLOTS = 1_500;
const FIVE_MINUTES = 300_000;

/**
 * The points on a line of equal steps, so that the same distance is the same time. A step without
 * a point is missing. `now` is what the account is worth at the moment.
 */
export function onGrid({ points, step }: Balances, now?: Omit<Point, 'worked_out' | 'gap'>) {
  const all = [...points];
  const newest = points.at(-1);
  // After a long silence the line must not go on as if nothing had been missing.
  if (now && newest && now.at > newest.at && now.at - newest.at < 3 * FIVE_MINUTES + step) {
    all.push({ ...now, worked_out: false, gap: false });
  }
  const start = all[0]?.at ?? 0;
  const span = (all.at(-1)?.at ?? 0) - start;
  const size = Math.max(step, FIVE_MINUTES, span / MOST_SLOTS);
  const slotOf = (at: number) => Math.round((at - start) / size);
  const slots = new Array<Point | undefined>(all.length ? slotOf(start + span) + 1 : 0).fill(
    undefined,
  );
  for (const point of all) {
    const at = slotOf(point.at);
    // Two can share a step. The gap before the first of them is still one.
    slots[at] = { ...point, gap: point.gap || (slots[at]?.gap ?? false) };
  }
  return { times: slots.map((_, i) => start + i * size), slots, slotOf };
}
