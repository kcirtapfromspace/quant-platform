import type { Position, Stop, Target, Trade } from './accounts';
import type { Side, WayOut } from './crypto';

/** What a chart of prices shows of one position. */
export interface Mark {
  key: string;
  /** The account, in as few words as possible. Empty where there is only one. */
  who: string;
  side: Side;
  /** When it was opened, in milliseconds. */
  at: number;
  /** Null for a position that is only planned. */
  entry: number | null;
  stops: Stop[];
  targets: Target[];
  wayOut?: WayOut | null;
  limit?: number | null;
}

/** Something happened at a time and a price. */
export interface Happening {
  kind: 'entry' | 'exit';
  /** For a person: "Wave long". */
  name: string;
  /** The direction of the position. Missing for coins that were only bought and sold. */
  side?: Side;
  at: number;
  price: number;
  /** Of a position that is over. */
  past?: boolean;
}

export const markOf = (p: Position): Mark => ({
  key: p.key,
  who: p.account.short,
  side: p.side,
  at: p.openedAt,
  entry: p.entry,
  stops: p.stops,
  targets: p.targets,
  wayOut: p.wayOut,
  limit: p.limit,
});

export const nameOf = ({ who, side }: Pick<Mark, 'who' | 'side'>) =>
  who ? `${who} ${side}` : side === 'long' ? 'Long' : 'Short';

/** Parts of one position have the same account, coin, side and opening. */
const same = (t: Trade) => `${t.account.key} ${t.symbol} ${t.side} ${t.openedAt}`;

/**
 * The entries and exits of positions that are over. Many strategies change a position a little
 * every day: only its last part is an exit here.
 */
export function pastOf(trades: Trade[], open: Position[]): Happening[] {
  const still = new Set(open.map((p) => `${p.account.key} ${p.symbol} ${p.side} ${p.openedAt}`));
  const last = new Map<string, Trade>();
  for (const trade of trades) {
    const known = last.get(same(trade));
    if (!known || known.closedAt < trade.closedAt) last.set(same(trade), trade);
  }
  return [...last].flatMap(([key, t]): Happening[] => {
    if (still.has(key)) return [];
    const name = nameOf({ who: t.account.short, side: t.side });
    return [
      { kind: 'entry', name, side: t.side, at: t.openedAt, price: t.entry, past: true },
      { kind: 'exit', name, side: t.side, at: t.closedAt, price: t.exit, past: true },
    ];
  });
}

/** The parts of an open position that were closed already. */
export const partsOf = (trades: Trade[], p: Position): Happening[] =>
  trades
    .filter((t) => same(t) === `${p.account.key} ${p.symbol} ${p.side} ${p.openedAt}`)
    .map((t) => ({
      kind: 'exit',
      name: `Part of ${nameOf(markOf(p))}`,
      side: t.side,
      at: t.closedAt,
      price: t.exit,
    }));

/** The place of a time in a list of times in milliseconds. -1 before the first of them. */
export function placeOf(times: number[], at: number): number {
  let [low, high] = [0, times.length];
  while (low < high) {
    const middle = (low + high) >> 1;
    if (times[middle]! <= at) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

/** Neighbors that are less than `room` apart, together. The items are sorted by their place. */
export function clusters<Item extends { place: number }>(items: Item[], room: number): Item[][] {
  const groups: Item[][] = [];
  for (const item of items) {
    const group = groups.at(-1);
    if (group && item.place - group.at(-1)!.place < room) group.push(item);
    else groups.push([item]);
  }
  return groups;
}

/** "Wave long", or "3 entries" for several. */
export function told(group: Happening[]): string {
  const [first] = group;
  if (group.length === 1) return first!.name;
  const entries = group.filter(({ kind }) => kind === 'entry').length;
  if (entries === group.length) return `${entries} entries`;
  if (entries === 0) return `${group.length} exits`;
  return `${group.length} entries and exits`;
}
