/** The days on show, as positions in the list. A day takes the room up to the next position. */
export interface View {
  from: number;
  to: number;
}

const FEWEST_DAYS = 10;

/**
 * The view after a hand has moved it: what was at `held` is now at `dropped`, both as a share of
 * the width, and `zoom` times as many days are on show.
 */
export function moveView(
  { from, to }: View,
  count: number,
  held: number,
  dropped: number,
  zoom: number,
): View {
  const days = Math.min(Math.max((to - from) * zoom, FEWEST_DAYS), count);
  const start = from + held * (to - from) - dropped * days;
  const first = Math.min(Math.max(start, 0), count - days);
  return { from: first, to: first + days };
}

/** The lowest and the highest value on show. */
export type Range = [low: number, high: number];

/**
 * The values after a hand has moved them: they went down by `drop`, a share of the height, and
 * `zoom` times as many are on show. They stay near `fit`, the values of the days on show, so the
 * chart can never be lost.
 */
export function moveRange([low, high]: Range, fit: Range, drop: number, zoom: number): Range {
  const all = fit[1] - fit[0];
  const size = between((high - low) * zoom, all / 10, all * 10);
  const middle = between((low + high) / 2 + drop * size, ...fit);
  return [middle - size / 2, middle + size / 2];
}

export const between = (value: number, low: number, high: number) =>
  Math.max(low, Math.min(value, high));

/** The lowest and the highest value, with some room below and above them. */
export function withRoom(values: number[]): Range {
  const low = Math.min(...values);
  const high = Math.max(...values);
  const room = (high - low || Math.abs(high) || 1) * 0.08;
  return [low - room, high + room];
}

/** The same for a scale on which equal distances are equal ratios. */
export function withRatioRoom(values: number[]): Range {
  const [low, high] = withRoom(values.map(Math.log));
  return [Math.exp(low), Math.exp(high)];
}

const digits = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 5], [1, 2, 5], [1, 3], [1]];

/** Round numbers for a scale on which equal distances are equal ratios. */
export function roundRatios(low: number, high: number, count: number): number[] {
  // Within a short range, equal steps are nearly equal ratios.
  if (high < low * 3) return roundNumbers(low, high, count);
  const first = Math.floor(Math.log10(low));
  const powers = Array.from({ length: Math.ceil(Math.log10(high)) - first }, (_, i) => first + i);
  const all = digits.map((some) =>
    powers
      .flatMap((power) => some.map((digit) => digit * 10 ** power))
      .filter((number) => number >= low && number <= high),
  );
  return all.find((numbers) => numbers.length <= count) ?? all.at(-1)!;
}

/** Round numbers between two values, at most about as many as asked for. */
export function roundNumbers(low: number, high: number, count: number): number[] {
  const least = (high - low) / Math.max(count, 1);
  const power = 10 ** Math.floor(Math.log10(least));
  const step = power * ([1, 2, 5].find((times) => times * power >= least) ?? 10);
  const first = Math.ceil(low / step);
  const last = Math.floor(high / step);
  return Array.from({ length: last - first + 1 }, (_, i) => (first + i) * step);
}

const DAY = 86_400_000;
const HOUR = DAY / 24;
const monthOf = (date: Date) => date.getUTCFullYear() * 12 + date.getUTCMonth();
/** Shorter than a day, in milliseconds. */
const parts = [12, 6, 3, 1].map((hours) => hours * HOUR);
/** From rare to frequent. A label stands where one of these is new. */
const periods: ((date: Date) => number)[] = [
  (date) => date.getUTCFullYear(),
  (date) => Math.floor(monthOf(date) / 6),
  (date) => Math.floor(monthOf(date) / 3),
  monthOf,
  // Weeks start on Monday, and the first day of 1970 was a Thursday.
  (date) => Math.floor((date.getTime() / DAY + 3) / 7),
  (date) => Math.floor(date.getTime() / DAY / 3),
  (date) => Math.floor(date.getTime() / DAY),
  ...parts.map((part) => (date: Date) => Math.floor(date.getTime() / part)),
];
const DAYS = periods.length - parts.length - 1;
const monthName = new Intl.DateTimeFormat('en-GB', { month: 'short', timeZone: 'UTC' });
const dayName = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric',
  month: 'short',
  timeZone: 'UTC',
});

const hourName = new Intl.DateTimeFormat('en-GB', { timeStyle: 'short', timeZone: 'UTC' });

/** The labels are for days in UTC. This moves a time in seconds to where the day starts here. */
export const onTheClock = (time: number) => time - new Date(time * 1000).getTimezoneOffset() * 60;

/** Labels for the days from `first` to `last`: as many as fit, but at least the years. */
export function dayLabels(times: number[], first: number, last: number, most: number) {
  const dates = times.slice(Math.max(first - 1, 0), last + 1).map((time) => new Date(time * 1000));
  const start = Math.max(first, 1);
  const isNew = (period: (date: Date) => number, i: number) =>
    period(dates[i]!) !== period(dates[i - 1]!);
  const news = periods.map((period) =>
    dates.flatMap((_, i) => (i > 0 && isNew(period, i) ? [i] : [])),
  );
  const chosen = Math.max(
    news.findLastIndex((found) => found.length <= most),
    0,
  );
  // The first time in a part of a day can be some minutes after its start.
  const part = parts[chosen - DAYS - 1] ?? 1;
  return news[chosen]!.map((i) => {
    const date = dates[i]!;
    const year = isNew(periods[0]!, i);
    const isDay = isNew(periods[DAYS]!, i);
    const name = isNew(monthOf, i) ? monthName : isDay ? dayName : hourName;
    return {
      at: start + i - 1,
      year,
      text: year
        ? String(date.getUTCFullYear())
        : name.format(isDay ? date : Math.floor(date.getTime() / part) * part),
    };
  });
}
