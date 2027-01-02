const LOCALE = 'en-US';

/** Intl writes a hyphen for negative numbers; a real minus sign is as wide as the plus. */
function formatter(options: Intl.NumberFormatOptions) {
  const format = new Intl.NumberFormat(LOCALE, options);
  return (value: number) => format.format(value).replace('-', '−');
}

export const price = formatter({ minimumFractionDigits: 2, maximumFractionDigits: 2 });
export const money = formatter({ style: 'currency', currency: 'USD', signDisplay: 'negative' });
export const dollars = formatter({ style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
export const gain = formatter({ style: 'currency', currency: 'USD', signDisplay: 'exceptZero' });
/** Preserve the OMS's smallest fractional share (1e-9). */
export const count = formatter({ maximumFractionDigits: 9 });
export const whole = formatter({ maximumFractionDigits: 0 });
export const rsi = (value: number | null) => (value == null ? '–' : whole(value));
export const compact = formatter({ notation: 'compact', maximumFractionDigits: 1 });
export const share = formatter({ style: 'percent', maximumFractionDigits: 1 });
export const score = formatter({
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
  signDisplay: 'exceptZero',
});
export const change = formatter({
  style: 'percent',
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
  signDisplay: 'exceptZero',
});

const DAY = 86_400_000;
const shortDay = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeZone: 'UTC' });
const longDay = new Intl.DateTimeFormat('en-GB', {
  weekday: 'long',
  day: 'numeric',
  month: 'long',
  timeZone: 'UTC',
});
const newYorkDay = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York' });
const localDay = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium' });
const minute = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' });

/** A trading day, given as YYYY-MM-DD or as seconds: "27 Mar 2026". */
export const day = (value: string | number) =>
  shortDay.format(typeof value === 'number' ? value * 1000 : Date.parse(value));
/** "Friday 27 March" */
export const weekday = (date: string) => longDay.format(Date.parse(date));
const newYorkDate = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric',
  month: 'short',
  timeZone: 'America/New_York',
});
/** The last day in New York before a moment in milliseconds: "31 Jan" */
export const dayBefore = (time: number) => newYorkDate.format(time - 1);
/** A moment in milliseconds, in local time: "1 Apr 2026, 20:36" and "1 Apr 2026" */
export const moment = (time: number) => minute.format(time);
export const dayOf = (time: number) => localDay.format(time);

const seconds = new Intl.DateTimeFormat('en-GB', { timeStyle: 'medium' });
/** A moment in milliseconds, in local time: "14:30:05" */
export const clockTime = (time: number) => seconds.format(time);

const clock = new Intl.DateTimeFormat('en-GB', { timeStyle: 'short' });
const weekdayClock = new Intl.DateTimeFormat('en-GB', {
  weekday: 'short',
  hour: '2-digit',
  minute: '2-digit',
});
/** A moment in milliseconds, in local time: "14:30" today, "Mon 14:30" on another day. */
export const soon = (time: number) =>
  (new Date(time).toDateString() === new Date().toDateString() ? clock : weekdayClock).format(time);

/** Whether a trading day, given as YYYY-MM-DD, is the current day in New York. */
export const isToday = (date: string) => date === newYorkDay.format(Date.now());

/** Whole days from a trading day until now. */
export const daysSince = (date: string) => Math.floor((Date.now() - Date.parse(date)) / DAY);

export const sentence = (word: string) =>
  word.charAt(0).toUpperCase() + word.slice(1).replaceAll('_', ' ');
