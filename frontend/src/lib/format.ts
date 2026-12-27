const LOCALE = 'en-US';

/** Intl writes a hyphen for negative numbers; a real minus sign is as wide as the plus. */
function formatter(options: Intl.NumberFormatOptions) {
  const format = new Intl.NumberFormat(LOCALE, options);
  return (value: number) => format.format(value).replace('-', '−');
}

export const price = formatter({ minimumFractionDigits: 2, maximumFractionDigits: 2 });
export const money = formatter({ style: 'currency', currency: 'USD', signDisplay: 'negative' });
export const gain = formatter({ style: 'currency', currency: 'USD', signDisplay: 'exceptZero' });
export const count = formatter({ maximumFractionDigits: 4 });
export const whole = formatter({ maximumFractionDigits: 0 });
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
const localDay = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium' });
const minute = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' });

/** A trading day, given as YYYY-MM-DD or as seconds: "27 Mar 2026". */
export const day = (value: string | number) =>
  shortDay.format(typeof value === 'number' ? value * 1000 : Date.parse(value));
/** "Friday 27 March" */
export const weekday = (date: string) => longDay.format(Date.parse(date));
/** A moment in milliseconds, in local time: "1 Apr 2026, 20:36" and "1 Apr 2026" */
export const moment = (time: number) => minute.format(time);
export const dayOf = (time: number) => localDay.format(time);

/** Whole days from a trading day until now. */
export const daysSince = (date: string) => Math.floor((Date.now() - Date.parse(date)) / DAY);

export const sentence = (word: string) =>
  word.charAt(0).toUpperCase() + word.slice(1).replaceAll('_', ' ');
