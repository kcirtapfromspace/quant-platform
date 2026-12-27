import { gain } from '../lib/format';

/** Money won or lost. The sign carries the direction, the color only repeats it. */
export function Gain({ value }: { value: number }) {
  // Less than half a cent shows as zero, so it has no direction either.
  if (Math.abs(value) < 0.005) return <span className="muted">{gain(0)}</span>;
  return <span className={value < 0 ? 'down' : 'up'}>{gain(value)}</span>;
}
