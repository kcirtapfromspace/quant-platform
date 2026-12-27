import { change } from '../lib/format';

/** A change in percent. The sign carries the direction, the color only repeats it. */
export function Change({ value }: { value: number | null }) {
  if (value === null) return <span className="muted">–</span>;
  return <span className={value < 0 ? 'down' : 'up'}>{change(value)}</span>;
}
