import type { CSSProperties } from 'react';
import { score } from '../lib/format';

/** A score from -1 to 1, drawn from the middle: to the left for sell, to the right for buy. */
export function ScoreBar({ value }: { value: number }) {
  return (
    <span className="score">
      <span
        className="bar"
        data-side={value < 0 ? 'sell' : 'buy'}
        style={{ '--size': Math.min(Math.abs(value), 1) } as CSSProperties}
        aria-hidden="true"
      />
      {score(value)}
    </span>
  );
}
