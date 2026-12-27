import { useQueryClient } from '@tanstack/react-query';
import { useRef, type ComponentProps } from 'react';
import { preparePage, stockPath } from '../pages';

/** Resting on a link this long usually comes before a click. */
const INTENT_MS = 80;

/** A link to a stock's chart. It gets the page ready while the pointer rests on it. */
export function StockLink({ symbol, ...props }: { symbol: string } & ComponentProps<'a'>) {
  const client = useQueryClient();
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const wait = () => {
    timer.current = setTimeout(() => void preparePage(client, stockPath(symbol)), INTENT_MS);
  };
  const cancel = () => clearTimeout(timer.current);
  return (
    <a
      className="ticker"
      href={stockPath(symbol)}
      onPointerEnter={wait}
      onPointerLeave={cancel}
      onFocus={wait}
      onBlur={cancel}
      {...props}
    >
      {symbol}
    </a>
  );
}
