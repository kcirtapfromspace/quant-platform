import { DYDX } from '../pages';

/** Leads from one paper account for crypto to the other. */
export function Exchanges({ dydx }: { dydx: boolean }) {
  return (
    <nav className="choices" aria-label="Exchanges">
      <a href="/crypto" aria-current={dydx ? undefined : 'page'}>
        GMX
      </a>
      <a href={DYDX} aria-current={dydx ? 'page' : undefined}>
        dYdX
      </a>
    </nav>
  );
}
