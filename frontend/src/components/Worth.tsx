import type { Worth as Account } from '../lib/crypto';
import { money, share } from '../lib/format';
import { Gain } from './Gain';

/** What a paper account for crypto is worth. */
export function Worth({ account }: { account: Account }) {
  const total = account.value - account.start;
  return (
    <dl className="facts">
      <div>
        <dt>Value</dt>
        <dd>{money(account.value)}</dd>
      </div>
      <div>
        <dt>Since the start with {money(account.start)}</dt>
        <dd>
          <Gain value={total} />
        </dd>
      </div>
      <div>
        <dt>Cash</dt>
        <dd>{money(account.cash)}</dd>
      </div>
      <div>
        <dt>Below its highest value</dt>
        <dd>{share(account.drawdown)}</dd>
      </div>
    </dl>
  );
}
