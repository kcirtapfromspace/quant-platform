import type { Account } from '../lib/account';
import { moment } from '../lib/format';
import { WarningIcon } from './WarningIcon';

/** Says why there is no account to show, or why its values are old. */
export function AccountNotice({ account }: { account: Account }) {
  if (!account.connected) return <p>No trading account is connected.</p>;
  if (account.problem) {
    return (
      <p className="warning">
        <WarningIcon />{' '}
        {account.updated_at
          ? `These values are from ${moment(account.updated_at)}, and can be wrong now. `
          : 'There are no values yet. '}
        {account.problem}.
      </p>
    );
  }
  if (!account.summary) return <p className="muted">Asking Alpaca…</p>;
  if (account.summary.stopped) {
    return (
      <p className="warning">
        <WarningIcon /> Trading is stopped. Alpaca refuses new orders for this account.
      </p>
    );
  }
  if (account.summary.blocked) {
    return (
      <p className="warning">
        <WarningIcon /> Alpaca accepts no orders for this account.
      </p>
    );
  }
  return null;
}
