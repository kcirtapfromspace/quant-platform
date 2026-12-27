import { resumeTrading, stopTrading, type Account } from '../lib/account';
import { ConfirmButton } from './ConfirmButton';

/** Stops all trading in the paper account, or allows it again. */
export function TradingSwitch({ account }: { account: Account }) {
  if (!account.connected) return null;
  return <div>{account.summary?.stopped ? <Allow /> : <Stop account={account} />}</div>;
}

function Allow() {
  return (
    <ConfirmButton
      label="Allow trading"
      question="Allow trading again?"
      confirm="Allow trading"
      cancel="Keep it stopped"
      act={resumeTrading}
    >
      <p>
        Every program with a key for this account can then place orders again. Cancelled orders do
        not come back.
      </p>
    </ConfirmButton>
  );
}

function Stop({ account }: { account: Account }) {
  const open = account.orders.filter((order) => order.open).length;
  return (
    <ConfirmButton
      label="Stop trading"
      question="Stop all trading?"
      confirm="Stop trading"
      cancel="Not now"
      act={stopTrading}
    >
      <p>
        Alpaca then refuses new orders from every program, until you allow trading again.{' '}
        {open === 0
          ? 'No order is open now.'
          : `It also cancels ${open === 1 ? 'the open order' : `all ${open} open orders`}.`}
      </p>
      <p>Your positions stay as they are. To get out of them, close them before you stop.</p>
    </ConfirmButton>
  );
}
