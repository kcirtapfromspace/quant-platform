import { useState } from 'react';
import { useAccountChange } from '../lib/account';
import { WALLET } from '../lib/accounts';
import {
  arrangeWallets,
  cryptoQuery,
  removeWallet,
  renameWallet,
  type Wallet,
} from '../lib/crypto';
import { Choice } from './Choice';
import { Dialog } from './Dialog';
import { WarningIcon } from './WarningIcon';

interface Props {
  wallet: Wallet;
  /** All of them in their order. */
  wallets: Wallet[];
}

/** The name of a wallet, its place on the list, and the way to take it off. */
export function WalletSettings({ wallet, wallets }: Props) {
  const [open, setOpen] = useState(false);
  const close = () => setOpen(false);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        Edit<span className="unseen"> {wallet.name}</span>
      </button>
      {open && (
        <Dialog title={`Edit ${wallet.name}`} onClose={close}>
          <Settings wallet={wallet} wallets={wallets} close={close} />
        </Dialog>
      )}
    </>
  );
}

function Settings({ wallet, wallets, close }: Props & { close: () => void }) {
  const [name, setName] = useState(wallet.name);
  const [removing, setRemoving] = useState(false);
  const [history, setHistory] = useState<'gone' | 'kept'>('gone');
  const { queryKey } = cryptoQuery;
  const rename = useAccountChange(() => renameWallet(wallet.id, name), queryKey);
  const up = useAccountChange(() => arrangeWallets(moved(-1)), queryKey);
  const down = useAccountChange(() => arrangeWallets(moved(1)), queryKey);
  const remove = useAccountChange(() => removeWallet(wallet.id, history === 'kept'), queryKey);
  const at = wallets.findIndex(({ id }) => id === wallet.id);
  function moved(by: number) {
    const ids = wallets.map(({ id }) => id);
    ids.splice(at, 1);
    return ids.toSpliced(at + by, 0, wallet.id);
  }
  const error = rename.error ?? up.error ?? down.error ?? remove.error;
  const busy = up.isPending || down.isPending;
  const trouble = error && (
    <p className="warning" role="alert">
      <WarningIcon /> {error.message}
    </p>
  );
  if (removing) {
    return (
      <>
        <p>
          The dashboard stops looking at {wallet.name}. Nothing happens to the wallet itself.
        </p>
        <Choice
          legend="What was written down about it"
          name="history"
          value={history}
          onChange={setHistory}
          options={[
            { value: 'gone', label: 'Delete it' },
            { value: 'kept', label: 'Keep it' },
          ]}
          hint={
            history === 'gone'
              ? 'The graph of its value and its risk is deleted too, and cannot be brought back.'
              : 'The address and the graph stay on the server. They are back when you connect the wallet again.'
          }
        />
        {trouble}
        <div className="answers">
          <button
            type="button"
            className="main"
            disabled={remove.isPending}
            onClick={() => remove.mutate(undefined, { onSuccess: close })}
          >
            {remove.isPending ? 'One moment…' : 'Remove the wallet'}
          </button>
          <button type="button" onClick={() => setRemoving(false)}>
            Keep the wallet
          </button>
        </div>
      </>
    );
  }
  return (
    <>
      <form
        className="trade"
        onSubmit={(event) => {
          event.preventDefault();
          rename.mutate(undefined, { onSuccess: close });
        }}
      >
        <label>
          Name
          <input
            type="text"
            value={name}
            required
            maxLength={40}
            autoComplete="off"
            onChange={(event) => setName(event.target.value)}
          />
        </label>
        <div className="answers">
          <button type="submit" className="main" disabled={rename.isPending}>
            {rename.isPending ? 'One moment…' : 'Save the name'}
          </button>
          <button type="button" onClick={close}>
            Close
          </button>
        </div>
      </form>
      {wallets.length > 1 && (
        <div className="answers">
          <button type="button" disabled={busy || at === 0} onClick={() => up.mutate()}>
            Move up
          </button>
          <button
            type="button"
            disabled={busy || at === wallets.length - 1}
            onClick={() => down.mutate()}
          >
            Move down
          </button>
          <p className="muted" role="status">
            Number {at + 1} of {wallets.length}
          </p>
        </div>
      )}
      {trouble}
      {wallet.id === WALLET ? (
        <p className="muted">
          The trading program uses this wallet, so it cannot be removed from the list.
        </p>
      ) : (
        <div>
          <button type="button" onClick={() => setRemoving(true)}>
            Remove this wallet…
          </button>
        </div>
      )}
    </>
  );
}
