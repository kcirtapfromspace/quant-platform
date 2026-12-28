import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import {
  addressesIn,
  askForAddresses,
  shortAddress,
  useBrowserWallets,
  type BrowserWallet,
} from '../lib/browserWallets';
import { connectWallet, cryptoQuery, type Wallet } from '../lib/crypto';
import { Dialog } from './Dialog';
import { WarningIcon } from './WarningIcon';

interface Props {
  /** Those that are on the list already. */
  wallets: Wallet[];
}

/** Adds real wallets to look at, one after the other. */
export function ConnectWallet({ wallets }: Props) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className="connect" onClick={() => setOpen(true)}>
        Connect a wallet
      </button>
      {open && (
        <Dialog title="Connect a wallet" onClose={() => setOpen(false)}>
          <Connecting wallets={wallets} close={() => setOpen(false)} />
        </Dialog>
      )}
    </>
  );
}

function Connecting({ wallets, close }: Props & { close: () => void }) {
  const found = useBrowserWallets();
  const [shown, setShown] = useState<{ by: BrowserWallet; addresses: string[] }>();
  const ask = useMutation({
    mutationFn: askForAddresses,
    onSuccess: (addresses, by) => setShown({ by, addresses }),
  });
  // Changing the account in the wallet brings the next address here, without asking again.
  const by = shown?.by;
  useEffect(() => {
    if (!by) return;
    const onChange = (answer: unknown) => {
      const addresses = addressesIn(answer);
      if (addresses.length > 0) setShown({ by, addresses });
    };
    by.provider.on?.('accountsChanged', onChange);
    return () => by.provider.removeListener?.('accountsChanged', onChange);
  }, [by]);
  return (
    <>
      <p>
        To look at only. The dashboard gets the public address, and never asks a wallet to sign,
        send or allow anything.
      </p>
      <h3>From this browser</h3>
      {found.length === 0 ? (
        <p className="muted">No wallet was found in this browser. You can paste an address.</p>
      ) : (
        <div className="answers">
          {found.map((wallet) => (
            <button
              key={wallet.id}
              type="button"
              disabled={ask.isPending}
              onClick={() => ask.mutate(wallet)}
            >
              {ask.isPending && ask.variables === wallet ? `Look at ${wallet.name}…` : wallet.name}
            </button>
          ))}
        </div>
      )}
      {ask.isError && (
        <p className="warning" role="alert">
          <WarningIcon /> {ask.error.message}
        </p>
      )}
      {shown?.addresses.map((address) => (
        <Add key={address} address={address} wallets={wallets} />
      ))}
      {shown && (
        <p>
          <small>
            {shown.by.name} may show only the account that is active in it. For the next one, change
            the account there. If it does not appear here, press {shown.by.name} again.
          </small>
        </p>
      )}
      <h3>Or by its address</h3>
      <Add wallets={wallets} />
      <div className="end">
        <button type="button" onClick={close}>
          Done
        </button>
      </div>
    </>
  );
}

const sameAddress = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();

/** One address with its name. Without an address, there is a field for it. */
function Add({ address, wallets }: { address?: string; wallets: Wallet[] }) {
  const client = useQueryClient();
  const usual = `Wallet ${wallets.length + 1}`;
  const [pasted, setPasted] = useState('');
  const [name, setName] = useState('');
  const connect = useMutation({
    mutationFn: () => connectWallet(address ?? pasted.trim(), name.trim() || usual),
    onSuccess: (news) => {
      client.setQueryData(cryptoQuery.queryKey, news);
      setPasted('');
      setName('');
    },
  });
  const known = address && wallets.find((wallet) => sameAddress(wallet.address, address));
  if (known) {
    return (
      <p role="status">
        {shortAddress(address)} is on the list, as {known.name}.
      </p>
    );
  }
  const newest = connect.data?.wallets.at(-1);
  return (
    <form
      className="trade"
      aria-label={address ? `Add ${shortAddress(address)}` : 'Add an address'}
      onSubmit={(event) => {
        event.preventDefault();
        connect.mutate();
      }}
    >
      {address ? (
        <p>
          <span className="address">{shortAddress(address)}</span>
        </p>
      ) : (
        <label>
          Address
          <input
            type="text"
            value={pasted}
            required
            autoComplete="off"
            spellCheck={false}
            placeholder="0x…"
            onChange={(event) => {
              setPasted(event.target.value);
              connect.reset();
            }}
          />
          <small>42 characters. Never paste a private key or a recovery phrase.</small>
        </label>
      )}
      <label>
        Name
        <input
          type="text"
          value={name}
          maxLength={40}
          autoComplete="off"
          placeholder={usual}
          onChange={(event) => setName(event.target.value)}
        />
      </label>
      <div role="status">
        {connect.isError && (
          <span className="warning">
            <WarningIcon /> {connect.error.message}
          </span>
        )}
        {connect.isSuccess && newest && `${newest.name} is on the list.`}
      </div>
      <div className="answers">
        <button type="submit" className="main" disabled={connect.isPending}>
          {connect.isPending ? 'One moment…' : 'Add this wallet'}
        </button>
      </div>
    </form>
  );
}
