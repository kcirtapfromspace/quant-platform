import { useEffect, useState } from 'react';

/** The only thing that this dashboard ever asks of a wallet: which address the person shows it. */
const ASK_FOR_ADDRESSES = 'eth_requestAccounts';

/** What a wallet in the browser offers to a page (EIP-1193), as far as it is used here. */
interface Provider {
  request: (question: { method: typeof ASK_FOR_ADDRESSES }) => Promise<unknown>;
  on?: (event: 'accountsChanged', listener: (addresses: unknown) => void) => void;
  removeListener?: (event: 'accountsChanged', listener: (addresses: unknown) => void) => void;
}

/** A wallet in the browser that has said that it is there (EIP-6963). */
export interface BrowserWallet {
  id: string;
  name: string;
  provider: Provider;
}

interface Announcement {
  info?: { uuid?: unknown; name?: unknown };
  provider?: Provider;
}

const FOUND = 'eip6963:announceProvider';

/** The wallets of this browser, such as Rabby. Finding them asks them nothing. */
export function useBrowserWallets(): BrowserWallet[] {
  const [wallets, setWallets] = useState<BrowserWallet[]>([]);
  useEffect(() => {
    function onFound(event: Event) {
      const { info, provider } = ((event as CustomEvent<Announcement>).detail ??
        {}) as Announcement;
      if (typeof info?.uuid !== 'string' || typeof info.name !== 'string' || !provider) return;
      const wallet = { id: info.uuid, name: info.name.slice(0, 40), provider };
      setWallets((known) =>
        known.some(({ id }) => id === wallet.id) ? known : [...known, wallet],
      );
    }
    window.addEventListener(FOUND, onFound);
    window.dispatchEvent(new Event('eip6963:requestProvider'));
    return () => window.removeEventListener(FOUND, onFound);
  }, []);
  return wallets;
}

const isAddress = (text: unknown): text is string =>
  typeof text === 'string' && /^0x[0-9a-f]{40}$/i.test(text);

export const addressesIn = (answer: unknown): string[] =>
  Array.isArray(answer) ? answer.filter(isAddress) : [];

/** Asks which addresses the person shows this page. The wallet lets them choose or refuse. */
export async function askForAddresses({ name, provider }: BrowserWallet): Promise<string[]> {
  let answer: unknown;
  try {
    answer = await provider.request({ method: ASK_FOR_ADDRESSES });
  } catch (error) {
    const { code } = (error ?? {}) as { code?: unknown };
    if (code === 4001) throw new Error(`You refused it in ${name}.`);
    if (code === -32002) throw new Error(`${name} is already asking you. Open it to answer.`);
    throw new Error(`${name} did not name an address. Unlock it and try again.`);
  }
  const addresses = addressesIn(answer);
  if (addresses.length === 0) throw new Error(`${name} named no address.`);
  return addresses;
}

export const shortAddress = (address: string) => `${address.slice(0, 6)}…${address.slice(-4)}`;
