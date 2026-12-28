import { useQueryClient } from '@tanstack/react-query';
import { useLayoutEffect, useRef, type ReactNode } from 'react';
import { PLAY, REAL, together, WALLET, type Account, type Accounts } from '../lib/accounts';
import { balancesQuery, FIRST_RANGE } from '../lib/balances';
import { shortAddress } from '../lib/browserWallets';
import { money } from '../lib/format';
import { cryptoPath } from '../pages';

interface Props {
  accounts: Accounts;
  /** The key of an account, or of all accounts of a kind. */
  chosen: string;
  /** The coin on show, which stays when another account is chosen. */
  symbol?: string;
  children: ReactNode;
}

/** All accounts with their values, real money apart from play money. */
export function AccountList({ accounts: { real, play }, chosen, symbol, children }: Props) {
  const client = useQueryClient();
  const list = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    const nav = list.current!;
    const current = nav.querySelector<HTMLElement>('[aria-current]');
    // On a phone it is one line, and the chosen one can be out of sight.
    if (current) nav.scrollLeft = current.offsetLeft - (nav.clientWidth - current.offsetWidth) / 2;
  }, [chosen]);
  const card = (key: string, name: string, value: number | null, more?: string) => (
    <li key={key}>
      <a
        href={cryptoPath(key, symbol)}
        aria-current={key === chosen ? 'page' : undefined}
        onPointerEnter={() => void client.prefetchQuery(balancesQuery(key, FIRST_RANGE))}
      >
        <span className="name">{name}</span>
        <span className="worth">{value === null ? '–' : money(value)}</span>
        {more && <span className="more">{more}</span>}
      </a>
    </li>
  );
  const all = (key: string, name: string, accounts: Account[]) =>
    accounts.length > 1 && card(key, name, together(accounts).value, `${accounts.length} accounts`);
  return (
    <nav className="accounts" aria-label="Accounts" ref={list}>
      <section>
        <h2>Real money</h2>
        <ul>
          {all(REAL, 'All wallets', real)}
          {real.map(({ key, name, value, wallet }) =>
            card(
              key,
              name,
              value,
              shortAddress(wallet!.address) + (key === WALLET ? ', used by the program' : ''),
            ),
          )}
          <li>{children}</li>
        </ul>
      </section>
      <section>
        <h2>Play money</h2>
        <ul>
          {all(PLAY, 'All play money', play)}
          {play.map(({ key, name, value, off, strategy }) =>
            card(key, name, value, off ?? (strategy?.stopped ? 'Stopped' : undefined)),
          )}
        </ul>
      </section>
    </nav>
  );
}
