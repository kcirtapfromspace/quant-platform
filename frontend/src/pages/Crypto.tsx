import {
  useMutation,
  useQuery,
  useQueryClient,
  useSuspenseQuery,
} from '@tanstack/react-query';
import { useEffect, useState, type ReactNode } from 'react';
import { AccountList } from '../components/AccountList';
import { BalanceChart } from '../components/BalanceChart';
import { Change } from '../components/Change';
import { Choice } from '../components/Choice';
import { CoinChart, type Plan } from '../components/CoinChart';
import { ConfirmButton } from '../components/ConfirmButton';
import { ConnectWallet } from '../components/ConnectWallet';
import { DataTable, type Column } from '../components/DataTable';
import { Gain } from '../components/Gain';
import { readTarget, StopCell, TargetCell } from '../components/Guards';
import { MomentNotice } from '../components/Moments';
import { OrderBook } from '../components/OrderBook';
import { CashButton, State, Switch } from '../components/Running';
import { Section } from '../components/Section';
import { Tabs } from '../components/Tabs';
import { DydxForm, GmxForm, hasStop, newDraft, stopOf } from '../components/TradeForm';
import { WalletMoments } from '../components/WalletMoments';
import { WalletPositions } from '../components/WalletPositions';
import { WalletSettings } from '../components/WalletSettings';
import { WalletSwitch, WalletTrader } from '../components/WalletTrader';
import { WarningIcon } from '../components/WarningIcon';
import {
  accountsOf,
  DYDX,
  GMX,
  ordersOf,
  PLAY,
  positionsOf,
  REAL,
  together,
  tradesOf,
  usualAccount,
  WALLET,
  type Account,
  type Order,
  type Position,
  type Trade,
} from '../lib/accounts';
import { stopsQuery } from '../lib/balances';
import { shortAddress } from '../lib/browserWallets';
import {
  closePosition,
  cryptoQuery,
  strategyTradesQuery,
  type Coin,
  type Crypto,
  type Holding,
  type Wallet,
} from '../lib/crypto';
import {
  closeDydx,
  dydxQuery,
  dydxToCash,
  middleOf,
  type Dydx,
  type DydxMarket,
} from '../lib/dydx';
import { change, count, gain, moment, money, price, score, sentence } from '../lib/format';
import type { Happening } from '../lib/marks';
import { useRoute } from '../lib/router';
import { coinPath, coinStrategyPath, cryptoPath, cryptoPlace } from '.';

const CHART = 'chart';

/** What the page shows: one account, or all of a kind together. */
interface Chosen {
  key: string;
  name: string;
  real: boolean;
  accounts: Account[];
}

export default function CryptoPage() {
  const { path } = useRoute();
  const { data: crypto } = useSuspenseQuery(cryptoQuery);
  // Every other account can be shown without it.
  const { data: dydx } = useQuery(dydxQuery);
  const accounts = accountsOf(crypto, dydx);
  const place = cryptoPlace(path);
  const [firstCoin] = useState(place.symbol);
  useEffect(() => {
    // A link to a coin, as in the alerts, is about its chart.
    if (firstCoin) document.getElementById(CHART)?.scrollIntoView();
  }, [firstCoin]);
  if (accounts.real.length + accounts.play.length === 0) {
    return (
      <>
        <title>Crypto – Quant</title>
        <h1>Crypto</h1>
        <p>This server has no paper account for crypto.</p>
      </>
    );
  }
  const key = place.account ?? usualAccount(crypto);
  const one = [...accounts.real, ...accounts.play].find((account) => account.key === key);
  const chosen: Chosen | undefined = one
    ? { ...one, accounts: [one] }
    : key === REAL
      ? { key, name: 'All wallets', real: true, accounts: accounts.real }
      : key === PLAY
        ? { key, name: 'All play money', real: false, accounts: accounts.play }
        : undefined;
  const wallets = accounts.real.flatMap(({ wallet }) => wallet ?? []);
  return (
    <div className="crypto">
      <AccountList accounts={accounts} chosen={key} symbol={place.symbol}>
        <ConnectWallet wallets={wallets} />
      </AccountList>
      <div className="account">
        {chosen ? (
          <Money
            chosen={chosen}
            wallets={wallets}
            symbol={place.symbol}
            crypto={crypto}
            dydx={dydx}
          />
        ) : (
          <>
            <title>Crypto – Quant</title>
            <h1>There is no account at this address</h1>
            <p>It can have been removed. Choose one from the list.</p>
          </>
        )}
      </div>
    </div>
  );
}

interface MoneyProps {
  chosen: Chosen;
  wallets: Wallet[];
  symbol?: string;
  crypto: Crypto;
  dydx?: Dydx;
}

function Money({ chosen, wallets, symbol, crypto, dydx }: MoneyProps) {
  const { name, real, accounts } = chosen;
  // The chart can do without the past of a stop.
  const { data: steps } = useQuery(stopsQuery);
  const { data: records } = useQuery(strategyTradesQuery);
  const positions = positionsOf(accounts, crypto, dydx, steps);
  const trades = tradesOf(accounts, crypto, dydx, records);
  const orders = ordersOf(accounts, crypto, records);
  const trader = accounts.some((account) => account.key === WALLET) ? crypto.trader : null;
  const tabs = [
    {
      name: 'Positions',
      content: (
        <>
          <Positions positions={positions} several={accounts.length > 1} />
          {trader && (
            <div id="on-gmx">
              <WalletPositions trader={trader} />
            </div>
          )}
        </>
      ),
    },
    ...(real ? [{ name: 'Tokens', content: <Tokens accounts={accounts} /> }] : []),
    {
      name: 'History',
      content: (
        <History chosen={chosen} trades={trades} orders={orders}>
          {trader?.report?.moments && <WalletMoments moments={trader.report.moments} />}
        </History>
      ),
    },
  ];
  return (
    <>
      <title>{`${symbol ? `${symbol}, ${name}` : name} – Quant`}</title>
      <Head chosen={chosen} wallets={wallets} crypto={crypto} dydx={dydx} />
      <Tabs label={`What is in ${name}`} tabs={tabs} />
      <CoinDesk
        key={chosen.key}
        chosen={chosen}
        symbol={symbol}
        crypto={crypto}
        dydx={dydx}
        positions={positions}
        trades={trades}
        orders={real ? orders : []}
      />
      {trader && (
        <section>
          <h2>The program that trades {accounts.length > 1 ? crypto.wallet?.name : 'this wallet'}</h2>
          <WalletTrader trader={trader} />
        </section>
      )}
    </>
  );
}

// ── What it is worth ──────────────────────────────────────────────────────────

type HeadProps = Pick<MoneyProps, 'chosen' | 'wallets' | 'crypto' | 'dydx'>;

function Head({ chosen, wallets, crypto, dydx }: HeadProps) {
  const { key, name, real, accounts } = chosen;
  const now = together(accounts);
  const [one] = accounts;
  const wallet = accounts.length === 1 ? one!.wallet : undefined;
  const strategy = accounts.length === 1 ? one!.strategy : undefined;
  const showsDydx = accounts.some((account) => account.key === DYDX);
  const showsGmx = accounts.some((account) => account.key !== DYDX);
  return (
    <header className="head">
      {/* It ends soon, and is for the wallet too. */}
      <MomentNotice crypto={crypto} />
      <div className="quote">
        <h1>{name}</h1>
        <span className={real ? 'kind real' : 'kind'}>{real ? 'Real money' : 'Play money'}</span>
        {wallet && <Address key={key} of={wallet.address} />}
      </div>
      <p className="value">{now.value === null ? 'Not known yet' : money(now.value)}</p>
      {!real && now.value !== null && (
        <p className="muted">
          {money(accounts.reduce((sum, { worth }) => sum + (worth?.cash ?? 0), 0))} of it is cash.
        </p>
      )}
      {real && <Missing accounts={accounts} />}
      {showsGmx && !real && <Problem of={crypto} from="GMX" />}
      {accounts.map(({ wallet }) => wallet && <WalletProblem key={wallet.id} of={wallet} />)}
      {key === DYDX && <DydxRules off={Boolean(one!.off)} />}
      {showsDydx && dydx?.active && <DydxProblem view={dydx} />}
      <div className="answers" key={key}>
        {key === WALLET && crypto.trader && <WalletSwitch trader={crypto.trader} />}
        {wallet && <WalletSettings wallet={wallet} wallets={wallets} />}
        {key === PLAY && crypto.active && <CashButton crypto={crypto} />}
        {showsDydx && dydx && dydx.positions.length > 0 && (
          <DydxCashButton view={dydx} alone={key === DYDX} />
        )}
        {strategy && <Switch strategy={strategy} />}
      </div>
      {strategy && (
        <p className="muted">
          <State of={strategy} />.{' '}
          <a href={coinStrategyPath(strategy.key)}>Its rule and its results</a>
        </p>
      )}
      <Section subject={key} loading="Loading what it was worth…">
        <BalanceChart of={key} name={name} now={now} coins={real} />
      </Section>
    </header>
  );
}

function Address({ of }: { of: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <span className="muted">
      <span className="address" title={of}>
        {shortAddress(of)}
      </span>{' '}
      <button
        type="button"
        className="quiet"
        onClick={() => navigator.clipboard.writeText(of).then(() => setCopied(true))}
        onBlur={() => setCopied(false)}
      >
        {copied ? 'Copied' : 'Copy'}
        <span className="unseen"> the address</span>
      </button>
    </span>
  );
}

const listed = new Intl.ListFormat('en', { type: 'conjunction' });

/** The networks that are not in the value, so that nobody takes it for everything. */
function Missing({ accounts }: { accounts: Account[] }) {
  const networks = accounts.flatMap(({ wallet }) => wallet?.networks ?? []);
  const namesOf = (state: string) => [
    ...new Set(networks.filter((network) => network.state === state).map(({ name }) => name)),
  ];
  const [silent, off, counted] = [namesOf('silent'), namesOf('off'), namesOf('counted')];
  if (silent.length + off.length === 0) return null;
  return (
    <p className={silent.length ? 'warning' : 'muted'}>
      {silent.length > 0 && <WarningIcon />} Not everything: this counts {listed.format(counted)}{' '}
      only.
      {silent.length > 0 && ` ${listed.format(silent)} does not answer now.`}
      {off.length > 0 &&
        ` ${listed.format(off)} ${off.length > 1 ? 'are' : 'is'} not switched on.`}
    </p>
  );
}

function WalletProblem({ of: { name, problem, updated_at } }: { of: Wallet }) {
  if (!problem) return updated_at ? null : <p className="muted">Asking about {name}…</p>;
  return (
    <p className="warning">
      <WarningIcon /> {name}: {problem}.{' '}
      {updated_at ? `These values are from ${moment(updated_at)}.` : 'There are no values yet.'}
    </p>
  );
}

function Problem({ of, from }: { of: Crypto; from: string }) {
  if (!of.problem) return of.account || !of.active ? null : <p className="muted">Asking {from}…</p>;
  return (
    <p className="warning">
      <WarningIcon />{' '}
      {of.updated_at
        ? `These values are from ${moment(of.updated_at)}, and can be wrong now. `
        : 'There are no values yet. '}
      {of.problem}.
    </p>
  );
}

function DydxRules({ off }: { off: boolean }) {
  return (
    <>
      <p>
        This is play money. dYdX’s perpetuals are not open to people in the United States, so this
        page only reads dYdX’s public prices. It has no way to send an order there.
      </p>
      {off && (
        <p className="warning">
          <WarningIcon /> The account at dYdX’s prices is switched off. It asks dYdX directly,
          without the gateway that other crypto traffic can use, so it starts only when this server
          is set to allow that: <code>DYDX_MARKET_DATA=direct</code>.
        </p>
      )}
    </>
  );
}

function DydxProblem({ view }: { view: Dydx }) {
  const { problem, account, updated_at, blocked, positions } = view;
  const stuck = positions.filter((position) => position.stuck);
  return (
    <>
      {!problem && !account && <p className="muted">Asking dYdX…</p>}
      {problem && (
        <p className="warning" role="alert">
          <WarningIcon /> {problem}.{' '}
          {updated_at
            ? `These values are from ${moment(updated_at)}, and can be wrong now.`
            : 'There are no values yet.'}{' '}
          {blocked && 'Nothing can be opened or closed, and stops do not work.'}
        </p>
      )}
      {stuck.map(({ id, symbol, side }) => (
        <p key={id} className="warning" role="alert">
          <WarningIcon /> The stop of {symbol} {side} is reached, but dYdX’s order book has too few
          orders to close it. It tries again every few seconds.
        </p>
      ))}
    </>
  );
}

function DydxCashButton({ view, alone }: { view: Dydx; alone: boolean }) {
  const names = view.positions.map(({ symbol, side }) => `${symbol} ${side}`).join(', ');
  return (
    <ConfirmButton
      label={alone ? 'Everything to cash' : 'Close all at dYdX’s prices'}
      question="Close all positions of this account?"
      confirm="Close them all"
      cancel="Keep them"
      act={dydxToCash}
      shownBy={dydxQuery.queryKey}
    >
      <p>
        This closes {names} at dYdX’s prices of this moment. It is play money. The accounts at GMX’s
        prices stay as they are.
      </p>
    </ConfirmButton>
  );
}

// ── What is in it ─────────────────────────────────────────────────────────────

function Positions({ positions, several }: { positions: Position[]; several: boolean }) {
  if (positions.length === 0) return <p>No open positions.</p>;
  return (
    <DataTable
      caption="Open positions"
      rows={positions}
      columns={several ? [accountColumn(), ...positionColumns] : positionColumns}
      rowKey={(position) => position.key}
      sortedBy={{ label: 'Size', descending: true }}
    />
  );
}

/** Which account a row is of, where there are several. */
const accountColumn = <Row extends { account: Account }>(): Column<Row> => ({
  label: 'Account',
  value: ({ account }) => account.name,
  show: ({ account }) => <a href={cryptoPath(account.key)}>{account.short}</a>,
});

function CoinLink({ symbol, account }: { symbol: string; account: Account }) {
  return (
    <a className="ticker" href={coinPath(symbol, account.key)}>
      {symbol}
    </a>
  );
}

const leverageOf = (value: number) => `${count(Math.round(value * 10) / 10)}×`;

const positionColumns: Column<Position>[] = [
  { label: 'Coin', value: (p) => p.symbol, show: (p) => <CoinLink {...p} /> },
  {
    label: 'Direction',
    value: (p) => p.side,
    show: (p) =>
      p.leverage === null ? sentence(p.side) : `${sentence(p.side)}, ${leverageOf(p.leverage)}`,
  },
  { label: 'Size', numeric: true, value: (p) => p.size, show: (p) => money(p.size) },
  {
    label: 'Entry',
    numeric: true,
    value: (p) => p.entry,
    show: (p) => (
      <>
        {price(p.entry)}
        <small className="below">now {price(p.price)}</small>
      </>
    ),
  },
  { label: 'Gain', numeric: true, value: (p) => p.gain, show: (p) => <Gain value={p.gain} /> },
  {
    label: 'Stop',
    value: (p) => p.stops[0]?.price ?? null,
    show: (p) => <StopCell of={p} />,
  },
  {
    label: 'Target',
    value: (p) => p.targets[0]?.from ?? null,
    show: (p) => <TargetCell of={p} />,
  },
  {
    label: 'Exchange’s limit',
    numeric: true,
    value: (p) => p.limit,
    show: (p) =>
      p.limit === null ? (
        '–'
      ) : (
        <>
          {price(p.limit)}
          <small className="below">{change(p.limit / p.price - 1)}</small>
        </>
      ),
  },
  {
    label: 'Close',
    show: (p) =>
      p.hand ? (
        <CloseButton position={p} hand={p.hand} />
      ) : p.listed ? (
        <a href="#on-gmx">
          Change<span className="unseen">{` ${p.symbol} ${p.side} on GMX`}</span>
        </a>
      ) : null,
  },
];

interface CloseProps {
  position: Position;
  hand: NonNullable<Position['hand']>;
}

function CloseButton({ position, hand }: CloseProps) {
  const client = useQueryClient();
  const close = useMutation({
    mutationFn: async () => {
      if (hand.at === 'gmx') {
        client.setQueryData(cryptoQuery.queryKey, await closePosition(hand.of.id));
      } else {
        client.setQueryData(dydxQuery.queryKey, await closeDydx(hand.of.id));
      }
    },
  });
  return (
    <>
      <button type="button" disabled={close.isPending} onClick={() => close.mutate()}>
        {close.isPending ? 'Closing…' : 'Close'}
        <span className="unseen">{` ${position.symbol} ${position.side}, ${position.account.short}`}</span>
      </button>
      {close.isError && <span className="warning" role="alert">{` ${close.error.message}`}</span>}
    </>
  );
}

type Token = Holding & { account: Account; on: string };

function Tokens({ accounts }: { accounts: Account[] }) {
  const tokens = accounts.flatMap((account) =>
    account.wallet!.holdings.map((holding): Token => {
      const network = account.wallet!.networks.find(({ key }) => key === holding.network);
      return { ...holding, account, on: network?.name ?? holding.network };
    }),
  );
  const waiting = accounts.reduce((sum, { wallet }) => sum + wallet!.waiting, 0);
  return (
    <>
      {tokens.length === 0 ? (
        <p>None of the tokens that are counted here.</p>
      ) : (
        <DataTable
          caption="Tokens"
          rows={tokens}
          columns={accounts.length > 1 ? [accountColumn(), ...tokenColumns] : tokenColumns}
          rowKey={({ account, on, symbol }) => `${account.key} ${on} ${symbol}`}
          sortedBy={{ label: 'Value', descending: true }}
        />
      )}
      {waiting > 0 && (
        <p>GMX keeps {money(waiting)} more for orders that it has not carried out yet.</p>
      )}
      <p className="muted">
        This counts ETH and a fixed list of well-known tokens. Other tokens, NFTs and deposits in
        other apps are not counted. Prices are GMX’s.
      </p>
    </>
  );
}

const tokenColumns: Column<Token>[] = [
  { label: 'Token', value: (t) => t.symbol, show: (t) => <strong>{t.symbol}</strong> },
  { label: 'Network', value: (t) => t.on, show: (t) => t.on },
  { label: 'Price', numeric: true, value: (t) => t.price, show: (t) => tokenPrice(t.price) },
  {
    label: 'In 24 hours',
    numeric: true,
    value: (t) => t.day_change,
    show: (t) => <Change value={t.day_change} />,
  },
  { label: 'Amount', numeric: true, value: (t) => t.amount, show: (t) => amountOf(t.amount) },
  { label: 'Value', numeric: true, value: (t) => t.value, show: (t) => money(t.value) },
];

/** Some tokens cost less than a cent. */
const tokenPrice = (value: number) =>
  value >= 1 ? money(value) : `$${Number(value.toPrecision(4))}`;
const amountOf = (value: number) => count(Number(value.toPrecision(6)));

// ── What is over ──────────────────────────────────────────────────────────────

interface HistoryProps {
  chosen: Chosen;
  trades: Trade[];
  orders: Order[];
  children: ReactNode;
}

function History({ chosen: { key, accounts }, trades, orders, children }: HistoryProps) {
  const several = accounts.length > 1;
  const onlyLooked = accounts.some((account) => account.real && account.key !== WALLET);
  return (
    <>
      {trades.length + orders.length === 0 && !children && <p>Nothing was traded here yet.</p>}
      {trades.length > 0 && (
        <>
          <h3>Closed positions</h3>
          {key === DYDX && <Score trades={trades} />}
          <DataTable
            caption="Closed positions"
            rows={trades}
            columns={several ? [accountColumn(), ...tradeColumns] : tradeColumns}
            rowKey={(trade) => trade.key}
            sortedBy={{ label: 'Closed', descending: true }}
          />
        </>
      )}
      {children}
      {orders.length > 0 && (
        <>
          <h3>Orders</h3>
          <DataTable
            caption="Orders"
            rows={orders}
            columns={several ? [accountColumn(), ...orderColumns] : orderColumns}
            rowKey={(order) => order.key}
            sortedBy={{ label: 'Traded', descending: true }}
          />
        </>
      )}
      {onlyLooked && (
        <p className="muted">
          What a connected wallet has traded is not read. Its value and its risk are written down
          from the moment it was connected.
        </p>
      )}
    </>
  );
}

function Score({ trades }: { trades: Trade[] }) {
  const results = trades.flatMap(({ result }) => result ?? []);
  if (results.length === 0) return null;
  const mean = results.reduce((sum, result) => sum + result, 0) / results.length;
  return (
    <p>
      A result of −1 lost what was at risk, and +3 gained three times as much. On average these
      brought {score(mean)}, after all costs.
    </p>
  );
}

const closers: Record<Trade['closedBy'], ReactNode> = {
  person: 'You',
  stop: 'The stop',
  target: 'The target',
  rule: 'The rule',
  gmx: <span className="warning">GMX, too little left</span>,
  dydx: <span className="warning">dYdX, too little left</span>,
};

const tradeColumns: Column<Trade>[] = [
  { label: 'Closed', value: (t) => t.closedAt, show: (t) => moment(t.closedAt) },
  { label: 'Coin', value: (t) => t.symbol, show: (t) => <CoinLink {...t} /> },
  { label: 'Direction', value: (t) => t.side, show: (t) => sentence(t.side) },
  { label: 'Size', numeric: true, value: (t) => t.size, show: (t) => money(t.size) },
  { label: 'Entry', numeric: true, value: (t) => t.entry, show: (t) => price(t.entry) },
  { label: 'Exit', numeric: true, value: (t) => t.exit, show: (t) => price(t.exit) },
  { label: 'Gain', numeric: true, value: (t) => t.gain, show: (t) => <Gain value={t.gain} /> },
  {
    label: 'Result',
    numeric: true,
    value: (t) => t.result,
    show: (t) => (t.result === null ? '–' : score(t.result)),
  },
  { label: 'Closed by', value: (t) => t.closedBy, show: (t) => closers[t.closedBy] },
  { label: 'Fees', numeric: true, value: (t) => t.fees, show: (t) => money(t.fees) },
  { label: 'Funding', numeric: true, value: (t) => -t.costs, show: (t) => gain(-t.costs) },
];

const orderColumns: Column<Order>[] = [
  { label: 'Traded', value: (o) => o.at, show: (o) => moment(o.at) },
  { label: 'Coin', value: (o) => o.symbol, show: (o) => <CoinLink {...o} /> },
  {
    label: 'Order',
    value: (o) => o.size,
    show: (o) => `${o.size > 0 ? 'Bought' : 'Sold'} ${money(Math.abs(o.size))}`,
  },
  { label: 'Price', numeric: true, value: (o) => o.price, show: (o) => price(o.price) },
  { label: 'Fee', numeric: true, value: (o) => o.fee, show: (o) => money(o.fee) },
  {
    label: 'Network fee',
    numeric: true,
    value: (o) => o.networkFee,
    show: (o) => (o.networkFee === null ? '–' : money(o.networkFee)),
  },
  {
    label: 'Proof',
    show: (o) =>
      o.hash ? (
        <a href={`https://arbiscan.io/tx/${o.hash}`} target="_blank" rel="noreferrer">
          Arbiscan
        </a>
      ) : null,
  },
];

// ── One coin ──────────────────────────────────────────────────────────────────

interface DeskProps {
  chosen: Chosen;
  symbol?: string;
  crypto: Crypto;
  dydx?: Dydx;
  positions: Position[];
  trades: Trade[];
  /** Of real money. */
  orders: Order[];
}

/** The chart of a coin with everything that the chosen accounts have of it, and the trade form. */
function CoinDesk({ chosen, crypto, dydx, positions, trades, orders, ...props }: DeskProps) {
  const [exchange, setExchange] = useState<'gmx' | 'dydx'>(chosen.key === DYDX ? 'dydx' : 'gmx');
  const [draft, setDraft] = useState(newDraft);
  const markets = dydx?.markets ?? [];
  const symbols = [...new Set([...crypto.coins, ...markets].map(({ symbol }) => symbol))];
  const symbol =
    props.symbol ?? symbols.find((one) => positions.some((p) => p.symbol === one)) ?? symbols[0];
  const coin = crypto.coins.find((one) => one.symbol === symbol);
  const market = markets.find((one) => one.symbol === symbol);
  if (!symbol) return null;
  if (!coin && !market) {
    return (
      <section id={CHART}>
        <h2>{symbol} cannot be traded here</h2>
        <p>
          <a href={cryptoPath(chosen.key)}>Open the coins that can</a>
        </p>
      </section>
    );
  }
  const atDydx = market && (exchange === 'dydx' || !coin);
  const now = atDydx ? market.price : coin!.price;
  const mine = positions.filter((p) => p.symbol === symbol);
  const forms = [
    ...(coin && crypto.account && chosen.key !== DYDX ? (['gmx'] as const) : []),
    ...(market && dydx?.account && chosen.key !== GMX ? (['dydx'] as const) : []),
  ];
  const byHand = !chosen.real && [PLAY, GMX, DYDX].includes(chosen.key) && forms.length > 0;
  const stop = atDydx || hasStop(draft, market?.normal_day) ? stopOf(draft, now, market?.normal_day) : 0;
  const target = readTarget(draft.target, draft.side, now).wish;
  // The form suggests a stop by itself. The chart shows only what a person has chosen.
  const plan: Plan | undefined = byHand && draft !== newDraft
    ? { side: draft.side, stop: stop || undefined, target: target && [target.from, target.to] }
    : undefined;
  const shared = {
    symbol,
    draft,
    onDraft: setDraft,
    now,
    normalDay: market?.normal_day,
    exchange: forms.length > 1 && (
      <Choice
        legend="At the prices of"
        name="exchange"
        value={exchange}
        onChange={setExchange}
        options={[
          { value: 'gmx', label: 'GMX' },
          { value: 'dydx', label: 'dYdX' },
        ]}
        hint={
          exchange === 'gmx'
            ? 'You say how much you put in. A stop is up to you.'
            : 'You say what you may lose at the stop. Without a stop nothing opens.'
        }
      />
    ),
  };
  const swaps = orders
    .filter((order) => order.symbol === symbol)
    .map(
      (order): Happening => ({
        kind: order.size > 0 ? 'entry' : 'exit',
        name: `${order.account.short} ${order.size > 0 ? 'bought' : 'sold'}`,
        at: order.at,
        price: order.price,
      }),
    );
  return (
    <section id={CHART} className="coin">
      <CoinHead
        chosen={chosen}
        symbol={symbol}
        symbols={symbols}
        coin={atDydx ? undefined : coin}
        market={atDydx ? market : undefined}
      />
      <div className="desk">
        <article>
          <CoinChart
            key={symbol}
            symbol={symbol}
            from={atDydx ? { dydx: market } : { gmx: coin! }}
            positions={mine}
            trades={trades.filter((trade) => trade.symbol === symbol)}
            swaps={swaps}
            plan={plan}
          />
        </article>
        {byHand &&
          (atDydx && dydx?.account ? (
            <DydxForm
              key={`dydx ${symbol}`}
              {...shared}
              market={market}
              view={dydx}
              cash={dydx.account.cash}
            />
          ) : (
            coin &&
            crypto.account && (
              <GmxForm
                key={`gmx ${symbol}`}
                {...shared}
                coin={coin}
                crypto={crypto}
                cash={crypto.account.cash}
              />
            )
          ))}
      </div>
      {atDydx && <OrderBook market={market} />}
    </section>
  );
}

interface CoinHeadProps {
  chosen: Chosen;
  symbol: string;
  symbols: string[];
  /** One of the two, whose prices are shown. */
  coin?: Coin;
  market?: DydxMarket;
}

function CoinHead({ chosen, symbol, symbols, coin, market }: CoinHeadProps) {
  const from = (coin ?? market)!;
  return (
    <>
      <div className="quote">
        <h2>{symbol}</h2>
        <p className="last">
          {money(from.price)} <Change value={from.day_change} />
        </p>
        <p className="muted">{market ? 'in 24 hours, on dYdX' : 'since midnight UTC, on GMX'}</p>
        <nav className="choices" aria-label="Coins">
          {symbols.map((one) => (
            <a
              key={one}
              href={coinPath(one, chosen.key)}
              aria-current={one === symbol ? 'page' : undefined}
            >
              {one}
            </a>
          ))}
        </nav>
      </div>
      {market && <DydxPrices market={market} />}
    </>
  );
}

function DydxPrices({ market }: { market: DydxMarket }) {
  const { price: oracle, bid, ask, funding } = market;
  const book = middleOf(market) / oracle - 1;
  /** Without a sign: the words around it tell the direction. */
  const percent = (value: number) => change(Math.abs(value)).replace('+', '');
  return (
    <p className="muted">
      Buy at {price(ask)}, sell at {price(bid)}. The order book is {percent(book)}{' '}
      {book < 0 ? 'below' : 'above'} the oracle’s price, which is the large one here, and the one
      that stops go by. {funding < 0 ? 'Shorts pay longs' : 'Longs pay shorts'}{' '}
      {percent(funding * 24)} of the size a day.
    </p>
  );
}
