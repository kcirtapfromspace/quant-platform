import {
  keepPreviousData,
  useMutation,
  useQuery,
  useQueryClient,
  useSuspenseQuery,
} from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { Change } from '../components/Change';
import { DataTable, type Column } from '../components/DataTable';
import { Gain } from '../components/Gain';
import { MomentNotice } from '../components/Moments';
import PriceChart from '../components/PriceChart';
import { Running } from '../components/Running';
import { Section } from '../components/Section';
import { WalletTrader } from '../components/WalletTrader';
import { WarningIcon } from '../components/WarningIcon';
import {
  closePosition,
  coinHistoryQuery,
  cryptoQuery,
  openPosition,
  previewQuery,
  type Coin,
  type Crypto,
  type CryptoPosition,
  type CryptoTrade,
  type Side,
  type Trader,
  type Wallet,
  type Wish,
} from '../lib/crypto';
import { change, count, gain, moment, money, price, sentence, share } from '../lib/format';
import type { Bar } from '../lib/queries';
import { useRoute } from '../lib/router';
import { COIN_STRATEGIES, coinAt, coinPath } from '.';

export default function CryptoPage() {
  const { path } = useRoute();
  const { data: crypto } = useSuspenseQuery(cryptoQuery);
  const { account, coins } = crypto;
  if (!crypto.active || !account) {
    return (
      <>
        <title>Crypto – Quant</title>
        <h1>Crypto</h1>
        {crypto.active ? (
          <Problem crypto={crypto} />
        ) : (
          <p>This server has no paper account for crypto.</p>
        )}
      </>
    );
  }
  const chosen = coinAt(path);
  const coin = chosen ? coins.find(({ symbol }) => symbol === chosen) : coins[0];
  if (!coin) {
    return (
      <>
        <title>Crypto – Quant</title>
        <h1>{chosen} cannot be traded here</h1>
        <p>
          <a href="/crypto">Open the coins that can</a>
        </p>
      </>
    );
  }
  return (
    <>
      <title>{`${coin.symbol} – Quant`}</title>
      <Problem crypto={crypto} />
      <MomentNotice crypto={crypto} />
      <div className="desk">
        <article>
          <CoinHeader coin={coin} coins={coins} />
          <Section subject={coin.symbol} loading={`Loading ${coin.symbol}…`}>
            <CoinChart coin={coin} />
          </Section>
        </article>
        <TradeForm key={coin.symbol} coin={coin} crypto={crypto} cash={account.cash} />
      </div>
      {crypto.wallet && crypto.trader && (
        <RealWallet wallet={crypto.wallet} trader={crypto.trader} />
      )}
      {crypto.strategies.length > 0 && (
        <section>
          <h2>Strategies that trade on their own</h2>
          <Running crypto={crypto} />
          <p>
            <a href={COIN_STRATEGIES}>See how they did since 2017</a>
          </p>
        </section>
      )}
      <section>
        <h2>Your paper account for crypto</h2>
        <Worth account={account} />
        <Positions positions={crypto.positions} />
      </section>
      {crypto.trades.length > 0 && (
        <section>
          <h2>Closed positions</h2>
          <DataTable
            caption="Closed positions"
            rows={crypto.trades}
            columns={tradeColumns}
            rowKey={(trade) => trade.id}
            sortedBy={{ label: 'Closed', descending: true }}
          />
        </section>
      )}
      {crypto.wallet && !crypto.trader && <RealWallet wallet={crypto.wallet} />}
    </>
  );
}

function Problem({ crypto }: { crypto: Crypto }) {
  if (!crypto.problem) return crypto.account ? null : <p className="muted">Asking GMX…</p>;
  return (
    <p className="warning">
      <WarningIcon />{' '}
      {crypto.updated_at
        ? `These values are from ${moment(crypto.updated_at)}, and can be wrong now. `
        : 'There are no values yet. '}
      {crypto.problem}.
    </p>
  );
}

function CoinHeader({ coin, coins }: { coin: Coin; coins: Coin[] }) {
  return (
    <div className="quote">
      <h1>{coin.symbol}</h1>
      <p className="last">
        {money(coin.price)} <Change value={coin.day_change} />
      </p>
      <p className="muted">since midnight UTC, on GMX</p>
      <nav className="choices" aria-label="Coins">
        {coins.map(({ symbol }) => (
          <a
            key={symbol}
            href={coinPath(symbol)}
            aria-current={symbol === coin.symbol ? 'page' : undefined}
          >
            {symbol}
          </a>
        ))}
      </nav>
    </div>
  );
}

function CoinChart({ coin }: { coin: Coin }) {
  const { data: days } = useSuspenseQuery(coinHistoryQuery(coin.symbol));
  const [finished, setFinished] = useState({ days, bars: days.slice(0, -1) });
  if (finished.days !== days) setFinished({ days, bars: days.slice(0, -1) });
  const last = days.at(-1);
  if (!last || finished.bars.length === 0) return <p>There are no earlier prices for this coin.</p>;
  const today: Bar = {
    ...last,
    high: Math.max(last.high, coin.price),
    low: Math.min(last.low, coin.price),
    close: coin.price,
  };
  return <PriceChart symbol={coin.symbol} bars={finished.bars} today={today} volume={false} />;
}

// ── A new position ────────────────────────────────────────────────────────────

const sides: { side: Side; hint: string }[] = [
  { side: 'long', hint: 'Gains when the price rises.' },
  { side: 'short', hint: 'Gains when the price falls.' },
];

/** The value once it has stayed the same for a moment, so typing does not ask for every digit. */
function useSettled<T>(value: T, delay = 300): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return settled;
}

interface TradeFormProps {
  coin: Coin;
  crypto: Crypto;
  cash: number;
}

function TradeForm({ coin, crypto, cash }: TradeFormProps) {
  const client = useQueryClient();
  const [side, setSide] = useState<Side>('long');
  const [amount, setAmount] = useState('1000');
  const [leverage, setLeverage] = useState(1);
  // Stays the same until the position is open: trying again must not open a second one.
  const [id, setId] = useState(() => newId());
  const open = useMutation({
    mutationFn: (wish: Wish) => openPosition(id, wish),
    onSuccess: (news) => {
      client.setQueryData(cryptoQuery.queryKey, news);
      setId(newId());
    },
  });

  const payment = Number(amount);
  const wish: Wish = { symbol: coin.symbol, side, payment, leverage };
  const same = crypto.positions.some((p) => p.symbol === coin.symbol && p.side === side);
  const obstacle = same
    ? `You already have a ${side} ${coin.symbol} position. Close it to open another one.`
    : !(payment >= 10)
      ? 'Put in at least $10.'
      : payment > cash
        ? `You have ${money(cash)} in cash.`
        : undefined;

  function change<T>(set: (value: T) => void) {
    return (value: T) => {
      set(value);
      open.reset();
    };
  }

  return (
    <form
      className="trade"
      aria-label={`New ${coin.symbol} position`}
      onSubmit={(event) => {
        event.preventDefault();
        if (!obstacle && !open.isPending) open.mutate(wish);
      }}
    >
      <h2>New position</h2>
      <Choice
        legend="Direction"
        name="side"
        value={side}
        onChange={change(setSide)}
        options={sides.map((option) => ({ value: option.side, label: sentence(option.side) }))}
        hint={sides.find((option) => option.side === side)?.hint}
      />
      <label>
        Amount in dollars
        <input
          type="number"
          inputMode="decimal"
          min={10}
          step="any"
          value={amount}
          onChange={(event) => change(setAmount)(event.target.value)}
        />
      </label>
      <Choice
        legend="Leverage"
        name="leverage"
        value={leverage}
        onChange={change(setLeverage)}
        options={Array.from({ length: Math.floor(crypto.max_leverage) }, (_, i) => ({
          value: i + 1,
          label: `${i + 1}×`,
        }))}
      />
      {obstacle ? <p>{obstacle}</p> : <Costs wish={wish} />}
      <button type="submit" className="main" disabled={Boolean(obstacle) || open.isPending}>
        {open.isPending ? 'Opening…' : `Open ${coin.symbol} ${side}`}
      </button>
      <p role="status">
        {open.isError && (
          <span className="warning">
            <WarningIcon /> {open.error.message}
          </span>
        )}
        {open.isSuccess && 'The position is open.'}
      </p>
      <small>
        Play money at GMX’s live prices, fees and rules. Nothing goes to a blockchain. The network
        fee and the seconds until GMX executes an order are left out.
      </small>
    </form>
  );
}

const newId = () => globalThis.crypto.randomUUID();

interface ChoiceProps<T> {
  legend: string;
  name: string;
  value: T;
  onChange: (value: T) => void;
  options: { value: T; label: string }[];
  hint?: string;
}

function Choice<T extends string | number>(props: ChoiceProps<T>) {
  const { legend, name, value, onChange, options, hint } = props;
  return (
    <fieldset>
      <legend>{legend}</legend>
      <div className="choices">
        {options.map((option) => (
          <label key={option.value}>
            <input
              type="radio"
              name={name}
              checked={option.value === value}
              onChange={() => onChange(option.value)}
            />
            {option.label}
          </label>
        ))}
      </div>
      {hint && <small>{hint}</small>}
    </fieldset>
  );
}

function Costs({ wish }: { wish: Wish }) {
  const { symbol, side, payment, leverage } = wish;
  const settled = useSettled(payment);
  const { data, error, isPlaceholderData } = useQuery({
    ...previewQuery({ symbol, side, payment: settled, leverage }),
    placeholderData: keepPreviousData,
  });
  if (error) {
    return (
      <p className="warning">
        <WarningIcon /> {error.message}
      </p>
    );
  }
  if (!data) return <p className="muted">Asking GMX for the price…</p>;
  const perDay = data.cost_per_day;
  return (
    <dl className="lines" aria-busy={isPlaceholderData || settled !== payment}>
      <Line label="Size">{money(data.size)}</Line>
      <Line label="Price you get">{price(data.price)}</Line>
      <Line label="Fee now">{money(data.fee)}</Line>
      <Line label={perDay < 0 ? 'Earns per day' : 'Costs per day'}>{money(Math.abs(perDay))}</Line>
      <Line label="Closed by GMX at">
        {data.liquidation_price === null ? 'Never' : price(data.liquidation_price)}
      </Line>
    </dl>
  );
}

function Line({ label, children }: { label: string; children: string }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

// ── The account ───────────────────────────────────────────────────────────────

function Worth({ account }: { account: NonNullable<Crypto['account']> }) {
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

function Positions({ positions }: { positions: CryptoPosition[] }) {
  if (positions.length === 0) return <p>No open positions.</p>;
  return (
    <DataTable
      caption="Open crypto positions"
      rows={positions}
      columns={positionColumns}
      rowKey={(position) => position.id}
      sortedBy={{ label: 'Value', descending: true }}
    />
  );
}

function CoinLink({ symbol }: { symbol: string }) {
  return (
    <a className="ticker" href={coinPath(symbol)}>
      {symbol}
    </a>
  );
}

const positionColumns: Column<CryptoPosition>[] = [
  { label: 'Coin', value: (p) => p.symbol, show: (p) => <CoinLink symbol={p.symbol} /> },
  {
    label: 'Direction',
    value: (p) => p.side,
    show: (p) =>
      p.leverage === null ? sentence(p.side) : `${sentence(p.side)}, ${leverageOf(p.leverage)}`,
  },
  { label: 'Size', numeric: true, value: (p) => p.size, show: (p) => money(p.size) },
  { label: 'Entry', numeric: true, value: (p) => p.entry_price, show: (p) => price(p.entry_price) },
  { label: 'Price', numeric: true, value: (p) => p.price, show: (p) => price(p.price) },
  {
    label: 'Closed by GMX at',
    numeric: true,
    value: (p) => p.liquidation_price,
    show: (p) =>
      p.liquidation_price === null
        ? '–'
        : `${price(p.liquidation_price)} (${change(p.liquidation_price / p.price - 1)})`,
  },
  { label: 'Value', numeric: true, value: (p) => p.value, show: (p) => money(p.value) },
  { label: 'Gain', numeric: true, value: (p) => p.gain, show: (p) => <Gain value={p.gain} /> },
  { label: 'Close', show: (p) => <CloseButton position={p} /> },
];

const leverageOf = (value: number) => `${count(Math.round(value * 10) / 10)}×`;

function CloseButton({ position }: { position: CryptoPosition }) {
  const client = useQueryClient();
  const close = useMutation({
    mutationFn: () => closePosition(position.id),
    onSuccess: (news) => client.setQueryData(cryptoQuery.queryKey, news),
  });
  return (
    <>
      <button type="button" disabled={close.isPending} onClick={() => close.mutate()}>
        {close.isPending ? 'Closing…' : 'Close'}
        <span className="unseen">
          {' '}
          {position.symbol} {position.side}
        </span>
      </button>
      {close.isError && (
        <span className="warning" role="alert">
          {' '}
          {close.error.message}
        </span>
      )}
    </>
  );
}

// ── A real wallet ─────────────────────────────────────────────────────────────

const shortAddress = (address: string) => `${address.slice(0, 6)}…${address.slice(-4)}`;

function RealWallet({ wallet, trader }: { wallet: Wallet; trader?: Trader }) {
  const { address, updated_at, problem, holdings, positions } = wallet;
  return (
    <section>
      <h2>{trader ? 'Your wallet on Arbitrum' : 'Your wallet on Arbitrum, view only'}</h2>
      <p className="muted">
        Real money at <span title={address}>{shortAddress(address)}</span>.{' '}
        {trader
          ? 'Its key is with a separate program that can only swap coins and dollars within the wallet.'
          : 'Only its public address is known here, so nothing here can trade with it or move it.'}
      </p>
      {problem && (
        <p className="warning">
          <WarningIcon />{' '}
          {updated_at
            ? `These values are from ${moment(updated_at)}. `
            : 'There are no values yet. '}
          {problem}.
        </p>
      )}
      {updated_at ? (
        <>
          <dl className="facts">
            <div>
              <dt>Value</dt>
              <dd>{money(wallet.value)}</dd>
            </div>
            {holdings.map((holding) => (
              <div key={holding.symbol}>
                <dt>{holding.symbol}</dt>
                <dd>
                  {count(holding.amount)} ({money(holding.value)})
                </dd>
              </div>
            ))}
          </dl>
          {positions.length === 0 ? (
            !trader && <p>No open positions on GMX.</p>
          ) : (
            <DataTable
              caption="Positions of the wallet on GMX"
              rows={positions}
              columns={walletColumns}
              rowKey={(p) => `${p.symbol} ${p.side} ${p.size} ${p.entry_price}`}
              sortedBy={{ label: 'Value', descending: true }}
            />
          )}
        </>
      ) : (
        !problem && <p className="muted">Asking Arbitrum…</p>
      )}
      {trader && <WalletTrader trader={trader} />}
    </section>
  );
}

const walletColumns: Column<Wallet['positions'][number]>[] = [
  { label: 'Coin', value: (p) => p.symbol, show: (p) => p.symbol },
  { label: 'Direction', value: (p) => p.side, show: (p) => sentence(p.side) },
  { label: 'Size', numeric: true, value: (p) => p.size, show: (p) => money(p.size) },
  { label: 'Entry', numeric: true, value: (p) => p.entry_price, show: (p) => price(p.entry_price) },
  { label: 'Price', numeric: true, value: (p) => p.price, show: (p) => price(p.price) },
  { label: 'Value', numeric: true, value: (p) => p.value, show: (p) => money(p.value) },
  {
    label: 'Gain before costs',
    numeric: true,
    value: (p) => p.gain,
    show: (p) => <Gain value={p.gain} />,
  },
];

const tradeColumns: Column<CryptoTrade>[] = [
  { label: 'Closed', value: (t) => t.closed_at, show: (t) => moment(t.closed_at) },
  { label: 'Coin', value: (t) => t.symbol, show: (t) => <CoinLink symbol={t.symbol} /> },
  { label: 'Direction', value: (t) => t.side, show: (t) => sentence(t.side) },
  { label: 'Size', numeric: true, value: (t) => t.size, show: (t) => money(t.size) },
  { label: 'Entry', numeric: true, value: (t) => t.entry_price, show: (t) => price(t.entry_price) },
  { label: 'Exit', numeric: true, value: (t) => t.exit_price, show: (t) => price(t.exit_price) },
  { label: 'Fees', numeric: true, value: (t) => t.fees, show: (t) => money(t.fees) },
  { label: 'Funding', numeric: true, value: (t) => -t.costs, show: (t) => gain(-t.costs) },
  { label: 'Gain', numeric: true, value: (t) => t.gain, show: (t) => <Gain value={t.gain} /> },
  {
    label: 'Closed by',
    value: (t) => (t.liquidated ? 'GMX' : 'You'),
    show: (t) => (t.liquidated ? <span className="warning">GMX, too little left</span> : 'You'),
  },
];
