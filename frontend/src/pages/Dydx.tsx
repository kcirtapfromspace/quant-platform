import {
  keepPreviousData,
  useMutation,
  useQuery,
  useQueryClient,
  useSuspenseQuery,
} from '@tanstack/react-query';
import { useState } from 'react';
import { Change } from '../components/Change';
import { Choice } from '../components/Choice';
import { ConfirmButton } from '../components/ConfirmButton';
import { DataTable, type Column } from '../components/DataTable';
import { DydxChart } from '../components/DydxChart';
import { Gain } from '../components/Gain';
import { Line } from '../components/Line';
import { OrderBook } from '../components/OrderBook';
import { WarningIcon } from '../components/WarningIcon';
import { Worth } from '../components/Worth';
import type { Side } from '../lib/crypto';
import {
  closeDydx,
  dydxPreviewQuery,
  dydxQuery,
  dydxToCash,
  middleOf,
  openDydx,
  suggestedStop,
  type Dydx as View,
  type DydxMarket,
  type DydxPosition,
  type DydxPreview,
  type DydxTrade,
  type DydxWish,
} from '../lib/dydx';
import { change, count, gain, moment, money, price, score, sentence, share } from '../lib/format';
import { useSettled } from '../lib/useSettled';
import { DYDX, dydxCoinAt, dydxPath } from '.';

const RISKS = [0.005, 0.01, 0.02, 0.05];
const LEVERAGES = [1, 2, 3, 5, 10];

/** The paper account at dYdX's prices. */
export function Dydx({ path }: { path: string }) {
  const { data: view } = useSuspenseQuery(dydxQuery);
  const { account, markets, positions, trades } = view;
  if (!view.active || !account) {
    return (
      <>
        <title>dYdX – Quant</title>
        <h1>dYdX</h1>
        {view.active ? <Problem view={view} /> : <Off />}
        <Rules />
      </>
    );
  }
  const chosen = dydxCoinAt(path);
  const market = chosen ? markets.find(({ symbol }) => symbol === chosen) : markets[0];
  if (!market) {
    return (
      <>
        <title>dYdX – Quant</title>
        <h1>{chosen} cannot be traded here</h1>
        <p>
          <a href={DYDX}>Open the coins that can</a>
        </p>
      </>
    );
  }
  return (
    <>
      <title>{`${market.symbol} on dYdX – Quant`}</title>
      <Rules />
      <Problem view={view} />
      <Desk key={market.symbol} market={market} view={view} cash={account.cash} />
      <OrderBook market={market} />
      <section>
        <h2>Your paper account at dYdX’s prices</h2>
        <Worth account={account} />
        {positions.length === 0 ? (
          <p>No open positions.</p>
        ) : (
          <>
            <div>
              <CashButton positions={positions} />
            </div>
            <DataTable
              caption="Open positions at dYdX’s prices"
              rows={positions}
              columns={positionColumns}
              rowKey={({ id }) => id}
              sortedBy={{ label: 'Value', descending: true }}
            />
          </>
        )}
      </section>
      {trades.length > 0 && <Closed trades={trades} />}
    </>
  );
}

function Rules() {
  return (
    <p>
      This is play money. dYdX’s perpetuals are not open to people in the United States, so this
      page only reads dYdX’s public prices. It has no wallet, and no way to send an order.
    </p>
  );
}

function Off() {
  return (
    <p className="warning">
      <WarningIcon /> The account at dYdX’s prices is switched off. It asks dYdX directly, without
      the gateway that other crypto traffic can use, so it starts only when this server is set to
      allow that: <code>DYDX_MARKET_DATA=direct</code>.
    </p>
  );
}

function Problem({ view: { problem, account, updated_at, blocked } }: { view: View }) {
  if (!problem) return account ? null : <p className="muted">Asking dYdX…</p>;
  return (
    <p className="warning" role="alert">
      <WarningIcon /> {problem}.{' '}
      {updated_at
        ? `These values are from ${moment(updated_at)}, and can be wrong now.`
        : 'There are no values yet.'}{' '}
      {blocked && 'Nothing can be opened or closed, and stops do not work.'}
    </p>
  );
}

// ── The chart and the trade next to it ────────────────────────────────────────

interface DeskProps {
  market: DydxMarket;
  view: View;
  cash: number;
}

function Desk({ market, view, cash }: DeskProps) {
  const [side, setSide] = useState<Side>('long');
  // Null follows the suggestion, until somebody types another price.
  const [typed, setTyped] = useState<string | null>(null);
  const position = view.positions.find(({ symbol }) => symbol === market.symbol);
  const suggested = suggestedStop(market, side);
  const stop = typed ?? (suggested === null ? '' : String(suggested));
  const drawn = position ? position.stop : Number(stop);
  return (
    <div className="desk">
      <article>
        <Header market={market} markets={view.markets} />
        <DydxChart
          market={market}
          entry={position?.entry_price}
          // A price far away would press the candles flat.
          stop={Math.abs(drawn / market.price - 1) < 0.25 ? drawn : undefined}
        />
      </article>
      {position ? (
        <Held position={position} />
      ) : (
        <TradeForm
          market={market}
          view={view}
          cash={cash}
          side={side}
          stop={stop}
          suggested={suggested}
          onSide={(next) => {
            setSide(next);
            setTyped(null);
          }}
          onStop={setTyped}
        />
      )}
    </div>
  );
}

function Header({ market, markets }: { market: DydxMarket; markets: DydxMarket[] }) {
  const { symbol, funding, day_change } = market;
  const book = middleOf(market) / market.price - 1;
  return (
    <div>
      <div className="quote">
        <h1>{symbol}</h1>
        <p className="last">
          {money(market.price)} <Change value={day_change} />
        </p>
        <p className="muted">in 24 hours, on dYdX</p>
        <nav className="choices" aria-label="Coins">
          {markets.map((other) => (
            <a
              key={other.symbol}
              href={dydxPath(other.symbol)}
              aria-current={other.symbol === symbol ? 'page' : undefined}
            >
              {other.symbol}
            </a>
          ))}
        </nav>
      </div>
      <p className="muted">
        Buy at {price(market.ask)}, sell at {price(market.bid)}. The order book is {percent(book)}{' '}
        {book < 0 ? 'below' : 'above'} the oracle’s price, which is the large one here, and the one
        that stops go by. {funding < 0 ? 'Shorts pay longs' : 'Longs pay shorts'}{' '}
        {percent(funding * 24)} of the size a day.
      </p>
    </div>
  );
}

/** Without a sign: the words around it tell the direction. */
const percent = (value: number) => change(Math.abs(value)).replace('+', '');

interface TradeFormProps extends DeskProps {
  side: Side;
  stop: string;
  suggested: number | null;
  onSide: (side: Side) => void;
  onStop: (stop: string | null) => void;
}

const newId = () => globalThis.crypto.randomUUID();

function TradeForm(props: TradeFormProps) {
  const { market, view, cash, side, stop, suggested, onSide, onStop } = props;
  const { symbol, normal_day } = market;
  const client = useQueryClient();
  const [risk, setRisk] = useState(0.01);
  const [leverage, setLeverage] = useState(3);
  const [trailing, setTrailing] = useState(false);
  // Stays the same until the position is open: trying again must not open a second one.
  const [id] = useState(newId);
  const open = useMutation({
    mutationFn: (wish: DydxWish) => openDydx(id, wish),
    // The position then takes the place of this form.
    onSuccess: (news) => client.setQueryData(dydxQuery.queryKey, news),
  });
  const wish = { symbol, side, stop: Number(stop), trailing, risk, leverage };
  const settled = useSettled(stop);
  const isSettled = settled === stop;
  const preview = useQuery({
    ...dydxPreviewQuery({ ...wish, stop: Number(settled) }),
    enabled: Number(settled) > 0 && !view.blocked,
    placeholderData: keepPreviousData,
  });
  const payment = preview.data?.payment ?? 0;
  const obstacle = view.blocked
    ? 'dYdX does not answer from here, so nothing can be opened.'
    : !(Number(stop) > 0)
      ? 'A position needs a stop. Enter the price that should close it.'
      : payment > cash
        ? `This needs ${money(payment)}, and you have ${money(cash)} in cash. Use more leverage or risk less.`
        : undefined;
  const ready = !obstacle && isSettled && preview.isSuccess && !preview.isPlaceholderData;

  function edit<T>(set: (value: T) => void) {
    return (value: T) => {
      set(value);
      open.reset();
    };
  }

  return (
    <form
      className="trade"
      aria-label={`New ${symbol} position`}
      onSubmit={(event) => {
        event.preventDefault();
        if (ready && !open.isPending) open.mutate(wish);
      }}
    >
      <h2>New position</h2>
      <Choice
        legend="Direction"
        name="side"
        value={side}
        onChange={edit(onSide)}
        options={(['long', 'short'] as const).map((value) => ({ value, label: sentence(value) }))}
        hint={`Gains when the price ${side === 'long' ? 'rises' : 'falls'}.`}
      />
      <div>
        <label htmlFor="stop">Stop: the price that closes it</label>
        <input
          id="stop"
          type="number"
          inputMode="decimal"
          min={0}
          step="any"
          value={stop}
          onChange={(event) => edit(onStop)(event.target.value)}
        />
        {normal_day !== null && (
          <small>
            {symbol} moves {share(normal_day)} on a normal day. A closer stop is often hit by
            chance.
          </small>
        )}
        {suggested !== null && Number(stop) !== suggested && (
          <button type="button" className="quiet" onClick={() => edit(onStop)(null)}>
            Use {price(suggested)}, a normal day away
          </button>
        )}
      </div>
      <label className="check">
        <input
          type="checkbox"
          checked={trailing}
          onChange={(event) => edit(setTrailing)(event.target.checked)}
        />
        Let the stop follow the price
      </label>
      {trailing && (
        <small>
          It starts there. Once the price has gone your way, it stays four times that distance
          behind the best price, and never moves back.
        </small>
      )}
      <Choice
        legend="Lose at the stop"
        name="risk"
        value={risk}
        onChange={edit(setRisk)}
        options={RISKS.filter((value) => value <= view.most_risk).map((value) => ({
          value,
          label: share(value),
        }))}
        hint="Of the account. The size of the position follows from this and the stop."
      />
      <Choice
        legend="Leverage"
        name="leverage"
        value={leverage}
        onChange={edit(setLeverage)}
        options={LEVERAGES.filter((value) => value <= market.max_leverage).map((value) => ({
          value,
          label: `${value}×`,
        }))}
        hint="Changes what you put in, and how near dYdX’s own limit is. Not what the stop loses."
      />
      {preview.error && !obstacle ? (
        <p className="warning">
          <WarningIcon /> {preview.error.message}
        </p>
      ) : (
        preview.data && (
          <Costs preview={preview.data} busy={!isSettled || preview.isPlaceholderData} />
        )
      )}
      {obstacle && <p>{obstacle}</p>}
      <button type="submit" className="main" disabled={!ready || open.isPending}>
        {open.isPending ? 'Opening…' : `Open ${symbol} ${side}`}
      </button>
      <p role="status">
        {open.isError && (
          <span className="warning">
            <WarningIcon /> {open.error.message}
          </span>
        )}
      </p>
      <small>
        Play money. The order takes what waits in dYdX’s order book now, and pays{' '}
        {`${count(market.fee * 100)}%`}
        {view.fees_known
          ? ', the fee that dYdX’s chain names'
          : ', the usual fee: the chain did not name it'}
        . The stop works only while this server runs, and a price that jumps over it loses more.
      </small>
    </form>
  );
}

function Costs({ preview, busy }: { preview: DydxPreview; busy: boolean }) {
  const { funding_per_day: funding } = preview;
  return (
    <dl className="lines" aria-busy={busy}>
      <Line label="Lost at the stop">{money(preview.loss_at_stop)}</Line>
      <Line label="Closed by dYdX at">
        {preview.liquidation_price === null ? 'Never' : price(preview.liquidation_price)}
      </Line>
      <Line label="Size">{money(preview.size)}</Line>
      <Line label="You put in">{money(preview.payment)}</Line>
      <Line label="Price you get">{price(preview.price)}</Line>
      <Line label="Lost to the order book">{money(preview.spread_cost)}</Line>
      <Line label="Fee now">{money(preview.fee)}</Line>
      <Line label={funding < 0 ? 'Earns per day' : 'Costs per day'}>
        {money(Math.abs(funding))}
      </Line>
    </dl>
  );
}

/** The open position, where the form was. dYdX has one for each coin. */
function Held({ position }: { position: DydxPosition }) {
  const { symbol, side, trailing } = position;
  return (
    <aside className="holdings" aria-label={`Your ${symbol} position`}>
      <h2>
        You are {side} {symbol}
      </h2>
      <Stuck position={position} />
      <dl className="lines">
        <Line label="Gain so far">
          <Gain value={position.gain} />
        </Line>
        <Line label={trailing ? 'Stop, follows the price' : 'Stop'}>
          {`${price(position.stop)} (${change(position.stop / position.price - 1)})`}
        </Line>
        <Line label="Closed by dYdX at">{limitOf(position)}</Line>
        <Line label="Entry">{price(position.entry_price)}</Line>
        <Line label="Size">{money(position.size)}</Line>
        <Line label="You put in">{money(position.payment)}</Line>
        <Line label="Was at risk">{money(position.risk)}</Line>
        <Line label={position.funding < 0 ? 'Funding earned' : 'Funding paid'}>
          {money(Math.abs(position.funding))}
        </Line>
      </dl>
      <div>
        <CloseButton position={position} />
      </div>
      <small>The gain is what closing now would bring, after the fee and the order book.</small>
    </aside>
  );
}

function Stuck({ position }: { position: DydxPosition }) {
  if (!position.stuck) return null;
  return (
    <p className="warning" role="alert">
      <WarningIcon /> The stop is reached, but the order book has too few orders to close it. It
      tries again every few seconds.
    </p>
  );
}

const limitOf = ({ liquidation_price: limit, price: now }: DydxPosition) =>
  limit === null ? 'Never' : `${price(limit)} (${change(limit / now - 1)})`;

function CloseButton({ position: { id, symbol, side } }: { position: DydxPosition }) {
  const client = useQueryClient();
  const close = useMutation({
    mutationFn: () => closeDydx(id),
    onSuccess: (news) => client.setQueryData(dydxQuery.queryKey, news),
  });
  return (
    <>
      <button type="button" disabled={close.isPending} onClick={() => close.mutate()}>
        {close.isPending ? 'Closing…' : 'Close'}
        <span className="unseen">{` ${symbol} ${side}`}</span>
      </button>
      {close.isError && <span className="warning" role="alert">{` ${close.error.message}`}</span>}
    </>
  );
}

// ── The account ───────────────────────────────────────────────────────────────

function CashButton({ positions }: { positions: DydxPosition[] }) {
  const names = positions.map(({ symbol, side }) => `${symbol} ${side}`).join(', ');
  return (
    <ConfirmButton
      label="Everything to cash"
      question="Close all positions of this account?"
      confirm="Close them all"
      cancel="Keep them"
      act={dydxToCash}
      shownBy={dydxQuery.queryKey}
    >
      <p>
        This closes {names} at dYdX’s prices of this moment. It is play money. The account at GMX’s
        prices stays as it is.
      </p>
    </ConfirmButton>
  );
}

function CoinLink({ symbol }: { symbol: string }) {
  return (
    <a className="ticker" href={dydxPath(symbol)}>
      {symbol}
    </a>
  );
}

const positionColumns: Column<DydxPosition>[] = [
  { label: 'Coin', value: (p) => p.symbol, show: (p) => <CoinLink symbol={p.symbol} /> },
  {
    label: 'Direction',
    value: (p) => p.side,
    show: (p) =>
      p.leverage === null
        ? sentence(p.side)
        : `${sentence(p.side)}, ${count(Math.round(p.leverage * 10) / 10)}×`,
  },
  { label: 'Size', numeric: true, value: (p) => p.size, show: (p) => money(p.size) },
  { label: 'Entry', numeric: true, value: (p) => p.entry_price, show: (p) => price(p.entry_price) },
  { label: 'Price', numeric: true, value: (p) => p.price, show: (p) => price(p.price) },
  { label: 'Stop', numeric: true, value: (p) => p.stop, show: (p) => price(p.stop) },
  {
    label: 'Closed by dYdX at',
    numeric: true,
    value: (p) => p.liquidation_price,
    show: limitOf,
  },
  { label: 'Value', numeric: true, value: (p) => p.value, show: (p) => money(p.value) },
  { label: 'Gain', numeric: true, value: (p) => p.gain, show: (p) => <Gain value={p.gain} /> },
  { label: 'Close', show: (p) => <CloseButton position={p} /> },
];

function Closed({ trades }: { trades: DydxTrade[] }) {
  const results = trades.map((trade) => trade.gain / trade.risk);
  const mean = results.reduce((sum, result) => sum + result, 0) / results.length;
  return (
    <section>
      <h2>Closed positions</h2>
      <p>
        A result of −1 lost what was at risk, and +3 gained three times as much. On average these
        brought {score(mean)}, after all costs.
      </p>
      <DataTable
        caption="Closed positions at dYdX’s prices"
        rows={trades}
        columns={tradeColumns}
        rowKey={({ id }) => id}
        sortedBy={{ label: 'Closed', descending: true }}
      />
    </section>
  );
}

const closers = { person: 'You', stop: 'The stop', dydx: 'dYdX, too little left' };

const tradeColumns: Column<DydxTrade>[] = [
  { label: 'Closed', value: (t) => t.closed_at, show: (t) => moment(t.closed_at) },
  { label: 'Coin', value: (t) => t.symbol, show: (t) => <CoinLink symbol={t.symbol} /> },
  { label: 'Direction', value: (t) => t.side, show: (t) => sentence(t.side) },
  { label: 'Size', numeric: true, value: (t) => t.size, show: (t) => money(t.size) },
  { label: 'Entry', numeric: true, value: (t) => t.entry_price, show: (t) => price(t.entry_price) },
  { label: 'Exit', numeric: true, value: (t) => t.exit_price, show: (t) => price(t.exit_price) },
  { label: 'Fees', numeric: true, value: (t) => t.fees, show: (t) => money(t.fees) },
  { label: 'Funding', numeric: true, value: (t) => -t.funding, show: (t) => gain(-t.funding) },
  { label: 'Gain', numeric: true, value: (t) => t.gain, show: (t) => <Gain value={t.gain} /> },
  {
    label: 'Result',
    numeric: true,
    value: (t) => t.gain / t.risk,
    show: (t) => score(t.gain / t.risk),
  },
  {
    label: 'Closed by',
    value: (t) => t.closed_by,
    show: (t) =>
      t.closed_by === 'dydx' ? (
        <span className="warning">{closers.dydx}</span>
      ) : (
        closers[t.closed_by]
      ),
  },
];
