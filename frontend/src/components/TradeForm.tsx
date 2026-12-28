import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import {
  cryptoQuery,
  openPosition,
  previewQuery,
  type Coin,
  type Crypto,
  type Side,
  type Wish,
} from '../lib/crypto';
import {
  dydxPreviewQuery,
  dydxQuery,
  openDydx,
  suggestedStop,
  type Dydx,
  type DydxMarket,
  type DydxPreview,
  type DydxWish,
} from '../lib/dydx';
import { count, money, price, sentence, share } from '../lib/format';
import { useSettled } from '../lib/useSettled';
import { Choice } from './Choice';
import { FollowField, noTarget, readTarget, TargetFields, type TargetDraft } from './Guards';
import { Line } from './Line';
import { WarningIcon } from './WarningIcon';

const RISKS = [0.005, 0.01, 0.02, 0.05];
const LEVERAGES = [1, 2, 3, 5, 10];

/** What somebody has typed so far. The chart shows it too. */
export interface Draft {
  side: Side;
  /** Null follows the suggestion, until somebody types another price. */
  stop: string | null;
  /** Null until somebody says it: then with a stop, if a sensible one is known. */
  withStop: boolean | null;
  trailing: boolean;
  target: TargetDraft;
}

export const newDraft: Draft = {
  side: 'long',
  stop: null,
  withStop: null,
  trailing: false,
  target: noTarget,
};

interface Shared {
  symbol: string;
  draft: Draft;
  onDraft: (draft: Draft) => void;
  /** The price that a stop goes by. */
  now: number;
  normalDay: number | null | undefined;
  /** The choice between the exchanges, if there is one. */
  exchange?: ReactNode;
}

/** Whether a position at GMX's prices gets a stop. */
export const hasStop = ({ withStop }: Draft, normalDay?: number | null) =>
  withStop ?? normalDay != null;

/** The stop in dollars that the draft stands for. 0 for none. */
export function stopOf({ stop, side }: Draft, now: number, normalDay?: number | null) {
  return Number(stop ?? suggestedStop(now, normalDay, side) ?? 0);
}

const newId = () => globalThis.crypto.randomUUID();

interface GmxProps extends Shared {
  coin: Coin;
  crypto: Crypto;
  cash: number;
}

/** A position at GMX's prices: so many dollars, and a stop for those who want one. */
export function GmxForm(props: GmxProps) {
  const { symbol, crypto, cash, draft, onDraft, now, normalDay } = props;
  const { side, trailing } = draft;
  const withStop = hasStop(draft, normalDay);
  const client = useQueryClient();
  const [amount, setAmount] = useState('1000');
  const [leverage, setLeverage] = useState(1);
  // Stays the same until the position is open: trying again must not open a second one.
  const [id, setId] = useState(newId);
  const open = useMutation({
    mutationFn: (wish: Wish) => openPosition(id, wish),
    onSuccess: (news) => {
      client.setQueryData(cryptoQuery.queryKey, news);
      setId(newId());
      onDraft({ ...draft, stop: null, target: noTarget });
    },
  });
  const payment = Number(amount);
  const stop = stopOf(draft, now, normalDay);
  const target = readTarget(draft.target, side, now);
  const wish: Wish = {
    symbol,
    side,
    payment,
    leverage,
    ...(withStop && { stop, trailing }),
    ...(target.wish && { target: target.wish }),
  };
  const same = crypto.positions.some((p) => p.symbol === symbol && p.side === side);
  const obstacle = same
    ? `You already have a ${side} ${symbol} position. Close it to open another one.`
    : !(payment >= 10)
      ? 'Put in at least $10.'
      : payment > cash
        ? `You have ${money(cash)} in cash.`
        : withStop && !(stop > 0)
          ? 'Enter the price that should close it, or open it without a stop.'
          : target.problem;
  const edit = <T,>(set: (value: T) => void) =>
    function change(value: T) {
      set(value);
      open.reset();
    };
  return (
    <form
      className="trade"
      aria-label={`New ${symbol} position`}
      onSubmit={(event) => {
        event.preventDefault();
        if (!obstacle && !open.isPending) open.mutate(wish);
      }}
    >
      <h3>New position</h3>
      {props.exchange}
      <Direction draft={draft} onDraft={edit(onDraft)} />
      <label>
        Amount in dollars
        <input
          type="number"
          inputMode="decimal"
          min={10}
          step="any"
          value={amount}
          onChange={(event) => edit(setAmount)(event.target.value)}
        />
      </label>
      <Choice
        legend="Leverage"
        name="leverage"
        value={leverage}
        onChange={edit(setLeverage)}
        options={Array.from({ length: Math.floor(crypto.max_leverage) }, (_, i) => ({
          value: i + 1,
          label: `${i + 1}×`,
        }))}
      />
      <label className="check">
        <input
          type="checkbox"
          checked={withStop}
          onChange={(event) => edit(onDraft)({ ...draft, withStop: event.target.checked })}
        />
        With a stop
      </label>
      {withStop ? (
        <StopFields {...props} onDraft={edit(onDraft)} />
      ) : (
        <small className="warning">
          <WarningIcon /> Without a stop you can lose all that you put in.
        </small>
      )}
      <TargetPart draft={draft} onDraft={edit(onDraft)} />
      {obstacle ? <p>{obstacle}</p> : <GmxCosts wish={wish} />}
      <button type="submit" className="main" disabled={Boolean(obstacle) || open.isPending}>
        {open.isPending ? 'Opening…' : `Open ${symbol} ${side}`}
      </button>
      <Answer error={open.error}>{open.isSuccess && 'The position is open.'}</Answer>
      <small>
        Play money at GMX’s live prices, fees and rules. Nothing goes to a blockchain. The network
        fee and the seconds until GMX executes an order are left out. A stop and a target work only
        while this server runs.
      </small>
    </form>
  );
}

function GmxCosts({ wish }: { wish: Wish }) {
  // A text stays the same while its parts do.
  const text = JSON.stringify(wish);
  const settled = useSettled(text);
  const { data, error, isPlaceholderData } = useQuery({
    ...previewQuery(JSON.parse(settled) as Wish),
    placeholderData: keepPreviousData,
  });
  if (error) return <Refusal error={error} />;
  if (!data) return <p className="muted">Asking GMX for the price…</p>;
  const perDay = data.cost_per_day;
  return (
    <dl className="lines" aria-busy={isPlaceholderData || settled !== text}>
      {data.loss_at_stop != null && (
        <Line label="Lost at the stop">{money(data.loss_at_stop)}</Line>
      )}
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

interface DydxProps extends Shared {
  market: DydxMarket;
  view: Dydx;
  cash: number;
}

/** A position at dYdX's prices: its size follows from the stop and what may be lost there. */
export function DydxForm(props: DydxProps) {
  const { symbol, market, view, cash, draft, onDraft, now, normalDay } = props;
  const { side, trailing } = draft;
  const client = useQueryClient();
  const [risk, setRisk] = useState(0.01);
  const [leverage, setLeverage] = useState(3);
  // Stays the same until the position is open: trying again must not open a second one.
  const [id, setId] = useState(newId);
  const open = useMutation({
    mutationFn: (wish: DydxWish) => openDydx(id, wish),
    onSuccess: (news) => {
      client.setQueryData(dydxQuery.queryKey, news);
      setId(newId());
      onDraft({ ...draft, stop: null, target: noTarget });
    },
  });
  const stop = stopOf(draft, now, normalDay);
  const target = readTarget(draft.target, side, now);
  const held = view.positions.find((p) => p.symbol === symbol);
  const wish: DydxWish = {
    symbol,
    side,
    stop,
    trailing,
    risk,
    leverage,
    ...(target.wish && { target: target.wish }),
  };
  const text = JSON.stringify(wish);
  const settled = useSettled(text);
  const isSettled = settled === text;
  const asked = JSON.parse(settled) as DydxWish;
  const preview = useQuery({
    ...dydxPreviewQuery(asked),
    enabled: asked.stop > 0 && !view.blocked && !held && !target.problem,
    placeholderData: keepPreviousData,
  });
  const payment = preview.data?.payment ?? 0;
  const obstacle = view.blocked
    ? 'dYdX does not answer from here, so nothing can be opened.'
    : held
      ? `You are already ${held.side} ${symbol}, and dYdX has one position for each coin. Close it to open another one.`
      : !(stop > 0)
        ? 'A position needs a stop. Enter the price that should close it.'
        : (target.problem ??
          (payment > cash
            ? `This needs ${money(payment)}, and you have ${money(cash)} in cash. Use more leverage or risk less.`
            : undefined));
  const ready = !obstacle && isSettled && preview.isSuccess && !preview.isPlaceholderData;
  const edit = <T,>(set: (value: T) => void) =>
    function change(value: T) {
      set(value);
      open.reset();
    };
  return (
    <form
      className="trade"
      aria-label={`New ${symbol} position`}
      onSubmit={(event) => {
        event.preventDefault();
        if (ready && !open.isPending) open.mutate(wish);
      }}
    >
      <h3>New position</h3>
      {props.exchange}
      <Direction draft={draft} onDraft={edit(onDraft)} />
      <StopFields {...props} onDraft={edit(onDraft)} />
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
      <TargetPart draft={draft} onDraft={edit(onDraft)} />
      {preview.error && !obstacle ? (
        <Refusal error={preview.error} />
      ) : (
        preview.data &&
        !held && <DydxCosts preview={preview.data} busy={!isSettled || preview.isPlaceholderData} />
      )}
      {obstacle && <p>{obstacle}</p>}
      <button type="submit" className="main" disabled={!ready || open.isPending}>
        {open.isPending ? 'Opening…' : `Open ${symbol} ${side}`}
      </button>
      <Answer error={open.error}>{open.isSuccess && 'The position is open.'}</Answer>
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

function DydxCosts({ preview, busy }: { preview: DydxPreview; busy: boolean }) {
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

// ── What both forms have ──────────────────────────────────────────────────────

type PartProps = Pick<Shared, 'draft' | 'onDraft'>;

function Direction({ draft, onDraft }: PartProps) {
  return (
    <Choice
      legend="Direction"
      name="side"
      value={draft.side}
      // A stop and a target are on the other side then.
      onChange={(side) => onDraft({ ...draft, side, stop: null, target: noTarget })}
      options={(['long', 'short'] as const).map((value) => ({ value, label: sentence(value) }))}
      hint={`Gains when the price ${draft.side === 'long' ? 'rises' : 'falls'}.`}
    />
  );
}

function StopFields({ symbol, draft, onDraft, now, normalDay }: Shared) {
  const suggested = suggestedStop(now, normalDay, draft.side);
  const stop = draft.stop ?? (suggested === null ? '' : String(suggested));
  return (
    <>
      <div>
        <label htmlFor="stop">Stop: the price that closes it</label>
        <input
          id="stop"
          type="number"
          inputMode="decimal"
          min={0}
          step="any"
          value={stop}
          onChange={(event) => onDraft({ ...draft, stop: event.target.value })}
        />
        {normalDay != null && (
          <small>
            {symbol} moves {share(normalDay)} on a normal day. A closer stop is often hit by chance.
          </small>
        )}
        {suggested !== null && Number(stop) !== suggested && (
          <button
            type="button"
            className="quiet"
            onClick={() => onDraft({ ...draft, stop: null })}
          >
            Use {price(suggested)}, a normal day away
          </button>
        )}
      </div>
      <FollowField
        value={draft.trailing}
        onChange={(trailing) => onDraft({ ...draft, trailing })}
      />
    </>
  );
}

/** Few set a target right away, so it takes no room until then. */
function TargetPart({ draft, onDraft }: PartProps) {
  return (
    <details>
      <summary>Set a target area</summary>
      <div className="trade">
        <TargetFields
          value={draft.target}
          onChange={(target) => onDraft({ ...draft, target })}
          name="then"
        />
      </div>
    </details>
  );
}

function Refusal({ error }: { error: Error }) {
  return (
    <p className="warning">
      <WarningIcon /> {error.message}
    </p>
  );
}

function Answer({ error, children }: { error: Error | null; children: ReactNode }) {
  return (
    <p role="status">
      {error && (
        <span className="warning">
          <WarningIcon /> {error.message}
        </span>
      )}
      {children}
    </p>
  );
}
