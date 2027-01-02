import { useState, type ReactNode } from 'react';
import {
  changeWalletPosition,
  cryptoQuery,
  type PositionChange,
  type Trader,
  type WalletChange,
  type WalletOrder,
  type WalletPosition,
  type WalletReport,
} from '../lib/crypto';
import { gain, moment, money, price, share } from '../lib/format';
import { ConfirmButton } from './ConfirmButton';
import { OddsNote, PositionOdds } from './Crowd';
import { DataTable, type Column } from './DataTable';
import { Gain } from './Gain';
import { WarningIcon } from './WarningIcon';

type Kind = 'stop' | 'take_profit';
const NAMES: Record<Kind, string> = { stop: 'stop', take_profit: 'take-profit' };

const nameOf = ({ symbol, long }: { symbol: string; long: boolean }) =>
  `${symbol} ${long ? 'long' : 'short'}`;

/** What all of a position pays, and its gain, when it is closed at another price. */
const at = (p: WalletPosition, then: number) => ({
  brings: Math.max(0, p.brings + (then - p.price) * p.per_dollar),
  gain: p.gain + (then - p.price) * p.tokens * (p.long ? 1 : -1),
});

/** Whether the list below shows all that the wallet has on GMX. */
export const showsPositions = (trader?: Trader | null) =>
  Boolean(trader?.report?.positions && !trader.report.other_positions && !trader.silence);

/** The positions on GMX, and what can make them safer. */
export function WalletPositions({ trader: { silence, report } }: { trader: Trader }) {
  // An older version of the wallet's program knows nothing of them.
  if (report?.positions === undefined) return null;
  const { positions, positions_problem: problem, other_positions: others, changes } = report;
  return (
    <>
      {problem && (
        <p className="warning">
          <WarningIcon /> The wallet’s program has trouble with the positions on GMX: {problem}.
        </p>
      )}
      {positions?.map((p) => (
        <Position key={p.key} of={p} report={report} canAct={report.live && !silence} />
      ))}
      {Boolean(positions?.length) && (
        <OddsNote byRule={Boolean(positions?.some(({ by_rule }) => by_rule))} />
      )}
      {Boolean(others) && (
        <p className="muted">
          {others === 1 ? 'One more position' : `${others} more positions`} on GMX can only be
          changed on GMX’s own page.
        </p>
      )}
      <WalletChanges changes={changes ?? []} />
    </>
  );
}

/** What someone who turns the wallet into cash has to know. */
export function StaysOpen({ report: { positions } }: { report: WalletReport }) {
  const own = positions?.filter(({ by_rule }) => !by_rule);
  if (!own?.length) return null;
  return (
    <p>
      <WarningIcon /> This does not close what you have on GMX: {own.map(nameOf).join(', ')}.
      It has its own “Close all”.
    </p>
  );
}

interface PositionProps {
  of: WalletPosition;
  report: WalletReport;
  /** The wallet's program answers, and may do more than watch. */
  canAct: boolean;
}

function Position({ of: p, report, canAct }: PositionProps) {
  const stops = p.orders.filter(({ kind }) => kind === 'stop');
  const profits = p.orders.filter(({ kind }) => kind === 'take_profit');
  const coming = report.changes?.find((c) => c.position === p.key && isOnItsWay(c));
  return (
    <div className="position" role="group" aria-label={`${nameOf(p)} on GMX`}>
      <h3>{nameOf(p)} on GMX</h3>
      {p.by_rule && (
        <p>
          The wallet’s rule opened it, and closes it when prices turn. If you close all of it, the
          rule can open a new one in the next hour. If you close half, the rest is yours, and the
          rule leaves it alone.
        </p>
      )}
      {stops.length === 0 && (
        <p className="warning">
          <WarningIcon /> It has no stop. You can lose all of the {money(p.brings)} that is in it.
        </p>
      )}
      {p.orders.some(({ frozen }) => frozen) && (
        <p className="warning">
          <WarningIcon /> GMX could not carry out an order of it, and may not try again. Move the
          order to make it ready again.
        </p>
      )}
      <dl className="facts">
        <Fact label="Size">{money(p.size)}</Fact>
        <Fact label="Entry">{price(p.entry)}</Fact>
        <Fact label="Price now">{price(p.price)}</Fact>
        <Fact label="Gain after all costs">
          <Gain value={p.gain} />
        </Fact>
        <Fact label="Pays if closed now">{money(p.brings)}</Fact>
        <Fact label="GMX closes it at">{p.liquidation ? price(p.liquidation) : 'No price'}</Fact>
        <Fact label="Stop">{told(p, stops)}</Fact>
        <Fact label="Take-profit">{told(p, profits)}</Fact>
        <PositionOdds of={p} />
      </dl>
      {coming && <p role="status">{describe(coming)}: this happens now.</p>}
      {canAct && !coming && (
        <div className="answers">
          <SetOrder kind="stop" of={p} report={report} old={stops[0]} />
          {/* The rule would set it again. */}
          {stops.length > 0 && !p.by_rule && <RemoveOrder kind="stop" of={p} />}
          <SetOrder kind="take_profit" of={p} report={report} old={profits[0]} />
          {profits.length > 0 && <RemoveOrder kind="take_profit" of={p} />}
          <ClosePosition of={p} report={report} part={0.5} label="Close half" />
          <ClosePosition of={p} report={report} label="Close all" />
        </div>
      )}
    </div>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function told(p: WalletPosition, orders: WalletOrder[]) {
  if (orders.length === 0) return 'None';
  return orders
    .map((order) => {
      const part = order.share < 1 ? ` for ${share(order.share)} of it` : '';
      if (order.leaves) return `${price(order.price)}${part}, is being removed`;
      if (order.becomes) return `${price(order.price)}${part}, soon ${price(order.becomes)}`;
      const result = order.share < 1 ? '' : ` (${gain(at(p, order.price).gain)})`;
      return `${price(order.price)}${part || result}`;
    })
    .join('; ');
}

// ── What can be changed ───────────────────────────────────────────────────────

const change = (p: WalletPosition, kind: PositionChange, amount?: number) => () =>
  changeWalletPosition(p.key, kind, amount);

/** What every order costs, whatever becomes of it. */
function Fee({ report }: { report: WalletReport }) {
  return (
    <p>
      {report.order_fee
        ? `The order puts ${money(report.order_fee)} of the wallet’s ether aside for GMX’s keepers.`
        : 'The order puts some of the wallet’s ether aside for GMX’s keepers.'}{' '}
      At the network’s price now they need about a third, and GMX gives the rest back. The network
      takes some cents.
    </p>
  );
}

interface SetOrderProps {
  kind: Kind;
  of: WalletPosition;
  report: WalletReport;
  old?: WalletOrder;
}

function SetOrder({ kind, of: p, report, old }: SetOrderProps) {
  const isStop = kind === 'stop';
  const suggested = old?.price ?? (isStop ? p.sensible_stop : null);
  const [typed, setTyped] = useState('');
  const wanted = Number(typed);
  const problem = obstacle(kind, p, wanted);
  const then = at(p, wanted);
  const name = NAMES[kind];
  return (
    <ConfirmButton
      label={old ? `Move the ${name}` : `Set a ${name}`}
      about={`of ${nameOf(p)}`}
      question={`${old ? 'Move' : 'Set'} the ${name} of ${nameOf(p)}?`}
      confirm={`${old ? 'Move' : 'Set'} the ${name}`}
      cancel="Change nothing"
      act={change(p, kind, wanted)}
      shownBy={cryptoQuery.queryKey}
      onAsk={() => setTyped(suggested?.toFixed(2) ?? '')}
      blocked={problem !== undefined}
    >
      <label>
        {isStop ? 'Stop at, in dollars' : 'Take the profit at, in dollars'}
        <input
          type="number"
          inputMode="decimal"
          step="any"
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
        />
      </label>
      {isStop && p.sensible_stop && p.normal_day && (
        <small>
          Suggested: {price(p.sensible_stop)}. That is one normal day’s move, {share(p.normal_day)},
          from {startsAtEntry(p) ? 'the entry' : 'the price now'}.
        </small>
      )}
      <p>
        {problem ??
          `This is real money. At ${price(wanted)} GMX closes all of it and pays about ${money(then.brings)}. That is ${gain(then.gain)} for this position, after GMX’s costs.`}
      </p>
      {isStop ? (
        <p>
          The stop waits at GMX, so it also works when this server is down. GMX’s keepers carry it
          out. If the price jumps, you get less than this. GMX does not promise that a stop works,
          and it can close the position itself first.
        </p>
      ) : (
        <p>
          The order waits at GMX, so it also works when this server is down. GMX’s keepers carry it
          out, at most 1% {p.long ? 'below' : 'above'} this price. GMX does not promise it.
        </p>
      )}
      {old ? (
        <p>GMX takes some seconds for a move. Until then the old price counts.</p>
      ) : (
        <Fee report={report} />
      )}
    </ConfirmButton>
  );
}

/** The suggestion starts at the entry, unless the price is already past that stop. */
function startsAtEntry({ entry, long, normal_day: day, sensible_stop: stop }: WalletPosition) {
  const fromEntry = entry * (1 + (day ?? 0) * (long ? -1 : 1));
  return Math.abs(fromEntry - (stop ?? 0)) < entry / 10_000;
}

/** The wallet's program decides. This only says it earlier. */
function obstacle(kind: Kind, p: WalletPosition, wanted: number) {
  // A stop is where the position loses, and a take-profit where it gains.
  const below = p.long === (kind === 'stop');
  const side = below ? 'below' : 'above';
  if (!(wanted > 0) || (below ? wanted >= p.price : wanted <= p.price)) {
    return `Type a price ${side} ${price(p.price)}, the price now.`;
  }
  const end = p.liquidation;
  if (kind === 'stop' && end && (p.long ? wanted <= end : wanted >= end)) {
    return `GMX closes the position at about ${price(end)}, so a stop there comes too late.`;
  }
  return undefined;
}

function RemoveOrder({ kind, of: p }: { kind: Kind; of: WalletPosition }) {
  const name = NAMES[kind];
  return (
    <ConfirmButton
      label={`Remove the ${name}`}
      about={`of ${nameOf(p)}`}
      question={`Remove the ${name} of ${nameOf(p)}?`}
      confirm={`Remove the ${name}`}
      cancel="Keep it"
      act={change(p, kind === 'stop' ? 'remove_stop' : 'remove_take_profit')}
      shownBy={cryptoQuery.queryKey}
    >
      {kind === 'stop' && (
        <p>
          <WarningIcon /> This is real money. Without a stop you can lose all of the{' '}
          {money(p.brings)} that is in this position.
        </p>
      )}
      <p>
        GMX takes some seconds for it, and until then the order can still be carried out. Its fee
        comes back to the wallet. The network takes some cents.
      </p>
    </ConfirmButton>
  );
}

interface CloseProps {
  of: WalletPosition;
  report: WalletReport;
  /** All of it when missing. */
  part?: number;
  label: string;
}

function ClosePosition({ of: p, report, part = 1, label }: CloseProps) {
  const all = part === 1;
  const result = p.gain * part;
  return (
    <ConfirmButton
      label={label}
      about={nameOf(p)}
      question={`Close ${all ? 'all' : share(part)} of ${nameOf(p)} on GMX?`}
      confirm={all ? 'Close all of it' : `Close ${share(part)} of it`}
      cancel="Keep it open"
      act={change(p, 'close', part)}
      shownBy={cryptoQuery.queryKey}
    >
      <p>
        {all
          ? `This is real money. GMX pays about ${money(p.brings)} to the wallet at ${price(p.price)}. That is ${gain(result)} for this position, after GMX’s costs. Its stop and its take-profit are removed.`
          : `This is real money. It closes ${money(p.size * part)} of the ${money(p.size)} at about ${price(p.price)}. That part made ${gain(result)} after GMX’s costs. A gain is paid to the wallet, and a loss is taken out of the position.`}
      </p>
      {!all && (
        <p>
          What you put in stays in the position, so its leverage falls. A stop stays, for what is
          left.
        </p>
      )}
      <p>
        GMX’s keepers do it within about a minute, at most 1% away from the price now. If the price
        moves further, GMX cancels it, and nothing changes.
      </p>
      <Fee report={report} />
      {all && <p>What GMX pays is then the wallet’s money, and its rule trades with it.</p>}
    </ConfirmButton>
  );
}

// ── What was changed ──────────────────────────────────────────────────────────

/** Something happens to it within a minute. A stop can wait for weeks. */
const isOnItsWay = ({ state, change: kind, gone }: WalletChange) =>
  state === 'asked' || (state === 'placed' && !gone && kind !== 'stop' && kind !== 'take_profit');

function describe({ change: kind, amount, size }: WalletChange) {
  if (kind === 'open') {
    const behind = money(amount ?? 0);
    return size && size > (amount ?? 0) ? `Open ${money(size)} with ${behind}` : `Open for ${behind}`;
  }
  if (kind === 'close') return `Close ${amount === 1 ? 'all' : share(amount ?? 0)}`;
  if (kind === 'remove_stop') return 'Remove the stop';
  if (kind === 'remove_take_profit') return 'Remove the take-profit';
  return `${kind === 'stop' ? 'Stop' : 'Take-profit'} at ${price(amount ?? 0)}`;
}

/** What the owner and the rule wanted of the positions, and what became of it. */
function WalletChanges({ changes }: { changes: WalletChange[] }) {
  if (changes.length === 0) return null;
  return (
    <DataTable
      caption="Orders on GMX"
      rows={changes}
      columns={columns}
      rowKey={({ id }) => String(id)}
      sortedBy={{ label: 'Asked', descending: true }}
    />
  );
}

function State({ of: c }: { of: WalletChange }) {
  if (c.state === 'failed') {
    return (
      <span className="warning">
        <WarningIcon /> Not done. {c.why}
      </span>
    );
  }
  if (c.state === 'asked') return 'Is being sent';
  if (c.state === 'placed' && c.gone) return 'Not at GMX any more. Looking up why';
  if (c.state === 'placed') return isOnItsWay(c) ? 'GMX does it now' : 'Waits at GMX';
  if (c.state === 'ended') return `Over. ${c.why ?? ''}`;
  return c.ended_at ? `Done, ${moment(c.ended_at)}` : 'Done';
}

const by = (c: WalletChange) => (c.by_rule ? 'The rule' : 'You');

const columns: Column<WalletChange>[] = [
  { label: 'Asked', value: (c) => c.at, show: (c) => moment(c.at) },
  { label: 'Position', value: nameOf, show: nameOf },
  { label: 'Change', value: (c) => c.change, show: describe },
  { label: 'By', value: by, show: by },
  { label: 'State', value: (c) => c.state, show: (c) => <State of={c} /> },
  {
    label: 'GMX paid',
    numeric: true,
    value: (c) => c.paid,
    show: (c) => (c.paid === null ? '–' : money(c.paid)),
  },
];
