import { useSuspenseQuery } from '@tanstack/react-query';
import { startTransition, useState } from 'react';
import type { Account } from '../lib/accounts';
import { balancesQuery, changeOf, FIRST_RANGE, onGrid, type Point, type Range } from '../lib/balances';
import type { Exposure } from '../lib/crypto';
import { change, dollars, gain, moment, money, share } from '../lib/format';
import { onTheClock, withRoom } from '../lib/plot';
import { DataTable, type Column } from './DataTable';
import { crisp, Plot, type Pane, type Scale } from './Plot';

const DAY = 86_400_000;
const ranges: { value: Range; label: string; days: number }[] = [
  { value: 'day', label: '24 hours', days: 1 },
  { value: 'week', label: '7 days', days: 7 },
  { value: 'month', label: '30 days', days: 30 },
  { value: 'all', label: 'All', days: Infinity },
];
const TABLE_ROWS = 60;
/** A number needs this much room above or below its line. */
const LABEL = 11;

interface Props {
  /** The account, or all accounts of a kind, by the name that the server has for it. */
  of: string;
  name: string;
  now: Pick<Account, 'value' | 'exposure' | 'at'>;
  /** Whether plain coins count as something without a stop. */
  coins: boolean;
  /** Where the values come from. The crypto accounts when missing. */
  query?: typeof balancesQuery;
  /** When a value is written down. */
  when?: string;
  /** Where the dashed values come from. */
  dashed?: string;
}

const FROM_THE_BOOKS =
  'The dashed part before is worked out from the books of the account, for the times without a position.';

/** What an account was worth, and under it how much of that was at risk at the same time. */
export function BalanceChart(props: Props) {
  const { of, name, now, coins, query = balancesQuery, when = 'every five minutes' } = props;
  const { dashed = FROM_THE_BOOKS } = props;
  const [range, setRange] = useState(FIRST_RANGE);
  const { data: balances } = useSuspenseQuery(query(of, range));
  const { label, days } = ranges.find(({ value }) => value === range)!;
  const current =
    now.value !== null && now.at !== null
      ? { at: now.at, value: now.value, exposure: now.exposure }
      : undefined;
  const { times, slots, slotOf } = onGrid(balances, current);
  const newest = slots.at(-1);
  const since = balances.points[0]?.at;
  const choices = (
    <fieldset className="choices">
      <legend className="unseen">Time</legend>
      {ranges.map(({ value, label }) => (
        <label key={value}>
          <input
            type="radio"
            name="range"
            checked={range === value}
            // The graph stays until the other one is there.
            onChange={() => startTransition(() => setRange(value))}
          />
          {label}
        </label>
      ))}
    </fieldset>
  );
  if (!newest || since === undefined) {
    return (
      <div className="chart">
        {choices}
        <p className="muted">
          There is no line for this time yet. The value is written down {when} from now on.
        </p>
      </div>
    );
  }
  // The account, or what was written down about it, can be younger than that.
  const whole = newest.at - since > 0.97 * days * DAY;
  const { gain: won, share: part } = changeOf(balances, newest.value);
  const { highest, lowest, moves } = balances;
  const flat = !highest || !lowest || highest.value - lowest.value < 0.01;
  const ends = flat ? [] : [highest.value, lowest.value];
  const known = (first: number, last: number) =>
    slots.slice(first, last + 1).filter((slot) => slot !== undefined);

  const value: Pane = {
    share: 0.54,
    range: (first, last) => {
      const [low, high] = withRoom([...known(first, last).map((p) => p.value), ...ends]);
      // The highest and the lowest have their words outside of their lines.
      const room = (high - low) * 0.06;
      return [low - room, high + room];
    },
    format: (amount) => (Math.abs(amount) >= 1_000 ? dollars(amount) : money(amount)),
    draw: (scale) => (
      <>
        {!flat && (
          <>
            <LevelLine scale={scale} name="Highest" value={highest.value} above />
            <LevelLine scale={scale} name="Lowest" value={lowest.value} />
          </>
        )}
        {moves.map(({ at, amount }) => (
          <Move key={at} x={scale.x(slotOf(at))} amount={amount} scale={scale} />
        ))}
        <Lines slots={slots} scale={scale} />
      </>
    ),
    tags: [{ value: newest.value, className: 'chosen' }],
    pointed: (i) => slots[i]?.value ?? NaN,
  };
  const risk = (title: string, size: number, part: keyof Exposure, className: string): Pane => {
    const at = (point?: Point) =>
      point?.exposure && point.value > 0 ? point.exposure[part] / point.value : undefined;
    return {
      share: size,
      title,
      range: (first, last) => [
        0,
        // The title needs the upper part.
        Math.max(...known(first, last).map((point) => at(point) ?? 0), 0.01) * 1.6,
      ],
      format: share,
      draw: (scale) => <Area slots={slots} of={at} scale={scale} className={className} />,
      tags: [{ value: at(newest) ?? NaN, className: `${className}-tag` }],
      pointed: (i) => at(slots[i]) ?? NaN,
    };
  };
  const without = coins ? 'In coins and positions without a stop' : 'In positions without a stop';
  const timeOf = (i: number) => moment(times[i]!);
  return (
    <figure className="chart">
      <Plot
        className="balance"
        label={`The value of ${name} and its risk since ${moment(since)}. The table below has the numbers.`}
        name={`${of} ${range}`}
        times={times.map((time) => onTheClock(time / 1000))}
        pointer={{ name: timeOf, width: 128 }}
        from={0}
        panes={[
          value,
          risk('Lost if the price hits every stop', 0.23, 'at_stops', 'stops'),
          risk(`${without}: nothing limits this loss`, 0.23, 'without_stop', 'open'),
        ]}
        controls={
          <div className="range">
            <p className="change">
              <span className={won < 0 ? 'down' : 'up'}>
                {gain(won)}
                {part !== null && ` (${change(part)})`}
              </span>{' '}
              <span className="muted">{whole ? `in ${label}` : `since ${moment(since)}`}</span>
            </p>
            {choices}
          </div>
        }
        reading={(i) => <Reading at={timeOf(i)} point={slots[i]} />}
      />
      <figcaption>
        <Origin since={balances.since} points={balances.points} when={when} dashed={dashed} />
        {moves.length > 0 && (
          <small>
            Arrows mark money that you moved in or out. It counts as neither a gain nor a loss.
          </small>
        )}
        <details>
          <summary>The last values as a table</summary>
          <DataTable
            caption={`Values of ${name}`}
            rows={balances.points.slice(-TABLE_ROWS)}
            columns={columns}
            rowKey={({ at }) => String(at)}
            sortedBy={{ label: 'Time', descending: true }}
          />
        </details>
      </figcaption>
    </figure>
  );
}

function Origin(props: { since: number | null; points: Point[]; when: string; dashed: string }) {
  const { since, points, when, dashed } = props;
  const guessed = points.some((point) => point.worked_out);
  return (
    <small>
      {since ? `Written down since ${moment(since)}, ${when}.` : ''} Shares are of the
      account at that time.{' '}
      {guessed && dashed}
    </small>
  );
}

function Reading({ at, point }: { at: string; point?: Point }) {
  if (!point) return <span>{at}: nothing was written down</span>;
  const { value, exposure } = point;
  const told = (amount: number) =>
    value > 0 ? `${money(amount)} (${share(amount / value)})` : money(amount);
  return (
    <>
      <span>{at}</span>
      <span>Value {money(value)}</span>
      {exposure ? (
        <>
          <span>Lost at the stops {told(exposure.at_stops)}</span>
          <span>Without a stop {told(exposure.without_stop)}</span>
        </>
      ) : (
        <span>The risk was not known</span>
      )}
    </>
  );
}

// ── The marks ─────────────────────────────────────────────────────────────────

/** Runs of points without anything missing between them. */
function runsOf(slots: (Point | undefined)[], use: (point: Point) => boolean) {
  const runs: { at: number; point: Point }[][] = [];
  let open = false;
  slots.forEach((point, at) => {
    if (!point) return;
    if (!use(point)) {
      open = false;
      return;
    }
    if (!open || point.gap) runs.push([]);
    runs.at(-1)!.push({ at, point });
    open = true;
  });
  return runs;
}

function Lines({ slots, scale }: { slots: (Point | undefined)[]; scale: Scale }) {
  const { x, y } = scale;
  const place = ({ at, point }: { at: number; point: Point }) => `${x(at)} ${y(point.value)}`;
  return runsOf(slots, () => true).map((run) => {
    const first = run[0]!;
    if (run.length === 1) {
      return <circle key={first.at} cx={x(first.at)} cy={y(first.point.value)} r={2.5} />;
    }
    // A line to or from a value that is worked out is not certain either.
    const parts: { worked: boolean; line: typeof run }[] = [];
    run.slice(1).forEach((next, i) => {
      const last = run[i]!;
      const worked = last.point.worked_out || next.point.worked_out;
      if (parts.at(-1)?.worked !== worked) parts.push({ worked, line: [last] });
      parts.at(-1)!.line.push(next);
    });
    return (
      <g key={first.at}>
        {parts.map(({ worked, line }) => (
          <path
            key={line[0]!.at}
            className={worked ? 'chosen worked' : 'chosen'}
            d={`M${line.map(place).join('L')}`}
          />
        ))}
      </g>
    );
  });
}

interface AreaProps {
  slots: (Point | undefined)[];
  of: (point: Point) => number | undefined;
  scale: Scale;
  className: string;
}

function Area({ slots, of, scale, className }: AreaProps) {
  const { x, y, height } = scale;
  return runsOf(slots, (point) => of(point) !== undefined).map((run) => {
    const [first, last] = [x(run[0]!.at), Math.max(x(run.at(-1)!.at), x(run[0]!.at) + 1)];
    const line = run.map(({ at, point }) => `${x(at)} ${y(of(point)!)}`).join('L');
    return (
      <g key={run[0]!.at} className={className}>
        <path className="fill" d={`M${first} ${height}L${line}L${last} ${height}Z`} />
        <path className="top" d={`M${line}`} />
      </g>
    );
  });
}

interface LevelProps {
  scale: Scale;
  name: string;
  value: number;
  above?: boolean;
}

function LevelLine({ scale, name, value, above = false }: LevelProps) {
  const at = scale.y(value);
  return (
    <>
      <path className="level" d={`M0 ${crisp(at)}H${scale.x(scale.last) + scale.step}`} />
      <text className="note" x={8} y={at + (above ? -LABEL : LABEL)}>
        {name} {money(value)}
      </text>
    </>
  );
}

/** An arrow at the lower edge: up for money that came in. */
function Move({ x, amount, scale }: { x: number; amount: number; scale: Scale }) {
  const base = scale.height - 4;
  const tip = amount > 0 ? base - 9 : base;
  const foot = amount > 0 ? base : base - 9;
  return (
    <g className="move">
      <path d={`M${x} ${tip}L${x - 5} ${foot}H${x + 5}Z`} />
      <text className="note" x={x + 9} y={base - 5}>
        {money(Math.abs(amount))} {amount > 0 ? 'in' : 'out'}
      </text>
    </g>
  );
}

const or = (value: number | undefined) => (value === undefined ? '–' : money(value));

const columns: Column<Point>[] = [
  { label: 'Time', value: (p) => p.at, show: (p) => moment(p.at) },
  { label: 'Value', numeric: true, value: (p) => p.value, show: (p) => money(p.value) },
  {
    label: 'Lost at the stops',
    numeric: true,
    value: (p) => p.exposure?.at_stops ?? null,
    show: (p) => or(p.exposure?.at_stops),
  },
  {
    label: 'Without a stop',
    numeric: true,
    value: (p) => p.exposure?.without_stop ?? null,
    show: (p) => or(p.exposure?.without_stop),
  },
  {
    label: 'Long',
    numeric: true,
    value: (p) => p.exposure?.long ?? null,
    show: (p) => or(p.exposure?.long),
  },
  {
    label: 'Short',
    numeric: true,
    value: (p) => p.exposure?.short ?? null,
    show: (p) => or(p.exposure?.short),
  },
];
