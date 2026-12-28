import type { ReactNode } from 'react';
import { compact, day, dayOf, moment, price, soon } from '../lib/format';
import { clusters, nameOf, placeOf, told, type Happening, type Mark } from '../lib/marks';
import { onTheClock, withRoom } from '../lib/plot';
import type { Bar } from '../lib/queries';
import { crisp, Plot, type Pane, type Scale } from './Plot';
import { Candles, Columns } from './PriceChart';

/** About how wide a letter of a label is. */
const LETTER = 6.2;
const LINE = 15;
/** Flags stand in so many rows above the prices. */
const ROWS = 4;
/** Marks that are closer than this look like one. */
const NEAR = 9;
/** With more than this, the lines of what is over would hide the prices. */
const MOST_PAST = 16;
/** A narrow chart has no room to say whose a line is. */
const NARROW = 480;
/** A price farther away than this would press the candles flat, so it is only named. */
const FAR = 0.25;

interface Props {
  /** For people who cannot see it. */
  label: string;
  /** Another name puts the chart back to its first view. */
  name: string;
  /** Oldest first, and the last one with the price of now. */
  bars: Bar[];
  hourly: boolean;
  /** How many of them are on show at first. */
  shown: number;
  marks: Mark[];
  happenings?: Happening[];
  /** The one that a person has chosen, with everything that is known of it. */
  chosen?: Mark;
  /** Shows how much was traded, in dollars. */
  volume?: boolean;
  /** What the reading adds about how much was traded. */
  aboutVolume?: (volume: number) => string;
  children?: ReactNode;
}

/** The prices of a coin, with when positions were opened and where they are going to be closed. */
export function MarkChart(props: Props) {
  const { label, name, bars, hourly, shown, marks, happenings = [], chosen } = props;
  const newest = bars.at(-1)!;
  const times = bars.map(({ time }) => time * 1000);
  const drawn = chosen ? [chosen] : marks;
  const timeOf = (i: number) => (hourly ? moment(times[i]!) : day(bars[i]!.time));
  const happened = [
    ...drawn.flatMap((mark): Happening[] =>
      mark.entry === null
        ? []
        : [{ kind: 'entry', name: nameOf(mark), side: mark.side, at: mark.at, price: mark.entry }],
    ),
    ...happenings,
  ];
  const levels = drawn
    .flatMap(({ entry, stops, targets, wayOut }) => [
      ...(chosen && entry !== null ? [entry] : []),
      ...(chosen && wayOut ? [wayOut.price] : []),
      ...stops.flatMap((stop) => [
        stop.price,
        ...(chosen ? stop.steps.map(([, step]) => step) : []),
      ]),
      ...targets.flatMap(({ from, to }) => [from, to]),
    ])
    .filter((level) => Math.abs(level / newest.close - 1) < FAR);

  const prices: Pane = {
    share: props.volume ? 0.78 : 1,
    range: (first, last) => {
      const [low, high] = withRoom([
        ...bars.slice(first, last + 1).flatMap((bar) => [bar.low, bar.high]),
        ...levels,
      ]);
      // The flags stand above the prices.
      return [low, happened.length ? high + (high - low) * 0.16 : high];
    },
    format: price,
    draw: (scale) => {
      const place = (at: number) => placeOf(times, at);
      // What is only planned has no start, so its lines go across the whole chart.
      const startOf = ({ entry, at }: Mark) => (entry === null ? -1 : place(at));
      return (
        <>
          {drawn.map((mark) => (
            <Targets key={mark.key} of={mark} from={startOf(mark)} scale={scale} />
          ))}
          <Candles bars={bars} scale={scale} />
          {drawn.map((mark) => (
            <Stops key={mark.key} of={mark} place={place} scale={scale} />
          ))}
          {chosen && <Chosen of={chosen} from={place(chosen.at)} scale={scale} />}
          <Labels marks={drawn} chosen={chosen} scale={scale} />
          <Happenings all={happened} place={place} scale={scale} />
        </>
      );
    },
    tags: [
      { value: newest.close, className: newest.close >= newest.open ? 'up' : 'down' },
      ...(chosen ? chosen.stops.map((stop) => ({ value: stop.price, className: 'other' })) : []),
      ...(chosen && chosen.entry !== null ? [{ value: chosen.entry, className: 'chosen' }] : []),
    ],
    pointed: (i) => bars[i]!.close,
  };
  const volume: Pane = {
    share: 0.22,
    range: (first, last) => [
      0,
      (Math.max(...bars.slice(first, last + 1).map((bar) => bar.volume ?? 0)) || 1) * 1.1,
    ],
    format: compact,
    draw: (scale) => <Columns bars={bars} scale={scale} />,
  };
  return (
    <figure className="chart">
      <Plot
        label={label}
        name={name}
        times={bars.map(({ time }) => (hourly ? onTheClock(time) : time))}
        pointer={{ name: timeOf, width: hourly ? 128 : 84 }}
        from={Math.max(bars.length - shown, 0)}
        panes={props.volume ? [prices, volume] : [prices]}
        movable
        controls={<Legend marks={drawn} happenings={happened} />}
        reading={(i) => {
          const bar = bars[i]!;
          const here = happened.filter(({ at }) => placeOf(times, at) === i);
          return (
            <>
              <span>{timeOf(i)}</span>
              <span>Open {price(bar.open)}</span>
              <span>High {price(bar.high)}</span>
              <span>Low {price(bar.low)}</span>
              <span>
                {i === bars.length - 1 ? 'Now' : 'Close'} {price(bar.close)}
              </span>
              {props.volume && <span>{props.aboutVolume?.(bar.volume ?? 0)}</span>}
              {here.map((one) => (
                <strong key={`${one.kind} ${one.name} ${one.at}`}>
                  {one.name}, {one.kind} {price(one.price)}
                </strong>
              ))}
            </>
          );
        }}
      />
      {props.children}
    </figure>
  );
}

/** The shapes, each with its word. */
function Legend({ marks, happenings }: { marks: Mark[]; happenings: Happening[] }) {
  const has = (kind: Happening['kind']) => happenings.some((one) => one.kind === kind);
  return (
    <p className="reading">
      {has('entry') && <span className="sign">▲ Long, ▼ short: entry</span>}
      {has('exit') && <span className="sign">× Exit</span>}
      {marks.some(({ stops }) => stops.length > 0) && <span className="key stop">Stop</span>}
      {marks.some(({ targets }) => targets.length > 0) && <span className="key aim">Target</span>}
    </p>
  );
}

// ── Lines and areas ───────────────────────────────────────────────────────────

const rightOf = ({ x, last, step }: Scale) => x(last) + step;
/** Where a line begins that belongs to a position. `from` is negative when that is too old. */
const leftOf = ({ x }: Scale, from: number) => (from < 0 ? 0 : Math.max(x(from), 0));

interface PartProps {
  of: Mark;
  from: number;
  scale: Scale;
}

function Targets({ of: { targets }, from, scale }: PartProps) {
  const [left, right] = [leftOf(scale, from), rightOf(scale)];
  return targets.map((target) => {
    const edges = [scale.y(target.from), scale.y(target.to)];
    const [top, bottom] = [Math.min(...edges), Math.max(...edges)];
    return (
      <rect
        key={target.from}
        className="aim"
        x={left}
        y={top}
        width={Math.max(right - left, 0)}
        height={Math.max(bottom - top, 2)}
      />
    );
  });
}

interface StopsProps {
  of: Mark;
  place: (at: number) => number;
  scale: Scale;
}

/** A stop that follows the price has steps, as far back as somebody wrote them down. */
function Stops({ of: { at, entry, stops }, place, scale }: StopsProps) {
  const { x, y } = scale;
  const right = rightOf(scale);
  return stops.map(({ price: now, steps }, i) => {
    // Without anything written down there is only the price of now, for all of the time.
    const known = steps.length ? steps : [[at, now] as const];
    let path = '';
    known.forEach(([since, level], n) => {
      const left = entry === null ? 0 : leftOf(scale, place(Math.max(since, at)));
      path += `${n ? 'H' : 'M'}${left}${n ? 'V' : ' '}${crisp(y(level))}`;
    });
    const level = crisp(y(now));
    // The history gets its line some seconds after the stop has moved.
    path += `H${right - (known.at(-1)![1] === now ? 0 : x(1) - x(0))}V${level}H${right}`;
    return <path key={i} className="stop" d={path} />;
  });
}

/** The entry and the ways out that only one position at a time has room for. */
function Chosen({ of: { entry, wayOut, limit }, from, scale }: PartProps) {
  const [left, right] = [leftOf(scale, from), rightOf(scale)];
  const across = (level: number) => `M${left} ${crisp(scale.y(level))}H${right}`;
  return (
    <>
      {entry !== null && <path className="chosen thin" d={across(entry)} />}
      {wayOut && <path className="way" d={across(wayOut.price)} />}
      {limit != null && <path className="way" d={across(limit)} />}
    </>
  );
}

// ── Words ─────────────────────────────────────────────────────────────────────

interface Label {
  kind: string;
  /** What several of the kind are called. */
  many: string;
  text: string;
  place: number;
}

/** What each line is, at its right end. Lines that nearly touch share their words. */
function Labels({ marks, chosen, scale }: { marks: Mark[]; chosen?: Mark; scale: Scale }) {
  const { y, height } = scale;
  const right = rightOf(scale) - 6;
  const all: Label[] = [];
  const add = (kind: string, many: string, level: number, text: string) =>
    all.push({ kind, many, text, place: y(level) });
  for (const mark of marks) {
    const of = chosen || !mark.who || right < NARROW ? '' : `, ${nameOf(mark)}`;
    for (const { price: level, share } of mark.stops) {
      add('stop', 'stops', level, `Stop ${price(level)}${share < 1 ? ' for a part' : ''}${of}`);
    }
    for (const { from, to, reached_at: reached } of mark.targets) {
      const far = Math.abs(y(to)) < Math.abs(y(from)) ? Math.max(from, to) : Math.min(from, to);
      const area = from === to ? price(from) : `${price(from)} to ${price(to)}`;
      add('target', 'targets', far, `Target ${area}${reached ? ', reached' : ''}${of}`);
    }
  }
  if (chosen) {
    const { entry, wayOut, limit } = chosen;
    if (entry !== null) add('entry', 'entries', entry, `Entry ${price(entry)}`);
    if (wayOut) {
      const side = wayOut.below ? 'below' : 'above';
      const text = `Gets out ${side} ${price(wayOut.price)} at its next decision, ${soon(wayOut.at)}`;
      add('way', 'ways', wayOut.price, text);
    }
    if (limit != null) add('limit', 'limits', limit, `The exchange closes it at ${price(limit)}`);
  }
  const outside = (label: Label) => label.place < 0 || label.place > height;
  const seen = all.filter((label) => !outside(label)).sort((a, b) => a.place - b.place);
  const kinds = [...new Set(seen.map(({ kind }) => kind))];
  const groups = kinds
    .flatMap((kind) =>
      clusters(
        seen.filter((label) => label.kind === kind),
        LINE,
      ),
    )
    .map((group) => ({
      place: group[0]!.place,
      text: group.length === 1 ? group[0]!.text : `${group.length} ${group[0]!.many}`,
    }))
    .sort((a, b) => a.place - b.place);
  let lowest = -Infinity;
  const below = all.filter(({ place }) => place > height);
  const above = all.filter(({ place }) => place < 0);
  return (
    <>
      {groups.map(({ place, text }) => {
        // Above its line, but below the words before it.
        const at = (lowest = Math.max(place - 8, lowest + LINE, 8));
        return (
          <text key={`${text} ${place}`} className="note end" x={right} y={at}>
            {text}
          </text>
        );
      })}
      {below.length > 0 && (
        <text className="note" x={8} y={height - 9}>
          ↓ {away(below)}
        </text>
      )}
      {above.length > 0 && (
        <text className="note" x={8} y={LINE * ROWS + 12}>
          ↑ {away(above)}
        </text>
      )}
    </>
  );
}

/** What is not in the picture, because it is too far from the price. */
const away = (labels: Label[]) =>
  labels.length === 1
    ? labels[0]!.text
    : `${labels.length} lines are farther away. Choose a position to see its own`;

interface HappeningsProps {
  all: Happening[];
  place: (at: number) => number;
  scale: Scale;
}

/** A line across the prices at every entry and exit, with a flag that says whose it is. */
function Happenings({ all, place, scale }: HappeningsProps) {
  const { x, y, height, first, last } = scale;
  const right = rightOf(scale);
  const placed = all
    .map((one) => ({ ...one, slot: place(one.at) }))
    .map((one) => ({ ...one, place: one.slot < 0 ? -Infinity : x(one.slot) }))
    .sort((a, b) => a.at - b.at);
  // Older than what is on show. An exit from then is over, and an entry can still be open.
  const older = placed.filter((one) => one.place < 0 && one.kind === 'entry');
  const open = older.filter(
    (entry) => !all.some((one) => one.kind === 'exit' && one.name === entry.name && one.at > entry.at),
  );
  const seen = placed.filter(({ slot, place }) => place >= 0 && slot >= first && slot <= last);
  const isPast = ({ past = false }: Happening) => past;
  // The words of what is still open go first.
  const groups = [
    ...clusters(
      seen.filter((one) => !isPast(one)),
      NEAR,
    ),
    ...clusters(seen.filter(isPast), NEAR),
  ];
  // On a phone, what is over makes room for what is open.
  const squeezed = right < NARROW && !seen.every(isPast);
  const crowded = squeezed || seen.filter(isPast).length > MOST_PAST;
  /** The parts of each row that have words already. */
  const taken = Array.from({ length: ROWS }, (): [number, number][] => []);
  const names = groups.map((group) => {
    const at = group[0]!.place;
    const arrow = signOf(group);
    const write = (text: string) => {
      const width = text.length * LETTER + 8;
      const start = at + width > right ? at - width : at + 5;
      const row = taken.findIndex((words) =>
        words.every(([from, to]) => start + width < from || start > to),
      );
      if (row < 0 || start < 0) return undefined;
      taken[row]!.push([start, start + width]);
      return { text, start, row };
    };
    if (crowded && isPast(group[0]!)) return { group, at };
    return { group, at, word: write(`${arrow} ${told(group)}`) ?? write(arrow) };
  });
  return (
    <>
      {names.flatMap(({ group }) =>
        [...new Set(group.map((one) => `${lookOf(one)} ${one.place}`))].map((key) => {
          const [look, where] = key.split(/ (?=[^ ]+$)/) as [string, string];
          const top = crowded && isPast(group[0]!) ? height - 12 : 0;
          return <path key={key} className={look} d={`M${crisp(Number(where))} ${top}V${height}`} />;
        }),
      )}
      {seen.map((one) => (
        <Sign key={`${one.kind} ${one.name} ${one.at}`} of={one} x={one.place} y={y(one.price)} />
      ))}
      {names.map(
        ({ word }) =>
          word && (
            <text
              key={`${word.row} ${word.start}`}
              className="flag"
              x={word.start}
              y={10 + word.row * LINE}
            >
              {word.text}
            </text>
          ),
      )}
      {open.length > 0 && (
        <text className="note" x={8} y={height - (LINE + 9)}>
          ← {open.length === 1 ? open[0]!.name : `${open.length} positions`}: opened{' '}
          {open.length === 1 ? dayOf(open[0]!.at) : 'earlier than this chart shows'}
        </text>
      )}
    </>
  );
}

const lookOf = ({ kind, past }: Happening) => (past ? `${kind} past` : kind);

const arrows = { long: '▲', short: '▼' };

function signOf(group: Happening[]) {
  const signs = new Set(
    group.map(({ kind, side }) => (kind === 'exit' ? '×' : side ? arrows[side] : '+')),
  );
  return [...signs].join('');
}

/** A triangle in the direction of the position, or a cross where it ended. */
function Sign({ of: { kind, side, past }, x, y }: { of: Happening; x: number; y: number }) {
  if (kind === 'exit') {
    return <path className="cross" d={`M${x - 4} ${y - 4}l8 8M${x + 4} ${y - 4}l-8 8`} />;
  }
  if (!side) return <circle className="arrow" cx={x} cy={y} r={4} />;
  const up = side === 'long' ? 1 : -1;
  return <path className={past ? 'arrow past' : 'arrow'} d={`M${x} ${y - 6 * up}l6 ${11 * up}h-12Z`} />;
}
