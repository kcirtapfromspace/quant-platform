import {
  Fragment,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useRef,
  useState,
  type PointerEvent,
  type ReactNode,
  type RefObject,
} from 'react';
import { day as dayName } from '../lib/format';
import {
  between,
  dayLabels,
  moveRange,
  moveView,
  roundNumbers,
  roundRatios,
  type Range,
  type View,
} from '../lib/plot';

const DAYS_HEIGHT = 28;
const TAG_HEIGHT = 20;
const LETTER = 7;
/** Keeps the newest day away from the axis. */
const EDGE = 6;

/** Where to draw, in pixels. */
export interface Scale {
  /** The middle of a day, given its position in the list. */
  x: (i: number) => number;
  y: (value: number) => number;
  /** The width of one day. */
  step: number;
  height: number;
  /** The first and the last day on show. */
  first: number;
  last: number;
}

/** One of the parts above each other. They share the days, and each has its own values. */
export interface Pane {
  /** The part of the height that it gets. */
  share: number;
  /** What it shows, where the chart has several parts. */
  title?: string;
  /** The lowest and the highest value to show for the days from `first` to `last`. */
  range: (first: number, last: number) => Range;
  /** The same distance for the same ratio, instead of for the same difference. */
  ratios?: boolean;
  format: (value: number) => string;
  draw: (scale: Scale) => ReactNode;
  /** Values that always have a label on the axis. */
  tags?: { value: number; className: string }[];
  /** The value of a day that gets a line and a label while the pointer is on it. NaN for none. */
  pointed?: (i: number) => number;
}

interface Props {
  /** What the chart shows, for people who cannot see it. */
  label: string;
  /** Another name puts the chart back to its first view. */
  name: string;
  /** The days in seconds, oldest first. */
  times: number[];
  /** What the pointer says about where it is, and how wide that is. The day when missing. */
  pointer?: { name: (i: number) => string; width: number };
  /** The position of the first day on show, until somebody moves the chart. */
  from: number;
  panes: [Pane, ...Pane[]];
  /** Whether it can be dragged and zoomed, and the values of the first pane stretched. */
  movable?: boolean;
  /** Next to `canvas`, for a chart of another height. */
  className?: string;
  controls: ReactNode;
  /** The numbers of one day: the one under the pointer, or else the last. */
  reading: (i: number) => ReactNode;
}

/** What somebody did with the chart. */
interface Hand {
  name: string;
  view?: View;
  /** The values of the first pane, once somebody has stretched them. */
  values?: Range;
  /** Where the pointer is, as a share of the width. */
  pointer?: number;
}

export function Plot(props: Props) {
  const { label, name, times, from, panes, movable, controls, reading } = props;
  const { name: nameOf, width: tagWidth } = props.pointer ?? {
    name: (i: number) => dayName(times[i]!),
    width: 84,
  };
  const box = useRef<HTMLDivElement>(null);
  const { width, height } = useSize(box);
  const [lastHand, setHand] = useState<Hand>({ name });
  const hand = lastHand.name === name ? lastHand : { name };
  // Forgotten for good, or it would be back together with its name.
  if (hand !== lastHand) setHand(hand);
  const change = (next: (hand: Hand) => Partial<Hand>) =>
    setHand((hand) => ({ ...hand, ...next(hand) }));

  const count = times.length;
  const home = { from, to: count };
  const see = ({ view = home, values }: Hand) => {
    const first = Math.floor(view.from);
    const last = Math.min(Math.ceil(view.to), count) - 1;
    const fit = panes[0].range(first, last);
    return { view, first, last, fit, values: values ? moveRange(values, fit, 0, 1) : fit };
  };
  const { view, first, last, values } = see(hand);

  // As wide as the longest label can get, so that moving the chart does not change its width.
  const letters = panes.flatMap(({ range, format }, i) =>
    [...range(0, count - 1), ...(i === 0 ? values : [])].map((value) => format(value).length),
  );
  const right = Math.max(width - Math.max(...letters) * LETTER - 20, EDGE + 1);
  const bottom = Math.max(height - DAYS_HEIGHT, 1);
  const daysWidth = right - EDGE;
  const valuesHeight = Math.round(panes[0].share * bottom);
  const step = daysWidth / (view.to - view.from);
  const x = (i: number) => (i + 0.5 - view.from) * step;

  const { pointer } = hand;
  const pointed =
    pointer !== undefined && pointer >= 0 && pointer < 1
      ? Math.min(Math.floor(view.from + pointer * (view.to - view.from)), count - 1)
      : undefined;

  const shareAt = (clientX: number) =>
    (clientX - box.current!.getBoundingClientRect().left) / daysWidth;
  const move = (held: number, dropped: number, zoom = 1) =>
    change(({ view = home }) => ({ view: moveView(view, count, held, dropped, zoom) }));
  /** Moves the values down by some pixels, and shows `zoom` times as many. */
  const moveValues = (pixels: number, zoom = 1) =>
    change((hand) => {
      const { values, fit } = see(hand);
      return { values: moveRange(values, fit, pixels / valuesHeight, zoom) };
    });

  const onWheel = useEffectEvent((event: WheelEvent) => {
    event.preventDefault();
    const at = shareAt(event.clientX);
    const pixels = event.deltaMode === WheelEvent.DOM_DELTA_PIXEL ? 1 : 16;
    if (Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
      move(at, at - (event.deltaX * pixels) / daysWidth);
    } else {
      // Two fingers on a trackpad arrive as small steps with the control key.
      move(at, at, Math.exp(event.deltaY * pixels * (event.ctrlKey ? 0.01 : 0.002)));
    }
  });
  useEffect(() => {
    if (!movable) return;
    const element = box.current!;
    const listen = (event: WheelEvent) => onWheel(event);
    // React listens in a way that cannot keep the page from scrolling.
    element.addEventListener('wheel', listen, { passive: false });
    return () => element.removeEventListener('wheel', listen);
  }, [movable]);

  /** Where each finger or pressed mouse button is. */
  const held = useRef(new Map<number, Held>());
  /** The chart as it was before the first of them. */
  const before = useRef(hand);
  const onPointerDown = (event: PointerEvent) => {
    if (movable && event.button === 0) {
      if (held.current.size === 0) before.current = hand;
      event.currentTarget.setPointerCapture(event.pointerId);
      held.current.set(event.pointerId, { x: shareAt(event.clientX), y: event.clientY });
    }
    onPointerMove(event);
  };
  const onPointerMove = (event: PointerEvent) => {
    const pointer = shareAt(event.clientX);
    if (held.current.has(event.pointerId)) {
      const last = grip(held.current);
      const next = grip(held.current.set(event.pointerId, { x: pointer, y: event.clientY }));
      move(last.middle, next.middle, last.gap / next.gap);
      // Values that fit the days have nowhere to go.
      if (hand.values) moveValues(next.height - last.height);
    }
    change(() => ({ pointer }));
  };
  const release = (event: PointerEvent) => held.current.delete(event.pointerId);
  const forget = () => change(() => ({ pointer: undefined }));

  /** How high the pointer that stretches the values is. */
  const stretching = useRef<number>(undefined);
  const stretch = (event: PointerEvent) => {
    if (stretching.current === undefined || !event.isPrimary) return;
    // Up makes the chart taller, so fewer values are on show.
    moveValues(0, Math.exp((2 * (event.clientY - stretching.current)) / valuesHeight));
    stretching.current = event.clientY;
    // The days do not follow a pointer that is busy here.
    event.stopPropagation();
  };
  const stopStretching = () => {
    stretching.current = undefined;
  };

  let top = 0;
  return (
    <>
      <div className="controls">
        {controls}
        <p className="reading">{reading(pointed ?? count - 1)}</p>
      </div>
      <div
        ref={box}
        className={['canvas', movable && 'movable', props.className].filter(Boolean).join(' ')}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={release}
        // The page scrolls instead, so the finger was not meant for the chart.
        onPointerCancel={(event) => {
          release(event);
          const { view, values } = before.current;
          change(() => ({ view, values, pointer: undefined }));
        }}
        // A finger is lifted to see the chart, so its day stays.
        onPointerLeave={(event) => event.pointerType !== 'touch' && forget()}
        onDoubleClick={() => change(() => ({ view: undefined, values: undefined }))}
      >
        <svg role="img" aria-label={label}>
          {width > 0 && (
            <>
              {dayLabels(times, first, last, right / 72).map(({ at, year, text }) => {
                const middle = x(at);
                return (
                  middle > 16 &&
                  middle < right && (
                    <text key={at} className={year ? 'year' : 'day'} x={middle} y={bottom + 14}>
                      {text}
                    </text>
                  )
                );
              })}
              {panes.map((pane, i) => {
                const start = top;
                top += pane.share * bottom;
                return (
                  <g key={i} transform={`translate(0 ${Math.round(start)})`}>
                    {i > 0 && <path className="grid" d={`M0 .5H${width}`} />}
                    <PaneParts
                      pane={pane}
                      range={i === 0 ? values : pane.range(first, last)}
                      scale={{ x, step, first, last, height: Math.round(pane.share * bottom) }}
                      right={right}
                      width={width}
                      pointed={pointed}
                    />
                  </g>
                );
              })}
              {pointed !== undefined && (
                <>
                  <path className="pointer" d={`M${crisp(x(pointed))} 0V${bottom}`} />
                  <g
                    className="tag pointed day"
                    transform={`translate(${between(x(pointed), tagWidth / 2, right - tagWidth / 2)} ${bottom + 14})`}
                  >
                    <rect
                      x={-tagWidth / 2}
                      y={-TAG_HEIGHT / 2}
                      width={tagWidth}
                      height={TAG_HEIGHT}
                      rx={3}
                    />
                    <text>{nameOf(pointed)}</text>
                  </g>
                </>
              )}
            </>
          )}
        </svg>
        {movable && width > 0 && (
          <div
            className="stretch"
            style={{ left: right, height: valuesHeight }}
            onPointerDown={(event) => {
              event.stopPropagation();
              if (event.button !== 0 || !event.isPrimary) return;
              event.currentTarget.setPointerCapture(event.pointerId);
              stretching.current = event.clientY;
            }}
            onPointerMove={stretch}
            onPointerUp={stopStretching}
            onPointerCancel={stopStretching}
            onDoubleClick={(event) => {
              event.stopPropagation();
              change(() => ({ values: undefined }));
            }}
          />
        )}
      </div>
    </>
  );
}

interface PaneProps {
  pane: Pane;
  range: Range;
  scale: Omit<Scale, 'y'>;
  /** Where the values end and the axis starts. */
  right: number;
  width: number;
  pointed?: number;
}

function PaneParts({ pane, range: [low, high], scale, right, width, pointed }: PaneProps) {
  const { height } = scale;
  const place = pane.ratios ? Math.log : (value: number) => value;
  const [end, start] = [place(low), place(high)];
  const y = (value: number) => ((start - place(value)) / (start - end)) * height;
  const numbers = pane.ratios ? roundRatios : roundNumbers;
  const inside = (at: number, room: number) => at >= room && at <= height - room;

  let lowest = -Infinity;
  const tags = (pane.tags ?? [])
    .map((tag) => ({ ...tag, at: y(tag.value) }))
    .filter(({ at }) => inside(at, 0))
    .sort((a, b) => a.at - b.at)
    .map((tag) => ({ ...tag, at: (lowest = Math.max(tag.at, lowest + TAG_HEIGHT)) }));
  const wanted = pointed === undefined ? undefined : pane.pointed?.(pointed);
  const value = wanted !== undefined && inside(y(wanted), 0) ? wanted : undefined;
  const taken = tags.map(({ at }) => at);
  if (value !== undefined) taken.push(y(value));
  const tag = (value: number, at: number, className: string, key?: number) => (
    <g key={key} className={`tag ${className}`} transform={`translate(${right} ${at})`}>
      <rect y={-TAG_HEIGHT / 2} width={width - right} height={TAG_HEIGHT} rx={3} />
      <text x={10}>{pane.format(value)}</text>
    </g>
  );

  return (
    <>
      {numbers(low, high, height / 40).map((number) => {
        const at = y(number);
        // Too close to the edge there is no room for the number. The lowest is only a base line.
        if (!inside(at, 8) && number !== low) return null;
        // Squeezed values leave room below zero, where none of ours can be.
        if (number < 0) return null;
        const free = inside(at, 8) && taken.every((other) => Math.abs(other - at) > 16);
        return (
          <Fragment key={number}>
            <path className="grid" d={`M0 ${crisp(at)}H${right}`} />
            {free && (
              <text x={right + 10} y={at}>
                {pane.format(number)}
              </text>
            )}
          </Fragment>
        );
      })}
      {/* An inner svg cuts off what is outside of it. */}
      <svg width={right} height={height}>
        {pane.draw({ ...scale, y })}
      </svg>
      {pane.title && (
        <text className="title" x={8} y={14}>
          {pane.title}
        </text>
      )}
      {tags.map(({ value, at, className }, i) => tag(value, at, className, i))}
      {value !== undefined && (
        <>
          <path className="pointer" d={`M0 ${crisp(y(value))}H${right}`} />
          {tag(value, y(value), 'pointed')}
        </>
      )}
    </>
  );
}

/** The middle of a pixel, where a thin line is sharp. */
export const crisp = (at: number) => Math.floor(at) + 0.5;

/** Where a finger is: sideways as a share of the width, and down in pixels. */
interface Held {
  x: number;
  y: number;
}

/** The middle of all fingers and how far they are apart, which has a least value for one. */
function grip(fingers: Map<number, Held>) {
  const all = [...fingers.values()];
  const low = Math.min(...all.map(({ x }) => x));
  const high = Math.max(...all.map(({ x }) => x));
  return {
    middle: (low + high) / 2,
    gap: Math.max(high - low, 0.05),
    height: all.reduce((sum, { y }) => sum + y, 0) / all.length,
  };
}

function useSize(box: RefObject<HTMLElement | null>) {
  const [size, setSize] = useState({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const element = box.current!;
    const measure = () => setSize({ width: element.clientWidth, height: element.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [box]);
  return size;
}
