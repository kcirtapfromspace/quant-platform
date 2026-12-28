import { useSuspenseQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { dydxDaysQuery, dydxHoursQuery, middleOf, type DydxMarket } from '../lib/dydx';
import { compact, moment, price } from '../lib/format';
import { withRoom } from '../lib/plot';
import type { Bar } from '../lib/queries';
import { crisp, Plot, type Pane, type Scale } from './Plot';
import PriceChart, { Candles, Columns } from './PriceChart';
import { Section } from './Section';

const HOURS_SHOWN = 5 * 24;

interface Props {
  market: DydxMarket;
  entry?: number;
  /** Of the open position, or the one in the form. */
  stop?: number;
}

export function DydxChart({ market, entry, stop }: Props) {
  const [hourly, setHourly] = useState(true);
  const { symbol } = market;
  return (
    <>
      <fieldset className="choices">
        <legend className="unseen">Candles</legend>
        {[true, false].map((hours) => (
          <label key={String(hours)}>
            <input
              type="radio"
              name="candles"
              checked={hourly === hours}
              onChange={() => setHourly(hours)}
            />
            {hours ? 'Hours' : 'Days'}
          </label>
        ))}
      </fieldset>
      <Section subject={`${symbol} ${hourly}`} loading={`Loading ${symbol}…`}>
        {hourly ? <Hours market={market} entry={entry} stop={stop} /> : <Days market={market} />}
      </Section>
    </>
  );
}

/** The last candle as it is now. The middle of the book moves even when nobody trades. */
const withNow = (bar: Bar, now: number): Bar => ({
  ...bar,
  high: Math.max(bar.high, now),
  low: Math.min(bar.low, now),
  close: now,
});

function Days({ market }: { market: DydxMarket }) {
  const { data: days } = useSuspenseQuery(dydxDaysQuery(market.symbol));
  const [finished, setFinished] = useState({ days, bars: days.slice(0, -1) });
  if (finished.days !== days) setFinished({ days, bars: days.slice(0, -1) });
  const last = days.at(-1);
  if (!last || finished.bars.length === 0) return <p>There are no earlier prices for this coin.</p>;
  const today = withNow(last, middleOf(market));
  return <PriceChart symbol={market.symbol} bars={finished.bars} today={today} />;
}

/** The hours with their volume, and the entry and the stop as lines. */
function Hours({ market, entry, stop }: Props) {
  const { data: hours } = useSuspenseQuery(dydxHoursQuery(market.symbol));
  const last = hours.at(-1);
  if (!last) return <p>There are no hourly prices yet.</p>;
  const { hour } = market;
  const now = middleOf(market);
  const began = (hour?.began ?? 0) / 1000;
  const isNew = began > last.time;
  const { close } = last;
  const newest = isNew ? { ...last, time: began, open: close, high: close, low: close } : last;
  const volumeNow = hour && began >= last.time ? hour.so_far : last.volume;
  const bars = [
    ...(isNew ? hours : hours.slice(0, -1)),
    { ...withNow(newest, now), volume: volumeNow },
  ];
  const lines = [entry, stop].filter((value) => value !== undefined);
  const across = (scale: Scale, value: number) =>
    `M0 ${crisp(scale.y(value))}H${crisp(scale.x(scale.last) + scale.step)}`;
  const prices: Pane = {
    share: 0.75,
    range: (first, last) =>
      withRoom([...bars.slice(first, last + 1).flatMap(({ low, high }) => [low, high]), ...lines]),
    format: price,
    draw: (scale) => (
      <>
        <Candles bars={bars} scale={scale} />
        {entry !== undefined && <path className="chosen" d={across(scale, entry)} />}
        {stop !== undefined && <path className="other" d={across(scale, stop)} />}
      </>
    ),
    tags: [
      { value: now, className: now >= newest.open ? 'up' : 'down' },
      ...(entry === undefined ? [] : [{ value: entry, className: 'chosen' }]),
      ...(stop === undefined ? [] : [{ value: stop, className: 'other' }]),
    ],
    pointed: (i) => bars[i]!.close,
  };
  const volume: Pane = {
    share: 0.25,
    range: (first, last) => [
      0,
      (Math.max(...bars.slice(first, last + 1).map((bar) => bar.volume ?? 0)) || 1) * 1.1,
    ],
    format: compact,
    draw: (scale) => <Columns bars={bars} scale={scale} />,
  };
  const beginOf = (i: number) => moment(bars[i]!.time * 1000);
  return (
    <figure className="chart">
      <Plot
        label={`Hourly prices and volume of ${market.symbol} on dYdX. The numbers next to it and below say what matters.`}
        name={market.symbol}
        times={bars.map(({ time }) => onTheClock(time))}
        pointer={{ name: beginOf, width: 128 }}
        from={Math.max(bars.length - HOURS_SHOWN, 0)}
        panes={[prices, volume]}
        movable
        controls={
          <p className="reading">
            {entry !== undefined && <span className="key">Entry</span>}
            {stop !== undefined && <span className="key other">Stop</span>}
          </p>
        }
        reading={(i) => {
          const bar = bars[i]!;
          const times = hour?.usual ? (bar.volume ?? 0) / hour.usual : null;
          return (
            <>
              <span>{beginOf(i)}</span>
              <span>Open {price(bar.open)}</span>
              <span>High {price(bar.high)}</span>
              <span>Low {price(bar.low)}</span>
              <span>
                {i === bars.length - 1 ? 'Now' : 'Close'} {price(bar.close)}
              </span>
              <span>
                Volume ${compact(bar.volume ?? 0)}
                {times !== null && `, ${compact(times)}× the usual hour`}
              </span>
            </>
          );
        }}
      />
    </figure>
  );
}

/** The labels under a chart are for days in UTC. This moves them to where the day starts here. */
const onTheClock = (time: number) => time - new Date(time * 1000).getTimezoneOffset() * 60;
