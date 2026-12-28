import { useState } from 'react';
import { compact, day as dayName, price } from '../lib/format';
import { withRoom } from '../lib/plot';
import type { Bar } from '../lib/queries';
import { crisp, Plot, type Pane, type Scale } from './Plot';

const DAY = 86_400;
const ranges = [
  { label: '3 months', days: 91 },
  { label: '6 months', days: 182 },
  { label: '1 year', days: 365 },
  { label: '2 years', days: 730 },
  { label: 'All', days: Infinity },
];
const TABLE_ROWS = 60;

interface Props {
  symbol: string;
  /** Finished days, oldest first. */
  bars: Bar[];
  /** The day so far, which changes with every trade. */
  today?: Bar;
  /** False when nobody tells how much was traded. */
  volume?: boolean;
}

export default function PriceChart({ symbol, bars, today, volume: withVolume = true }: Props) {
  const [days, setDays] = useState(365);
  const day = today && today.time > (bars.at(-1)?.time ?? 0) ? today : undefined;
  const all = day ? [...bars, day] : bars;
  const newest = all.at(-1)!;

  const prices: Pane = {
    share: withVolume ? 0.8 : 1,
    range: (first, last) =>
      withRoom(all.slice(first, last + 1).flatMap(({ low, high }) => [low, high])),
    format: price,
    draw: (scale) => <Candles bars={all} scale={scale} />,
    tags: [{ value: newest.close, className: rose(newest) ? 'up' : 'down' }],
    pointed: (i) => all[i]!.close,
  };
  const volume: Pane = {
    share: 0.2,
    range: (first, last) => {
      const most = Math.max(...all.slice(first, last + 1).map((bar) => bar.volume ?? 0));
      return [0, (most || 1) * 1.1];
    },
    format: compact,
    draw: (scale) => <Columns bars={all} scale={scale} />,
  };

  return (
    <figure className="chart">
      <Plot
        label={`Daily prices ${withVolume ? 'and volume ' : ''}of ${symbol}. The table below has the numbers.`}
        name={`${symbol} ${days}`}
        times={all.map(({ time }) => time)}
        from={all.findIndex(({ time }) => time >= newest.time - days * DAY)}
        panes={withVolume ? [prices, volume] : [prices]}
        movable
        controls={
          <fieldset className="choices">
            <legend className="unseen">Period</legend>
            {ranges.map((range) => (
              <label key={range.label}>
                <input
                  type="radio"
                  name="period"
                  checked={days === range.days}
                  onChange={() => setDays(range.days)}
                />
                {range.label}
              </label>
            ))}
          </fieldset>
        }
        reading={(i) => {
          const bar = all[i]!;
          return (
            <>
              <span>{dayName(bar.time)}</span>
              <span>Open {price(bar.open)}</span>
              <span>High {price(bar.high)}</span>
              <span>Low {price(bar.low)}</span>
              <span>
                {bar === day ? 'Now' : 'Close'} {price(bar.close)}
              </span>
              {bar.volume !== null && <span>Volume {compact(bar.volume)}</span>}
            </>
          );
        }}
      />
      <figcaption>
        <details>
          <summary>Last {Math.min(TABLE_ROWS, bars.length)} days as a table</summary>
          <PriceTable symbol={symbol} bars={bars} volume={withVolume} />
        </details>
      </figcaption>
    </figure>
  );
}

const rose = (bar: Bar) => bar.close >= bar.open;

interface MarksProps {
  bars: Bar[];
  scale: Scale;
}

/** How far a candle reaches to each side of its middle. Zero when there is only room for a line. */
function reach(step: number) {
  const sharp = devicePixelRatio >= 2 ? 0.5 : 1;
  return Math.max(Math.floor((step * 0.8 - 1) / 2 / sharp) * sharp, 0);
}

/** Rising candles are hollow and falling ones filled, so they differ without color too. */
export function Candles({ bars, scale: { x, y, step, first, last } }: MarksProps) {
  const side = reach(step);
  let up = '';
  let down = '';
  for (let i = first; i <= last; i++) {
    const bar = bars[i]!;
    const middle = crisp(x(i));
    const [high, low, open, close] = [bar.high, bar.low, bar.open, bar.close].map((value) =>
      crisp(y(value)),
    ) as [number, number, number, number];
    const top = Math.min(open, close);
    const end = Math.max(open, close);
    const wicks = `M${middle} ${high}V${top}M${middle} ${end}V${low}`;
    const body = `M${middle - side} ${top}H${middle + side}V${end}H${middle - side}Z`;
    if (rose(bar)) up += wicks + body;
    else down += wicks + body;
  }
  return (
    <>
      <path className="up" d={up} />
      <path className="down" d={down} />
    </>
  );
}

export function Columns({ bars, scale: { x, y, step, height, first, last } }: MarksProps) {
  const side = reach(step) + 0.5;
  let columns = '';
  for (let i = first; i <= last; i++) {
    const middle = crisp(x(i));
    const top = Math.round(y(bars[i]!.volume ?? 0));
    columns += `M${middle - side} ${height}V${top}H${middle + side}V${height}Z`;
  }
  return <path className="volume" d={columns} />;
}

interface PriceTableProps {
  symbol: string;
  bars: Bar[];
  volume: boolean;
}

export function PriceTable({ symbol, bars, volume }: PriceTableProps) {
  return (
    <div className="table" role="region" aria-label={`Prices of ${symbol}`} tabIndex={0}>
      <table>
        <thead>
          <tr>
            <th scope="col">Day</th>
            {['Open', 'High', 'Low', 'Close', ...(volume ? ['Volume'] : [])].map((label) => (
              <th key={label} scope="col" className="numeric">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {bars
            .slice(-TABLE_ROWS)
            .reverse()
            .map((bar) => (
              <tr key={bar.time}>
                <td>{dayName(bar.time)}</td>
                {[bar.open, bar.high, bar.low, bar.close].map((value, i) => (
                  <td key={i} className="numeric">
                    {price(value)}
                  </td>
                ))}
                {volume && (
                  <td className="numeric">{bar.volume === null ? '–' : compact(bar.volume)}</td>
                )}
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  );
}
