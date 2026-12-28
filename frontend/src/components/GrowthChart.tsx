import {
  LineSeries,
  LineStyle,
  PriceScaleMode,
  type IChartApi,
  type ISeriesApi,
} from 'lightweight-charts';
import type { UTCTimestamp } from 'lightweight-charts';
import { useEffect, useMemo, useRef, useState } from 'react';
import { emptyChart, paintChart } from '../lib/chart';
import { day as dayName, dollars } from '../lib/format';
import { useTheme } from '../lib/theme';
import { Change } from './Change';
import { ChartCredit } from './ChartCredit';

const START = 10_000;
const TRADING_DAYS = 252;
/** More points than this do not fit next to each other on a phone. */
const MOST_POINTS = 900;

export interface Line {
  name: string;
  /** What one dollar became, for each of the days. */
  values: number[];
}

interface Props {
  /** As YYYY-MM-DD, oldest first. */
  days: string[];
  chosen: Line;
  /** What the chosen line is compared with. */
  other?: Line;
  /** The day from which the chosen line is a test. */
  since: string;
  /** How many of the days make a year. */
  year?: number;
  /** The same distance for the same percentage. For lines that end far apart. */
  ratios?: boolean;
}

interface Parts {
  chart: IChartApi;
  chosen: ISeriesApi<'Line'>;
  other: ISeriesApi<'Line'>;
}

const time = (day: string) => (Date.parse(day) / 1000) as UTCTimestamp;

/** What $10,000 became with one strategy, next to what it became with another. */
export default function GrowthChart(props: Props) {
  const { days, chosen, other, since, year = TRADING_DAYS, ratios = false } = props;
  const box = useRef<HTMLDivElement>(null);
  const parts = useRef<Parts>(undefined);
  const [period, setPeriod] = useState('all');
  const [pointed, setPointed] = useState<number>();
  const theme = useTheme();

  const written = days.findLastIndex((day) => day <= since);
  const periods = [
    ...(written >= 0 && written < days.length - 1
      ? [{ key: 'since', label: 'Since it was written', first: written }]
      : []),
    ...(days.length > year
      ? [{ key: 'year', label: 'Last year', first: days.length - 1 - year }]
      : []),
    { key: 'all', label: `Since ${days[0]!.slice(0, 4)}`, first: 0 },
  ];
  const { first } = periods.find(({ key }) => key === period) ?? periods.at(-1)!;

  const lines = useMemo(() => {
    const last = days.length - 1;
    const step = Math.ceil((last - first) / MOST_POINTS) || 1;
    // The last day is always one of them.
    const shown = days.flatMap((_, i) => (i >= first && (last - i) % step === 0 ? [i] : []));
    const points = (line?: Line) =>
      line
        ? shown.map((i) => ({
            time: time(days[i]!),
            value: (START * line.values[i]!) / line.values[first]!,
          }))
        : [];
    return { chosen: points(chosen), other: points(other) };
  }, [days, chosen, other, first]);

  useEffect(() => {
    const chart = emptyChart(box.current!, { handleScroll: false, handleScale: false });
    const options = {
      lineWidth: 2,
      priceLineVisible: false,
      priceFormat: { type: 'custom', formatter: dollars, minMove: 1 },
    } as const;
    const other = chart.addSeries(LineSeries, { ...options, lineStyle: LineStyle.Dashed });
    parts.current = { chart, other, chosen: chart.addSeries(LineSeries, options) };
    chart.subscribeCrosshairMove(({ time }) => setPointed(time as number | undefined));
    return () => {
      parts.current = undefined;
      chart.remove();
    };
  }, []);

  useEffect(() => {
    const mode = ratios ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal;
    parts.current?.chart.priceScale('right').applyOptions({ mode });
  }, [ratios]);

  useEffect(() => {
    if (!parts.current) return;
    const { chart, chosen, other } = parts.current;
    const colors = paintChart(chart, box.current!);
    chosen.applyOptions({ color: colors.chosen });
    other.applyOptions({ color: colors.other });
  }, [theme]);

  useEffect(() => {
    if (!parts.current) return;
    parts.current.chosen.setData(lines.chosen);
    parts.current.other.setData(lines.other);
    parts.current.chart.timeScale().fitContent();
  }, [lines]);

  const found = lines.chosen.findIndex(({ time }) => time === pointed);
  const at = found < 0 ? lines.chosen.length - 1 : found;
  return (
    <figure className="chart">
      <div className="controls">
        <fieldset className="choices">
          <legend className="unseen">Period</legend>
          {periods.map(({ key, label, first: start }) => (
            <label key={key}>
              <input
                type="radio"
                name="period"
                checked={start === first}
                onChange={() => setPeriod(key)}
              />
              {label}
            </label>
          ))}
        </fieldset>
        <p className="reading">
          <span>{dayName(lines.chosen[at]!.time)}</span>
          <span className="key">
            {chosen.name} {dollars(lines.chosen[at]!.value)}
          </span>
          {other && (
            <span className="key other">
              {other.name} {dollars(lines.other[at]!.value)}
            </span>
          )}
        </p>
      </div>
      <div
        ref={box}
        className="canvas"
        role="img"
        aria-label={`What $10,000 became with ${chosen.name}. The table below has the gain of each year.`}
      />
      <figcaption>
        <details>
          <summary>Each year as a table</summary>
          <YearTable days={days} chosen={chosen} other={other} />
        </details>
        <small>
          What $10,000 at the start of the period became, after costs.
          {ratios && ' The same distance up or down is the same percentage.'}
        </small>
        <ChartCredit />
      </figcaption>
    </figure>
  );
}

function YearTable({ days, chosen, other }: Pick<Props, 'days' | 'chosen' | 'other'>) {
  const lines = other ? [chosen, other] : [chosen];
  // The last day of each year, and the first day of all.
  const ends = days.flatMap((day, i) =>
    i === 0 || day.slice(0, 4) !== days[i + 1]?.slice(0, 4) ? [i] : [],
  );
  return (
    <div className="table" role="region" aria-label="Gain of each year" tabIndex={0}>
      <table>
        <thead>
          <tr>
            <th scope="col">Year</th>
            {lines.map(({ name }) => (
              <th key={name} scope="col" className="numeric">
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ends
            .slice(1)
            .map((end, i) => (
              <tr key={end}>
                <td>{days[end]!.slice(0, 4)}</td>
                {lines.map(({ name, values }) => (
                  <td key={name} className="numeric">
                    <Change value={values[end]! / values[ends[i]!]! - 1} />
                  </td>
                ))}
              </tr>
            ))
            .reverse()}
        </tbody>
      </table>
    </div>
  );
}
