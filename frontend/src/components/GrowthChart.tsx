import { useState } from 'react';
import { day as dayName, dollars } from '../lib/format';
import { withRatioRoom, withRoom } from '../lib/plot';
import { Change } from './Change';
import { Plot, type Pane, type Scale } from './Plot';

const START = 10_000;
const TRADING_DAYS = 252;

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

/** What $10,000 became with one strategy, next to what it became with another. */
export function GrowthChart(props: Props) {
  const { days, chosen, other, since, year = TRADING_DAYS, ratios = false } = props;
  const [period, setPeriod] = useState('all');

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

  const worth = ({ values }: Line, i: number) => (START * values[i]!) / values[first]!;
  // The chosen line is drawn last, so it is on top.
  const lines = [
    ...(other ? [{ line: other, look: 'other' }] : []),
    { line: chosen, look: 'chosen' },
  ];
  const pane: Pane = {
    share: 1,
    ratios,
    range: (first, last) => {
      const values = lines.flatMap(({ line }) =>
        line.values.slice(first, last + 1).map((_, i) => worth(line, first + i)),
      );
      return ratios ? withRatioRoom(values) : withRoom(values);
    },
    format: dollars,
    draw: (scale) =>
      lines.map(({ line, look }) => (
        <path key={look} className={look} d={path((i) => worth(line, i), scale)} />
      )),
    tags: lines.map(({ line, look }) => ({
      value: worth(line, days.length - 1),
      className: look,
    })),
    pointed: (i) => worth(chosen, i),
  };

  return (
    <figure className="chart">
      <Plot
        label={`What $10,000 became with ${chosen.name}. The table below has the gain of each year.`}
        name={`${chosen.name} ${first}`}
        times={days.map((day) => Date.parse(day) / 1000)}
        from={first}
        panes={[pane]}
        controls={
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
        }
        reading={(i) => (
          <>
            <span>{dayName(days[i]!)}</span>
            <span className="key">
              {chosen.name} {dollars(worth(chosen, i))}
            </span>
            {other && (
              <span className="key other">
                {other.name} {dollars(worth(other, i))}
              </span>
            )}
          </>
        )}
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
      </figcaption>
    </figure>
  );
}

function path(value: (i: number) => number, { x, y, first, last }: Scale) {
  let line = '';
  for (let i = first; i <= last; i++) {
    line += `${line ? 'L' : 'M'}${x(i).toFixed(1)} ${y(value(i)).toFixed(1)}`;
  }
  return line;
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
