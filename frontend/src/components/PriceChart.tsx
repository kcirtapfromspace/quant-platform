import {
  CandlestickSeries,
  createChart,
  HistogramSeries,
  type IChartApi,
  type ISeriesApi,
  type UTCTimestamp,
} from 'lightweight-charts';
import { useEffect, useRef, useState } from 'react';
import { compact, day as dayName, price } from '../lib/format';
import type { Bar } from '../lib/queries';
import { useTheme } from '../lib/theme';

const DAY = 86_400;
const ranges = [
  { label: '3 months', days: 91 },
  { label: '6 months', days: 182 },
  { label: '1 year', days: 365 },
  { label: '2 years', days: 730 },
  { label: 'All', days: Infinity },
];
const TABLE_ROWS = 60;

interface Parts {
  chart: IChartApi;
  candles: ISeriesApi<'Candlestick'>;
  volume?: ISeriesApi<'Histogram'>;
}

const candle = (bar: Bar) => ({ ...bar, time: bar.time as UTCTimestamp });

/** The chart draws on a canvas, which needs the resolved colors of the current theme. */
function themeColors(element: HTMLElement) {
  const probe = element.appendChild(document.createElement('i'));
  const color = (name: string) => {
    probe.style.color = `var(${name})`;
    return getComputedStyle(probe).color;
  };
  const colors = {
    surface: color('--surface'),
    text: color('--muted'),
    line: color('--line'),
    up: color('--up-mark'),
    down: color('--down-mark'),
    volume: color('--volume'),
  };
  probe.remove();
  return colors;
}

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
  const box = useRef<HTMLDivElement>(null);
  const parts = useRef<Parts>(undefined);
  const [days, setDays] = useState(365);
  const [pointed, setPointed] = useState<number>();
  const theme = useTheme();

  useEffect(() => {
    const chart = createChart(box.current!, {
      autoSize: true,
      // The link below the chart names TradingView, as the library's license asks.
      layout: { fontFamily: 'inherit', attributionLogo: false, panes: { enableResize: false } },
      rightPriceScale: { borderVisible: false },
      timeScale: { borderVisible: false, minBarSpacing: 0.2 },
      grid: { vertLines: { visible: false } },
      handleScroll: { vertTouchDrag: false },
    });
    const candles = chart.addSeries(CandlestickSeries, { priceLineVisible: false });
    const volume = withVolume
      ? chart.addSeries(
          HistogramSeries,
          { priceFormat: { type: 'volume' }, priceLineVisible: false, lastValueVisible: false },
          1,
        )
      : undefined;
    chart.panes()[0]?.setStretchFactor(4);
    chart.panes()[1]?.setStretchFactor(1);
    chart.subscribeCrosshairMove(({ time }) => setPointed(time as number | undefined));
    parts.current = { chart, candles, volume };
    return () => {
      parts.current = undefined;
      chart.remove();
    };
  }, [withVolume]);

  useEffect(() => {
    if (!parts.current) return;
    const { chart, candles, volume } = parts.current;
    const colors = themeColors(box.current!);
    chart.applyOptions({
      layout: {
        background: { color: colors.surface },
        textColor: colors.text,
        panes: { separatorColor: colors.line },
        fontFamily: getComputedStyle(box.current!).fontFamily,
      },
      grid: { horzLines: { color: colors.line } },
    });
    // Rising candles are hollow and falling ones filled, so they differ without color too.
    candles.applyOptions({
      upColor: colors.surface,
      downColor: colors.down,
      borderUpColor: colors.up,
      borderDownColor: colors.down,
      wickUpColor: colors.up,
      wickDownColor: colors.down,
    });
    volume?.applyOptions({ color: colors.volume });
  }, [theme, withVolume]);

  useEffect(() => {
    if (!parts.current) return;
    const { candles, volume } = parts.current;
    candles.setData(bars.map(candle));
    volume?.setData(
      bars.map((bar) => ({ time: bar.time as UTCTimestamp, value: bar.volume ?? 0 })),
    );
  }, [bars, withVolume]);

  // Changes only the last candle, so the chart stays where it was moved to.
  const day = today && today.time > (bars.at(-1)?.time ?? 0) ? today : undefined;
  useEffect(() => {
    if (day) parts.current?.candles.update(candle(day));
  }, [bars, day, withVolume]);

  const end = day?.time ?? bars.at(-1)?.time;
  useEffect(() => {
    const first = bars[0];
    if (!parts.current || !first || !end) return;
    parts.current.chart.timeScale().setVisibleRange({
      from: Math.max(first.time, end - days * DAY) as UTCTimestamp,
      to: end as UTCTimestamp,
    });
  }, [bars, end, days, withVolume]);

  const newest = day ?? bars.at(-1)!;
  const bar = bars.find(({ time }) => time === pointed) ?? newest;
  return (
    <figure className="chart">
      <div className="controls">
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
        <p className="reading">
          <span>{dayName(bar.time)}</span>
          <span>Open {price(bar.open)}</span>
          <span>High {price(bar.high)}</span>
          <span>Low {price(bar.low)}</span>
          <span>
            {bar === day ? 'Now' : 'Close'} {price(bar.close)}
          </span>
          {bar.volume !== null && <span>Volume {compact(bar.volume)}</span>}
        </p>
      </div>
      <div
        ref={box}
        className="canvas"
        role="img"
        aria-label={`Daily prices ${withVolume ? 'and volume ' : ''}of ${symbol}. The table below has the numbers.`}
      />
      <figcaption>
        <details>
          <summary>Last {Math.min(TABLE_ROWS, bars.length)} days as a table</summary>
          <PriceTable symbol={symbol} bars={bars} volume={withVolume} />
        </details>
        <small>
          Charts by <a href="https://www.tradingview.com/">TradingView</a>. Lightweight Charts™ ©
          2025 TradingView, Inc.
        </small>
      </figcaption>
    </figure>
  );
}

interface PriceTableProps {
  symbol: string;
  bars: Bar[];
  volume: boolean;
}

function PriceTable({ symbol, bars, volume }: PriceTableProps) {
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
