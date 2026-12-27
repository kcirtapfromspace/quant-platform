import {
  CandlestickSeries,
  createChart,
  HistogramSeries,
  type IChartApi,
  type ISeriesApi,
  type UTCTimestamp,
} from 'lightweight-charts';
import { useEffect, useRef, useState } from 'react';
import { compact, day, price } from '../lib/format';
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
  volume: ISeriesApi<'Histogram'>;
}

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

export default function PriceChart({ symbol, bars }: { symbol: string; bars: Bar[] }) {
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
    const volume = chart.addSeries(
      HistogramSeries,
      { priceFormat: { type: 'volume' }, priceLineVisible: false, lastValueVisible: false },
      1,
    );
    chart.panes()[0]?.setStretchFactor(4);
    chart.panes()[1]?.setStretchFactor(1);
    chart.subscribeCrosshairMove(({ time }) => setPointed(time as number | undefined));
    parts.current = { chart, candles, volume };
    return () => {
      parts.current = undefined;
      chart.remove();
    };
  }, []);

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
    volume.applyOptions({ color: colors.volume });
  }, [theme]);

  useEffect(() => {
    if (!parts.current) return;
    const { candles, volume } = parts.current;
    candles.setData(bars.map((bar) => ({ ...bar, time: bar.time as UTCTimestamp })));
    volume.setData(bars.map((bar) => ({ time: bar.time as UTCTimestamp, value: bar.volume })));
  }, [bars]);

  useEffect(() => {
    const [first, last] = [bars[0], bars.at(-1)];
    if (!parts.current || !first || !last) return;
    parts.current.chart.timeScale().setVisibleRange({
      from: Math.max(first.time, last.time - days * DAY) as UTCTimestamp,
      to: last.time as UTCTimestamp,
    });
  }, [bars, days]);

  const bar = bars.find(({ time }) => time === pointed) ?? bars.at(-1)!;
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
          <span>{day(bar.time)}</span>
          <span>Open {price(bar.open)}</span>
          <span>High {price(bar.high)}</span>
          <span>Low {price(bar.low)}</span>
          <span>Close {price(bar.close)}</span>
          <span>Volume {compact(bar.volume)}</span>
        </p>
      </div>
      <div
        ref={box}
        className="canvas"
        role="img"
        aria-label={`Daily prices and volume of ${symbol}. The table below has the numbers.`}
      />
      <figcaption>
        <details>
          <summary>Last {Math.min(TABLE_ROWS, bars.length)} days as a table</summary>
          <PriceTable symbol={symbol} bars={bars} />
        </details>
        <small>
          Charts by <a href="https://www.tradingview.com/">TradingView</a>. Lightweight Charts™ ©
          2025 TradingView, Inc.
        </small>
      </figcaption>
    </figure>
  );
}

function PriceTable({ symbol, bars }: { symbol: string; bars: Bar[] }) {
  return (
    <div className="table" role="region" aria-label={`Prices of ${symbol}`} tabIndex={0}>
      <table>
        <thead>
          <tr>
            <th scope="col">Day</th>
            {['Open', 'High', 'Low', 'Close', 'Volume'].map((label) => (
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
                <td>{day(bar.time)}</td>
                {[bar.open, bar.high, bar.low, bar.close].map((value, i) => (
                  <td key={i} className="numeric">
                    {price(value)}
                  </td>
                ))}
                <td className="numeric">{compact(bar.volume)}</td>
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  );
}
