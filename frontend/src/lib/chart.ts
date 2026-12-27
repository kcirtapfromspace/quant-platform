import {
  createChart,
  type DeepPartial,
  type IChartApi,
  type ChartOptions,
} from 'lightweight-charts';

/** A chart without anything on it. It has no colors before `paintChart`. */
export function emptyChart(element: HTMLElement, options: DeepPartial<ChartOptions> = {}) {
  return createChart(element, {
    autoSize: true,
    // The credit below each chart names TradingView, as the library's license asks.
    layout: { fontFamily: 'inherit', attributionLogo: false, panes: { enableResize: false } },
    rightPriceScale: { borderVisible: false },
    timeScale: { borderVisible: false, minBarSpacing: 0.2 },
    grid: { vertLines: { visible: false } },
    handleScroll: { vertTouchDrag: false },
    ...options,
  });
}

/** Gives the chart the colors of the current theme, and returns them for what is drawn on it. */
export function paintChart(chart: IChartApi, element: HTMLElement) {
  const colors = themeColors(element);
  chart.applyOptions({
    layout: {
      background: { color: colors.surface },
      textColor: colors.text,
      panes: { separatorColor: colors.line },
      fontFamily: getComputedStyle(element).fontFamily,
    },
    grid: { horzLines: { color: colors.line } },
  });
  return colors;
}

/** The chart draws on a canvas, which needs the resolved colors. */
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
    chosen: color('--accent'),
    other: color('--edge'),
  };
  probe.remove();
  return colors;
}
