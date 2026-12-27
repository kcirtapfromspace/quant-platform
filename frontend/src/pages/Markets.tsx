import { useSuspenseQuery } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';
import { Change } from '../components/Change';
import { DataTable, type Column } from '../components/DataTable';
import { ScoreBar } from '../components/ScoreBar';
import { Section } from '../components/Section';
import { StockLink } from '../components/StockLink';
import { clockTime, compact, day, money, price, rsi } from '../lib/format';
import { useCode } from '../lib/loadCode';
import {
  dayChange,
  historyQuery,
  signalDay,
  signalsQuery,
  type Bar,
  type LivePrice,
  type Quote,
} from '../lib/queries';
import { useRoute } from '../lib/router';
import { useStocks } from '../lib/stocks';
import { priceChart, stockAt } from '.';

export default function Markets() {
  const { path, nextPath } = useRoute();
  const quotes = useStocks();
  const chosen = stockAt(path);
  const symbol = chosen || quotes[0]?.symbol;
  if (!symbol) {
    return (
      <>
        <title>Markets – Quant</title>
        <h1>No prices yet</h1>
        <p>Import daily prices, and the stocks appear here.</p>
      </>
    );
  }
  return (
    <div className="markets" data-chosen={Boolean(chosen)}>
      <title>{`${chosen || 'Markets'} – Quant`}</title>
      <StockList quotes={quotes} current={stockAt(nextPath) || symbol} />
      <article aria-busy={path !== nextPath}>
        <a className="back" href="/markets">
          All stocks
        </a>
        <Section subject={symbol} loading={`Loading ${symbol}…`}>
          <Stock symbol={symbol} quote={quotes.find((quote) => quote.symbol === symbol)} />
        </Section>
      </article>
    </div>
  );
}

function StockList({ quotes, current }: { quotes: Quote[]; current: string }) {
  const [search, setSearch] = useState('');
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== '/' || event.target instanceof HTMLInputElement) return;
      event.preventDefault();
      input.current?.focus();
      input.current?.select();
    }
    addEventListener('keydown', onKeyDown);
    return () => removeEventListener('keydown', onKeyDown);
  }, []);

  const live = quotes.some((quote) => quote.live);
  const columns: Column<Quote>[] = [
    {
      label: 'Stock',
      value: (q) => q.symbol,
      show: (q) => (
        <StockLink symbol={q.symbol} aria-current={q.symbol === current ? 'true' : undefined} />
      ),
    },
    {
      label: live ? 'Price' : 'Close',
      numeric: true,
      value: (q) => q.adj_close,
      show: (q) => price(q.adj_close),
    },
    {
      label: 'Change',
      numeric: true,
      value: dayChange,
      show: (q) => <Change value={dayChange(q)} />,
    },
  ];
  const found = quotes.filter((quote) => quote.symbol.includes(search.trim().toUpperCase()));
  return (
    <section className="list" aria-label="Stocks">
      <h1>Markets</h1>
      <input
        ref={input}
        type="search"
        aria-label="Find a stock"
        aria-keyshortcuts="/"
        placeholder="Find a stock"
        value={search}
        onChange={(event) => setSearch(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter') event.currentTarget.parentElement?.querySelector('a')?.click();
        }}
      />
      {found.length > 0 ? (
        <DataTable
          caption={live ? 'Stocks and their live prices' : 'Stocks and their last close'}
          rows={found}
          columns={columns}
          rowKey={(q) => q.symbol}
          sortedBy={{ label: 'Stock', descending: false }}
        />
      ) : (
        <p className="muted">No stock has “{search.trim()}” in its symbol.</p>
      )}
    </section>
  );
}

function Stock({ symbol, quote }: { symbol: string; quote?: Quote }) {
  const { data: bars } = useSuspenseQuery(historyQuery(symbol));
  const PriceChart = useCode(priceChart);
  if (!quote || bars.length === 0) {
    return (
      <>
        <h1>{symbol}</h1>
        <p>There are no prices for this stock.</p>
      </>
    );
  }
  return (
    <>
      <div className="quote">
        <h1>{symbol}</h1>
        <p className="last">
          {money(quote.adj_close)} <Change value={dayChange(quote)} />
        </p>
        <p className="muted">
          {quote.live
            ? lastTrade(quote.live)
            : `Close on ${day(quote.date)}, ${compact(quote.volume)} shares traded`}
        </p>
      </div>
      <PriceChart symbol={symbol} bars={bars} today={quote.live && barOf(quote.live)} />
      <Section loading="Loading signals…">
        <StockSignals symbol={symbol} />
      </Section>
    </>
  );
}

function lastTrade({ time, bid, ask }: LivePrice): string {
  const offers = bid !== null && ask !== null ? ` Bid ${price(bid)}, ask ${price(ask)}.` : '';
  return `Last trade at ${clockTime(time)} on the IEX exchange.${offers}`;
}

/** The day so far. IEX sees a small part of all trades, so its volume says little. */
const barOf = ({ date, open, high, low, price }: LivePrice): Bar => ({
  time: Date.parse(date) / 1000,
  open,
  high,
  low,
  close: price,
  volume: null,
});

function StockSignals({ symbol }: { symbol: string }) {
  const { data: signals } = useSuspenseQuery(signalsQuery);
  const signal = signals.find((s) => s.symbol === symbol);
  if (!signal) return null;
  const date = signalDay(signal);
  const parts = [
    ['Combined', <ScoreBar value={signal.combined_target} />],
    ['Momentum', <ScoreBar value={signal.momentum_score} />],
    ['Mean reversion', <ScoreBar value={signal.mean_reversion_score} />],
    ['Trend', <ScoreBar value={signal.trend_score} />],
    ['RSI', rsi(signal.rsi)],
  ] as const;
  return (
    <section>
      <h2>Signals</h2>
      <p className="muted">Default model scores · {date ? day(date) : 'Date unavailable'}</p>
      <dl className="facts">
        {parts.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
