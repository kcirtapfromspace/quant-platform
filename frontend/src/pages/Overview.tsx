import { useSuspenseQueries, useSuspenseQuery } from '@tanstack/react-query';
import { DataTable, type Column } from '../components/DataTable';
import { ScoreBar } from '../components/ScoreBar';
import { Section } from '../components/Section';
import { StockLink } from '../components/StockLink';
import { change, count, dayOf, gain, money, sentence, share, weekday } from '../lib/format';
import {
  dayChange,
  newestDay,
  ordersQuery,
  positionsQuery,
  quotesQuery,
  signalsQuery,
  type Position,
  type Quote,
} from '../lib/queries';

export default function Overview() {
  return (
    <>
      <title>Overview – Quant</title>
      <MarketDay />
      <div className="columns">
        <section>
          <h2>Strongest signals</h2>
          <Section loading="Loading signals…">
            <StrongestSignals />
          </Section>
        </section>
        <section>
          <h2>Account</h2>
          <Section loading="Loading the account…">
            <Account />
          </Section>
        </section>
      </div>
    </>
  );
}

type Mover = { quote: Quote; change: number };

function MarketDay() {
  const { data: quotes } = useSuspenseQuery(quotesQuery);
  const newest = newestDay(quotes);
  if (!newest) {
    return (
      <>
        <h1>No prices yet</h1>
        <p>Import daily prices, and the market’s last day appears here.</p>
      </>
    );
  }
  // A stock that did not trade on the last day says nothing about that day.
  const movers = quotes.flatMap((quote): Mover[] => {
    const change = dayChange(quote);
    return quote.date === newest && change !== null ? [{ quote, change }] : [];
  });
  if (movers.length === 0) {
    return (
      <>
        <h1>No daily moves yet</h1>
        <p>A stock appears here once it has prices for two days.</p>
      </>
    );
  }
  const rose = movers.filter((mover) => mover.change > 0).length;
  return (
    <>
      <h1>
        {rose} of {movers.length} stocks rose on {weekday(newest)}
      </h1>
      <StemPlot movers={movers} />
    </>
  );
}

/** Larger moves share the outermost row. */
const OUTER_STEM = 5;

/** The whole percent of a change, rounded away from zero: 0 is "0 to 1%", -1 is "0 to −1%". */
function stemOf(change: number): number {
  const size = Math.min(Math.floor(Math.abs(change) * 100), OUTER_STEM);
  return change < 0 ? -size - 1 : size;
}

function stemLabel(stem: number): string {
  const sign = stem < 0 ? '−' : '+';
  const from = stem < 0 ? -stem - 1 : stem;
  if (from === OUTER_STEM) return `${sign}${from}% or more`;
  return `${from === 0 ? '0' : `${sign}${from}`} to ${sign}${from + 1}%`;
}

/** A stem-and-leaf plot of the day: a row for each whole percent, a leaf for each stock. */
function StemPlot({ movers }: { movers: Mover[] }) {
  const sorted = movers.toSorted((a, b) => b.change - a.change);
  const rows = Map.groupBy(sorted, (mover) => stemOf(mover.change));
  const [top, bottom] = [Math.max(...rows.keys()), Math.min(...rows.keys())];
  const stems = Array.from({ length: top - bottom + 1 }, (_, i) => top - i);
  return (
    <ol className="stems" aria-label="Stocks by the size of their move">
      {stems.map((stem) => {
        const leaves = rows.get(stem) ?? [];
        return (
          <li key={stem} data-side={stem < 0 ? 'down' : 'up'}>
            <span className="stem">{stemLabel(stem)}</span>
            <span className="total">
              {leaves.length}
              <span className="unseen"> stocks</span>
            </span>
            <ul>
              {leaves.map(({ quote, change: moved }) => (
                <li key={quote.symbol}>
                  <StockLink
                    symbol={quote.symbol}
                    title={`${quote.symbol} ${change(moved)}, closed at ${money(quote.adj_close)}`}
                  />
                </li>
              ))}
            </ul>
          </li>
        );
      })}
    </ol>
  );
}

const SHOWN_SIGNALS = 4;

function StrongestSignals() {
  const { data: signals } = useSuspenseQuery(signalsQuery);
  if (signals.length === 0) {
    return <p className="muted">A stock needs about a year of prices before it gets a signal.</p>;
  }
  const sorted = signals.toSorted((a, b) => b.combined_target - a.combined_target);
  const groups = [
    { label: 'Buy', signals: sorted.filter((s) => s.combined_target > 0).slice(0, SHOWN_SIGNALS) },
    {
      label: 'Sell',
      signals: sorted
        .filter((s) => s.combined_target < 0)
        .slice(-SHOWN_SIGNALS)
        .reverse(),
    },
  ];
  return (
    <>
      <div className="pair">
        {groups.map((group) => (
          <div key={group.label}>
            <h3>{group.label}</h3>
            <ul className="rows">
              {group.signals.map((signal) => (
                <li key={signal.symbol}>
                  <StockLink symbol={signal.symbol} />
                  <ScoreBar value={signal.combined_target} />
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <p>
        <a href="/signals">All {signals.length} signals</a>
      </p>
    </>
  );
}

const positionColumns: Column<Position>[] = [
  { label: 'Stock', value: (p) => p.symbol, show: (p) => <StockLink symbol={p.symbol} /> },
  { label: 'Shares', numeric: true, value: (p) => p.quantity, show: (p) => count(p.quantity) },
  {
    label: 'Value',
    numeric: true,
    value: (p) => p.market_value,
    show: (p) => money(p.market_value),
  },
  {
    label: 'Gain',
    numeric: true,
    value: (p) => p.unrealized_pnl,
    show: (p) => (
      <span className={p.unrealized_pnl < 0 ? 'down' : 'up'}>{gain(p.unrealized_pnl)}</span>
    ),
  },
  { label: 'Share of total', numeric: true, value: (p) => p.weight, show: (p) => share(p.weight) },
];

function Account() {
  const [{ data: positions }, { data: orders }] = useSuspenseQueries({
    queries: [positionsQuery, ordersQuery],
  });
  const last = orders[0];
  return (
    <>
      {positions.length === 0 ? (
        <p>No open positions.</p>
      ) : (
        <DataTable
          caption="Open positions"
          rows={positions}
          columns={positionColumns}
          rowKey={(p) => p.symbol}
          sortedBy={{ label: 'Value', descending: true }}
        />
      )}
      {last ? (
        <p>
          Last order: {last.side} {count(last.quantity)} {last.symbol} on {dayOf(last.createdAt)},{' '}
          {sentence(last.status).toLowerCase()}. <a href="/orders">All {orders.length} orders</a>
        </p>
      ) : (
        <p>No orders yet.</p>
      )}
    </>
  );
}
