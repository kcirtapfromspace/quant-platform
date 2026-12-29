import { useSuspenseQuery } from '@tanstack/react-query';
import { AccountNotice } from '../components/AccountNotice';
import { Change } from '../components/Change';
import { ConfirmButton } from '../components/ConfirmButton';
import { DataTable, type Column } from '../components/DataTable';
import { Etrade } from '../components/Etrade';
import { Gain } from '../components/Gain';
import { ScoreBar } from '../components/ScoreBar';
import { Section } from '../components/Section';
import { StockLink } from '../components/StockLink';
import { TradingStatus } from '../components/TradingStatus';
import { TradingSwitch } from '../components/TradingSwitch';
import {
  accountQuery,
  closePosition,
  type Account,
  type Position,
  type Summary,
} from '../lib/account';
import {
  change,
  count,
  day,
  dayOf,
  isToday,
  money,
  price,
  sentence,
  share,
  soon,
  weekday,
} from '../lib/format';
import {
  dayChange,
  latestSignalDay,
  newestDay,
  signalDay,
  signalsQuery,
  type Quote,
} from '../lib/queries';
import { useStocks } from '../lib/stocks';

export default function Overview() {
  return (
    <>
      <title>Overview – Quant</title>
      <MarketDay />
      <Etrade />
      <div className="columns">
        <section>
          <h2>Strongest signals</h2>
          <Section loading="Loading signals…">
            <StrongestSignals />
          </Section>
        </section>
        <section>
          <h2>Paper account</h2>
          <TradingStatus />
          <Section loading="Loading the account…">
            <PaperAccount />
          </Section>
        </section>
      </div>
    </>
  );
}

type Mover = { quote: Quote; change: number };

function MarketDay() {
  const quotes = useStocks();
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
  const live = movers.some(({ quote }) => quote.live);
  return (
    <>
      <h1>
        {rose} of {movers.length} stocks{' '}
        {live && isToday(newest) ? 'are up today' : `rose on ${weekday(newest)}`}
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
                    title={`${quote.symbol} ${change(moved)}, ${quote.live ? 'now' : 'closed at'} ${money(quote.adj_close)}`}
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
  const newest = latestSignalDay(signals);
  const sorted = signals
    .filter((s) => !newest || signalDay(s) === newest)
    .sort((a, b) => b.combined_target - a.combined_target);
  const groups = [
    {
      label: 'Positive',
      signals: sorted.filter((s) => s.combined_target > 0).slice(0, SHOWN_SIGNALS),
    },
    {
      label: 'Negative',
      signals: sorted
        .filter((s) => s.combined_target < 0)
        .slice(-SHOWN_SIGNALS)
        .reverse(),
    },
  ];
  return (
    <>
      <p className="muted">Default model scores · {newest ? day(newest) : 'Date unavailable'}</p>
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
    label: 'Price',
    numeric: true,
    value: (p) => p.market_price,
    show: (p) => price(p.market_price),
  },
  {
    label: 'Value',
    numeric: true,
    value: (p) => p.market_value,
    show: (p) => money(p.market_value),
  },
  {
    label: 'Today',
    numeric: true,
    value: (p) => p.day_pnl,
    show: (p) => <Gain value={p.day_pnl} />,
  },
  {
    label: 'Gain',
    numeric: true,
    value: (p) => p.unrealized_pnl,
    show: (p) => <Gain value={p.unrealized_pnl} />,
  },
];

function PaperAccount() {
  const { data: account } = useSuspenseQuery(accountQuery);
  const { summary, positions, orders } = account;
  const last = orders[0];
  if (!summary) {
    return (
      <>
        <AccountNotice account={account} />
        <TradingSwitch account={account} />
      </>
    );
  }
  return (
    <>
      <AccountNotice account={account} />
      <Worth summary={summary} />
      <TradingSwitch account={account} />
      {positions.length === 0 ? (
        <p>No open positions.</p>
      ) : (
        <DataTable
          caption="Open positions"
          rows={positions}
          columns={[
            ...positionColumns,
            { label: 'Close', show: (p) => <CloseButton position={p} account={account} /> },
          ]}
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

function CloseButton({ position, account }: { position: Position; account: Account }) {
  const { symbol, quantity, market_value: value, closing } = position;
  if (closing) return <span className="muted">Closing</span>;
  const { market, orders, summary } = account;
  const shares = `${count(Math.abs(quantity))} ${symbol}`;
  const waits = market && !market.open;
  return (
    <ConfirmButton
      label="Close"
      about={symbol}
      question={quantity > 0 ? `Sell all ${shares}?` : `Buy back ${shares}?`}
      confirm={quantity > 0 ? `Sell ${shares}` : `Buy ${shares}`}
      cancel="Keep it"
      act={() => closePosition(symbol)}
    >
      <p>
        {waits
          ? `The market is closed, so the order waits until it opens, ${soon(market.next_open)}. It then gets the price of that moment. At the last close this was worth ${money(Math.abs(value))}.`
          : `At the market price, about ${money(Math.abs(value))} now.`}
      </p>
      {orders.some((order) => order.open && order.symbol === symbol) && (
        <p>Its open orders are cancelled first.</p>
      )}
      {summary?.stopped && <p>Trading is stopped, so Alpaca can refuse this.</p>}
    </ConfirmButton>
  );
}

function Worth({ summary }: { summary: Summary }) {
  const { value, cash, day_change: moved, day_change_ratio: ratio, past } = summary;
  return (
    <>
      <div className="quote">
        <p className="last">{money(value)}</p>
        {Math.abs(moved) < 0.005 ? (
          <p className="muted">No change since the previous close</p>
        ) : (
          <p>
            <Gain value={moved} /> <Change value={ratio} />{' '}
            <span className="muted">since the previous close</span>
          </p>
        )}
      </div>
      <dl className="facts">
        <div>
          <dt>Cash</dt>
          <dd>{money(cash)}</dd>
        </div>
        {past && (
          <div>
            <dt>Highest value</dt>
            <dd>
              {past.highest_on
                ? `${money(past.highest)} on ${day(past.highest_on)}, now ${share(past.drawdown)} lower`
                : 'Now'}
            </dd>
          </div>
        )}
      </dl>
    </>
  );
}
