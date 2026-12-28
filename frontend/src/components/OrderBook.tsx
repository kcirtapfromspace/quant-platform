import { middleOf, type DydxMarket, type Print, type Waiting } from '../lib/dydx';
import { change, clockTime, compact, price, share } from '../lib/format';
import { DataTable, type Column } from './DataTable';
import { Line } from './Line';

const about = (dollars: number) => `$${compact(dollars)}`;

/** What waits in the order book and what was traded, for people who trade by eye. */
export function OrderBook({ market }: { market: DydxMarket }) {
  const { symbol, prints } = market;
  const middle = middleOf(market);
  const large = [
    ...market.large_asks.map((order) => ({
      ...order,
      buys: false,
      away: order.price / middle - 1,
    })),
    ...market.large_bids.map((order) => ({ ...order, buys: true, away: order.price / middle - 1 })),
  ];
  return (
    <section>
      <h2>Order book and volume of {symbol}</h2>
      <p>
        Information, not a signal: nobody has tested whether any of this tells where the price goes.
        Most of the largest orders here are gone within seconds, so do not take them for a wall.
      </p>
      <div className="columns">
        <div className="holdings">
          <h3>Orders near the price</h3>
          <Depth market={market} />
          <h3>Volume</h3>
          <Volume market={market} />
        </div>
        <div className="holdings">
          <h3>Large orders</h3>
          {large.length === 0 ? (
            <p>No order stands out now.</p>
          ) : (
            <DataTable
              caption="Large orders"
              rows={large}
              columns={largeColumns}
              rowKey={(order) => String(order.price)}
              sortedBy={{ label: 'Price', descending: true }}
            />
          )}
          <h3>Latest trades</h3>
          {prints.length === 0 ? (
            <p>No trades are known yet.</p>
          ) : (
            <DataTable
              caption="Latest trades"
              rows={prints}
              columns={printColumns}
              rowKey={(print) => print.id}
              sortedBy={{ label: 'Time', descending: true }}
            />
          )}
        </div>
      </div>
    </section>
  );
}

function Depth({ market: { symbol, depth } }: { market: DydxMarket }) {
  const ends = depth.some(({ bids, asks }) => bids === null || asks === null);
  return (
    <>
      <div className="table" role="region" aria-label={`Orders for ${symbol}`} tabIndex={0}>
        <table>
          <thead>
            <tr>
              <th scope="col">Within</th>
              <th scope="col" className="numeric">
                To buy
              </th>
              <th scope="col" className="numeric">
                To sell
              </th>
              <th scope="col">
                <span className="unseen">Which side has more</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {depth.map(({ within, bids, asks }) => (
              <tr key={within}>
                <td>{narrow(within)}</td>
                <td className="numeric">{bids === null ? '–' : about(bids)}</td>
                <td className="numeric">{asks === null ? '–' : about(asks)}</td>
                <td>{bids !== null && asks !== null && <Balance bids={bids} asks={asks} />}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {ends && (
        <p className="muted">
          – : dYdX publishes 100 prices for each side, and they end before that.
        </p>
      )}
    </>
  );
}

const narrow = (within: number) => `${Number((within * 100).toFixed(2))}%`;

function Balance({ bids, asks }: { bids: number; asks: number }) {
  if (bids + asks === 0) return null;
  const more = (bids - asks) / (bids + asks);
  return (
    <span className="score">
      <span className="unseen">
        {share(Math.max(bids, asks) / (bids + asks))} {more < 0 ? 'to sell' : 'to buy'}
      </span>
      <span
        className="bar"
        data-side={more < 0 ? 'sell' : 'buy'}
        style={{ '--size': Math.abs(more) } as React.CSSProperties}
      />
    </span>
  );
}

function Volume({ market: { hour, volume, open_interest } }: { market: DydxMarket }) {
  const times = (value: number) =>
    hour && hour.usual > 0 ? ` (${compact(value / hour.usual)}× the usual)` : '';
  return (
    <>
      <dl className="lines">
        {hour && (
          <>
            <Line label={`This hour, after ${minutes(hour.began)} min`}>
              {about(hour.so_far)}
              {times(hour.so_far)}
            </Line>
            <Line label="The hour before">
              {about(hour.last)}
              {times(hour.last)}
            </Line>
            <Line label="A usual hour of the last 7 days">{about(hour.usual)}</Line>
          </>
        )}
        <Line label="In 24 hours">{about(volume)}</Line>
        <Line label="In open positions">{about(open_interest)}</Line>
      </dl>
      <p className="muted">
        Little is traded on dYdX, so a single trade can make an hour look busy.
      </p>
    </>
  );
}

const minutes = (began: number) => Math.max(Math.floor((Date.now() - began) / 60_000), 0);

const largeColumns: Column<Waiting & { buys: boolean; away: number }>[] = [
  { label: 'Side', value: (o) => (o.buys ? 1 : 0), show: (o) => (o.buys ? 'To buy' : 'To sell') },
  { label: 'Price', numeric: true, value: (o) => o.price, show: (o) => price(o.price) },
  { label: 'Away', numeric: true, value: (o) => o.away, show: (o) => change(o.away) },
  { label: 'Dollars', numeric: true, value: (o) => o.value, show: (o) => about(o.value) },
];

const printColumns: Column<Print>[] = [
  { label: 'Time', value: (p) => p.at, show: (p) => clockTime(p.at) },
  {
    label: 'Taken by',
    value: (p) => (p.bought ? 1 : 0),
    show: (p) => (
      <span className={p.bought ? 'up' : 'down'}>
        {p.bought ? 'Buyer' : 'Seller'}
        {p.forced && ', forced'}
      </span>
    ),
  },
  { label: 'Price', numeric: true, value: (p) => p.price, show: (p) => price(p.price) },
  {
    label: 'Dollars',
    numeric: true,
    value: (p) => p.price * p.size,
    show: (p) => about(p.price * p.size),
  },
];
