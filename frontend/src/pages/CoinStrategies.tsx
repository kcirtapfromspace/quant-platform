import { useSuspenseQuery } from '@tanstack/react-query';
import { Change } from '../components/Change';
import { DataTable, type Column } from '../components/DataTable';
import { GrowthChart } from '../components/GrowthChart';
import { MomentNotice, Moments } from '../components/Moments';
import { Running, State, Switch } from '../components/Running';
import {
  coinResultsQuery,
  cryptoQuery,
  type CoinBook,
  type CoinResults,
  type CoinStrategy,
  type Crypto,
} from '../lib/crypto';
import { day, money, moment, price, share, whole } from '../lib/format';
import { useRoute } from '../lib/router';
import { COIN_STRATEGIES, coinPath, coinStrategyAt, coinStrategyPath, cryptoPath } from '.';

const YEAR = 365;

export function StrategiesHeader({ coins }: { coins: boolean }) {
  return (
    <div className="quote">
      <h1>Strategies</h1>
      <nav className="choices" aria-label="Markets">
        <a href="/strategies" aria-current={coins ? undefined : 'page'}>
          Stocks
        </a>
        <a href={COIN_STRATEGIES} aria-current={coins ? 'page' : undefined}>
          Crypto
        </a>
      </nav>
    </div>
  );
}

type Result = CoinResults['strategies'][number];

export function CoinStrategies() {
  const { path } = useRoute();
  const { data: crypto } = useSuspenseQuery(cryptoQuery);
  const key = coinStrategyAt(path);
  const hourly = crypto.strategies.find((s) => s.key === key && s.every === 'hour');
  // These have no results of every day, and must not wait for those of the others.
  return hourly ? <Hourly strategy={hourly} crypto={crypto} /> : <Daily of={key} crypto={crypto} />;
}

function Hourly({ strategy, crypto }: { strategy: CoinStrategy; crypto: Crypto }) {
  const { name, rule, tested, moments } = strategy;
  return (
    <>
      <title>{`${name} – Quant`}</title>
      <StrategiesHeader coins />
      <section>
        <h2>{name}</h2>
        {moments && (
          <Moments
            strategy={strategy}
            moments={moments}
            coins={crypto.coins}
            trader={crypto.trader}
          />
        )}
        <div className="desk">
          <article>
            <p>{rule}</p>
            <p>{tested}</p>
            <p className="muted">
              It decides with the prices of Coinbase and trades play money at those of GMX.
            </p>
            <Orders of={strategy} />
          </article>
          <Now strategy={strategy} />
        </div>
      </section>
      <section>
        <h2>Running now</h2>
        <Running crypto={crypto} />
        <p>
          <a href={COIN_STRATEGIES}>See how the daily ones did since 2017</a>
        </p>
      </section>
    </>
  );
}

function Daily({ of: key, crypto }: { of: string; crypto: Crypto }) {
  const { data: results } = useSuspenseQuery(coinResultsQuery);
  const [hold, ...rules] = results.strategies;
  const chosen = key ? results.strategies.find((s) => s.key === key) : rules[0];
  if (!hold || !chosen) {
    return (
      <>
        <title>Strategies – Quant</title>
        <h1>There is no strategy at this address</h1>
        <p>
          <a href={COIN_STRATEGIES}>Open all strategies for crypto</a>
        </p>
      </>
    );
  }
  const live = crypto.strategies.find((s) => s.key === chosen.key);
  return (
    <>
      <title>{key ? `${chosen.name} – Quant` : 'Crypto strategies – Quant'}</title>
      <StrategiesHeader coins />
      <MomentNotice crypto={crypto} />
      <section>
        <h2>Running now</h2>
        <Running crypto={crypto} />
      </section>
      <section>
        <h2>Since {results.start.slice(0, 4)}, with today’s rules</h2>
        <DataTable
          caption="Results of the crypto strategies"
          rows={results.strategies}
          columns={columns(chosen.key)}
          rowKey={(s) => s.key}
          sortedBy={{ label: 'Per year', descending: true }}
        />
        <p className="muted">
          Worked out from past prices of BTC and ETH: {share(results.cost)} of each trade’s value
          and {share(results.long_cost)} a year for holding, with {share(results.saved)} of new
          gains saved each month. The network fee is left out: on $5,000 it takes up to 0.6% a year
          more. These years were known when the rules were chosen, and most of the gains are from
          before 2022. Only the time since a rule was written is a test.
          {results.strategies.some(({ key }) => key === 'wallet') &&
            ' Your wallet holds plain coins: it pays 0.15% for a trade, with the network fee, and nothing for holding, and it saves nothing.'}
        </p>
      </section>
      <section>
        <h2>{chosen.name}</h2>
        <p>{live?.rule ?? (chosen.key === 'wallet' ? WALLET_RULE : HOLD_RULE)}</p>
        <div className="desk">
          <article>
            <Growth chosen={chosen} hold={hold} days={results.days} />
          </article>
          {live && <Now strategy={live} />}
        </div>
        {live && <Orders of={live} />}
      </section>
    </>
  );
}

function Orders({ of: { key, name, orders } }: { of: CoinStrategy }) {
  if (orders.length === 0) return null;
  return (
    <DataTable
      key={key}
      caption={`Orders of ${name}`}
      rows={orders}
      columns={orderColumns(key)}
      rowKey={(order) => `${order.at} ${order.symbol}`}
      sortedBy={{ label: 'Traded', descending: true }}
    />
  );
}

const HOLD_RULE =
  'Half of the money in each coin, evened out once a month. A strategy has to do better than this, or fall much less.';
const WALLET_RULE =
  'The rule of the real wallet: the mean of Breakout, Weekly momentum and Slow trend, at twice their size. It never holds more than it has, and never bets on a falling price. The results here are without its stop at a loss of 25% and without its limit for buying.';

const columns = (chosen: string): Column<Result>[] => {
  const gain = (label: string, of: (book: CoinBook) => number | null | undefined) => ({
    label,
    numeric: true,
    value: (s: Result) => of(s.book) ?? null,
    show: (s: Result) => <Change value={of(s.book) ?? null} />,
  });
  return [
    {
      label: 'Strategy',
      value: (s) => s.name,
      show: (s) => (
        <a href={coinStrategyPath(s.key)} aria-current={s.key === chosen ? 'true' : undefined}>
          {s.name}
        </a>
      ),
    },
    gain('Since written', (book) => book.since?.gain),
    gain('Last year', (book) => book.year?.gain),
    gain('Per year', (book) => book.all.yearly),
    {
      label: 'Largest fall',
      numeric: true,
      value: (s) => s.book.all.worst_fall,
      show: (s) => share(s.book.all.worst_fall),
    },
    {
      label: 'Sharpe ratio',
      numeric: true,
      value: (s) => s.book.all.sharpe,
      show: (s) => s.book.all.sharpe?.toFixed(2) ?? '–',
    },
    {
      label: 'In coins',
      numeric: true,
      value: (s) => s.book.invested,
      show: (s) => share(s.book.invested),
    },
    {
      label: 'Trades a year',
      numeric: true,
      value: (s) => s.book.trades_per_year,
      show: (s) => whole(s.book.trades_per_year),
    },
  ];
};

function Growth({ chosen, hold, days }: { chosen: Result; hold: Result; days: string[] }) {
  const line = ({ name, book }: Result) => ({ name, values: book.values });
  return (
    <GrowthChart
      days={days}
      chosen={line(chosen)}
      other={chosen === hold ? undefined : line(hold)}
      since={chosen.since}
      year={YEAR}
      ratios
    />
  );
}

function Now({ strategy }: { strategy: CoinStrategy }) {
  const { account, targets, decided, saved, network_fees, every } = strategy;
  return (
    <aside className="holdings">
      <h3>Its account now</h3>
      <dl className="lines">
        <Line label="State">
          <State of={strategy} />
        </Line>
        {account && <Line label="Value">{money(account.value)}</Line>}
        {targets.map(({ symbol, share: part }) => (
          <Line key={symbol} label={`${symbol} target`}>
            {part === 0 ? 'None' : part < 0 ? `${share(-part)} short` : share(part)}
          </Line>
        ))}
        {every === 'day' && <Line label="Saved from gains">{money(saved)}</Line>}
        <Line label="Network fees so far">{money(network_fees)}</Line>
      </dl>
      <div>
        <Switch strategy={strategy} />
      </div>
      <p>
        <a href={cryptoPath(strategy.key)}>Its positions, its value and its risk</a>
      </p>
      <p className="muted">
        {decided &&
          `Last decided with the prices up to ${every === 'day' ? day(decided) : moment(Date.parse(decided))}. `}
        Written on {day(strategy.since)}.
      </p>
    </aside>
  );
}

function Line({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

const orderColumns = (key: string): Column<CoinStrategy['orders'][number]>[] => [
  { label: 'Traded', value: (o) => o.at, show: (o) => moment(o.at) },
  {
    label: 'Coin',
    value: (o) => o.symbol,
    show: (o) => (
      <a className="ticker" href={coinPath(o.symbol, key)}>
        {o.symbol}
      </a>
    ),
  },
  {
    label: 'Order',
    value: (o) => o.size,
    show: (o) => `${o.size > 0 ? 'Bought' : 'Sold'} ${money(Math.abs(o.size))}`,
  },
  { label: 'Price', numeric: true, value: (o) => o.price, show: (o) => price(o.price) },
  { label: 'Fee', numeric: true, value: (o) => o.fee, show: (o) => money(o.fee) },
  {
    label: 'Network fee',
    numeric: true,
    value: (o) => o.network_fee,
    show: (o) => money(o.network_fee),
  },
];
