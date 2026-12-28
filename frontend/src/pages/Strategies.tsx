import { useQuery, useSuspenseQuery } from '@tanstack/react-query';
import { Change } from '../components/Change';
import { DataTable, type Column } from '../components/DataTable';
import { Gain } from '../components/Gain';
import { StockLink } from '../components/StockLink';
import { TradingStatus } from '../components/TradingStatus';
import { WarningIcon } from '../components/WarningIcon';
import { day, money, share } from '../lib/format';
import { useCode } from '../lib/loadCode';
import { riskSnapshotQuery } from '../lib/queries';
import { useRoute } from '../lib/router';
import { strategiesQuery, type Book, type Strategy, type StrategyResults } from '../lib/strategies';
import { CoinStrategies, StrategiesHeader } from './CoinStrategies';
import { growthChart, isCoinStrategies, strategyAt, strategyPath } from '.';

export default function Strategies() {
  const { path } = useRoute();
  return isCoinStrategies(path) ? <CoinStrategies /> : <StockStrategies path={path} />;
}

function StockStrategies({ path }: { path: string }) {
  const { data: results } = useSuspenseQuery(strategiesQuery);
  const { strategies } = results;
  const key = strategyAt(path);
  const chosen = key ? strategies.find((s) => s.key === key) : (strategies[1] ?? strategies[0]);
  if (!chosen) {
    return (
      <>
        <title>Strategies – Quant</title>
        <h1>There is no strategy at this address</h1>
        <p>
          <a href="/strategies">Open all strategies</a>
        </p>
      </>
    );
  }
  return (
    <>
      <title>{key ? `${chosen.name} – Quant` : 'Strategies – Quant'}</title>
      <StrategiesHeader coins={false} />
      <section>
        <Verdict results={results} />
        <DataTable
          caption="Strategies"
          rows={strategies}
          columns={columns(chosen.key, results)}
          rowKey={(s) => s.key}
          sortedBy={{ label: 'Per year', descending: true }}
        />
        <p className="muted">
          This table is worked out from past prices. Every strategy decides after one close, trades
          at the next, and pays {share(results.cost)} of the value of each trade. The stocks are
          companies that are large today, so results from before a strategy was written look better
          than they would have been. Only the time since then is a test.
        </p>
        {results.left_out.length > 0 && (
          <p className="muted">
            Left out, because their prices do not cover the whole time:{' '}
            {results.left_out.join(', ')}.
          </p>
        )}
      </section>
      <section>
        <h2>{chosen.name}</h2>
        <p>{chosen.rule}</p>
        {chosen.key === PROGRAM && <InPaperAccount />}
        {chosen.book ? (
          <Detail strategy={chosen} book={chosen.book} results={results} />
        ) : (
          <p className="warning">
            <WarningIcon /> There are no results: {chosen.problem}.
          </p>
        )}
      </section>
    </>
  );
}

/** The strategy that also trades at Alpaca. */
const PROGRAM = 'program';

/** What the trading program made of the paper account, by its own books. */
function InPaperAccount() {
  const { data: program } = useQuery(riskSnapshotQuery);
  const { since, startValue, lastValue, marketSession } = program ?? {};
  if (!since) return null;
  return (
    <>
      <p>
        It also trades on its own in the paper account at Alpaca, since {day(since)}. It decides
        after each close, and its orders wait for the next open.
      </p>
      {startValue && lastValue && marketSession ? (
        <dl className="facts">
          <div>
            <dt>Paper account on {day(marketSession)}</dt>
            <dd>{money(lastValue)}</dd>
          </div>
          <div>
            <dt>Since the start with {money(startValue)}</dt>
            <dd>
              <Gain value={lastValue - startValue} />
            </dd>
          </div>
        </dl>
      ) : (
        <p className="muted">It has not decided yet.</p>
      )}
      <TradingStatus />
    </>
  );
}

/** How many of the strategies are worth their trades. */
function Verdict({ results }: { results: StrategyResults }) {
  const [base, ...others] = results.strategies;
  const books = others.flatMap(({ book }) => book ?? []);
  const all = base?.book?.all;
  if (!all || books.length === 0) return null;
  const richer = books.filter((book) => book.all.gain > all.gain).length;
  const better = books.filter((book) => (book.all.sharpe ?? 0) > (all.sharpe ?? 0)).length;
  return (
    <p>
      {richer || 'None'} of {books.length} strategies gained more than equal shares of all stocks
      since {day(results.start)}, after costs. Measured against the ups and downs on the way, which
      is the Sharpe ratio, {better || 'none'} did better.
    </p>
  );
}

const columns = (chosen: string, { cost }: StrategyResults): Column<Strategy>[] => {
  const gain = (label: string, value: (book: Book) => number | null | undefined) => {
    const of = ({ book }: Strategy) => (book && value(book)) ?? null;
    return { label, numeric: true, value: of, show: (s: Strategy) => <Change value={of(s)} /> };
  };
  const number = (
    label: string,
    value: (book: Book) => number | null,
    format: (value: number) => string,
  ) => {
    const of = ({ book }: Strategy) => book && value(book);
    const show = (s: Strategy) => {
      const found = of(s);
      return found === null ? '–' : format(found);
    };
    return { label, numeric: true, value: of, show };
  };
  return [
    {
      label: 'Strategy',
      value: (s) => s.name,
      show: (s) => (
        <a href={strategyPath(s.key)} aria-current={s.key === chosen ? 'true' : undefined}>
          {s.name}
        </a>
      ),
    },
    gain('Since written', (book) => book.since?.gain),
    gain('Last year', (book) => book.year?.gain),
    gain('Per year', (book) => book.all.yearly),
    number('Largest fall', (book) => book.all.worst_fall, share),
    number(
      'Sharpe ratio',
      (book) => book.all.sharpe,
      (value) => value.toFixed(2),
    ),
    number('Costs per year', (book) => book.traded_per_year * cost, share),
  ];
};

interface DetailProps {
  strategy: Strategy;
  book: Book;
  results: StrategyResults;
}

function Detail({ strategy, book, results }: DetailProps) {
  const GrowthChart = useCode(growthChart);
  const base = results.strategies[0]!;
  return (
    <div className="desk">
      <article>
        <GrowthChart
          days={results.days}
          chosen={{ name: strategy.name, values: book.values }}
          other={
            base.book && base !== strategy
              ? { name: base.name, values: base.book.values }
              : undefined
          }
          since={strategy.since}
        />
      </article>
      <Holdings strategy={strategy} book={book} asOf={results.as_of} />
    </div>
  );
}

interface Row {
  symbol: string;
  now: number;
  next: number;
}

const stock: Column<Row> = {
  label: 'Stock',
  value: (row) => row.symbol,
  show: (row) => <StockLink symbol={row.symbol} />,
};
const now: Column<Row> = {
  label: 'Share',
  numeric: true,
  value: (row) => row.now,
  show: (row) => share(row.now),
};
const next: Column<Row> = {
  label: 'After the next trade',
  numeric: true,
  value: (row) => row.next,
  show: (row) => share(row.next),
};

function Holdings({ strategy, book, asOf }: { strategy: Strategy; book: Book; asOf: string }) {
  const { holdings, changes, next_in } = book;
  const rows = new Map(
    holdings.map(({ symbol, share }) => [symbol, { symbol, now: share, next: share }]),
  );
  for (const { symbol, from, to } of changes ?? [])
    rows.set(symbol, { symbol, now: from, next: to });
  const stocks = holdings.reduce((total, holding) => total + holding.share, 0);
  return (
    <aside className="holdings">
      <h3>What it would hold</h3>
      <p>
        {holdings.length} stocks for {share(stocks)} of its play money at the close of {day(asOf)}.{' '}
        {!changes && `It trades again in ${next_in} trading days, and decides the evening before.`}
        {changes?.length === 0 && 'At the next close it changes nothing.'}
        {changes && changes.length > 0 && 'It trades at the next close.'}
      </p>
      {rows.size > 0 && (
        <DataTable
          key={strategy.key}
          caption={`Stocks of ${strategy.name}`}
          rows={[...rows.values()]}
          columns={changes?.length ? [stock, now, next] : [stock, now]}
          rowKey={(row) => row.symbol}
          sortedBy={{ label: 'Share', descending: true }}
        />
      )}
      <p className="muted">Written on {day(strategy.since)}.</p>
    </aside>
  );
}
