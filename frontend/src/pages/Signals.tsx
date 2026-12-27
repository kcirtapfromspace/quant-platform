import { useSuspenseQuery } from '@tanstack/react-query';
import { DataTable, type Column } from '../components/DataTable';
import { ScoreBar } from '../components/ScoreBar';
import { Section } from '../components/Section';
import { StockLink } from '../components/StockLink';
import { day, gain, money, share, whole } from '../lib/format';
import { riskQuery, signalsQuery, type Signal } from '../lib/queries';

const scoreColumn = (label: string, value: (signal: Signal) => number): Column<Signal> => ({
  label,
  numeric: true,
  value,
  show: (signal) => <ScoreBar value={value(signal)} />,
});

const columns: Column<Signal>[] = [
  { label: 'Stock', value: (s) => s.symbol, show: (s) => <StockLink symbol={s.symbol} /> },
  scoreColumn('Combined', (s) => s.combined_target),
  scoreColumn('Momentum', (s) => s.momentum_score),
  scoreColumn('Mean reversion', (s) => s.mean_reversion_score),
  scoreColumn('Trend', (s) => s.trend_score),
  { label: 'RSI', numeric: true, value: (s) => s.rsi, show: (s) => whole(s.rsi) },
];

export default function Signals() {
  return (
    <>
      <title>Signals & risk – Quant</title>
      <h1>Signals & risk</h1>
      <section>
        <h2>Risk</h2>
        <Section loading="Loading risk…">
          <RiskFigures />
        </Section>
      </section>
      <section>
        <h2>Signals</h2>
        <Section loading="Loading signals…">
          <SignalTable />
        </Section>
      </section>
    </>
  );
}

function RiskFigures() {
  const { data: risk } = useSuspenseQuery(riskQuery);
  const measured = (value: number | null) => (value === null ? 'Not measured yet' : share(value));
  const figures = [
    ['Gross exposure', money(risk.gross_exposure)],
    ['Net exposure', money(risk.net_exposure)],
    ['Unrealized gain', gain(risk.unrealized_pnl)],
    ['Positions', `${risk.n_long} long, ${risk.n_short} short`],
    ['Max drawdown', measured(risk.max_drawdown)],
    ['30-day volatility', measured(risk.rolling_vol_30d)],
  ];
  return (
    <dl className="facts">
      {figures.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function SignalTable() {
  const { data: signals } = useSuspenseQuery(signalsQuery);
  const newest = signals.reduce((date, signal) => {
    return signal.date && signal.date > date ? signal.date : date;
  }, '');
  if (signals.length === 0) {
    return <p>A stock needs about a year of prices before it gets a signal.</p>;
  }
  return (
    <>
      <p className="muted">
        {newest && `Calculated from the prices to ${day(newest)}. `}
        Scores run from −1, sell, to +1, buy. Combined weighs the three others by how sure each one
        is.
      </p>
      <DataTable
        caption="Signals for each stock"
        rows={signals}
        columns={columns}
        rowKey={(s) => s.symbol}
        sortedBy={{ label: 'Combined', descending: true }}
      />
    </>
  );
}
