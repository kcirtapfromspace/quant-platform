import { useSuspenseQuery } from '@tanstack/react-query';
import { AccountNotice } from '../components/AccountNotice';
import { DataTable, type Column } from '../components/DataTable';
import { Gain } from '../components/Gain';
import { ScoreBar } from '../components/ScoreBar';
import { Section } from '../components/Section';
import { StockLink } from '../components/StockLink';
import { TradingStatus } from '../components/TradingStatus';
import { accountQuery } from '../lib/account';
import { day, money, rsi, share } from '../lib/format';
import { latestSignalDay, signalDay, signalsQuery, type Signal } from '../lib/queries';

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
  { label: 'RSI', numeric: true, value: (s) => s.rsi, show: (s) => rsi(s.rsi) },
  {
    label: 'As of',
    value: signalDay,
    show: (s) => {
      const date = signalDay(s);
      return date ? day(date) : 'Unknown';
    },
  },
];

export default function Signals() {
  return (
    <>
      <title>Signals & risk – Quant</title>
      <h1>Signals & risk</h1>
      <section>
        <h2>Risk</h2>
        <TradingStatus />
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
  const { data: account } = useSuspenseQuery(accountQuery);
  const risk = account.summary;
  if (!risk) return <AccountNotice account={account} />;
  const { past } = risk;
  const measured = (value?: number | null) => (value == null ? 'Not measured yet' : share(value));
  const figures = [
    ['Gross exposure', `${money(risk.gross_exposure)}, ${share(risk.gross_exposure / risk.value)}`],
    ['Net exposure', `${money(risk.net_exposure)}, ${share(risk.net_exposure / risk.value)}`],
    ['Unrealized gain', <Gain value={risk.unrealized_pnl} />],
    ['Positions', `${risk.n_long} long, ${risk.n_short} short`],
    ['Below its highest value', measured(past?.drawdown)],
    ['Largest fall so far', measured(past?.max_drawdown)],
    ['30-day volatility', measured(past?.volatility)],
  ] as const;
  return (
    <>
      <AccountNotice account={account} />
      <dl className="facts">
        {figures.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <p className="muted">
        Your paper account at Alpaca. Exposure is the value of all positions, also as a share of the
        account.
      </p>
    </>
  );
}

function SignalTable() {
  const { data: signals } = useSuspenseQuery(signalsQuery);
  const newest = latestSignalDay(signals);
  if (signals.length === 0) {
    return <p>A stock needs about a year of prices before it gets a signal.</p>;
  }
  return (
    <>
      <p className="muted">
        {newest && signals.every((s) => signalDay(s) === newest)
          ? `Calculated from the prices to ${day(newest)}. `
          : 'Each row shows its own observation date. '}
        Default model scores range from −1 to +1. The combined score weights each signal by strength
        and confidence. Actual holdings appear on the overview.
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
