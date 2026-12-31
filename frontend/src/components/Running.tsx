import {
  cryptoQuery,
  everythingToCash,
  resumeStrategy,
  stopStrategy,
  type CoinStrategy,
  type Crypto,
} from '../lib/crypto';
import { money, moment, share, soon } from '../lib/format';
import { coinStrategyPath } from '../pages';
import { ConfirmButton } from './ConfirmButton';
import { DataTable, type Column } from './DataTable';
import { Gain } from './Gain';
import { WarningIcon } from './WarningIcon';

const DAY = 86_400_000;
const nextMidnight = () => (Math.floor(Date.now() / DAY) + 1) * DAY;

/** The strategies that trade on their own, and the way out of everything. */
export function Running({ crypto }: { crypto: Crypto }) {
  const { strategies, loss_limit } = crypto;
  const values = strategies.flatMap(({ account }) => account ?? []);
  const total = values.reduce((sum, { value }) => sum + value, 0);
  const start = values.reduce((sum, account) => sum + account.start, 0);
  const troubled = strategies.filter(({ problem }) => problem);
  return (
    <>
      <p>
        Play money, at GMX’s live prices, fees and network fee. {rhythm(strategies)}{' '}
        {loss_limit !== null &&
          `One that falls ${share(loss_limit)} below its highest value sells everything and stops.`}
      </p>
      {troubled.map(({ key, name, problem }) => (
        <p key={key} className="warning">
          <WarningIcon /> {name} tries again: {problem}.
        </p>
      ))}
      {values.length > 0 && (
        <dl className="facts">
          <div>
            <dt>Value</dt>
            <dd>{money(total)}</dd>
          </div>
          <div>
            <dt>Since the start with {money(start)}</dt>
            <dd>
              <Gain value={total - start} />
            </dd>
          </div>
          <div>
            <dt>Saved from gains</dt>
            <dd>{money(strategies.reduce((sum, { saved }) => sum + saved, 0))}</dd>
          </div>
        </dl>
      )}
      <div>
        <CashButton crypto={crypto} />
      </div>
      <DataTable
        caption="Strategies that trade on their own"
        rows={strategies}
        columns={columns}
        rowKey={({ key }) => key}
        sortedBy={{ label: 'Value', descending: true }}
      />
    </>
  );
}

/** When those that run decide. */
function rhythm(strategies: CoinStrategy[]): string {
  const running = strategies.filter(({ stopped }) => !stopped);
  const daily = running.some(({ every }) => every === 'day');
  const hourly = running.filter(({ every, moments }) => every === 'hour' && !moments);
  const asking = running.filter(({ moments }) => moments);
  return [
    daily && `The daily ones decide next ${soonAt(nextMidnight())}, and trade right after.`,
    hourly.length > 0 &&
      `${listOf(hourly.map(({ name }) => name))} ${hourly.length > 1 ? 'decide' : 'decides'} every hour.`,
    ...asking.map(({ name }) => `${name} looks every hour too, but asks you before it buys.`),
  ]
    .filter(Boolean)
    .join(' ');
}

/** "A", "A and B", "A, B and C". */
const listOf = (names: string[]) =>
  [names.slice(0, -1).join(', '), names.at(-1)].filter(Boolean).join(' and ');

const soonAt = (time: number) => {
  const text = soon(time);
  return text.includes(' ') ? `on ${text}` : `at ${text}`;
};

/** Stops the strategies, and closes everything at GMX's prices that is play money. */
export function CashButton({ crypto }: { crypto: Crypto }) {
  const own = crypto.positions.length;
  const theirs = crypto.strategies.reduce((sum, { positions }) => sum + positions.length, 0);
  return (
    <ConfirmButton
      label="Everything to cash"
      question="Turn everything into cash?"
      confirm="Everything to cash"
      cancel="Keep it running"
      act={everythingToCash}
      shownBy={cryptoQuery.queryKey}
    >
      <p>
        This closes {countOf(theirs, 'position')} of the strategies and {own || 'none'} of your own,
        at the price of this moment. Each strategy then stays in cash until you resume it.
      </p>
      <p>It is about the play money here. Your wallet and your stocks stay as they are.</p>
    </ConfirmButton>
  );
}

const countOf = (number: number, thing: string) =>
  number === 1 ? `1 ${thing}` : `${number || 'no'} ${thing}s`;

/** "BTC 14.1%, ETH −3%": what a strategy has now, as a share of its value. */
export function holdings({ account, positions }: CoinStrategy): string {
  if (!account || positions.length === 0) return 'Cash';
  return positions
    .map((p) => {
      const coins = (p.size / p.entry_price) * p.price;
      return `${p.symbol} ${share(((p.side === 'long' ? 1 : -1) * coins) / account.value)}`;
    })
    .toSorted()
    .join(', ');
}

const columns: Column<CoinStrategy>[] = [
  {
    label: 'Strategy',
    value: (s) => s.name,
    show: (s) => <a href={coinStrategyPath(s.key)}>{s.name}</a>,
  },
  {
    label: 'Value',
    numeric: true,
    value: (s) => s.account?.value ?? null,
    show: (s) => (s.account ? money(s.account.value) : '–'),
  },
  {
    label: 'Gain',
    numeric: true,
    value: (s) => s.account && s.account.value - s.account.start,
    show: (s) => (s.account ? <Gain value={s.account.value - s.account.start} /> : '–'),
  },
  { label: 'Holds', value: holdings, show: holdings },
  {
    label: 'Below its highest',
    numeric: true,
    value: (s) => s.account?.drawdown ?? null,
    show: (s) => (s.account ? share(s.account.drawdown) : '–'),
  },
  { label: 'State', value: (s) => (s.stopped ? 'Stopped' : 'Runs'), show: (s) => <State of={s} /> },
  { label: 'Change', show: (s) => <Switch strategy={s} /> },
];

export function State({ of: { stopped, decided } }: { of: CoinStrategy }) {
  if (!stopped) return decided ? 'Runs' : 'Starts';
  if (stopped.by === 'person') return 'Stopped by you';
  return (
    <span className="warning">
      <WarningIcon /> Lost too much, stopped {moment(stopped.at)}
    </span>
  );
}

export function Switch({ strategy }: { strategy: CoinStrategy }) {
  const { key, name, stopped, positions, moments } = strategy;
  if (stopped) {
    return (
      <ConfirmButton
        label="Resume"
        about={name}
        question={`Resume ${name}?`}
        confirm="Resume"
        cancel="Leave it in cash"
        act={() => resumeStrategy(key)}
        shownBy={cryptoQuery.queryKey}
      >
        <p>
          {moments
            ? 'It asks you again at the next breakout.'
            : 'It decides at once and buys what its rule says now.'}{' '}
          Its loss limit counts from the value that it has now.
        </p>
      </ConfirmButton>
    );
  }
  return (
    <ConfirmButton
      label="Stop"
      about={name}
      question={`Stop ${name}?`}
      confirm="Stop and sell"
      cancel="Let it run"
      act={() => stopStrategy(key)}
      shownBy={cryptoQuery.queryKey}
    >
      <p>
        It closes {countOf(positions.length, 'position')} at the price of this moment, and stays in
        cash until you resume it.
        {moments && moments.waiting.length > 0 && ' The moment that waits for you is then missed.'}
      </p>
    </ConfirmButton>
  );
}
