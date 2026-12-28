import { useQuery, useSuspenseQuery } from '@tanstack/react-query';
import { stopsQuery } from '../lib/balances';
import {
  coinHoursQuery,
  cryptoQuery,
  skipMoment,
  takeMoment,
  type Coin,
  type CoinStrategy,
  type Crypto,
  type CryptoPosition,
  type Moment,
  type MomentGroup,
  type Moments as AllMoments,
  type Trader,
} from '../lib/crypto';
import { change, moment, money, price, score, sentence, share, soon } from '../lib/format';
import type { Mark } from '../lib/marks';
import type { Bar } from '../lib/queries';
import { coinPath, coinStrategyPath } from '../pages';
import { ConfirmButton } from './ConfirmButton';
import { DataTable, type Column } from './DataTable';
import { Gain } from './Gain';
import { MarkChart } from './MarkChart';
import { Section } from './Section';
import { WalletAnswer } from './WalletMoments';

const HOUR = 3600;
const HOURS_SHOWN = 7 * 24;
/** The key of the strategy that asks. */
const MOMENTS = 'moments';

const nameOf = ({ symbol, side }: Moment) => `${symbol} ${side}`;

/** Leads to the moments that wait for an answer, if there are any. */
export function MomentNotice({ crypto }: { crypto: Crypto }) {
  return crypto.strategies.map(
    ({ key, moments }) =>
      moments &&
      moments.waiting.length > 0 && (
        <p key={key} role="status">
          <a href={coinStrategyPath(key)}>
            {moments.waiting.length === 1 ? 'A moment waits' : 'Moments wait'} for your answer
          </a>
          : {moments.waiting.map((m) => `${nameOf(m)}, until ${soon(m.ends_at)}`).join('; ')}.
        </p>
      ),
  );
}

interface Props {
  strategy: CoinStrategy;
  moments: AllMoments;
  coins: Coin[];
  /** Of the real wallet. */
  trader: Trader | null;
}

/** What waits for an answer, what is open, and how the answers so far turned out. */
export function Moments({ strategy, moments, coins, trader }: Props) {
  const { waiting, past } = moments;
  const open = past.filter(({ taken }) => taken && taken.result === null);
  const now = (symbol: string) => coins.find((coin) => coin.symbol === symbol)?.price;
  return (
    <>
      {waiting.length === 0 && (
        <p>
          {strategy.stopped
            ? 'It is stopped, and finds no new moments until you resume it.'
            : 'No moment waits for you. In past prices there were about two a week.'}
        </p>
      )}
      {waiting.map((m) => (
        <Card key={m.id} of={m} now={now(m.symbol)}>
          <Offer of={m} />
          <WalletAnswer of={m} trader={trader} now={now(m.symbol)} />
        </Card>
      ))}
      {open.map((m) => {
        const position = strategy.positions.find((p) => p.symbol === m.symbol);
        return (
          <Card key={m.id} of={m} now={now(m.symbol)} position={position}>
            <Position of={m} position={position} />
            <WalletAnswer of={m} trader={trader} now={now(m.symbol)} />
          </Card>
        );
      })}
      {past.length > 0 && <Score moments={moments} />}
    </>
  );
}

interface CardProps {
  of: Moment;
  now?: number;
  /** What came of it, while it is open. */
  position?: CryptoPosition;
  children: React.ReactNode;
}

function Card({ of: m, now, position, children }: CardProps) {
  return (
    <div className="desk" role="group" aria-label={`Moment of ${nameOf(m)}`}>
      <article>
        <Section subject={m.id} loading={`Loading ${m.symbol}…`}>
          <HourChart of={m} now={now} position={position} />
        </Section>
      </article>
      <aside className="holdings">{children}</aside>
    </div>
  );
}

function Offer({ of: m }: { of: Moment }) {
  const { symbol, side, offer } = m;
  if (!offer) return null;
  const name = nameOf(m);
  return (
    <>
      <h3>{name}: take it?</h3>
      <p>
        {symbol} {side === 'long' ? 'rose above' : 'fell below'} the range of the last 7 days, at{' '}
        {price(m.price)} on {moment(m.at)}. You can answer until {soon(m.ends_at)}.
      </p>
      <dl className="lines">
        <Line label="Entry, about">{price(offer.price)}</Line>
        <Line label="Stop">
          {price(offer.stop)} ({change(offer.stop / offer.price - 1)})
        </Line>
        <Line label="Size">{money(offer.size)}</Line>
        <Line label="You put in">{money(offer.payment)}</Line>
        <Line label="Lost at the stop">{money(offer.risk)}</Line>
      </dl>
      <div className="answers">
        <ConfirmButton
          label="Take"
          about={name}
          question={`Take the moment of ${name}?`}
          confirm="Take it"
          cancel="Not yet"
          act={() => takeMoment(m.id)}
          shownBy={cryptoQuery.queryKey}
        >
          <p>
            This opens a position of {money(offer.size)} with play money, at the price of this
            moment. It closes itself at the stop, about {price(offer.stop)}, which loses about{' '}
            {money(offer.risk)} and the fees. A price that jumps over the stop loses more.
          </p>
          <p>The rule is not proven: fewer than one in four such trades won in past prices.</p>
        </ConfirmButton>
        <ConfirmButton
          label="Skip"
          about={name}
          question={`Skip the moment of ${name}?`}
          confirm="Skip it"
          cancel="Not yet"
          act={() => skipMoment(m.id)}
          shownBy={cryptoQuery.queryKey}
        >
          <p>
            It cannot be taken after that. You will see here what the rule would have made of it.
          </p>
        </ConfirmButton>
      </div>
    </>
  );
}

function Position({ of: m, position }: Pick<CardProps, 'of' | 'position'>) {
  const { taken } = m;
  if (!taken) return null;
  return (
    <>
      <h3>{nameOf(m)}: you are in</h3>
      <p>The stop follows the price, and closes the position by itself.</p>
      <dl className="lines">
        <Line label="Entry">{price(taken.entry)}</Line>
        <Line label="Stop now">{price(taken.stop)}</Line>
        {position && (
          <>
            <Line label="Size">{money(position.size)}</Line>
            <Line label="Gain so far">
              <Gain value={position.gain} />
            </Line>
          </>
        )}
        <Line label="Was at risk">{money(taken.risk)}</Line>
      </dl>
    </>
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

// ── The chart ─────────────────────────────────────────────────────────────────

/** The hours of a coin, with the entry and the stop. */
function HourChart({ of: m, now, position }: Omit<CardProps, 'children'>) {
  const { data: hours } = useSuspenseQuery(coinHoursQuery(m.symbol));
  const { data: steps } = useQuery(stopsQuery);
  const last = hours.at(-1);
  if (!last) return <p>There are no hourly prices yet.</p>;
  const bars = now === undefined ? hours : [...hours, hourSoFar(last, now)];
  const stop = m.taken?.stop ?? m.offer?.stop;
  const known = position && steps?.[MOMENTS]?.[position.id];
  const mark: Mark = {
    key: m.id,
    who: '',
    side: m.side,
    at: position?.opened_at ?? last.time * 1000,
    entry: position?.entry_price ?? null,
    stops: stop === undefined ? [] : [{ price: stop, share: 1, steps: known ?? [] }],
    targets: [],
  };
  return (
    <MarkChart
      label={`Hourly prices of ${m.symbol} on Coinbase, with the stop. The numbers next to it say the same.`}
      name={m.id}
      bars={bars}
      hourly
      shown={HOURS_SHOWN}
      marks={[mark]}
      chosen={mark}
    />
  );
}

const hourSoFar = ({ time, close: open }: Bar, close: number): Bar => ({
  time: time + HOUR,
  open,
  high: Math.max(open, close),
  low: Math.min(open, close),
  close,
  volume: null,
});

// ── How the answers turned out ────────────────────────────────────────────────

function Score({ moments }: { moments: AllMoments }) {
  const groups = (['taken', 'skipped', 'missed'] as const).map((answer) => ({
    answer,
    ...moments[answer],
  }));
  return (
    <>
      <h3>Were your answers good?</h3>
      <p>
        The rule also follows every moment on paper, whatever you answer. A result of −1 lost what
        was at risk, and +3 gained three times as much.
        {moments.result !== null &&
          ` Your own positions brought ${score(moments.result)} on average, after all costs.`}
      </p>
      <DataTable
        caption="Moments by your answer"
        rows={groups}
        columns={groupColumns}
        rowKey={({ answer }) => answer}
        sortedBy={{ label: 'Moments', descending: true }}
      />
      <DataTable
        caption="Earlier moments"
        rows={moments.past}
        columns={pastColumns}
        rowKey={({ id }) => id}
        sortedBy={{ label: 'Broke out', descending: true }}
      />
    </>
  );
}

const result = (value: number | null | undefined) => (value == null ? '–' : score(value));

const groupColumns: Column<MomentGroup & { answer: string }>[] = [
  { label: 'Answer', value: (g) => g.answer, show: (g) => sentence(g.answer) },
  { label: 'Moments', numeric: true, value: (g) => g.count, show: (g) => g.count },
  { label: 'Finished', numeric: true, value: (g) => g.finished, show: (g) => g.finished },
  {
    label: 'Won',
    numeric: true,
    value: (g) => (g.finished ? g.won / g.finished : null),
    show: (g) => (g.finished ? share(g.won / g.finished) : '–'),
  },
  {
    label: 'Average result by the rule',
    numeric: true,
    value: (g) => g.mean,
    show: (g) => result(g.mean),
  },
];

const pastColumns: Column<Moment>[] = [
  { label: 'Broke out', value: (m) => m.at, show: (m) => moment(m.at) },
  {
    label: 'Coin',
    value: (m) => m.symbol,
    show: (m) => (
      <a className="ticker" href={coinPath(m.symbol, MOMENTS)}>
        {m.symbol}
      </a>
    ),
  },
  { label: 'Direction', value: (m) => m.side, show: (m) => sentence(m.side) },
  { label: 'Price', numeric: true, value: (m) => m.price, show: (m) => price(m.price) },
  { label: 'Answer', value: (m) => m.state, show: (m) => sentence(m.state) },
  {
    label: 'Your result',
    numeric: true,
    value: (m) => m.taken?.result ?? null,
    show: (m) => (m.taken && m.taken.result === null ? 'Open' : result(m.taken?.result)),
  },
  {
    label: 'By the rule',
    numeric: true,
    value: (m) => m.shadow,
    show: (m) => (m.shadow === null ? 'Open' : result(m.shadow)),
  },
];
