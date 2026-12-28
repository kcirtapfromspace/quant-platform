import {
  buyMomentWithWallet,
  cryptoQuery,
  type Moment,
  type Trader,
  type WalletMoment,
} from '../lib/crypto';
import { WALLET } from '../lib/accounts';
import { moment, money, price, score } from '../lib/format';
import { coinPath } from '../pages';
import { ConfirmButton } from './ConfirmButton';
import { DataTable, type Column } from './DataTable';
import { Gain } from './Gain';
import { WarningIcon } from './WarningIcon';

/** The wallet holds plain coins, so it cannot bet on a falling price. */
const COINS = ['BTC', 'ETH'];

interface Props {
  of: Moment;
  trader: Trader | null;
  /** Of the coin, now. */
  now?: number;
}

/** What the real wallet does with a moment, and the button to buy it. */
export function WalletAnswer({ of: m, trader, now }: Props) {
  const report = trader?.report;
  const limits = report?.moment_limits;
  // An older version of the wallet's program knows no moments.
  if (!report || !limits || !COINS.includes(m.symbol) || m.side !== 'long') return null;
  const same = report.moments?.find(({ symbol, hour }) => symbol === m.symbol && hour === m.at);
  if (same && same.state !== 'dropped') return <p>Your wallet: {told(same)}.</p>;
  const dropped = same && <p>Your wallet did not buy it. {same.why}.</p>;
  const at = now ?? m.offer?.price;
  if (trader.silence || !report.live || report.stopped || m.ends_at <= Date.now() || !at) {
    return dropped;
  }
  if (report.moments?.some(({ symbol, state }) => symbol === m.symbol && isOn(state))) {
    return <p>Your wallet still has an earlier breakout of {m.symbol}, and buys no second one.</p>;
  }
  const size = Math.min(limits.risk / m.day, limits.most);
  if (size < limits.least) {
    return (
      <p>
        Your wallet cannot buy it: {money(size)} is all that it could use now, and less than{' '}
        {money(limits.least)} is not worth the fees.
      </p>
    );
  }
  return (
    <>
      {dropped}
      <div className="answers">
        <ConfirmButton
          label="Buy with the wallet"
          about={m.symbol}
          question={`Buy ${m.symbol} with real money?`}
          confirm="Buy with real money"
          cancel="Not yet"
          act={() => buyMomentWithWallet(m.id)}
          shownBy={cryptoQuery.queryKey}
        >
          <p>
            <WarningIcon /> This is real money. Your wallet buys {m.symbol} for about {money(size)}{' '}
            on Uniswap. It sells it again at the stop, at first about {price(at * (1 - m.day))}.
            That loses about {money(size * m.day)} and the fees. The stop follows the price.
          </p>
          <p>
            The wallet’s program watches the stop itself, about every 10 seconds. If the price
            jumps, or a service that it needs does not answer, it sells later and for less, and you
            lose more.
          </p>
          <p>The rule is not proven: fewer than one in four such trades won in past prices.</p>
        </ConfirmButton>
      </div>
    </>
  );
}

const isOn = (state: WalletMoment['state']) => state === 'asked' || state === 'open';

function told({ state, paid, entry, stop, result, hit_at, why }: WalletMoment) {
  if (state === 'asked') return 'it is about to buy this';
  if (state === 'closed') return result === null ? (why ?? 'sold') : `sold, ${score(result)}`;
  if (hit_at) return 'the stop is hit, and it sells';
  return `bought for ${money(paid ?? 0)} at ${price(entry ?? 0)}, stop now at ${price(stop ?? 0)}`;
}

/** The breakouts that the wallet was told to buy, and what became of them. */
export function WalletMoments({ moments }: { moments: WalletMoment[] }) {
  if (moments.length === 0) return null;
  return (
    <DataTable
      caption="Breakouts that you told the wallet to buy"
      rows={moments}
      columns={columns}
      rowKey={({ symbol, hour }) => `${symbol}-${hour}`}
      sortedBy={{ label: 'Broke out', descending: true }}
    />
  );
}

function State({ of: { state, hit_at, why } }: { of: WalletMoment }) {
  if (state === 'asked') return 'Waits to buy';
  if (state === 'dropped') return `Not bought. ${why ?? ''}`;
  if (state === 'closed') return why ?? 'Sold';
  if (!hit_at) return 'Open';
  return (
    <span className="warning">
      <WarningIcon /> At its stop since {moment(hit_at)}, sells
    </span>
  );
}

const or = (value: number | null, show: (value: number) => React.ReactNode) =>
  value === null ? '–' : show(value);

const columns: Column<WalletMoment>[] = [
  { label: 'Broke out', value: (m) => m.hour, show: (m) => moment(m.hour) },
  {
    label: 'Coin',
    value: (m) => m.symbol,
    show: (m) => (
      <a className="ticker" href={coinPath(m.symbol, WALLET)}>
        {m.symbol}
      </a>
    ),
  },
  { label: 'State', value: (m) => m.state, show: (m) => <State of={m} /> },
  { label: 'Bought for', numeric: true, value: (m) => m.paid, show: (m) => or(m.paid, money) },
  { label: 'Entry', numeric: true, value: (m) => m.entry, show: (m) => or(m.entry, price) },
  { label: 'Stop', numeric: true, value: (m) => m.stop, show: (m) => or(m.stop, price) },
  {
    label: 'Gain',
    numeric: true,
    value: (m) => m.gain,
    show: (m) => or(m.gain, (value) => <Gain value={value} />),
  },
  {
    label: 'Times the risk',
    numeric: true,
    value: (m) => m.result,
    show: (m) => or(m.result, score),
  },
];
