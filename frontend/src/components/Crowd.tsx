import { useQuery } from '@tanstack/react-query';
import { cryptoQuery, type WalletPosition, type WalletReport } from '../lib/crypto';
import { dayBefore, whole } from '../lib/format';
import { chanceOf, oddsQuery, type Odds } from '../lib/odds';
import { DataTable, type Column } from './DataTable';

/** How likely the price is to get so far before the month is over: "76%", or "below 2%". */
function likely(odds: Odds | undefined, long: boolean, now: number, price: number) {
  if (long ? now <= price : now >= price) return 'It is there now';
  const found = odds && chanceOf(odds, now, price);
  if (!found) return 'No odds now';
  const percent = Math.round(found.chance * 100);
  if (percent < 1) return 'below 1%';
  return found.atMost ? `below ${percent}%` : `${percent}%`;
}

/** That the price reaches the nearest stop, and the price at which GMX closes the position. */
export function PositionOdds({ of: p }: { of: WalletPosition }) {
  const { data } = useQuery(oddsQuery);
  if (!data) return null;
  const odds = data.find(({ symbol }) => symbol === p.symbol);
  const by = odds ? ` by ${dayBefore(odds.ends)}` : '';
  const stops = p.orders
    .filter(({ kind, leaves, frozen }) => kind === 'stop' && !leaves && !frozen)
    .map(({ price, becomes }) => becomes ?? price);
  const stop = p.long ? Math.max(...stops) : Math.min(...stops);
  return (
    <>
      {stops.length > 0 && (
        <div>
          <dt>Chance to reach the stop{by}</dt>
          <dd>{likely(odds, p.long, p.price, stop)}</dd>
        </div>
      )}
      {p.liquidation && (
        <div>
          <dt>Chance to reach GMX’s limit{by}</dt>
          <dd>{likely(odds, p.long, p.price, p.liquidation)}</dd>
        </div>
      )}
    </>
  );
}

/** Where the chances come from, once below all positions. */
export function OddsNote({ byRule }: { byRule: boolean }) {
  const { data } = useQuery(oddsQuery);
  if (!data?.length) return null;
  return (
    <p className="muted">
      The chances are the odds at Polymarket, where people bet money on how far the price gets. A
      stop closes a position before the price is at GMX’s limit.
      {byRule && ' The rule often closes it sooner still, and then the chance is smaller.'}
    </p>
  );
}

// ── Before there is a position ────────────────────────────────────────────────

/** How the wallet's program opens a position: see `leverage.rs` and `stop_of` in `bets.rs` there. */
const TIMES = 10;
const TIMES_OF_ALL = 1.1;
const ALWAYS_BEHIND = 1;
const STOP = 0.2;
const STOP_BEFORE_THE_END = 0.6;
/** GMX closes a position when less than this part of its size is left after the fee to close it, or
 * less than a dollar. */
const LEFT_AT_THE_END = 0.005;
const FEE = 0.0006;

/** How far from its entry a position of this size stops, and how far GMX lets it go. */
function room(leverage: number, size: number) {
  const behind =
    leverage > 1 ? 1 / Math.max(TIMES, TIMES_OF_ALL * leverage) + ALWAYS_BEHIND / size : 1;
  const end = behind - Math.max(LEFT_AT_THE_END, 1 / size) - FEE;
  return { stop: Math.min(STOP, end * STOP_BEFORE_THE_END), end };
}

interface Reach {
  price: number;
  chance: string;
}

interface New {
  name: string;
  stop: Reach;
  end: Reach;
}

const reach = ({ price, chance }: Reach) => (
  <>
    {chance}
    <br />
    <small>at {whole(price)}</small>
  </>
);

const COLUMNS: Column<New>[] = [
  { label: 'Opened now', value: ({ name }) => name, show: ({ name }) => name },
  { label: 'Its stop', value: ({ stop }) => stop.price, show: ({ stop }) => reach(stop) },
  { label: 'GMX’s limit', value: ({ end }) => end.price, show: ({ end }) => reach(end) },
];

/** What could happen to the positions that the rule may open with this leverage. */
export function NewPositionOdds({ leverage, report }: { leverage: number; report: WalletReport }) {
  const { data } = useQuery(oddsQuery);
  const { data: crypto } = useQuery(cryptoQuery);
  const sides = [...(report.may_bet ? [false] : []), ...(leverage > 1 ? [true] : [])];
  if (!data || !crypto || sides.length === 0) return null;
  // All of the wallet can go into one coin. The larger a position is, the nearer is its stop.
  const { stop, end } = room(leverage, report.value * leverage);
  const rows = ['BTC', 'ETH'].flatMap((symbol) => {
    const odds = data.find((known) => known.symbol === symbol);
    const now = crypto.coins.find((coin) => coin.symbol === symbol)?.price;
    if (!odds || !now) return [];
    return sides.map((long) => {
      const cell = (far: number) => {
        const price = now * (1 + (long ? -far : far));
        return { price, chance: likely(odds, long, now, price) };
      };
      return { name: `${symbol} ${long ? 'long' : 'short'}`, stop: cell(stop), end: cell(end) };
    });
  });
  if (rows.length === 0) {
    return <p className="muted">There are no odds from Polymarket now.</p>;
  }
  return (
    <>
      <p>
        How likely the price is to reach the stop of the largest position that could be opened now, or
        the limit at which GMX would close it, by {dayBefore(data[0]!.ends)}. These are the odds at
        Polymarket, where people bet money on how far the price gets. The rule often closes a position
        sooner.
      </p>
      <DataTable
        caption="Chances of a position that is opened now"
        rows={rows}
        columns={COLUMNS}
        rowKey={({ name }) => name}
        sortedBy={{ label: 'Opened now', descending: false }}
      />
    </>
  );
}
