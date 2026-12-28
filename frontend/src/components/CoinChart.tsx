import { useSuspenseQuery } from '@tanstack/react-query';
import { useState } from 'react';
import type { Position, Trade } from '../lib/accounts';
import { coinHistoryQuery, coinHoursQuery, type Coin, type Side } from '../lib/crypto';
import { dydxDaysQuery, dydxHoursQuery, middleOf, type DydxMarket } from '../lib/dydx';
import { change, compact, money, moment, price, share, soon } from '../lib/format';
import { markOf, nameOf, partsOf, pastOf, type Happening, type Mark } from '../lib/marks';
import type { Bar } from '../lib/queries';
import { Gain } from './Gain';
import { MarkChart } from './MarkChart';
import { PriceTable } from './PriceChart';
import { Section } from './Section';

const HOUR = 3600;
const TABLE_ROWS = 60;
const periods = [
  { label: '7 days', hours: true, bars: 7 * 24 },
  { label: '30 days', hours: true, bars: 30 * 24 },
  { label: '1 year', hours: false, bars: 365 },
  { label: 'All', hours: false, bars: Infinity },
];

/** What somebody is about to open. */
export interface Plan {
  side: Side;
  stop?: number;
  target?: [number, number];
}

interface Props {
  symbol: string;
  /** GMX's price of the coin, or its market at dYdX: the one whose prices are shown. */
  from: { gmx: Coin } | { dydx: DydxMarket };
  /** Of this coin, from the chosen accounts. */
  positions: Position[];
  trades: Trade[];
  /** Coins of the real wallet that were only bought or sold. */
  swaps: Happening[];
  plan?: Plan;
}

/** One chart for a coin, whoever has a position in it. */
export function CoinChart(props: Props) {
  const { symbol, positions } = props;
  const [period, setPeriod] = useState(periods[0]!);
  const [key, setKey] = useState('');
  const chosen = positions.length === 1 ? positions[0] : positions.find((p) => p.key === key);
  const dydx = 'dydx' in props.from;
  return (
    <>
      <div className="filters">
        <fieldset className="choices">
          <legend className="unseen">Period</legend>
          {periods.map((one) => (
            <label key={one.label}>
              <input
                type="radio"
                name="period"
                checked={period === one}
                onChange={() => setPeriod(one)}
              />
              {one.label}
            </label>
          ))}
        </fieldset>
        {positions.length > 1 && (
          <fieldset className="choices">
            <legend className="unseen">Positions in {symbol}</legend>
            {[undefined, ...positions].map((one) => (
              <label key={one?.key ?? ''}>
                <input
                  type="radio"
                  name="position"
                  checked={chosen === one}
                  onChange={() => setKey(one?.key ?? '')}
                />
                {one ? nameOf(markOf(one)) : `All ${positions.length}`}
              </label>
            ))}
          </fieldset>
        )}
      </div>
      <Section
        subject={`${symbol} ${dydx} ${period.label}`}
        loading={`Loading the prices of ${symbol}…`}
      >
        <Prices {...props} period={period} chosen={chosen} />
      </Section>
      {/* The list of the wallet's positions on GMX tells more. */}
      {chosen && !chosen.listed && <Details of={chosen} />}
    </>
  );
}

interface PricesProps extends Props {
  period: (typeof periods)[number];
  chosen?: Position;
}

function Prices(props: PricesProps) {
  const { from } = props;
  if ('gmx' in from) return <AtGmx {...props} coin={from.gmx} />;
  return <AtDydx {...props} market={from.dydx} />;
}

/** The last bar as it is now. */
const withNow = (bar: Bar, now: number): Bar => ({
  ...bar,
  high: Math.max(bar.high, now),
  low: Math.min(bar.low, now),
  close: now,
});

const opening = (last: Bar, time: number): Bar => {
  const { close } = last;
  return { time, open: close, high: close, low: close, close, volume: null };
};

function AtGmx({ coin, ...props }: PricesProps & { coin: Coin }) {
  const { symbol, period } = props;
  const query = period.hours ? coinHoursQuery(symbol) : coinHistoryQuery(symbol);
  const { data: bars } = useSuspenseQuery(query);
  const last = bars.at(-1);
  if (!last) return <p>There are no earlier prices for this coin.</p>;
  // The hours are finished ones, and the last day is not over.
  const all = period.hours
    ? [...bars, withNow(opening(last, last.time + HOUR), coin.price)]
    : [...bars.slice(0, -1), withNow(last, coin.price)];
  return <Drawn {...props} bars={all} source={period.hours ? 'Coinbase' : 'GMX'} />;
}

function AtDydx({ market, ...props }: PricesProps & { market: DydxMarket }) {
  const { symbol, period } = props;
  const query = period.hours ? dydxHoursQuery(symbol) : dydxDaysQuery(symbol);
  const { data: bars } = useSuspenseQuery(query);
  const last = bars.at(-1);
  if (!last) return <p>There are no earlier prices for this coin.</p>;
  const { hour } = market;
  // The middle of the book moves even when nobody trades.
  const now = middleOf(market);
  const began = (hour?.began ?? 0) / 1000;
  const isNew = period.hours && began > last.time;
  const newest = isNew ? opening(last, began) : last;
  const isThisHour = period.hours && hour && began >= last.time;
  const volume = isThisHour ? hour.so_far : last.volume;
  const all = [...(isNew ? bars : bars.slice(0, -1)), { ...withNow(newest, now), volume }];
  const usual = period.hours ? hour?.usual : undefined;
  return (
    <Drawn
      {...props}
      bars={all}
      source="dYdX"
      volume
      aboutVolume={(volume) =>
        `Volume $${compact(volume)}${usual ? `, ${compact(volume / usual)}× the usual hour` : ''}`
      }
    />
  );
}

interface DrawnProps extends PricesProps {
  bars: Bar[];
  source: string;
  volume?: boolean;
  aboutVolume?: (volume: number) => string;
}

function Drawn(props: DrawnProps) {
  const { symbol, positions, trades, swaps, plan, period, chosen, bars, source, volume } = props;
  const planned: Mark[] = [];
  if (plan && !chosen && (plan.stop || plan.target)) {
    planned.push({
      key: 'plan',
      who: 'New',
      side: plan.side,
      at: bars.at(-1)!.time * 1000,
      entry: null,
      stops: plan.stop ? [{ price: plan.stop, share: 1, steps: [] }] : [],
      targets: plan.target ? [{ from: plan.target[0], to: plan.target[1] }] : [],
    });
  }
  return (
    <MarkChart
      label={`${period.hours ? 'Hourly' : 'Daily'} prices ${volume ? 'and volume ' : ''}of ${symbol} from ${source}, with entries, exits, stops and targets. The table of the positions has the numbers.`}
      name={`${symbol} ${source} ${period.label}`}
      bars={bars}
      hourly={period.hours}
      shown={period.bars}
      marks={[...positions.map(markOf), ...planned]}
      chosen={chosen && markOf(chosen)}
      happenings={chosen ? partsOf(trades, chosen) : [...pastOf(trades, positions), ...swaps]}
      volume={volume}
      aboutVolume={props.aboutVolume}
    >
      <figcaption>
        <small>
          {period.hours ? 'Hourly' : 'Daily'} prices from {source}.
        </small>
        {!period.hours && (
          <details>
            <summary>Last {Math.min(TABLE_ROWS, bars.length)} days as a table</summary>
            <PriceTable symbol={symbol} bars={bars} volume={Boolean(volume)} />
          </details>
        )}
      </figcaption>
    </MarkChart>
  );
}

/** What there is no room for in the chart and in the table. */
function Details({ of: p }: { of: Position }) {
  const { account, hand } = p;
  const away = (level: number) => `${price(level)} (${change(level / p.price - 1)})`;
  const parts = (part: number) => (part < 1 ? ` for ${share(part)} of it` : '');
  const funding = hand && (hand.at === 'gmx' ? hand.of.costs : hand.of.funding);
  return (
    <section aria-label={`${nameOf(markOf(p))} ${p.symbol}`}>
      <h3>
        {p.symbol} {p.side}, {account.name}
      </h3>
      <dl className="facts">
        <Fact label="Entry">
          {price(p.entry)} on {moment(p.openedAt)}
        </Fact>
        <Fact label="Gain so far">
          <Gain value={p.gain} />
        </Fact>
        <Fact label={p.trailing ? 'Stop, follows the price' : 'Stop'}>
          {p.stops.length
            ? p.stops.map((stop) => `${away(stop.price)}${parts(stop.share)}`).join('; ')
            : 'None'}
        </Fact>
        <Fact label="Target">
          {p.targets.length
            ? p.targets.map((target) => `${areaOf(target)}${parts(target.share ?? 1)}`).join('; ')
            : p.account.strategy
              ? 'No fixed target'
              : 'None'}
        </Fact>
        {p.wayOut && (
          <Fact label={`At its next decision, ${soon(p.wayOut.at)}`}>
            Gets out {p.wayOut.below ? 'below' : 'above'} {away(p.wayOut.price)}
          </Fact>
        )}
        {p.limit !== null && <Fact label="The exchange closes it at">{away(p.limit)}</Fact>}
        {hand && <Fact label="You put in">{money(hand.of.payment)}</Fact>}
        {hand?.at === 'dydx' && <Fact label="Was at risk">{money(hand.of.risk)}</Fact>}
        {funding !== undefined && (
          <Fact label={funding < 0 ? 'Funding earned' : 'Funding paid'}>
            {money(Math.abs(funding))}
          </Fact>
        )}
      </dl>
    </section>
  );
}

export const areaOf = ({ from, to }: { from: number; to: number }) =>
  from === to ? price(from) : `${price(from)} to ${price(to)}`;

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}
