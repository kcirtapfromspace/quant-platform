import { useState } from 'react';
import {
  allowShorts,
  cryptoQuery,
  resumeWallet,
  setLeverage,
  walletToCash,
  type Trader,
  type WalletReport,
} from '../lib/crypto';
import { moment, money, share } from '../lib/format';
import { coinStrategyPath } from '../pages';
import { Choice } from './Choice';
import { ConfirmButton } from './ConfirmButton';
import { NewPositionOdds } from './Crowd';
import { Gain } from './Gain';
import { StaysOpen } from './WalletPositions';
import { WarningIcon } from './WarningIcon';

/** What the program that trades the real wallet does. */
export function WalletTrader({ trader: { silence, report } }: { trader: Trader }) {
  return (
    <>
      <p>
        It trades on its own, by <a href={coinStrategyPath('wave')}>the wave</a>: only BTC and ETH
        {borrowsNothing(report) ? ', no loans' : ''}.{' '}
        {report?.may_bet
          ? 'When prices rise it holds plain coins. When they fall it opens shorts on GMX, half as large, each with a stop. '
          : 'It holds plain coins, and has no shorts. '}
        {borrows(report) &&
          `You let its positions be ${times(report.leverage)} as large as the wallet. What is more than the wallet has is on GMX, with a stop. `}
        {!borrows(report) &&
          stillBorrows(report) &&
          'You let it borrow nothing any more, and it is closing what it still has borrowed on GMX. '}
        {report?.moment_limits &&
          'It also buys the breakouts that you tell it to, and sells each one at its stop. '}
        {report &&
          !report.stopped &&
          'It decides every hour, and swaps when a coin is off by more than a fifth of the wallet. '}
        {report &&
          `It buys for at most ${money(report.buys_a_day)} a day. If it falls ${share(report.loss_limit)} below its highest value, it sells everything and stops.`}
      </p>
      {silence && (
        <p className="warning">
          <WarningIcon /> {silence}
          {report?.updated_at ? `. This is from ${moment(report.updated_at)}` : ''}.
        </p>
      )}
      {report && !report.live && (
        <p className="warning">
          <WarningIcon /> It only watches for now, and trades nothing.
        </p>
      )}
      {report?.problem && (
        <p className="warning">
          <WarningIcon /> It keeps trying: {report.problem}.
        </p>
      )}
      {report?.updated_at && <Report report={report} />}
    </>
  );
}

function Report({ report }: { report: WalletReport }) {
  const { start, started_at, value, drawdown, fees, targets, stopped } = report;
  return (
    <dl className="facts">
        <div>
          <dt>State</dt>
          <dd>
            <State report={report} />
          </dd>
        </div>
        <div>
          <dt>Since {started_at ? moment(started_at) : 'the start'}</dt>
          <dd>
            <Gain value={value - start} />
          </dd>
        </div>
        <div>
          <dt>Below its highest</dt>
          <dd>{share(drawdown)}</dd>
        </div>
        <div>
          <dt>Network fees so far</dt>
          <dd>{money(fees)}</dd>
        </div>
        {!stopped &&
          targets.map((target) => (
            <div key={target.symbol}>
              <dt>{target.symbol} target</dt>
              <dd>{aim(target.share * (report.leverage ?? 1))}</dd>
            </div>
          ))}
    </dl>
  );
}

const times = (leverage: number) => `${leverage} times`;

const borrows = (report: WalletReport | null): report is WalletReport & { leverage: number } =>
  (report?.leverage ?? 1) > 1;

/** What its rule has on GMX that is larger than the dollars behind it, or about to be. */
const stillBorrows = (report: WalletReport | null) =>
  !!report?.positions?.some(({ borrows }) => borrows) ||
  !!report?.changes?.some(
    ({ by_rule, size, amount, state, gone }) =>
      by_rule && !gone && (state === 'asked' || state === 'placed') && (size ?? 0) > (amount ?? 0),
  );

/** Only when it is known what it has on GMX. */
const borrowsNothing = (report: WalletReport | null) =>
  !!report?.positions && !report.positions_problem && !borrows(report) && !stillBorrows(report);

function aim(part: number) {
  if (part === 0) return 'None';
  return part < 0 ? `Short ${share(-part)}` : share(part);
}

/** The things to tell it: sell everything, trade again, open shorts or not, and borrow. */
export function WalletSwitch({ trader: { report } }: { trader: Trader }) {
  if (!report?.updated_at) return null;
  return (
    <>
      {report.may_bet === true && <NoShorts report={report} />}
      {report.may_bet === false && report.live && !report.stopped && <Shorts report={report} />}
      {report.leverage !== undefined && report.live && (
        <Leverage key={report.leverage} now={report.leverage} report={report} />
      )}
      {report.stopped ? <Resume /> : <ToCash report={report} />}
    </>
  );
}

function State({ report: { stopped, in_cash, decided, live } }: { report: WalletReport }) {
  if (!stopped) return live ? (decided ? 'Runs' : 'Starts') : 'Watches';
  const now = in_cash ? 'in cash' : 'selling';
  if (stopped.by === 'person') return `Stopped by you, ${now}`;
  return (
    <span className="warning">
      <WarningIcon /> Lost too much, {now} since {moment(stopped.at)}
    </span>
  );
}

function ToCash({ report }: { report: WalletReport }) {
  return (
    <ConfirmButton
      label="Wallet to cash"
      question="Turn the wallet into dollars?"
      confirm="Sell everything"
      cancel="Keep it running"
      act={walletToCash}
      shownBy={cryptoQuery.queryKey}
    >
      <p>
        This is real money. All BTC and ETH in the wallet are sold for USDC on Uniswap, except about
        $2 of ETH that pays network fees. It usually takes about a minute. If something is in the
        way, it is shown here and tried again.
      </p>
      {(report.may_bet || borrows(report) || stillBorrows(report)) && (
        <p>{borrows(report) || stillBorrows(report) ? 'Positions' : 'Shorts'} that its rule has opened on GMX are closed too.</p>
      )}
      <p>It then buys nothing until you let it trade again.</p>
      <StaysOpen report={report} />
    </ConfirmButton>
  );
}

function Shorts({ report }: { report: WalletReport }) {
  return (
    <ConfirmButton
      label="Allow shorts"
      question="Let the wallet open shorts?"
      confirm="Allow shorts"
      cancel="Only plain coins"
      act={() => allowShorts(true)}
      shownBy={cryptoQuery.queryKey}
    >
      <p>
        This is real money. When its rule says that BTC or ETH falls, the wallet opens a short on
        GMX, half as large as what it would hold of a rising coin. That is at most half of the wallet
        for each coin, so together it can be all of it. It decides anew at once.
      </p>
      <p>
        {borrows(report)
          ? `With your leverage a short can be ${times(report.leverage)} as large as that. It has about a tenth of its size behind it, or less, and its stop is nearer.`
          : 'A short has as many dollars behind it as it is large. It gets a stop at GMX, 20% above its entry.'}{' '}
        GMX does not promise that a stop works.
      </p>
      <p>
        <WarningIcon /> With past prices, shorts did not pass our test: they made the result worse
        from 2020 to 2023, and better since 2024. Opening, protecting and closing one takes three
        orders. {report.order_fee && `Each puts up to ${money(report.order_fee)} aside, and `}
        about a third of that is spent.
      </p>
    </ConfirmButton>
  );
}

function NoShorts({ report }: { report: WalletReport }) {
  return (
    <ConfirmButton
      label="No more shorts"
      question="Close the wallet’s shorts, and open no more?"
      confirm="No more shorts"
      cancel="Keep shorts"
      act={() => allowShorts(false)}
      shownBy={cryptoQuery.queryKey}
    >
      <p>
        This is real money. GMX closes the shorts that the rule has opened, usually within a minute
        or two.{' '}
        {borrows(report)
          ? 'When prices rise it still opens larger positions there, because of your leverage.'
          : 'Then the wallet holds only plain coins and dollars.'}{' '}
        Positions that you opened yourself stay.
      </p>
    </ConfirmButton>
  );
}

/**
 * What each level did from January 2024 to November 2026 with past prices, in a wallet of $5,000 that
 * may open shorts. `lost` is how often it fell 25% within a year, of starts every 10 days since 2020,
 * and `after` is how long that took in the middle.
 */
const LEVELS: { times: number; year: number; fall: number; lost: number; after?: string }[] = [
  { times: 1, year: 0.25, fall: 0.13, lost: 0 },
  { times: 1.5, year: 0.33, fall: 0.18, lost: 0.1 },
  { times: 2, year: 0.45, fall: 0.23, lost: 0.21 },
  { times: 3, year: 0.44, fall: 0.48, lost: 0.92, after: 'about 5 months' },
  { times: 5, year: 0.45, fall: 0.54, lost: 1, after: 'about 2 months' },
  { times: 10, year: 0.33, fall: 0.85, lost: 1, after: 'about 2 weeks' },
  { times: 25, year: -0.74, fall: 0.99, lost: 1, after: '6 days' },
];
/** The last one that was worth it in that test, also with higher costs. GMX closed one position. */
const PASSED = 1.5;

function Leverage({ now, report }: { now: number; report: WalletReport }) {
  const [wanted, setWanted] = useState(now);
  const level = LEVELS.find((known) => known.times === wanted);
  return (
    <ConfirmButton
      label={`Leverage: ${now}x`}
      question="How large may its positions be?"
      confirm={wanted === now ? `Keep ${now}x` : `Set ${wanted}x`}
      cancel="Change nothing"
      act={() => setLeverage(wanted)}
      shownBy={cryptoQuery.queryKey}
      onAsk={() => setWanted(now)}
    >
      <Choice
        legend="Times what the wallet has, all together"
        name="leverage"
        value={wanted}
        onChange={setWanted}
        options={LEVELS.map(({ times }) => ({ value: times, label: `${times}x` }))}
      />
      {level && (
        <dl className="facts">
          <div>
            <dt>Growth a year, 2024 to 2026</dt>
            <dd>{share(level.year)}</dd>
          </div>
          <div>
            <dt>Largest fall on the way</dt>
            <dd>{share(level.fall)}</dd>
          </div>
          <div>
            <dt>Fell 25% within a year</dt>
            <dd>
              {share(level.lost)} of starts{level.after && `, after ${level.after}`}
            </dd>
          </div>
        </dl>
      )}
      <NewPositionOdds leverage={wanted} report={report} />
      <p>
        This is real money. The growth and the falls are from past prices, for a wallet of $5,000
        with shorts. Below about $300 the fees of GMX eat what leverage brings. Higher fees move that
        line up.
      </p>
      {wanted === PASSED && (
        <p>
          {wanted}x passed our test but for one thing: GMX closed a small position there. The wallet
          lost 0.5% on that day.
        </p>
      )}
      {wanted > PASSED && (
        <p className="warning">
          <WarningIcon /> {wanted}x did not pass our test.{' '}
          {wanted > 2 &&
            `When the wallet falls ${share(report.loss_limit)} below its highest value, it sells everything and stops. At full size a move of ${share(report.loss_limit / wanted)} against it is enough. The growth above is without that limit, so you would not have got it.`}
        </p>
      )}
      <p>
        {wanted > 1
          ? 'Rising coins stay plain coins as far as the money goes. What is more, and every short, is a position on GMX with about a tenth of its size behind it, or less. Its stop is usually about 6% away, and nearer above 9x. What is behind a position can be lost in full.'
          : 'Nothing is borrowed then. What it has borrowed is closed within minutes.'}{' '}
        {wanted > 1 && !report.may_bet && 'It opens shorts only if you allow them too.'}
      </p>
    </ConfirmButton>
  );
}

function Resume() {
  return (
    <ConfirmButton
      label="Trade again"
      question="Let the wallet trade again?"
      confirm="Trade again"
      cancel="Leave it in cash"
      act={resumeWallet}
      shownBy={cryptoQuery.queryKey}
    >
      <p>
        This is real money. It decides at once and buys what its rule says now. Its loss limit
        counts from the value that it has now.
      </p>
    </ConfirmButton>
  );
}
