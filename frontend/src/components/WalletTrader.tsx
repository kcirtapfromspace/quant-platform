import {
  allowShorts,
  cryptoQuery,
  resumeWallet,
  walletToCash,
  type Trader,
  type WalletReport,
} from '../lib/crypto';
import { moment, money, share } from '../lib/format';
import { coinStrategyPath } from '../pages';
import { ConfirmButton } from './ConfirmButton';
import { Gain } from './Gain';
import { StaysOpen } from './WalletPositions';
import { WarningIcon } from './WarningIcon';

/** What the program that trades the real wallet does. */
export function WalletTrader({ trader: { silence, report } }: { trader: Trader }) {
  return (
    <>
      <p>
        It trades on its own, by <a href={coinStrategyPath('wave')}>the wave</a>: only BTC and ETH,
        no loans.{' '}
        {report?.may_bet
          ? 'When prices rise it holds plain coins. When they fall it opens shorts on GMX, half as large, each with a stop. '
          : 'It holds plain coins, and has no shorts. '}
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
              <dd>{aim(target.share)}</dd>
            </div>
          ))}
    </dl>
  );
}

function aim(part: number) {
  if (part === 0) return 'None';
  return part < 0 ? `Short ${share(-part)}` : share(part);
}

/** The things to tell it: sell everything, trade again, and open shorts or not. */
export function WalletSwitch({ trader: { report } }: { trader: Trader }) {
  if (!report?.updated_at) return null;
  return (
    <>
      {report.may_bet === true && <NoShorts />}
      {report.may_bet === false && report.live && !report.stopped && <Shorts report={report} />}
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
      {report.may_bet && <p>Shorts that its rule has opened on GMX are closed too.</p>}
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
        A short has as many dollars behind it as it is large. It gets a stop at GMX, 20% above its
        entry. GMX does not promise that a stop works.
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

function NoShorts() {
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
        or two. Then the wallet holds only plain coins and dollars. Positions that you opened
        yourself stay.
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
