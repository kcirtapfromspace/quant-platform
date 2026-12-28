import {
  cryptoQuery,
  resumeWallet,
  walletToCash,
  type Trader,
  type WalletReport,
} from '../lib/crypto';
import { moment, money, share, soon } from '../lib/format';
import { coinStrategyPath } from '../pages';
import { ConfirmButton } from './ConfirmButton';
import { Gain } from './Gain';
import { StaysOpen } from './WalletPositions';
import { WarningIcon } from './WarningIcon';

const DAY = 86_400_000;
const nextMidnight = () => (Math.floor(Date.now() / DAY) + 1) * DAY;

/** What the program that trades the real wallet does. */
export function WalletTrader({ trader: { silence, report } }: { trader: Trader }) {
  return (
    <>
      <p>
        It trades on its own, by <a href={coinStrategyPath('wallet')}>one rule</a>: plain coins, no
        loans, no bets on falling prices.{' '}
        {report?.moment_limits &&
          'It also buys the breakouts that you tell it to, and sells each one at its stop. '}
        {report && !report.stopped && `It decides once a day, next at ${soon(nextMidnight())}. `}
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
              <dd>{target.share === 0 ? 'None' : share(target.share)}</dd>
            </div>
          ))}
    </dl>
  );
}

/** The two things to tell it: sell everything, and trade again. */
export function WalletSwitch({ trader: { report } }: { trader: Trader }) {
  if (!report?.updated_at) return null;
  return report.stopped ? <Resume /> : <ToCash report={report} />;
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
      <p>It then buys nothing until you let it trade again.</p>
      <StaysOpen report={report} />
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
