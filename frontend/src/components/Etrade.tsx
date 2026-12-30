import { useMutation, useQueryClient, useSuspenseQuery } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import {
  actionOf,
  ALL,
  beginLogin,
  cancelWaiting,
  etradeBalancesQuery,
  etradeEventsQuery,
  etradeQuery,
  finishLogin,
  freeOf,
  logOut,
  wayOut,
  withoutStop,
  type Advice,
  type Etrade as View,
  type EtradeAccount,
  type EtradeEvent,
  type Holding,
  type Place,
  type Risk,
  type WaitingOrder,
} from '../lib/etrade';
import type { Exposure } from '../lib/crypto';
import { count, day, dayOf, moment, money, price, sentence, share } from '../lib/format';
import { BalanceChart } from './BalanceChart';
import { Change } from './Change';
import { Choice } from './Choice';
import { ConfirmButton } from './ConfirmButton';
import { DataTable, type Column } from './DataTable';
import { EtradeOrder, type Plan } from './EtradeOrder';
import { Gain } from './Gain';
import { Section } from './Section';
import { WarningIcon } from './WarningIcon';

/**
 * The owner's accounts at E*TRADE: what they are worth, their risk, and what to do about it. They
 * stay here without a login, at the prices of today. Only orders need one.
 */
export function Etrade() {
  const [place, setPlace] = useState<Place>('real');
  return (
    <section
      id="etrade"
      className="etrade"
      // An old bookmark leads here, before this part is there.
      ref={(section) => {
        if (location.hash === '#etrade') section?.scrollIntoView();
      }}
    >
      <h2>E*TRADE</h2>
      <Section loading="Loading your accounts…" subject={place}>
        <Inside key={place} place={place} onPlace={setPlace} />
      </Section>
    </section>
  );
}

function Inside({ place, onPlace }: { place: Place; onPlace: (place: Place) => void }) {
  const { data: etrade } = useSuspenseQuery(etradeQuery(place));
  const practice = place === 'practice';
  return (
    <>
      {(practice || etrade.has_practice) && (
        <Choice
          legend="Money"
          name="place"
          value={place}
          onChange={onPlace}
          options={[
            { value: 'real', label: 'Real' },
            { value: 'practice', label: 'Practice' },
          ]}
          hint={practice ? 'Made-up accounts from E*TRADE. Orders here go nowhere.' : undefined}
        />
      )}
      {etrade.problem && (
        <p className="warning">
          <WarningIcon /> {etrade.problem}.
          {etrade.logged_in &&
            etrade.updated_at &&
            ` These numbers are from ${moment(etrade.updated_at)}.`}
        </p>
      )}
      {etrade.logged_in || etrade.accounts.length > 0 ? (
        <Accounts etrade={etrade} place={place} />
      ) : (
        <Login place={place}>
          <p>
            Log in once, and your accounts stay here. E*TRADE opens in a new tab and shows a code.
            Your password stays there.
          </p>
        </Login>
      )}
    </>
  );
}

/** E*TRADE shows a code after its own login, and wants to see it again here. */
function Login({ place, children }: { place: Place; children: ReactNode }) {
  const client = useQueryClient();
  const [code, setCode] = useState('');
  const begin = useMutation({
    mutationFn: async (tab: Window | null) => {
      try {
        const { url } = await beginLogin(place);
        if (tab) tab.location.href = url;
        return { url, opened: tab !== null };
      } catch (error) {
        tab?.close();
        throw error;
      }
    },
  });
  const finish = useMutation({
    mutationFn: () => finishLogin(place, code),
    onSuccess: (view) => {
      client.setQueryData(etradeQuery(place).queryKey, view);
      return client.invalidateQueries({ queryKey: ['etrade', 'balances'] });
    },
  });
  const error = finish.error ?? begin.error;
  return (
    <>
      {children}
      <button
        type="button"
        id={LOGIN}
        className={begin.data ? undefined : 'main'}
        disabled={begin.isPending}
        onClick={() => {
          finish.reset();
          // Browsers only open a tab at the moment of the click, before the address is known.
          const tab = window.open('', '_blank');
          if (tab) tab.opener = null;
          begin.mutate(tab);
        }}
      >
        {begin.isPending ? 'One moment…' : begin.data ? 'Get a new code' : 'Log in at E*TRADE'}
      </button>
      {begin.data && (
        <form
          className="trade code"
          onSubmit={(event) => {
            event.preventDefault();
            if (code.trim() && !finish.isPending) finish.mutate();
          }}
        >
          {!begin.data.opened && (
            <p>
              <a href={begin.data.url} target="_blank" rel="noreferrer">
                Open E*TRADE’s login
              </a>
            </p>
          )}
          <label>
            Code from E*TRADE
            <input
              autoComplete="off"
              autoCapitalize="characters"
              spellCheck={false}
              value={code}
              onChange={(event) => setCode(event.target.value)}
            />
            <small>It is good for five minutes.</small>
          </label>
          <button type="submit" className="main" disabled={!code.trim() || finish.isPending}>
            {finish.isPending ? 'Loading your accounts…' : 'Show my accounts'}
          </button>
        </form>
      )}
      {error && (
        <p className="warning" role="alert">
          <WarningIcon /> {error.message}
        </p>
      )}
    </>
  );
}

const LOGIN = 'etrade-login';

/** Between two logins: from when all of this is, and what a login is good for. */
function LoggedOut({ etrade, place }: { etrade: View; place: Place }) {
  const { updated_at: seen, priced_at: priced } = etrade;
  return (
    <div className="logged-out">
      <Login place={place}>
        <p>
          You are logged out.{' '}
          {seen && (
            <>
              This is what you held on {moment(seen)}
              {priced ? `, at the prices of ${moment(priced)}` : ''}.{' '}
            </>
          )}
          To trade, or after a trade somewhere else, log in again. E*TRADE ends every login at
          midnight in New York.
        </p>
      </Login>
    </div>
  );
}

const titleOf = ({ name, number }: EtradeAccount) => `${name} ${number}`;
/** The sum, or null when one of the numbers is not known. */
const sumOf = (numbers: (number | null)[]) =>
  numbers.reduce<number | null>((sum, n) => (sum === null || n === null ? null : sum + n), 0);

type Held = Holding & { account: EtradeAccount };
type Waiting = WaitingOrder & { account: EtradeAccount };

function Accounts({ etrade, place }: { etrade: View; place: Place }) {
  const [chosen, setChosen] = useState(ALL);
  const [plan, setPlan] = useState<Plan>();
  const [news, setNews] = useState('');
  const { accounts } = etrade;
  const one = accounts.length === 1 ? accounts[0] : accounts.find(({ id }) => id === chosen);
  const shown = one ? [one] : accounts;
  const of = one?.id ?? ALL;
  if (accounts.length === 0) {
    return (
      <>
        {!etrade.problem && <p>E*TRADE shows no open account.</p>}
        <LogOut place={place} />
      </>
    );
  }
  const holdings = shown.flatMap((account) => account.positions.map((p): Held => ({ ...p, account })));
  const waiting = shown.flatMap((account) => (account.orders ?? []).map((o): Waiting => ({ ...o, account })));
  const advice = etrade.advice.filter(({ account }) => !one || account === one.id);
  const value = sumOf(shown.map((account) => account.value));
  const cash = sumOf(shown.map((account) => account.cash));
  const today = holdings.reduce((sum, { day_gain }) => sum + (day_gain ?? 0), 0);
  const { logged_in: inside, updated_at: seen } = etrade;
  const risk = etrade.risk[of];
  /** Orders need a login. Without one the way there is what the button does. */
  const canStart = () => {
    setNews(inside ? '' : 'Log in at E*TRADE first. Then press the button again.');
    if (!inside) document.getElementById(LOGIN)?.focus();
    return inside;
  };
  const start = (what: 'close' | 'stop', { account, ...held }: Held, quantity?: number) => {
    if (!canStart()) return;
    const free = freeOf(held, account.orders);
    setPlan({ place, account: account.id, what, held, quantity: Math.min(quantity ?? free, free) });
  };
  return (
    <>
      {accounts.length > 1 && (
        <Choice
          legend="Account"
          name="account"
          value={of}
          onChange={setChosen}
          options={[
            { value: ALL, label: 'All' },
            ...accounts.map((account) => ({ value: account.id, label: titleOf(account) })),
          ]}
        />
      )}
      {shown.map(
        (account) =>
          account.problem && (
            <p key={account.id} className="warning">
              <WarningIcon /> {titleOf(account)} cannot be shown now: {account.problem}.
            </p>
          ),
      )}
      {/* It stays there while it is empty, so that a screen reader notices the change. */}
      <p role="status">{news}</p>
      {!inside && <LoggedOut etrade={etrade} place={place} />}
      <div className="quote">
        <p className="last">{value === null ? 'Value not known' : money(value)}</p>
        {Math.abs(today) < 0.005 ? (
          <p className="muted">No change since the previous close</p>
        ) : (
          <p>
            <Gain value={today} />{' '}
            {value !== null && value - today > 0 && <Change value={today / (value - today)} />}{' '}
            <span className="muted">since the previous close</span>
          </p>
        )}
      </div>
      <Facts cash={cash} risk={risk} />
      {place === 'real' && (
        <Section loading="Loading the history…" subject={of}>
          <BalanceChart
            of={of}
            name={one ? titleOf(one) : 'all accounts at E*TRADE'}
            now={{ value, exposure: exposureOf(holdings), at: etrade.priced_at ?? seen }}
            coins={false}
            query={etradeBalancesQuery}
            when="every five minutes while you are logged in"
            dashed="The dashed parts are worked out from what happened in your accounts and the prices of those days. Old stops are not known there, so everything counts as without a stop."
          />
        </Section>
      )}
      <Look advice={advice} holdings={holdings} onStart={start} />
      <section>
        <h3>What you hold</h3>
        {holdings.length === 0 ? (
          <p>No positions.</p>
        ) : (
          <DataTable
            caption="Positions at E*TRADE"
            rows={holdings}
            columns={[
              ...holdingColumns(!one),
              { label: 'Orders', show: (held) => <Buttons held={held} onStart={start} /> },
            ]}
            rowKey={({ account, id }) => `${account.id} ${id}`}
            sortedBy={{ label: 'Value', descending: true }}
          />
        )}
        {one && !one.problem ? (
          <button
            type="button"
            onClick={() => {
              if (canStart()) setPlan({ place, account: one.id, what: 'buy' });
            }}
          >
            Buy…
          </button>
        ) : (
          accounts.length > 1 && <p className="muted">Choose one account to buy something.</p>
        )}
      </section>
      {shown.some(({ orders, problem }) => orders === null && !problem) ? (
        <p className="warning">
          <WarningIcon /> E*TRADE did not say which orders wait.
        </p>
      ) : (
        waiting.length > 0 && (
          <section>
            <h3>Waiting orders</h3>
            <DataTable
              caption="Waiting orders at E*TRADE"
              rows={waiting}
              columns={[
                ...waitingColumns,
                ...(inside ? [cancelColumn(place, setNews)] : []),
              ]}
              rowKey={({ id, symbol }) => `${id} ${symbol}`}
              sortedBy={{ label: 'Since', descending: true }}
            />
          </section>
        )
      )}
      {place === 'real' && <Happened of={of} />}
      {inside && <LogOut place={place} />}
      {plan && (
        <EtradeOrder
          plan={plan}
          etrade={etrade}
          onClose={() => setPlan(undefined)}
          onSent={setNews}
        />
      )}
    </>
  );
}

function Facts({ cash, risk }: { cash: number | null; risk?: Risk }) {
  return (
    <>
      <dl className="facts">
        <div>
          <dt>{cash !== null && cash < 0 ? 'Borrowed' : 'Cash'}</dt>
          <dd>{cash === null ? 'Not known' : money(Math.abs(cash))}</dd>
        </div>
        {risk && (
          <>
            <div>
              <dt>Below its best day</dt>
              <dd>{risk.fall < 0.0005 ? 'Not now' : `${share(risk.fall)}, since ${dayOf(risk.best_at)}`}</dd>
            </div>
            <div>
              <dt>Largest fall</dt>
              <dd>{share(risk.largest_fall)}</dd>
            </div>
            {risk.volatility !== null && (
              <div>
                <dt>Swings in a year</dt>
                <dd>{share(risk.volatility)}</dd>
              </div>
            )}
          </>
        )}
      </dl>
      {risk && (
        <small>
          Falls and swings are since {dayOf(risk.since)}. Money that you moved in or out does not
          count.
        </small>
      )}
    </>
  );
}

function exposureOf(holdings: Holding[]): Exposure {
  const all: Exposure = { long: 0, short: 0, at_stops: 0, without_stop: 0 };
  for (const held of holdings) {
    const { quantity, value, price, stops, kind } = held;
    const dollars = Math.abs(value ?? 0);
    all[quantity > 0 ? 'long' : 'short'] += dollars;
    if (price === null) {
      all.without_stop += dollars;
      continue;
    }
    const each = Math.sign(quantity) * (kind === 'option' ? 100 : 1);
    for (const stop of stops) all.at_stops += Math.max((price - stop.price) * stop.quantity * each, 0);
    all.without_stop += (dollars * withoutStop(held)) / Math.abs(quantity);
  }
  return all;
}

type Start = (what: 'close' | 'stop', held: Held, quantity?: number) => void;

const REASONS: Record<Advice['why'], string> = {
  borrowed: 'Borrowed money',
  expires: 'Expires soon',
  too_large: 'A lot in one company',
  losing: 'A large loss',
  tax_loss: 'A loss for your taxes',
  soon_long_term: 'Lower tax soon',
};

/** What deserves a decision, the most urgent first. */
function Look(props: { advice: Advice[]; holdings: Held[]; onStart: Start }) {
  const { advice, holdings, onStart } = props;
  return (
    <section>
      <h3>What needs a decision</h3>
      {advice.length === 0 ? (
        <p>Nothing now.</p>
      ) : (
        <ul className="advice">
          {advice.map(({ why, account, position, name, text, careful, sell }) => {
            const held = holdings.find((h) => h.account.id === account && h.id === position);
            return (
              <li key={`${why} ${account} ${position}`}>
                <h4>
                  {name} <span className="muted">{REASONS[why]}</span>
                </h4>
                <p>{text}</p>
                {careful && (
                  <p>
                    <WarningIcon /> {careful}
                  </p>
                )}
                {held && sell !== null && (
                  <div className="answers">
                    <button type="button" onClick={() => onStart('close', held, sell)}>
                      {wayOut(held)} {count(sell)}…<span className="unseen"> {name}</span>
                    </button>
                    {why === 'losing' && withoutStop(held) > 0 && (
                      <button type="button" onClick={() => onStart('stop', held)}>
                        Set a stop…<span className="unseen"> {name}</span>
                      </button>
                    )}
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
      <small>
        These are rules about risk, dates and taxes. None of them says where a price goes.
      </small>
    </section>
  );
}

function Buttons({ held, onStart }: { held: Held; onStart: Start }) {
  if (held.kind === 'other') return <span className="muted">Only at E*TRADE</span>;
  if (held.account.orders && freeOf(held, held.account.orders) === 0) {
    return <span className="muted">An order waits</span>;
  }
  return (
    <div className="answers">
      <button type="button" onClick={() => onStart('close', held)}>
        {wayOut(held)}
        <span className="unseen"> {held.name}</span>
      </button>
      {withoutStop(held) > 0 && (
        <button type="button" onClick={() => onStart('stop', held)}>
          Stop<span className="unseen"> for {held.name}</span>
        </button>
      )}
    </div>
  );
}

const or = (value: number | null, show: (value: number) => ReactNode) =>
  value === null ? <span className="muted">–</span> : show(value);

/** Where it is sold by itself, and how much of it is not. */
function Stops({ of: held }: { of: Holding }) {
  const { stops, quantity } = held;
  if (stops.length === 0) return <span className="muted">–</span>;
  const left = withoutStop(held);
  return (
    <>
      {stops.map((stop) => price(stop.price)).join(', ')}
      {left > 0 && (
        <small>
          <WarningIcon /> {count(left)} of {count(Math.abs(quantity))} without
        </small>
      )}
    </>
  );
}

const holdingColumns = (withAccount: boolean): Column<Held>[] => [
  { label: 'Name', value: (p) => p.name, show: (p) => p.name },
  ...(withAccount
    ? [{ label: 'Account', value: (p: Held) => p.account.number, show: (p: Held) => p.account.number }]
    : []),
  { label: 'Quantity', numeric: true, value: (p) => p.quantity, show: (p) => count(p.quantity) },
  { label: 'Price', numeric: true, value: (p) => p.price, show: (p) => or(p.price, price) },
  { label: 'Value', numeric: true, value: (p) => p.value, show: (p) => or(p.value, money) },
  {
    label: 'Today',
    numeric: true,
    value: (p) => p.day_gain,
    show: (p) => or(p.day_gain, (value) => <Gain value={value} />),
  },
  {
    label: 'Gain',
    numeric: true,
    value: (p) => p.gain,
    show: (p) => or(p.gain, (value) => <Gain value={value} />),
  },
  { label: 'Stop', numeric: true, value: (p) => p.stops[0]?.price ?? null, show: (p) => <Stops of={p} /> },
  {
    label: 'Bought',
    value: (p) => p.lots[0]?.bought ?? null,
    show: (p) => (p.lots[0] ? day(p.lots[0].bought) : <span className="muted">–</span>),
  },
];

const waitingColumns: Column<Waiting>[] = [
  {
    label: 'Order',
    value: (o) => o.symbol,
    show: (o) => `${actionOf(o.action)} ${count(o.quantity)} ${o.symbol}${o.is_option ? ' option' : ''}`,
  },
  { label: 'Account', value: (o) => o.account.number, show: (o) => o.account.number },
  {
    label: 'Price',
    value: (o) => o.stop ?? o.limit,
    show: (o) =>
      o.stop !== null
        ? `At the stop ${price(o.stop)}`
        : o.limit !== null
          ? `${price(o.limit)} or better`
          : 'The market’s',
  },
  {
    label: 'Since',
    value: (o) => o.placed_at,
    show: (o) => (o.placed_at ? moment(o.placed_at) : '–'),
  },
  { label: 'State', value: (o) => o.status, show: (o) => sentence(o.status.toLowerCase()) },
];

const cancelColumn = (place: Place, onNews: (news: string) => void): Column<Waiting> => ({
  label: 'Cancel',
  show: (order) => <Cancel order={order} place={place} onNews={onNews} />,
});

interface CancelProps {
  order: Waiting;
  place: Place;
  onNews: (news: string) => void;
}

function Cancel({ order, place, onNews }: CancelProps) {
  if (order.status === 'CANCEL_REQUESTED') return <span className="muted">Being cancelled</span>;
  const what = `${actionOf(order.action).toLowerCase()} ${count(order.quantity)} ${order.symbol}`;
  const cancel = async () => {
    const view = await cancelWaiting(place, order.account.id, order.id);
    const { orders } = view.accounts.find(({ id }) => id === order.account.id) ?? {};
    const isGone = orders?.every(({ id }) => id !== order.id);
    onNews(
      isGone
        ? `The order to ${what} is cancelled.`
        : `E*TRADE has been asked to cancel the order to ${what}. It can still be done until it is gone from the waiting orders.`,
    );
    return view;
  };
  return (
    <ConfirmButton
      label="Cancel"
      about={what}
      question={`Cancel the order to ${what}?`}
      confirm="Cancel the order"
      cancel="Keep it"
      act={cancel}
      onAsk={() => onNews('')}
      shownBy={etradeQuery(place).queryKey}
    >
      <p>
        {order.stop !== null
          ? 'What it is for then has no stop at E*TRADE.'
          : 'What was done of it already stays done.'}
      </p>
    </ConfirmButton>
  );
}

function Happened({ of }: { of: string }) {
  const [open, setOpen] = useState(false);
  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>What happened in the last two years</summary>
      {open && (
        <Section loading="Loading…" subject={of}>
          <Events of={of} />
        </Section>
      )}
    </details>
  );
}

function Events({ of }: { of: string }) {
  const { data: events } = useSuspenseQuery(etradeEventsQuery(of));
  if (events.length === 0) return <p>Nothing, as far as E*TRADE says.</p>;
  return (
    <DataTable
      caption="What happened at E*TRADE"
      rows={events}
      columns={eventColumns}
      rowKey={({ id, at }) => `${id} ${at}`}
      sortedBy={{ label: 'Day', descending: true }}
    />
  );
}

const eventColumns: Column<EtradeEvent>[] = [
  { label: 'Day', value: (e) => e.at, show: (e) => dayOf(e.at) },
  { label: 'What', value: (e) => e.kind, show: (e) => e.kind || '–' },
  { label: 'Name', value: (e) => e.symbol, show: (e) => e.symbol ?? '–' },
  {
    label: 'Quantity',
    numeric: true,
    value: (e) => e.quantity,
    show: (e) => (e.quantity ? count(e.quantity) : '–'),
  },
  {
    label: 'Price',
    numeric: true,
    value: (e) => e.price,
    show: (e) => (e.price ? price(e.price) : '–'),
  },
  { label: 'Money', numeric: true, value: (e) => e.amount, show: (e) => <Gain value={e.amount} /> },
];

function LogOut({ place }: { place: Place }) {
  const client = useQueryClient();
  const out = useMutation({
    mutationFn: () => logOut(place),
    onSuccess: (view) => client.setQueryData(etradeQuery(place).queryKey, view),
  });
  return (
    <p className="answers">
      <button type="button" className="quiet" disabled={out.isPending} onClick={() => out.mutate()}>
        Log out of E*TRADE
      </button>
      {out.error && <span className="warning">{out.error.message}</span>}
    </p>
  );
}
