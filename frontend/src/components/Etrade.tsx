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
  type Advice,
  type Etrade as View,
  type EtradeAccount,
  type EtradeEvent,
  type Holding,
  type Place,
  type WaitingOrder,
} from '../lib/etrade';
import type { Exposure } from '../lib/crypto';
import { count, day, dayOf, moment, money, price, sentence } from '../lib/format';
import { BalanceChart } from './BalanceChart';
import { Choice } from './Choice';
import { ConfirmButton } from './ConfirmButton';
import { DataTable, type Column } from './DataTable';
import { EtradeOrder, type Plan } from './EtradeOrder';
import { Gain } from './Gain';
import { Section } from './Section';
import { WarningIcon } from './WarningIcon';

/** The owner's accounts at E*TRADE: the login, what is in them, and what to do about it. */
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
      {etrade.logged_in ? <Accounts etrade={etrade} place={place} /> : <Login place={place} />}
    </>
  );
}

/** E*TRADE shows a code after its own login, and wants to see it again here. */
function Login({ place }: { place: Place }) {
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
    onSuccess: (view) => client.setQueryData(etradeQuery(place).queryKey, view),
  });
  const error = finish.error ?? begin.error;
  return (
    <>
      <p>
        Log in once a day. E*TRADE opens in a new tab and shows a code. Your password stays there.
      </p>
      <button
        type="button"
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
  const start = (what: 'close' | 'stop', { account, ...held }: Held, quantity?: number) => {
    setNews('');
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
      <div className="quote">
        <p className="last">{value === null ? 'Value not known' : money(value)}</p>
        <p>
          <Gain value={today} /> <span className="muted">today</span>
        </p>
      </div>
      <dl className="facts">
        <div>
          <dt>{cash !== null && cash < 0 ? 'Borrowed' : 'Cash'}</dt>
          <dd>{cash === null ? 'Not known' : money(Math.abs(cash))}</dd>
        </div>
      </dl>
      {/* It stays there while it is empty, so that a screen reader notices the change. */}
      <p role="status">{news}</p>
      <Look advice={advice} holdings={holdings} onStart={start} />
      {place === 'real' && (
        <Section loading="Loading the history…" subject={of}>
          <BalanceChart
            of={of}
            name={one ? titleOf(one) : 'all accounts at E*TRADE'}
            now={{ value, exposure: exposureOf(holdings), at: etrade.updated_at }}
            coins={false}
            query={etradeBalancesQuery}
            when="every five minutes while you are logged in"
          />
        </Section>
      )}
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
              setNews('');
              setPlan({ place, account: one.id, what: 'buy' });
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
                { label: 'Cancel', show: (order) => <Cancel order={order} place={place} /> },
              ]}
              rowKey={({ id, symbol }) => `${id} ${symbol}`}
              sortedBy={{ label: 'Since', descending: true }}
            />
          </section>
        )
      )}
      {place === 'real' && <Happened of={of} />}
      <LogOut place={place} />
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

function exposureOf(holdings: Holding[]): Exposure {
  const all: Exposure = { long: 0, short: 0, at_stops: 0, without_stop: 0 };
  for (const { quantity, value, price, stop, kind } of holdings) {
    const dollars = Math.abs(value ?? 0);
    all[quantity > 0 ? 'long' : 'short'] += dollars;
    if (stop === null || price === null) all.without_stop += dollars;
    else all.at_stops += Math.max((price - stop) * quantity * (kind === 'option' ? 100 : 1), 0);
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
                    {why === 'losing' && held.stop === null && (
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
      {held.stop === null && (
        <button type="button" onClick={() => onStart('stop', held)}>
          Stop<span className="unseen"> for {held.name}</span>
        </button>
      )}
    </div>
  );
}

const or = (value: number | null, show: (value: number) => ReactNode) =>
  value === null ? <span className="muted">–</span> : show(value);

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
  { label: 'Stop', numeric: true, value: (p) => p.stop, show: (p) => or(p.stop, price) },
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

function Cancel({ order, place }: { order: Waiting; place: Place }) {
  if (order.status === 'CANCEL_REQUESTED') return <span className="muted">Being cancelled</span>;
  const what = `${actionOf(order.action).toLowerCase()} ${count(order.quantity)} ${order.symbol}`;
  return (
    <ConfirmButton
      label="Cancel"
      about={what}
      question={`Cancel the order to ${what}?`}
      confirm="Cancel the order"
      cancel="Keep it"
      act={() => cancelWaiting(place, order.account.id, order.id)}
      shownBy={etradeQuery(place).queryKey}
    >
      <p>
        {order.stop !== null
          ? 'The position then has no stop at E*TRADE.'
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
  if (events.length === 0) return <p>Nothing, or E*TRADE has not said it yet.</p>;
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
