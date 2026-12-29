import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useRef, useState, type ReactNode } from 'react';
import {
  actionOf,
  etradeQuery,
  previewOrder,
  sendOrder,
  wayOut,
  type Etrade,
  type Holding,
  type Place,
  type Preview,
  type Wish,
} from '../lib/etrade';
import { count, money } from '../lib/format';
import { Choice } from './Choice';
import { Dialog } from './Dialog';
import { Line } from './Line';
import { WarningIcon } from './WarningIcon';

/** Below or above the price by this much: where a stop starts, until somebody types another. */
const USUAL_STOP = 0.1;

export type Plan = { place: Place; account: string } & (
  | { what: 'close' | 'stop'; held: Holding; quantity: number }
  | { what: 'buy' }
);

interface Props {
  plan: Plan;
  etrade: Etrade;
  onClose: () => void;
  /** Tells the page what came of it. */
  onSent: (text: string) => void;
}

/** An order in two steps: what it should be, and then what E*TRADE says that it does. */
export function EtradeOrder({ plan, etrade, onClose, onSent }: Props) {
  const { place } = plan;
  const client = useQueryClient();
  const { queryKey } = etradeQuery(place);
  const check = useMutation({ mutationFn: (wish: Wish) => previewOrder(place, wish) });
  const send = useMutation({
    mutationFn: (preview: Preview) => sendOrder(place, preview.id),
    onSuccess: ({ order, view }, preview) => {
      client.setQueryData(queryKey, view);
      const { action, quantity, name } = preview.order;
      onSent(
        `E*TRADE has the order: ${actionOf(action).toLowerCase()} ${count(quantity)} ${name}. Its number is ${order}.`,
      );
      onClose();
    },
    // The order can be there although the answer was not clear, so the page looks again.
    onError: () => client.invalidateQueries({ queryKey }),
  });
  const preview = check.data;
  const title =
    plan.what === 'buy'
      ? 'Buy a stock or a fund'
      : plan.what === 'stop'
        ? `Set a stop for ${plan.held.name}`
        : `${wayOut(plan.held)} ${plan.held.name}`;
  return (
    <Dialog title={title} onClose={onClose}>
      {preview ? (
        <Answer
          preview={preview}
          practice={place === 'practice'}
          error={send.error}
          sending={send.isPending}
          onSend={() => send.mutate(preview)}
          onBack={() => {
            send.reset();
            check.reset();
          }}
        />
      ) : null}
      {/* Stays there, so that going back finds everything as it was typed. */}
      <div hidden={Boolean(preview)}>
        <Form plan={plan} etrade={etrade} asking={check.isPending} onAsk={check.mutate} onClose={onClose}>
          {check.error && <Refusal error={check.error} />}
        </Form>
      </div>
    </Dialog>
  );
}

const cents = (value: number) => (value < 1 ? value.toFixed(4) : value.toFixed(2));

interface FormProps {
  plan: Plan;
  etrade: Etrade;
  asking: boolean;
  onAsk: (wish: Wish) => void;
  onClose: () => void;
  children: ReactNode;
}

function Form({ plan, etrade, asking, onAsk, onClose, children }: FormProps) {
  const held = plan.what === 'buy' ? null : plan.held;
  const isLong = !held || held.quantity > 0;
  const now = held?.price ?? null;
  const [symbol, setSymbol] = useState('');
  const [quantity, setQuantity] = useState(plan.what === 'buy' ? '' : String(plan.quantity));
  const [type, setType] = useState<'limit' | 'market'>('limit');
  const [price, setPrice] = useState(() => {
    if (now === null) return '';
    return cents(plan.what === 'stop' ? now * (isLong ? 1 - USUAL_STOP : 1 + USUAL_STOP) : now);
  });
  const [keep, setKeep] = useState(true);
  const account = etrade.accounts.find(({ id }) => id === plan.account);
  const [size, at] = [Number(quantity), Number(price)];
  const each = held?.kind === 'option' ? 100 : 1;
  const atMarket = plan.what === 'close' && type === 'market';
  const ready = size > 0 && (atMarket || at > 0) && (plan.what !== 'buy' || symbol.trim() !== '');

  function wish(): Wish {
    const shared = { account: plan.account, quantity: size };
    if (plan.what === 'buy') return { ...shared, what: 'buy', symbol: symbol.trim(), limit: at };
    const position = plan.held.id;
    if (plan.what === 'stop') return { ...shared, what: 'stop', position, stop: at, keep };
    return { ...shared, what: 'close', position, limit: atMarket ? null : at };
  }

  return (
    <form
      className="trade"
      onSubmit={(event) => {
        event.preventDefault();
        if (ready && !asking) onAsk(wish());
      }}
    >
      {plan.what === 'buy' && (
        <label>
          Symbol
          <input
            autoCapitalize="characters"
            autoComplete="off"
            spellCheck={false}
            value={symbol}
            onChange={(event) => setSymbol(event.target.value)}
          />
        </label>
      )}
      <label>
        {held?.kind === 'option' ? 'Contracts' : 'Shares'}
        <input
          type="number"
          inputMode="decimal"
          min={0}
          step="any"
          value={quantity}
          onChange={(event) => setQuantity(event.target.value)}
        />
      </label>
      {plan.what === 'close' && (
        <Choice
          legend="Price"
          name="type"
          value={type}
          onChange={setType}
          options={[
            { value: 'limit', label: 'Not worse than' },
            { value: 'market', label: 'Whatever the market pays' },
          ]}
          hint={
            atMarket
              ? 'It is done almost at once, but the price can be worse than the last one.'
              : 'It is only done at this price or a better one, and ends with the trading day.'
          }
        />
      )}
      {!atMarket && (
        <label>
          {plan.what === 'stop'
            ? `${wayOut(plan.held)} when the price ${isLong ? 'falls' : 'rises'} to`
            : plan.what === 'buy'
              ? 'Pay at most, for each'
              : 'Price for each'}
          <input
            type="number"
            inputMode="decimal"
            min={0}
            step="any"
            value={price}
            onChange={(event) => setPrice(event.target.value)}
          />
          {now !== null && <small>The last price was {money(now)}.</small>}
        </label>
      )}
      {plan.what === 'stop' && (
        <>
          <label className="check">
            <input
              type="checkbox"
              checked={keep}
              onChange={(event) => setKeep(event.target.checked)}
            />
            Keep it until I cancel it
          </label>
          <small>
            It waits at E*TRADE, also while this dashboard is off. After a jump of the price it can
            get less than this.
          </small>
        </>
      )}
      {ready && !atMarket && (
        <p>
          About {money(size * at * each)}
          {plan.what === 'buy' && account?.cash != null && ` of ${money(account.cash)} in cash`}.
        </p>
      )}
      {plan.what === 'buy' && <small>One order buys for {money(etrade.largest_buy)} at most.</small>}
      {children}
      <div className="answers">
        <button type="submit" className="main" disabled={!ready || asking}>
          {asking ? 'Asking E*TRADE…' : 'Check with E*TRADE'}
        </button>
        <button type="button" onClick={onClose}>
          Cancel
        </button>
      </div>
    </form>
  );
}

interface AnswerProps {
  preview: Preview;
  practice: boolean;
  error: Error | null;
  sending: boolean;
  onSend: () => void;
  onBack: () => void;
}

/** What E*TRADE says about the order. Only from here it can be sent. */
function Answer({ preview, practice, error, sending, onSend, onBack }: AnswerProps) {
  const { order, total, commission, warnings, can_be_sent } = preview;
  const back = useRef<HTMLButtonElement>(null);
  const action = `${actionOf(order.action)} ${count(order.quantity)} ${order.name}`;
  return (
    <>
      <dl className="lines">
        <Line label="Order">{action}</Line>
        <Line label="Price">
          {order.stop !== null
            ? `The market’s, once it is at ${money(order.stop)}`
            : order.limit !== null
              ? `${money(order.limit)} or better`
              : 'The market’s'}
        </Line>
        <Line label="Good">{order.until_cancelled ? 'Until you cancel it' : 'For this trading day'}</Line>
        {total !== null && <Line label="About, in all">{money(Math.abs(total))}</Line>}
        {commission !== null && <Line label="Commission in that">{money(commission)}</Line>}
      </dl>
      {warnings.length > 0 && (
        <section>
          <h3>E*TRADE says</h3>
          <ul>
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </section>
      )}
      {practice ? (
        <p className="muted">This is practice. No real order comes of it.</p>
      ) : (
        can_be_sent || (
          <p className="warning">
            <WarningIcon /> Sending real orders is switched off. This is what it would do.
          </p>
        )
      )}
      {error && <Refusal error={error} />}
      <div className="answers">
        {can_be_sent && !error && (
          <button type="button" className="main" disabled={sending} onClick={onSend}>
            {sending ? 'Sending…' : action}
          </button>
        )}
        <button
          type="button"
          ref={(button) => {
            // Pressing Enter twice must send nothing.
            if (button && !back.current) button.focus();
            back.current = button;
          }}
          disabled={sending}
          onClick={onBack}
        >
          Back
        </button>
      </div>
    </>
  );
}

function Refusal({ error }: { error: Error }) {
  return (
    <p className="warning" role="alert">
      <WarningIcon /> {error.message}
    </p>
  );
}
