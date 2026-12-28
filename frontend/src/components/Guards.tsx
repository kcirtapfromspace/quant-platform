import { useState, type ReactNode } from 'react';
import { useAccountChange } from '../lib/account';
import type { Position } from '../lib/accounts';
import {
  cryptoQuery,
  setStop,
  setTarget,
  type AimWish,
  type Side,
  type Then,
} from '../lib/crypto';
import { dydxQuery, setDydxTarget } from '../lib/dydx';
import { change, gain, price, soon } from '../lib/format';
import { Choice } from './Choice';
import { areaOf } from './CoinChart';
import { Dialog } from './Dialog';
import { WarningIcon } from './WarningIcon';

const actions: { value: Then; label: string }[] = [
  { value: 'show', label: 'Only show it' },
  { value: 'half', label: 'Close half' },
  { value: 'all', label: 'Close all' },
];

/** A target while somebody types it. */
export interface TargetDraft {
  from: string;
  to: string;
  then: Then;
}

export const noTarget: TargetDraft = { from: '', to: '', then: 'show' };

/** What the server gets, or what is wrong with it. Undefined for a target without prices. */
export function readTarget({ from, to, then }: TargetDraft, side: Side, now: number) {
  if (!from && !to) return {};
  const edges = [Number(from), Number(to || from)] as const;
  const wins = side === 'long' ? 'above' : 'below';
  const right = edges.every((edge) => (side === 'long' ? edge > now : edge > 0 && edge < now));
  if (!from || !right) {
    return { problem: `The target of a ${side} is ${wins} ${price(now)}, the price now.` };
  }
  const wish: AimWish = { from: edges[0], to: edges[1], then };
  return { wish };
}

interface FieldsProps {
  value: TargetDraft;
  onChange: (value: TargetDraft) => void;
  /** Tells several of them on a page apart. */
  name: string;
}

export function TargetFields({ value, onChange, name }: FieldsProps) {
  const edge = (part: 'from' | 'to', label: string) => (
    <label>
      {label}
      <input
        type="number"
        inputMode="decimal"
        min={0}
        step="any"
        value={value[part]}
        onChange={(event) => onChange({ ...value, [part]: event.target.value })}
      />
    </label>
  );
  return (
    <>
      <div className="edges">
        {edge('from', 'Target from')}
        {edge('to', 'Target to')}
      </div>
      <Choice
        legend="When the price reaches it"
        name={name}
        value={value.then}
        onChange={(then) => onChange({ ...value, then })}
        options={actions}
        hint="It counts from the edge that the price reaches first, and works once."
      />
    </>
  );
}

export function FollowField(props: { value: boolean; onChange: (value: boolean) => void }) {
  return (
    <>
      <label className="check">
        <input
          type="checkbox"
          checked={props.value}
          onChange={(event) => props.onChange(event.target.checked)}
        />
        Let the stop follow the price
      </label>
      {props.value && (
        <small>
          It starts there. Once the price has gone your way, it stays four times that distance
          behind the best price, and never moves back.
        </small>
      )}
    </>
  );
}

// ── In the table of positions ─────────────────────────────────────────────────

const distance = (level: number, p: Position) => change(level / p.price - 1);

/** The stop. For a position at GMX's prices by hand it is a button that changes it. */
export function StopCell({ of: p }: { of: Position }) {
  const words = p.stops.map((stop) => <span key={stop.price}>{price(stop.price)}</span>);
  const content = words.length > 0 ? words : p.hand ? 'Set a stop' : 'None';
  const [stop] = p.stops;
  const follows = stop && (
    <small className="below">
      {distance(stop.price, p)}
      {p.trailing && ', follows'}
    </small>
  );
  if (p.hand?.at !== 'gmx') {
    return (
      <>
        {content}
        {follows}
      </>
    );
  }
  return (
    <Editor
      label={content}
      about={`of ${p.symbol} ${p.side}, ${p.account.short}: change the stop`}
      form={(close) => <StopForm of={p} close={close} />}
      title={`${p.stops.length ? 'Change' : 'Set'} the stop of ${p.symbol} ${p.side}`}
      below={follows}
    />
  );
}

/** The target. For a position by hand it is a button that changes it. */
export function TargetCell({ of: p }: { of: Position }) {
  if (p.account.strategy) {
    return (
      <>
        <span className="muted">No fixed target</span>
        {p.wayOut && (
          <small className="below">
            gets out {p.wayOut.below ? 'below' : 'above'} {price(p.wayOut.price)}
            <br />
            at its next decision, {soon(p.wayOut.at)}
          </small>
        )}
      </>
    );
  }
  const [target] = p.targets;
  const words = p.targets.map((one) => <span key={one.from}>{areaOf(one)}</span>);
  const then = target?.then && actions.find(({ value }) => value === target.then)?.label;
  const below = target && (
    <small className="below">
      {target.reached_at ? `reached ${soon(target.reached_at)}` : (then ?? 'closes it').toLowerCase()}
    </small>
  );
  if (!p.hand) {
    return (
      <>
        {words.length ? words : 'None'}
        {below}
      </>
    );
  }
  return (
    <Editor
      label={words.length ? words : 'Set a target'}
      about={`of ${p.symbol} ${p.side}, ${p.account.short}: change the target`}
      form={(close) => <TargetForm of={p} close={close} />}
      title={`${target ? 'Change' : 'Set'} the target of ${p.symbol} ${p.side}`}
      below={below}
    />
  );
}

interface EditorProps {
  label: ReactNode;
  about: string;
  title: string;
  form: (close: () => void) => ReactNode;
  below: ReactNode;
}

function Editor({ label, about, title, form, below }: EditorProps) {
  const [open, setOpen] = useState(false);
  const close = () => setOpen(false);
  return (
    <>
      <button type="button" className="edit" onClick={() => setOpen(true)}>
        {label}
        <span className="unseen"> {about}</span>
      </button>
      {below}
      {open && (
        <Dialog title={title} onClose={close}>
          {form(close)}
        </Dialog>
      )}
    </>
  );
}

interface FormProps {
  of: Position;
  close: () => void;
}

/** What the position gains or loses in all when it is closed at another price. */
function gainAt(p: Position, level: number) {
  const coins = p.size / p.entry;
  return gain(p.gain + (level - p.price) * coins * (p.side === 'long' ? 1 : -1));
}

function StopForm({ of: p, close }: FormProps) {
  const [old] = p.stops;
  const [stop, setStopText] = useState(old ? String(Number(old.price.toFixed(4))) : '');
  const [trailing, setTrailing] = useState(p.trailing);
  const wanted = Number(stop);
  const save = useAccountChange(
    () => setStop(p.hand!.of.id, wanted, trailing),
    cryptoQuery.queryKey,
  );
  const loses = p.side === 'long' ? 'below' : 'above';
  const right = wanted > 0 && (p.side === 'long' ? wanted < p.price : wanted > p.price);
  return (
    <form
      className="trade"
      onSubmit={(event) => {
        event.preventDefault();
        if (right) save.mutate(undefined, { onSuccess: close });
      }}
    >
      <label>
        Stop: the price that closes it
        <input
          type="number"
          inputMode="decimal"
          min={0}
          step="any"
          value={stop}
          onChange={(event) => setStopText(event.target.value)}
        />
      </label>
      <FollowField value={trailing} onChange={setTrailing} />
      <p>
        {right
          ? `There the position ends with about ${gainAt(p, wanted)}, before the costs of closing. A price that jumps over the stop loses more.`
          : `The stop of a ${p.side} is ${loses} ${price(p.price)}, the price now.`}
        {old && ' It can move closer to the price, but not away from it.'}
      </p>
      <Answer error={save.error} />
      <div className="answers">
        <button type="submit" className="main" disabled={!right || save.isPending}>
          {save.isPending ? 'One moment…' : 'Save the stop'}
        </button>
        <button type="button" onClick={close}>
          Change nothing
        </button>
      </div>
    </form>
  );
}

function TargetForm({ of: p, close }: FormProps) {
  const [old] = p.targets;
  const [draft, setDraft] = useState<TargetDraft>(
    old ? { from: String(old.from), to: String(old.to), then: old.then ?? 'show' } : noTarget,
  );
  const hand = p.hand!;
  const { wish, problem } = readTarget(draft, p.side, p.price);
  const set = (target: AimWish | null) =>
    hand.at === 'gmx' ? setTarget(hand.of.id, target) : setDydxTarget(hand.of.id, target);
  const query = hand.at === 'gmx' ? cryptoQuery : dydxQuery;
  const save = useAccountChange<unknown>(() => set(wish ?? null), query.queryKey);
  const remove = useAccountChange<unknown>(() => set(null), query.queryKey);
  const busy = save.isPending || remove.isPending;
  return (
    <form
      className="trade"
      onSubmit={(event) => {
        event.preventDefault();
        if (wish) save.mutate(undefined, { onSuccess: close });
      }}
    >
      <TargetFields value={draft} onChange={setDraft} name="then-later" />
      <p>
        {problem ??
          (wish
            ? `At ${price(wish.from)} the position has about ${gainAt(p, wish.from)}, before the costs of closing.`
            : 'Type the prices between which you want to get out.')}
      </p>
      <Answer error={save.error ?? remove.error} />
      <div className="answers">
        <button type="submit" className="main" disabled={!wish || busy}>
          {save.isPending ? 'One moment…' : 'Save the target'}
        </button>
        {old && (
          <button
            type="button"
            disabled={busy}
            onClick={() => remove.mutate(undefined, { onSuccess: close })}
          >
            Remove it
          </button>
        )}
        <button type="button" onClick={close}>
          Change nothing
        </button>
      </div>
    </form>
  );
}

function Answer({ error }: { error: Error | null }) {
  if (!error) return null;
  return (
    <p className="warning" role="alert">
      <WarningIcon /> {error.message}
    </p>
  );
}
