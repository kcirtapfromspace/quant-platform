import { useRef, useState, type ReactNode } from 'react';
import type { QueryKey } from '@tanstack/react-query';
import { accountQuery, useAccountChange } from '../lib/account';
import { Dialog } from './Dialog';
import { WarningIcon } from './WarningIcon';

interface Props<T> {
  /** What the button says. */
  label: string;
  /** What a screen reader adds to it, where several buttons say the same. */
  about?: string;
  question: string;
  /** What is going to happen. */
  children: ReactNode;
  confirm: string;
  cancel: string;
  act: () => Promise<T>;
  /** The data that the answer of `act` replaces. The stock account when missing. */
  shownBy?: QueryKey;
  /** Runs when the question opens. */
  onAsk?: () => void;
  /** Something in the question has to be put right first. */
  blocked?: boolean;
}

/** A button that says what it is going to do to the account, and does it only after a yes. */
export function ConfirmButton<T>(props: Props<T>) {
  const { label, about, question, children, confirm, cancel, act } = props;
  const [asking, setAsking] = useState(false);
  const change = useAccountChange(act, props.shownBy ?? accountQuery.queryKey);
  const keep = useRef<HTMLButtonElement>(null);
  return (
    <>
      <button
        type="button"
        onClick={() => {
          change.reset();
          props.onAsk?.();
          setAsking(true);
        }}
      >
        {label}
        {about && <span className="unseen"> {about}</span>}
      </button>
      {asking && (
        // Pressing Enter twice must change nothing.
        <Dialog title={question} onClose={() => setAsking(false)} focus={keep}>
          {children}
          {change.isError && (
            <p className="warning" role="alert">
              <WarningIcon /> {change.error.message}
            </p>
          )}
          <form method="dialog">
            <button
              type="button"
              className="main"
              disabled={change.isPending || props.blocked}
              onClick={() => change.mutate(undefined, { onSuccess: () => setAsking(false) })}
            >
              {change.isPending ? 'One moment…' : confirm}
            </button>
            <button ref={keep}>{cancel}</button>
          </form>
        </Dialog>
      )}
    </>
  );
}
