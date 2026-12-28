import { useRef, useState, type ReactNode } from 'react';
import type { QueryKey } from '@tanstack/react-query';
import { accountQuery, useAccountChange } from '../lib/account';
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
          setAsking(true);
        }}
      >
        {label}
        {about && <span className="unseen"> {about}</span>}
      </button>
      {asking && (
        <dialog
          ref={(dialog) => {
            if (!dialog || dialog.open) return;
            dialog.showModal();
            // Pressing Enter twice must change nothing.
            keep.current?.focus();
          }}
          aria-label={question}
          onClose={() => setAsking(false)}
        >
          <h2>{question}</h2>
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
              disabled={change.isPending}
              onClick={() => change.mutate(undefined, { onSuccess: () => setAsking(false) })}
            >
              {change.isPending ? 'One moment…' : confirm}
            </button>
            <button ref={keep}>{cancel}</button>
          </form>
        </dialog>
      )}
    </>
  );
}
