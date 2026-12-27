import { useRef, useState, type ReactNode } from 'react';
import { useAccountChange, type Account } from '../lib/account';
import { WarningIcon } from './WarningIcon';

interface Props {
  /** What the button says. */
  label: string;
  /** What a screen reader adds to it, where several buttons say the same. */
  about?: string;
  question: string;
  /** What is going to happen. */
  children: ReactNode;
  confirm: string;
  cancel: string;
  act: () => Promise<Account>;
}

/** A button that says what it is going to do to the account, and does it only after a yes. */
export function ConfirmButton({ label, about, question, children, confirm, cancel, act }: Props) {
  const [asking, setAsking] = useState(false);
  const change = useAccountChange(act);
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
