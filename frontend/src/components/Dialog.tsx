import { useRef, type ReactNode, type RefObject } from 'react';

interface Props {
  title: string;
  onClose: () => void;
  /** What Enter presses first. The first thing in it when missing. */
  focus?: RefObject<HTMLElement | null>;
  children: ReactNode;
}

/** A question or a small form in front of the page. */
export function Dialog({ title, onClose, focus, children }: Props) {
  const heading = useRef<HTMLHeadingElement>(null);
  return (
    <dialog
      ref={(dialog) => {
        if (!dialog || dialog.open) return;
        dialog.showModal();
        (focus?.current ?? heading.current)?.focus();
      }}
      aria-label={title}
      onClose={onClose}
    >
      <h2 ref={heading} tabIndex={-1}>
        {title}
      </h2>
      {children}
    </dialog>
  );
}
