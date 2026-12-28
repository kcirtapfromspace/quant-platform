import type { ReactNode } from 'react';

/** One line of a list with the class `lines`. */
export function Line({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}
