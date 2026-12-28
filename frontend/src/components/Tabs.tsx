import { useId, useState, type KeyboardEvent, type ReactNode } from 'react';

interface Props {
  label: string;
  tabs: { name: string; content: ReactNode }[];
}

/** Several views of the same thing, of which one is open. The arrow keys move between them. */
export function Tabs({ label, tabs }: Props) {
  const id = useId();
  const [name, setName] = useState('');
  // The one that was open can be missing for another account.
  const at = Math.max(
    tabs.findIndex((tab) => tab.name === name),
    0,
  );
  function onKeyDown(event: KeyboardEvent<HTMLElement>) {
    const next = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: tabs.length - 1 }[
      event.key
    ];
    if (next === undefined) return;
    event.preventDefault();
    const { name } = tabs[(next + tabs.length) % tabs.length]!;
    setName(name);
    event.currentTarget
      .querySelectorAll<HTMLElement>('[role=tab]')
      [(next + tabs.length) % tabs.length]?.focus();
  }
  return (
    <section className="tabs">
      <div role="tablist" aria-label={label} onKeyDown={onKeyDown}>
        {tabs.map((tab, i) => (
          <button
            key={tab.name}
            type="button"
            role="tab"
            id={`${id}${i}`}
            aria-selected={i === at}
            aria-controls={`${id}panel`}
            tabIndex={i === at ? 0 : -1}
            onClick={() => setName(tab.name)}
          >
            {tab.name}
          </button>
        ))}
      </div>
      <div role="tabpanel" id={`${id}panel`} aria-labelledby={`${id}${at}`}>
        <h2 className="unseen">{tabs[at]!.name}</h2>
        {tabs[at]!.content}
      </div>
    </section>
  );
}
