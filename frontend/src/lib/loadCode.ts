import { lazy, useState, type ComponentType } from 'react';

const STORAGE_KEY = 'quant-code-reload';
const ONCE_PER_MS = 10_000;

/**
 * Code fails to load when the GitHub login has ended, and when a new version has replaced this
 * one. Loading the page again solves both. It happens once in a while only, so that a broken
 * version shows its error instead of loading forever.
 */
function reloadPage() {
  if (Date.now() - Number(sessionStorage.getItem(STORAGE_KEY)) < ONCE_PER_MS) return;
  sessionStorage.setItem(STORAGE_KEY, String(Date.now()));
  location.reload();
}

/** A component whose code is fetched when it is needed, or before that with `load`. */
export interface Code<Props> {
  load: () => Promise<{ default: ComponentType<Props> }>;
  component: () => ComponentType<Props>;
}

export function code<Props = object>(load: Code<Props>['load']): Code<Props> {
  let arrived: ComponentType<Props> | undefined;
  const fetchCode = async () => {
    const module = await load();
    arrived = module.default;
    return module;
  };
  const Waiting = lazy(() =>
    fetchCode().catch((error: unknown) => {
      reloadPage();
      throw error;
    }),
  ) as unknown as ComponentType<Props>;
  // React shows a placeholder for lazy code even when it is there already, and then keeps the
  // placeholder for 300 ms. So code that has arrived is used as it is.
  return { load: fetchCode, component: () => arrived ?? Waiting };
}

/** The component of `code`. It stays the same one while it is on screen. */
export function useCode<Props>(code: Code<Props>): ComponentType<Props> {
  const [component] = useState(code.component);
  return component;
}
