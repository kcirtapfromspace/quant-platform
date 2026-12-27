import { useSyncExternalStore } from 'react';

type Theme = 'light' | 'dark';
const STORAGE_KEY = 'quant-theme';
const system = matchMedia('(prefers-color-scheme: dark)');
const listeners = new Set<() => void>();

const systemTheme = (): Theme => (system.matches ? 'dark' : 'light');
const currentTheme = () =>
  (document.documentElement.dataset.theme as Theme | undefined) ?? systemTheme();

/** Uses the theme chosen earlier on this device. Without one, the system decides. */
export function restoreTheme() {
  const chosen = localStorage.getItem(STORAGE_KEY);
  if (chosen) document.documentElement.dataset.theme = chosen;
}

/** The choice is kept only while it differs from the system. */
export function chooseTheme(theme: Theme) {
  if (theme === systemTheme()) {
    delete document.documentElement.dataset.theme;
    localStorage.removeItem(STORAGE_KEY);
  } else {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem(STORAGE_KEY, theme);
  }
  listeners.forEach((notify) => notify());
}

function subscribe(notify: () => void) {
  listeners.add(notify);
  system.addEventListener('change', notify);
  return () => {
    listeners.delete(notify);
    system.removeEventListener('change', notify);
  };
}

export const useTheme = () => useSyncExternalStore(subscribe, currentTheme);
