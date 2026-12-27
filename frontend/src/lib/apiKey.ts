// The API key lives in this browser only. It is never part of the build: anyone who can
// load the page can read its JavaScript.
const STORAGE_KEY = 'quant-api-key';
const listeners = new Set<() => void>();

export function getApiKey(): string {
  return localStorage.getItem(STORAGE_KEY) ?? '';
}

export function saveApiKey(key: string): void {
  localStorage.setItem(STORAGE_KEY, key);
  listeners.forEach((notify) => notify());
}

/** Forget the key: the GitHub login in front of the dashboard makes it unnecessary. */
export function forgetApiKey(): void {
  rejectApiKey(getApiKey());
}

/** Forget `key` after the API refused it, unless a newer one has replaced it meanwhile. */
export function rejectApiKey(key: string): void {
  if (getApiKey() !== key) return;
  localStorage.removeItem(STORAGE_KEY);
  listeners.forEach((notify) => notify());
}

export function onApiKeyChange(notify: () => void): () => void {
  listeners.add(notify);
  return () => listeners.delete(notify);
}
