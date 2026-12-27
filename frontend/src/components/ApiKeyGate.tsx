import { useState, useSyncExternalStore, type FormEvent, type ReactNode } from 'react';
import { API_V1 } from '../lib/apiClient';
import { getApiKey, onApiKeyChange, saveApiKey } from '../lib/apiKey';

/** Shows the dashboard once this browser has an API key, and asks for one until then. */
export function ApiKeyGate({ children }: { children: ReactNode }) {
  const apiKey = useSyncExternalStore(onApiKeyChange, getApiKey);
  return apiKey ? children : <ApiKeyForm />;
}

function ApiKeyForm() {
  const [draft, setDraft] = useState('');
  const [error, setError] = useState('');
  const [checking, setChecking] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    const key = draft.trim();
    setChecking(true);
    setError('');
    try {
      // This route answers even when the market database is missing.
      const res = await fetch(`${API_V1}/strategies`, { headers: { 'X-API-Key': key } });
      if (res.ok) saveApiKey(key);
      else if (res.status === 401) setError('The API did not accept this key.');
      else setError(`The API could not check the key (error ${res.status}). Try again.`);
    } catch {
      setError('Could not reach the API. Try again.');
    } finally {
      setChecking(false);
    }
  }

  return (
    <main className="flex h-screen items-center justify-center bg-surface-900 text-slate-100">
      <form
        onSubmit={submit}
        className="w-full max-w-sm space-y-4 rounded-lg border border-slate-700/50 bg-surface-800 p-6"
      >
        <h1 className="text-lg font-semibold tracking-tight">
          <span className="text-accent">QUA</span> Trading
        </h1>
        <label className="block space-y-1.5">
          <span className="text-sm text-slate-400">API key</span>
          <input
            type="password"
            autoComplete="current-password"
            autoFocus
            required
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            className="w-full rounded border border-slate-700 bg-surface-900 px-3 py-2 font-mono text-sm focus:border-accent focus:outline-none"
          />
        </label>
        {error && (
          <p role="alert" className="text-sm text-loss">
            {error}
          </p>
        )}
        <button
          type="submit"
          disabled={checking}
          className="w-full rounded bg-accent px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
        >
          {checking ? 'Checking…' : 'Open dashboard'}
        </button>
      </form>
    </main>
  );
}
