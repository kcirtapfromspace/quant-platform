import { useEffect, useState, useSyncExternalStore, type FormEvent, type ReactNode } from 'react';
import { API_V1 } from '../lib/apiClient';
import { forgetApiKey, getApiKey, onApiKeyChange, saveApiKey } from '../lib/apiKey';

// This route answers even when the market database is missing.
const CHECK_URL = `${API_V1}/strategies`;

/**
 * Shows the dashboard when the API lets this browser in, and asks for an API key until then.
 * Behind the GitHub login no key is needed: the login proxy adds it to each request.
 *
 * `prepare` runs before the dashboard shows. React delays content that replaces a placeholder,
 * so a first page that is ready at once appears sooner than one that loads in its place.
 */
export function ApiKeyGate({
  prepare,
  children,
}: {
  prepare: () => Promise<unknown>;
  children: ReactNode;
}) {
  const apiKey = useSyncExternalStore(onApiKeyChange, getApiKey);
  const [signedIn, setSignedIn] = useState<boolean>();

  useEffect(() => {
    let current = true;
    fetch(CHECK_URL).then(
      async (res) => {
        if (res.ok) forgetApiKey();
        if (res.ok || getApiKey()) await prepare();
        if (current) setSignedIn(res.ok);
      },
      () => current && setSignedIn(false),
    );
    return () => {
      current = false;
    };
  }, [prepare]);

  if (signedIn === undefined) return <p className="loading">Loading…</p>;
  return signedIn || apiKey ? children : <ApiKeyForm />;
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
      const res = await fetch(CHECK_URL, { headers: { 'X-API-Key': key } });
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
    <main className="gate">
      <title>Sign in – Quant</title>
      <form onSubmit={submit}>
        <h1>Quant</h1>
        <label>
          API key
          <input
            type="password"
            autoComplete="current-password"
            autoFocus
            required
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
          />
        </label>
        {error && (
          <p role="alert" className="down">
            {error}
          </p>
        )}
        <button type="submit" className="main" disabled={checking}>
          {checking ? 'Checking…' : 'Open dashboard'}
        </button>
      </form>
    </main>
  );
}
