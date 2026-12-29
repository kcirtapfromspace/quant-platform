import { getApiKey, rejectApiKey } from './apiKey';

// Base URL for all REST requests. VITE_API_URL defaults to '' (relative paths),
// which lets Nginx proxy /api/v1/* to the backend in production.
const API_BASE = import.meta.env.VITE_API_URL ?? '';

export const API_V1 = `${API_BASE}/api/v1`;

/**
 * fetch with the API key, if this browser has one. A refused key is forgotten, so the
 * dashboard asks for it again. Without a key it was the GitHub login that let us in, so a
 * refusal means that it ended: loading the page again signs in again.
 */
async function authFetch(path: string, body?: unknown): Promise<Response> {
  const key = getApiKey();
  const headers: HeadersInit = key ? { 'X-API-Key': key } : {};
  const options: RequestInit =
    body === undefined
      ? { headers }
      : {
          method: 'POST',
          headers: { ...headers, 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        };
  const res = await fetch(path, options).catch(() => {
    throw new ApiError('The API could not be reached.');
  });
  if (res.status === 401) {
    if (key) rejectApiKey(key);
    else window.location.reload();
  }
  return res;
}

/** The API refused or could not be reached. Asking again may help. */
export class ApiError extends Error {}

/** Reads one answer of the API. */
export const apiGet = <T>(path: string): Promise<T> => answerFrom<T>(`${API_V1}${path}`);

/** Sends something to the API, and reads the answer. */
export const apiPost = <T>(path: string, body: unknown): Promise<T> =>
  post<T>(`${API_V1}${path}`, body);

/** The same for the other program at this address: the one with the accounts at E*TRADE. */
export const answerFrom = <T>(path: string): Promise<T> => answerOf<T>(authFetch(path));
export const post = <T>(path: string, body: unknown): Promise<T> =>
  answerOf<T>(authFetch(path, body));

async function answerOf<T>(request: Promise<Response>): Promise<T> {
  const res = await request;
  if (!res.ok) {
    throw new ApiError(
      reasonIn(await res.text().catch(() => '')) || `The API answered with error ${res.status}.`,
    );
  }
  return res.json() as Promise<T>;
}

/** The API writes its reason as {"error": "…"}. A proxy before it can send anything. */
function reasonIn(body: string): string {
  try {
    const { error } = JSON.parse(body) as { error?: unknown };
    return typeof error === 'string' ? error : body;
  } catch {
    return body;
  }
}
