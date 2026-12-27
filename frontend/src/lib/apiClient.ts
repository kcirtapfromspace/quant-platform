import { getApiKey, rejectApiKey } from './apiKey';

// Base URL for all REST requests. VITE_API_URL defaults to '' (relative paths),
// which lets Nginx proxy /api/v1/* to the backend in production.
const API_BASE = (import.meta.env.VITE_API_URL as string) ?? '';

export const API_V1 = `${API_BASE}/api/v1`;

/** fetch with the API key. A refused key is forgotten, so the dashboard asks for it again. */
async function authFetch(path: string, init?: RequestInit): Promise<Response> {
  const key = getApiKey();
  const res = await fetch(`${API_V1}${path}`, {
    ...init,
    headers: { 'X-API-Key': key, ...init?.headers },
  });
  if (res.status === 401) rejectApiKey(key);
  return res;
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await authFetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  });
  if (!res.ok) {
    const body = await res.text().catch(() => res.statusText);
    throw new Error(body || res.statusText);
  }
  return res.json() as Promise<T>;
}

export async function apiDelete(path: string): Promise<void> {
  const res = await authFetch(path, { method: 'DELETE' });
  if (!res.ok) {
    throw new Error(res.statusText);
  }
}
