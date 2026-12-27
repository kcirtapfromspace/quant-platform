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
async function authFetch(path: string): Promise<Response> {
  const key = getApiKey();
  const headers: HeadersInit = key ? { 'X-API-Key': key } : {};
  const res = await fetch(`${API_V1}${path}`, { headers }).catch(() => {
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
export async function apiGet<T>(path: string): Promise<T> {
  const res = await authFetch(path);
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new ApiError(body || `The API answered with error ${res.status}.`);
  }
  return res.json() as Promise<T>;
}
