import { useEffect, useState } from 'react';

// Replace the whole snapshot together so simulated rows cannot overwrite a
// paper snapshot or linger after a strategy disappears.
export function useMonitorSnapshot<T>(url: string, refreshMs?: number) {
  const [data, setData] = useState<T | null>();
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function load() {
      let next = null;
      try {
        const response = await fetch(url, { signal: controller.signal, cache: 'no-store' });
        if (response.ok) next = await response.json();
      } catch {
        // A failed read clears the previous observation.
      }
      if (controller.signal.aborted) return;
      setData(next);
      if (refreshMs) timer = setTimeout(load, refreshMs);
    }
    void load();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [url, refreshMs]);
  return data;
}
