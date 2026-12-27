import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { getApiKey } from './apiKey';
import { quotesQuery, type Quote } from './queries';

const FIRST_RETRY = 2_000;
const SLOWEST_RETRY = 30_000;

function socketUrl(): string {
  if (import.meta.env.VITE_WS_URL) return import.meta.env.VITE_WS_URL;
  return `${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/ws`;
}

/** Keeps the quotes up to date from the live feed. Returns whether the feed is connected. */
export function useLiveQuotes(): boolean {
  const client = useQueryClient();
  // Only a lost connection is worth a message, so this starts as connected.
  const [connected, setConnected] = useState(true);

  useEffect(() => {
    let socket: WebSocket;
    let timer: ReturnType<typeof setTimeout>;
    let retry = FIRST_RETRY;
    let missedSome = false;
    let frame = 0;
    const waiting = new Map<string, Quote>();

    // An import changes every quote at once: they are shown together, in the next frame.
    function show() {
      frame = 0;
      const news = new Map(waiting);
      waiting.clear();
      client.setQueryData(quotesQuery.queryKey, (quotes) => {
        if (!quotes) return quotes;
        const known = new Set(quotes.map((quote) => quote.symbol));
        return [
          ...quotes.map((quote) => news.get(quote.symbol) ?? quote),
          ...[...news.values()].filter((quote) => !known.has(quote.symbol)),
        ];
      });
      for (const symbol of news.keys()) {
        void client.invalidateQueries({ queryKey: ['history', symbol] });
      }
      void client.invalidateQueries({ queryKey: ['signals'] });
    }

    function connect() {
      // A browser cannot set headers here, and a key in the URL would end up in logs, so the
      // key travels as a subprotocol. The API answers with the first one. Behind the GitHub
      // login there is no key here: the proxy adds it.
      const key = getApiKey();
      socket = new WebSocket(socketUrl(), key ? ['quant', `api-key.${key}`] : ['quant']);
      socket.onopen = () => {
        retry = FIRST_RETRY;
        setConnected(true);
        if (missedSome) void client.invalidateQueries();
        missedSome = false;
      };
      socket.onclose = () => {
        setConnected(false);
        missedSome = true;
        // Asks the old way meanwhile. The answer also tells when the login has ended, which a
        // refused socket does not.
        void client.refetchQueries({ queryKey: quotesQuery.queryKey });
        timer = setTimeout(connect, retry);
        retry = Math.min(retry * 2, SLOWEST_RETRY);
      };
      socket.onmessage = ({ data }: MessageEvent<string>) => {
        const message = JSON.parse(data) as { type: string; data?: Quote };
        if (message.type !== 'quote' || !message.data?.date) return;
        waiting.set(message.data.symbol, message.data);
        frame ||= requestAnimationFrame(show);
      };
    }

    connect();
    return () => {
      clearTimeout(timer);
      cancelAnimationFrame(frame);
      socket.onclose = null;
      socket.close();
    };
  }, [client]);

  return connected;
}
