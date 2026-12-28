import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { accountQuery, type Account } from './account';
import { getApiKey } from './apiKey';
import { cryptoQuery, type Crypto } from './crypto';
import { dydxQuery, type Dydx } from './dydx';
import { LIVE, livePricesQuery, quotesQuery, type LivePrice, type Quote } from './queries';
import { strategiesQuery } from './strategies';

const FIRST_RETRY = 2_000;
const SLOWEST_RETRY = 30_000;

type Message =
  | { type: 'quote'; data: Quote }
  | { type: 'prices'; data: LivePrice[] }
  | { type: 'account'; data: Account }
  | { type: 'crypto'; data: Crypto }
  | { type: 'dydx'; data: Dydx }
  | { type: 'heartbeat' };

function socketUrl(): string {
  if (import.meta.env.VITE_WS_URL) return import.meta.env.VITE_WS_URL;
  return `${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/ws`;
}

/** The items in the same order, with the news in place of the old ones and new symbols last. */
function merge<Item extends { symbol: string }>(items: Item[], news: Item[]): Item[] {
  return [...new Map([...items, ...news].map((item) => [item.symbol, item])).values()];
}

/** Keeps prices and the account up to date from the live feed. Returns whether it is connected. */
export function useLiveUpdates(): boolean {
  const client = useQueryClient();
  // Only a lost connection is worth a message, so this starts as connected.
  const [connected, setConnected] = useState(true);

  useEffect(() => {
    let socket: WebSocket;
    let timer: ReturnType<typeof setTimeout>;
    let retry = FIRST_RETRY;
    let missedSome = false;
    let frame = 0;
    const newQuotes = new Map<string, Quote>();
    const newPrices = new Map<string, LivePrice>();

    // Many prices change at once: they are shown together, in the next frame.
    function show() {
      frame = 0;
      if (newPrices.size > 0) {
        const news = [...newPrices.values()];
        newPrices.clear();
        client.setQueryData(livePricesQuery.queryKey, (prices) => prices && merge(prices, news));
      }
      if (newQuotes.size > 0) {
        const news = [...newQuotes.values()];
        newQuotes.clear();
        for (const { symbol } of news) {
          void client.invalidateQueries({ queryKey: ['history', symbol] });
        }
        client.setQueryData(quotesQuery.queryKey, (quotes) => quotes && merge(quotes, news));
        void client.invalidateQueries({ queryKey: ['signals'] });
        void client.invalidateQueries({ queryKey: strategiesQuery.queryKey });
      }
    }

    function receive(message: Message) {
      if (message.type === 'account') client.setQueryData(accountQuery.queryKey, message.data);
      if (message.type === 'crypto') client.setQueryData(cryptoQuery.queryKey, message.data);
      if (message.type === 'dydx') client.setQueryData(dydxQuery.queryKey, message.data);
      if (message.type === 'quote') newQuotes.set(message.data.symbol, message.data);
      if (message.type === 'prices') {
        for (const price of message.data) newPrices.set(price.symbol, price);
      }
      if (newQuotes.size + newPrices.size > 0) frame ||= requestAnimationFrame(show);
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
        void client.refetchQueries({ queryKey: [LIVE] });
        timer = setTimeout(connect, retry);
        retry = Math.min(retry * 2, SLOWEST_RETRY);
      };
      socket.onmessage = ({ data }: MessageEvent<string>) => receive(JSON.parse(data) as Message);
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
