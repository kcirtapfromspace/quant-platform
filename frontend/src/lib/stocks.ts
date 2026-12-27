import { useQuery, useSuspenseQuery } from '@tanstack/react-query';
import { useMemo } from 'react';
import { livePricesQuery, quotesQuery, type LivePrice, type Quote } from './queries';

/**
 * Every stock with its newest price: the live one from the market's opening until the day's
 * official prices are imported, and the last close otherwise.
 */
export function useStocks(): Quote[] {
  const { data: quotes } = useSuspenseQuery(quotesQuery);
  const { data: prices } = useQuery(livePricesQuery);
  return useMemo(() => withLivePrices(quotes, prices ?? []), [quotes, prices]);
}

function withLivePrices(quotes: Quote[], prices: LivePrice[]): Quote[] {
  const bySymbol = new Map(prices.map((live) => [live.symbol, live]));
  return quotes.map((quote) => {
    const live = bySymbol.get(quote.symbol);
    if (!live || live.date <= quote.date) return quote;
    // The official close is better, but only if it is from the day before.
    const known = live.previous_date === quote.date;
    return {
      ...quote,
      date: live.date,
      open: live.open,
      high: live.high,
      low: live.low,
      adj_close: live.price,
      previous_close: known ? quote.adj_close : live.previous_close,
      live,
    };
  });
}
