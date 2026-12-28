import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ViewTransition } from 'react';
import { Section } from './components/Section';
import { WarningIcon } from './components/WarningIcon';
import { accountQuery } from './lib/account';
import { day, daysSince, soon } from './lib/format';
import { useLiveUpdates } from './lib/live';
import { useCode } from './lib/loadCode';
import { livePricesQuery, newestDay, quotesQuery } from './lib/queries';
import { Router, useRoute } from './lib/router';
import { chooseTheme, useTheme } from './lib/theme';
import { pageAt, pages, preparePage, type Page } from './pages';

/** A long weekend is normal. After this many days without prices, something is wrong. */
const STALE_AFTER_DAYS = 4;

const isPage = (path: string) => pageAt(path) !== undefined;

export function App() {
  return (
    <Router handles={isPage}>
      <Header />
      <CurrentPage />
    </Router>
  );
}

function CurrentPage() {
  const page = pageAt(useRoute().path);
  if (!page) {
    return (
      <main className="page">
        <title>Page not found – Quant</title>
        <h1>There is no page at this address</h1>
        <p>
          <a href="/">Open the overview</a>
        </p>
      </main>
    );
  }
  // The section stays while pages change, so the old page is there until the new one is ready.
  return (
    <Section subject={page.href} loading="Loading…">
      <ViewTransition key={page.href} default="none" enter="page" exit="page">
        <main className="page">
          <Content page={page} />
        </main>
      </ViewTransition>
    </Section>
  );
}

function Content({ page }: { page: Page }) {
  const Component = useCode(page.code);
  return <Component />;
}

function Header() {
  const client = useQueryClient();
  const { path, nextPath } = useRoute();
  const current = pageAt(nextPath);
  return (
    <header className="top" data-opening={path !== nextPath}>
      <nav aria-label="Pages">
        {pages.map((page) => {
          const prepare = () => void preparePage(client, page.href);
          return (
            <a
              key={page.href}
              href={page.href}
              aria-current={page === current ? 'page' : undefined}
              onPointerEnter={prepare}
              onFocus={prepare}
            >
              {page.label}
            </a>
          );
        })}
        {/* A program of its own (etrade-view), so the browser leaves the dashboard for it. */}
        <a href="/etrade/">E*TRADE</a>
      </nav>
      <DataStatus />
      <ThemeButton />
    </header>
  );
}

/** How old the prices are: everything on the pages depends on it. */
function DataStatus() {
  const connected = useLiveUpdates();
  const { data: quotes } = useQuery(quotesQuery);
  const { data: prices } = useQuery(livePricesQuery);
  const { data: account } = useQuery(accountQuery);
  const market = account?.market;
  const newest = quotes && newestDay(quotes);
  const live = newest && prices?.some((price) => price.date > newest);
  const age = newest ? daysSince(newest) : 0;
  return (
    <p className="status" role="status">
      {market && (
        <span>
          {market.open
            ? `Market open until ${soon(market.next_close)}`
            : `Market closed until ${soon(market.next_open)}`}
        </span>
      )}
      {newest && <span>{live ? 'Live prices' : `Prices to ${day(newest)}`}</span>}
      {account?.problem && (
        <strong>
          <WarningIcon /> Alpaca does not answer
        </strong>
      )}
      {age > STALE_AFTER_DAYS && (
        <strong>
          <WarningIcon /> {live && 'Daily prices are '}
          {age} days old
        </strong>
      )}
      {!connected && (
        <strong>
          <WarningIcon /> Live updates lost, reconnecting
        </strong>
      )}
    </p>
  );
}

function ThemeButton() {
  const other = useTheme() === 'dark' ? 'light' : 'dark';
  return (
    <button type="button" className="quiet" onClick={() => chooseTheme(other)}>
      {other === 'dark' ? 'Dark' : 'Light'}
      <span className="unseen"> colors</span>
    </button>
  );
}
