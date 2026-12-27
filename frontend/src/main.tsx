import '@fontsource-variable/archivo/wdth.css';
import './styles.css';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { ApiKeyGate } from './components/ApiKeyGate';
import { restoreTheme } from './lib/theme';
import { pageAt, preparePage } from './pages';

restoreTheme();

// Prices are daily and new ones arrive over the live feed, so answers stay good for a while.
const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 5 * 60_000, gcTime: 60 * 60_000, retry: 1 } },
});

// The code can come before the login is checked, the data only after it.
pageAt(location.pathname)
  ?.code.load()
  .catch(() => {});
const prepare = () => preparePage(queryClient, location.pathname);

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <ApiKeyGate prepare={prepare}>
        <App />
      </ApiKeyGate>
    </QueryClientProvider>
  </StrictMode>,
);
