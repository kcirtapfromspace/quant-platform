import {
  createContext,
  startTransition,
  use,
  useEffect,
  useLayoutEffect,
  useOptimistic,
  useState,
  type ReactNode,
} from 'react';

interface Route {
  /** The address on screen. */
  path: string;
  /** The address being opened: differs from `path` until its page is ready. */
  nextPath: string;
}

const RouteContext = createContext<Route>({ path: '/', nextPath: '/' });
export const useRoute = () => use(RouteContext);

/**
 * Turns ordinary links into page changes without a reload, through the browser's Navigation
 * API. It also takes care of focus, scroll position and the back button. A browser without
 * it loads the page again, which works too.
 */
export function Router({
  handles,
  children,
}: {
  handles: (path: string) => boolean;
  children: ReactNode;
}) {
  const [shown, setShown] = useState<{ path: string; done?: () => void }>({
    path: location.pathname,
  });
  const [nextPath, setNextPath] = useOptimistic(shown.path);

  useEffect(() => {
    if (!('navigation' in window)) return;
    const { navigation } = window;
    function onNavigate(event: NavigateEvent) {
      const { origin, pathname } = new URL(event.destination.url);
      if (!event.canIntercept || event.hashChange || event.downloadRequest !== null) return;
      if (event.navigationType === 'reload' || event.formData) return;
      if (origin !== location.origin || !handles(pathname)) return;
      event.intercept({
        handler: () =>
          new Promise<void>((done) => {
            startTransition(() => {
              setNextPath(pathname);
              setShown({ path: pathname, done });
            });
          }),
      });
    }
    navigation.addEventListener('navigate', onNavigate);
    return () => navigation.removeEventListener('navigate', onNavigate);
  }, [handles, setNextPath]);

  useLayoutEffect(() => shown.done?.(), [shown]);

  return <RouteContext value={{ path: shown.path, nextPath }}>{children}</RouteContext>;
}
