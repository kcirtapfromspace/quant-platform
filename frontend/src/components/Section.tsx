import { QueryErrorResetBoundary } from '@tanstack/react-query';
import { Component, Suspense, type ReactNode } from 'react';
import { ApiError } from '../lib/apiClient';

interface Props {
  loading: string;
  /** What is shown here. A failure ends when this changes. */
  subject?: string;
  children: ReactNode;
}

/** A part of a page that loads, and fails, on its own. */
export function Section({ loading, subject, children }: Props) {
  return (
    <QueryErrorResetBoundary>
      {({ reset }) => (
        <ErrorBoundary subject={subject} onRetry={reset}>
          <Suspense fallback={<p className="loading">{loading}</p>}>{children}</Suspense>
        </ErrorBoundary>
      )}
    </QueryErrorResetBoundary>
  );
}

class ErrorBoundary extends Component<
  { subject?: string; onRetry: () => void; children: ReactNode },
  { error?: Error }
> {
  state: { error?: Error } = {};

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidUpdate(before: { subject?: string }, { error }: { error?: Error }) {
    // Only a failure that was on screen already belongs to the subject before.
    if (error && before.subject !== this.props.subject) this.reset();
  }

  reset() {
    this.props.onRetry();
    this.setState({ error: undefined });
  }

  retry = () => {
    if (this.state.error instanceof ApiError) this.reset();
    else location.reload();
  };

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div className="failure" role="alert">
        <p>This part could not be loaded.</p>
        <p className="muted">{error.message}</p>
        <button type="button" onClick={this.retry}>
          Try again
        </button>
      </div>
    );
  }
}
