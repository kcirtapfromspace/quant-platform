import { useQuery } from '@tanstack/react-query';
import { day } from '../lib/format';
import { riskSnapshotQuery } from '../lib/queries';
import { WarningIcon } from './WarningIcon';

/** Preserve a recorded halt even when the latest refresh failed. */
export function TradingStatus() {
  const { data, isPending, isError } = useQuery(riskSnapshotQuery);
  if (isPending) return <p className="muted">Checking trading status…</p>;
  const halted = data?.circuitBreakerArmed === true;
  const current = !isError && data?.dataStatus === 'available' && !!data.marketSession;
  let status = 'Halt status unknown';
  if (halted) {
    status = current ? 'Trading halted' : 'Halt recorded';
    if (data.haltReason === 'daily') status += ' · daily loss limit';
    if (data.haltReason === 'drawdown') status += ' · drawdown limit';
  } else if (current && data.circuitBreakerArmed === false) {
    status = 'No halt recorded';
  }
  const detail = isError ? 'refresh failed' : (data?.dataStatus ?? 'unavailable');
  return (
    <p className={halted ? 'down' : 'muted'}>
      {(halted || !current) && <WarningIcon />} <strong>{status}</strong>
      {data?.marketSession && ` · ${day(data.marketSession)}`}
      {!current && ` · Risk snapshot ${detail === 'available' ? 'undated' : detail}`}
    </p>
  );
}
