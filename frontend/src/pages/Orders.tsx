import { useSuspenseQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { AccountNotice } from '../components/AccountNotice';
import { DataTable, type Column } from '../components/DataTable';
import { StockLink } from '../components/StockLink';
import { TradingSwitch } from '../components/TradingSwitch';
import { accountQuery, cancelOrder, useAccountChange, type Order } from '../lib/account';
import { count, moment, money, sentence } from '../lib/format';

const optionalMoney = (value: number | null) => (value === null ? '–' : money(value));

const columns: Column<Order>[] = [
  { label: 'Placed', value: (o) => o.createdAt, show: (o) => moment(o.createdAt) },
  { label: 'Stock', value: (o) => o.symbol, show: (o) => <StockLink symbol={o.symbol} /> },
  { label: 'Side', value: (o) => o.side, show: (o) => sentence(o.side) },
  { label: 'Ordered', numeric: true, value: (o) => o.quantity, show: (o) => count(o.quantity) },
  {
    label: 'Filled',
    numeric: true,
    value: (o) => o.filledQuantity,
    show: (o) => count(o.filledQuantity),
  },
  { label: 'Type', value: (o) => o.type, show: (o) => sentence(o.type) },
  {
    label: 'Limit',
    numeric: true,
    value: (o) => o.limitPrice,
    show: (o) => optionalMoney(o.limitPrice),
  },
  {
    label: 'Avg. fill price',
    numeric: true,
    value: (o) => o.fillPrice,
    show: (o) => optionalMoney(o.fillPrice),
  },
  {
    label: 'Last fill',
    value: (o) => o.filledAt,
    show: (o) => (o.filledAt === null ? '–' : moment(o.filledAt)),
  },
  { label: 'Status', value: (o) => o.status, show: (o) => sentence(o.status) },
];

const cancelColumn: Column<Order> = {
  label: 'Cancel',
  show: (order) => order.open && <CancelButton order={order} />,
};

function CancelButton({ order }: { order: Order }) {
  const cancel = useAccountChange(() => cancelOrder(order.id), accountQuery.queryKey);
  return (
    <>
      <button type="button" disabled={cancel.isPending} onClick={() => cancel.mutate()}>
        {cancel.isPending ? 'Cancelling…' : 'Cancel'}
        <span className="unseen">
          {' '}
          the order to {order.side} {order.symbol}
        </span>
      </button>
      {cancel.isError && (
        <span className="warning" role="alert">
          {' '}
          {cancel.error.message}
        </span>
      )}
    </>
  );
}

export default function Orders() {
  const { data: account } = useSuspenseQuery(accountQuery);
  const { orders } = account;
  const [chosen, setChosen] = useState<string>();
  const statuses = [...Map.groupBy(orders, (order) => order.status)];
  // The last order with the chosen status can change to another one while the page is open.
  const status = statuses.some(([known]) => known === chosen) ? chosen : undefined;
  const shown = status ? orders.filter((order) => order.status === status) : orders;
  const filters = [
    { status: undefined, label: 'All', total: orders.length },
    ...statuses.map(([status, { length }]) => ({ status, label: sentence(status), total: length })),
  ];
  return (
    <>
      <title>Orders – Quant</title>
      <h1>{orders.length === 0 ? 'No orders yet' : 'Orders'}</h1>
      <p className="muted">
        The newest orders of your paper account at Alpaca. You can close a position on the{' '}
        <a href="/">overview</a>. Placing other orders is not possible here yet.
      </p>
      <AccountNotice account={account} />
      <TradingSwitch account={account} />
      {statuses.length > 1 && (
        <fieldset className="choices">
          <legend className="unseen">Show orders by status</legend>
          {filters.map(({ status: choice, label, total }) => (
            <label key={label}>
              <input
                type="radio"
                name="status"
                checked={choice === status}
                onChange={() => setChosen(choice)}
              />
              {label} {total}
            </label>
          ))}
        </fieldset>
      )}
      {orders.length > 0 && (
        <DataTable
          caption="Orders"
          rows={shown}
          columns={shown.some((order) => order.open) ? [...columns, cancelColumn] : columns}
          rowKey={(o) => o.id}
          sortedBy={{ label: 'Placed', descending: true }}
        />
      )}
    </>
  );
}
