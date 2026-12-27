import { useState, type KeyboardEvent, type ReactNode } from 'react';

export interface Column<Row> {
  label: string;
  /** What the column sorts by. Without it, the column has no order and no visible title. */
  value?: (row: Row) => string | number | null;
  show: (row: Row) => ReactNode;
  /** Numbers align right, and sort from high to low first. */
  numeric?: boolean;
}

interface Sort {
  label: string;
  descending: boolean;
}

interface Props<Row> {
  caption: string;
  rows: Row[];
  columns: Column<Row>[];
  rowKey: (row: Row) => string;
  sortedBy: Sort;
}

function sortRows<Row>(rows: Row[], columns: Column<Row>[], { label, descending }: Sort) {
  const column = columns.find((c) => c.label === label);
  const value = column?.value;
  if (!value) return rows;
  return rows.toSorted((a, b) => {
    const [x, y] = [value(a), value(b)];
    if (x === y) return 0;
    if (x === null) return 1;
    if (y === null) return -1;
    return (x < y ? -1 : 1) * (descending ? -1 : 1);
  });
}

/** The arrow keys move between the links of neighboring rows. */
function moveBetweenRows(event: KeyboardEvent<HTMLElement>) {
  const step = { ArrowDown: 'nextElementSibling', ArrowUp: 'previousElementSibling' } as const;
  if (!(event.key in step)) return;
  const row = (event.target as Element).closest('tr')?.[step[event.key as keyof typeof step]];
  const link = row?.querySelector('a');
  if (!link) return;
  event.preventDefault();
  link.focus();
}

export function DataTable<Row>({ caption, rows, columns, rowKey, sortedBy }: Props<Row>) {
  const [sort, setSort] = useState(sortedBy);
  return (
    <div className="table" role="region" aria-label={caption} tabIndex={0}>
      <table>
        <caption className="unseen">{caption}</caption>
        <thead>
          <tr>
            {columns.map(({ label, numeric, value }) => {
              const active = sort.label === label;
              const direction = sort.descending ? 'descending' : 'ascending';
              if (!value) {
                return (
                  <th key={label} scope="col">
                    <span className="unseen">{label}</span>
                  </th>
                );
              }
              return (
                <th
                  key={label}
                  scope="col"
                  className={numeric ? 'numeric' : undefined}
                  aria-sort={active ? direction : undefined}
                >
                  <button
                    type="button"
                    onClick={() =>
                      setSort({ label, descending: active ? !sort.descending : Boolean(numeric) })
                    }
                  >
                    {label}
                  </button>
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody onKeyDown={moveBetweenRows}>
          {sortRows(rows, columns, sort).map((row) => (
            <tr key={rowKey(row)}>
              {columns.map(({ label, show, numeric }) => (
                <td key={label} className={numeric ? 'numeric' : undefined}>
                  {show(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
