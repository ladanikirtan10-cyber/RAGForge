import type { ReactNode } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { Method } from "../lib/lanes";

export interface Series {
  key: string;
  name: string;
  method?: Method;
}

const AXIS = { fill: "var(--color-muted)", fontSize: 12 };
const GRID = "var(--color-line)";

/** Columns over categories, with a tooltip and the same numbers as a table. */
export function ColumnChart({
  title,
  category,
  data,
  series,
  format,
  domain,
}: {
  title: string;
  category: string;
  data: Record<string, string | number | undefined>[];
  series: Series[];
  format: (value: number) => string;
  domain?: [number, number];
}) {
  return (
    <figure>
      <div role="img" aria-label={`${title}. The numbers are in the table below.`}>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={data} barGap={2} margin={{ top: 8, right: 0, bottom: 0, left: -12 }}>
            <CartesianGrid vertical={false} stroke={GRID} />
            <XAxis
              dataKey={category}
              tick={AXIS}
              tickLine={false}
              axisLine={{ stroke: GRID }}
              interval="equidistantPreserveStart"
              minTickGap={16}
            />
            <YAxis
              tick={AXIS}
              tickLine={false}
              axisLine={false}
              domain={domain}
              allowDecimals={domain !== undefined}
              tickFormatter={format}
            />
            <Tooltip
              cursor={{ fill: "var(--color-raised)", opacity: 0.5 }}
              isAnimationActive={false}
              content={({ active, label, payload }) =>
                active && (
                  <Readout
                    title={String(label)}
                    series={series}
                    row={payload[0]?.payload ?? {}}
                    format={format}
                  />
                )
              }
            />
            {series.length > 1 && (
              <Legend
                align="left"
                itemSorter={null}
                iconType="circle"
                iconSize={10}
                formatter={(name) => <span className="text-sm text-ink">{name}</span>}
              />
            )}
            {series.map(({ key, name, method }) => (
              <Bar
                key={key}
                dataKey={key}
                name={name}
                fill={method ? `var(--color-${method})` : "var(--color-muted)"}
                maxBarSize={24}
                radius={[4, 4, 0, 0]}
                isAnimationActive={false}
              />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <details className="mt-2 text-sm">
        <summary className="text-muted">Show as table</summary>
        <div className="mt-2 overflow-x-auto">
          <table className="text-left tabular-nums">
            <caption className="sr-only">{title}</caption>
            <thead className="text-muted">
              <tr>
                <th className="py-1 pr-6 font-medium">{category}</th>
                {series.map(({ key, name }) => (
                  <th key={key} className="py-1 pr-6 font-medium">
                    {name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.map((row) => (
                <tr key={row[category]}>
                  <th className="py-1 pr-6 font-normal">{row[category]}</th>
                  {series.map(({ key }) => (
                    <td key={key} className="py-1 pr-6">
                      {row[key] === undefined ? "–" : format(Number(row[key]))}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

function Readout({
  title,
  series,
  row,
  format,
}: {
  title: string;
  series: Series[];
  row: Record<string, string | number | undefined>;
  format: (value: number) => string;
}) {
  return (
    <div className="rounded-md border border-line bg-ground px-3 py-2 text-sm">
      <p className="mb-1 text-muted">{title}</p>
      {series.map(({ key, name, method }) => (
        <p key={key} className="flex items-center gap-2">
          <span
            className="h-0.5 w-3"
            style={{ background: `var(--color-${method ?? "muted"})` }}
            aria-hidden
          />
          <span className="font-semibold tabular-nums">
            {row[key] === undefined ? "–" : format(Number(row[key]))}
          </span>
          <span className="text-muted">{name}</span>
        </p>
      ))}
    </div>
  );
}

/** One bar per row, each labelled with its value, so no axis or tooltip is needed. */
export function BarList({
  rows,
  format,
}: {
  rows: { key: string; label: ReactNode; value: number; method?: Method }[];
  format: (value: number) => string;
}) {
  const largest = Math.max(...rows.map((row) => row.value), Number.MIN_VALUE);
  return (
    <dl className="grid grid-cols-[max-content_1fr] items-center gap-x-4 gap-y-2.5 text-sm">
      {rows.map(({ key, label, value, method }) => (
        <div key={key} className="contents">
          <dt className="text-muted">{label}</dt>
          <dd className="flex items-center gap-2 tabular-nums">
            <span className="h-4 flex-1">
              <span
                className="block h-full min-w-0.5 rounded-r"
                style={{
                  width: `${(100 * value) / largest}%`,
                  background: `var(--color-${method ?? "muted"})`,
                }}
              />
            </span>
            <span className="min-w-16 text-right">{format(value)}</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}
