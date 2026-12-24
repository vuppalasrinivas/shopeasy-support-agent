"use client";
// Charts for the metrics page. One measure per chart (never two y-axes), thin marks,
// fixed colors per series, a hover tooltip, a legend for 2 series, and a table view.
import type { ReactNode } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

// Categorical slots 1 and 2 of a colorblind-validated palette (on a white surface).
export const SERIES_1 = "#257de0";
export const SERIES_2 = "#f47230";
const GRID = "#e2e8f0";
const AXIS = { fontSize: 12, fill: "#475569" };

export type Series = { key: string; name: string; color: string };

function Frame({ title, note, children, table }: { title: string; note?: string; children: ReactNode; table: ReactNode }) {
  return (
    <figure className="card">
      <figcaption className="mb-2 font-medium">{title}{note && <span className="block text-xs font-normal text-slate-600">{note}</span>}</figcaption>
      <div className="h-56">{children}</div>
      <details className="mt-2 text-sm">
        <summary className="cursor-pointer text-slate-600">Show as table</summary>
        <div className="mt-2 max-h-64 overflow-auto">{table}</div>
      </details>
    </figure>
  );
}

function DataTable<T extends Record<string, unknown>>({ rows, series, format }: {
  rows: T[]; series: Series[]; format: (v: number | null) => string;
}) {
  return (
    <table className="table">
      <thead><tr><th scope="col">Time</th>{series.map((s) => <th key={s.key} scope="col">{s.name}</th>)}</tr></thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i}><td>{String(r.label)}</td>{series.map((s) => <td key={s.key}>{format(r[s.key] as number | null)}</td>)}</tr>
        ))}
      </tbody>
    </table>
  );
}

type Props<T> = { title: string; note?: string; rows: T[]; series: Series[]; format: (v: number | null) => string; stacked?: boolean };

export function BarSeriesChart<T extends Record<string, unknown>>({ title, note, rows, series, format, stacked = false }: Props<T>) {
  return (
    <Frame title={title} note={note} table={<DataTable rows={rows} series={series} format={format} />}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} barCategoryGap="20%" accessibilityLayer>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="label" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} minTickGap={16} />
          <YAxis tick={AXIS} tickLine={false} axisLine={false} width={56} tickFormatter={(v) => format(v)} allowDecimals={false} />
          <Tooltip formatter={(v) => format(v as number)} cursor={{ fill: "#f1f5f9" }} />
          {series.length > 1 && <Legend iconType="square" />}
          {series.map((s, i) => (
            <Bar key={s.key} dataKey={s.key} name={s.name} fill={s.color} stackId={stacked ? "a" : undefined}
              stroke="#ffffff" strokeWidth={stacked ? 1 : 0}
              radius={!stacked || i === series.length - 1 ? [4, 4, 0, 0] : 0} maxBarSize={28} isAnimationActive={false} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </Frame>
  );
}

export function LineSeriesChart<T extends Record<string, unknown>>({ title, rows, series, format }: Props<T>) {
  return (
    <Frame title={title} table={<DataTable rows={rows} series={series} format={format} />}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} accessibilityLayer>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="label" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} minTickGap={16} />
          <YAxis tick={AXIS} tickLine={false} axisLine={false} width={56} tickFormatter={(v) => format(v)} />
          <Tooltip formatter={(v) => format(v as number)} />
          {series.length > 1 && <Legend iconType="plainline" />}
          {series.map((s) => (
            <Line key={s.key} type="monotone" dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={2}
              dot={{ r: 4, strokeWidth: 0, fill: s.color }} activeDot={{ r: 5 }} connectNulls={false} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </Frame>
  );
}
