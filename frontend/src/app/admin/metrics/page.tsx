"use client";
import { useState } from "react";
import { BarSeriesChart, LineSeriesChart, SERIES_1, SERIES_2 } from "@/components/admin/charts";
import { Empty, ErrorBanner, PageHeader, Skeleton } from "@/components/ui";
import { useApi } from "@/lib/api";
import { int, label, ms, percent, timeAgo, usd } from "@/lib/format";
import type { Metrics } from "@/lib/types";

const RANGES = [{ hours: 24, text: "24 h" }, { hours: 168, text: "7 days" }, { hours: 720, text: "30 days" }];

function Stat({ name, value, note }: { name: string; value: string; note?: string }) {
  return (
    <div className="card">
      <dt className="text-xs font-medium uppercase tracking-wide text-slate-500">{name}</dt>
      <dd className="mt-1 text-2xl font-semibold">{value}</dd>
      {note && <dd className="text-xs text-slate-500">{note}</dd>}
    </div>
  );
}

export default function MetricsPage() {
  const [hours, setHours] = useState(24);
  const m = useApi<Metrics>(`admin/metrics?hours=${hours}`);
  const data = m.data;

  const rows = (data?.series.points ?? []).map((p) => {
    const t = new Date(p.t);
    return {
      ...p,
      ok: p.requests - p.errors,
      label: data?.series.unit === "hour"
        ? t.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })
        : t.toLocaleDateString(undefined, { month: "short", day: "numeric" }),
    };
  });

  return (
    <>
      <PageHeader title="Metrics">
        <div role="group" aria-label="Time range" className="inline-flex rounded-md border border-slate-300 bg-white p-0.5">
          {RANGES.map((r) => (
            <button key={r.hours} type="button" aria-pressed={hours === r.hours} onClick={() => setHours(r.hours)}
              className={`rounded px-3 py-1.5 text-sm font-medium ${hours === r.hours ? "bg-indigo-600 text-white" : "text-slate-700 hover:bg-slate-100"}`}>
              {r.text}
            </button>
          ))}
        </div>
      </PageHeader>

      {m.loading && <Skeleton rows={4} label="Loading metrics" />}
      {m.error && <ErrorBanner message={m.error.message} onRetry={() => m.reload()} />}
      {data && (
        <>
          <dl className="mb-6 grid grid-cols-2 gap-3 lg:grid-cols-5">
            <Stat name="Requests" value={int(data.requests)} />
            <Stat name="Error rate" value={percent(data.error_rate)} note={`${data.errors} errors`} />
            <Stat name="Latency p95" value={ms(data.latency_ms.p95)} note={`p50 ${ms(data.latency_ms.p50)}`} />
            <Stat name="Cost" value={data.requests_without_price ? `${usd(data.cost_usd)} + unknown` : usd(data.cost_usd)}
              note={data.requests_without_price ? `${data.requests_without_price} requests with unknown price` : `${int(data.tokens.input + data.tokens.output)} tokens`} />
            <Stat name="Helpful" value={percent(data.feedback.up_rate)} note={`👍 ${data.feedback.up} · 👎 ${data.feedback.down}`} />
          </dl>

          {data.requests === 0 && data.feedback.up + data.feedback.down === 0 ? (
            <Empty title="No traffic in this period">Chat as a customer, then come back.</Empty>
          ) : (
            <div className="grid gap-4 xl:grid-cols-2">
              <BarSeriesChart title="Requests and errors" rows={rows} stacked format={(v) => int(v)}
                series={[{ key: "ok", name: "Answered", color: SERIES_1 }, { key: "errors", name: "Errors", color: SERIES_2 }]} />
              <LineSeriesChart title="Latency" rows={rows} format={(v) => ms(v)}
                series={[{ key: "p50_ms", name: "p50", color: SERIES_1 }, { key: "p95_ms", name: "p95", color: SERIES_2 }]} />
              <BarSeriesChart title="Cost (USD)" rows={rows} format={(v) => usd(v)}
                note={data.requests_without_price ? `Leaves out ${data.requests_without_price} requests whose model has no known price.` : undefined}
                series={[{ key: "cost_usd", name: "Cost", color: SERIES_1 }]} />
              <BarSeriesChart title="Feedback" rows={rows} stacked format={(v) => int(v)}
                series={[{ key: "thumbs_up", name: "👍 Helpful", color: SERIES_1 }, { key: "thumbs_down", name: "👎 Not helpful", color: SERIES_2 }]} />
            </div>
          )}

          <h2 className="mb-2 mt-8 text-lg font-semibold">By route</h2>
          {data.by_route.length === 0 ? <p className="text-sm text-slate-600">No requests in this period.</p> : (
            <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
              <table className="table">
                <thead><tr><th scope="col">Route</th><th scope="col">Model</th><th scope="col">Requests</th><th scope="col">Errors</th>
                  <th scope="col">p50</th><th scope="col">Tokens</th><th scope="col">Cost</th></tr></thead>
                <tbody>
                  {data.by_route.map((r) => (
                    <tr key={`${r.route}-${r.model}`}><td>{r.route}</td><td>{r.model}</td><td>{int(r.requests)}</td><td>{int(r.errors)}</td>
                      <td>{ms(r.p50_ms === null ? null : Math.round(r.p50_ms))}</td><td>{int(r.tokens)}</td><td>{usd(r.cost_usd)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <h2 className="mb-2 mt-8 text-lg font-semibold">Recent errors</h2>
          {data.recent.filter((r) => r.error).length === 0 ? <p className="text-sm text-slate-600">No errors among the latest 20 requests.</p> : (
            <ul className="space-y-2">
              {data.recent.filter((r) => r.error).map((r) => (
                <li key={r.id} className="card text-sm">
                  <span className="font-medium">{timeAgo(r.created_at)}</span> · {r.customer_id} · {label(r.outcome)}
                  <p className="mt-1 font-mono text-xs text-rose-800">{r.error}</p>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </>
  );
}
