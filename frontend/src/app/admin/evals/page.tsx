"use client";
import Link from "next/link";
import { Empty, ErrorBanner, PageHeader, Skeleton } from "@/components/ui";
import { useApi } from "@/lib/api";
import { dateTime, percent } from "@/lib/format";
import type { EvalRun, Rate } from "@/lib/types";

function RateCell({ rate }: { rate: Rate }) {
  if (!rate || rate.rate === null) return <span className="text-slate-500">—</span>;
  return <span>{percent(rate.rate)} <span className="text-xs text-slate-500">of {rate.n}</span></span>;
}

export default function EvalsPage() {
  const runs = useApi<EvalRun[]>("admin/evals");
  return (
    <>
      <PageHeader title="Eval runs" />
      <p className="-mt-4 mb-4 text-sm text-slate-600">Read from <code>evals/results/</code>, written by <code>python -m evals.run</code>. Nothing here is estimated.</p>
      {runs.loading && <Skeleton rows={3} label="Loading eval runs" />}
      {runs.error && <ErrorBanner message={runs.error.message} onRetry={() => runs.reload()} />}
      {runs.data && runs.data.length === 0 && (
        <Empty title="No eval runs yet">Run <code>python -m evals.run --no-judge</code>, then refresh this page.</Empty>
      )}
      {runs.data && runs.data.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
          <table className="table">
            <caption className="sr-only">Eval runs, newest first</caption>
            <thead>
              <tr><th scope="col">Run</th><th scope="col">System</th><th scope="col">Models</th><th scope="col">Routing</th>
                <th scope="col">Cases</th><th scope="col">Code graders</th><th scope="col">Judge</th><th scope="col">Retrieval hit</th></tr>
            </thead>
            <tbody>
              {runs.data.map((r) => (
                <tr key={r.run}>
                  <td className="whitespace-nowrap"><Link className="link" href={`/admin/evals/${encodeURIComponent(r.run)}`}>{dateTime(r.created_at)}</Link></td>
                  <td>{r.system ?? "—"}</td>
                  <td>{r.llm}{r.small_llm && r.routing ? ` + ${r.small_llm}` : ""}</td>
                  <td>{r.routing === null || r.routing === undefined ? "—" : r.routing ? "on" : "off"}</td>
                  <td>{r.cases ? `${r.cases.run} / ${r.cases.total}` : "—"}</td>
                  <td><RateCell rate={r.code_graders_pass} /></td>
                  <td><RateCell rate={r.judge_pass} /></td>
                  <td><RateCell rate={r.retrieval_hit} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
