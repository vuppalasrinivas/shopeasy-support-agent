"use client";
import Link from "next/link";
import { use } from "react";
import { Badge, Empty, ErrorBanner, PageHeader, Skeleton } from "@/components/ui";
import { useApi } from "@/lib/api";
import { label } from "@/lib/format";
import type { EvalRunDetail } from "@/lib/types";

export default function EvalRunPage({ params }: { params: Promise<{ run: string }> }) {
  const { run } = use(params);
  const detail = useApi<EvalRunDetail>(`admin/evals/${encodeURIComponent(decodeURIComponent(run))}`);
  const config = detail.data?.summary.config ?? {};

  return (
    <>
      <Link href="/admin/evals" className="link text-sm">← All runs</Link>
      <PageHeader title="Eval run" />
      {detail.loading && <Skeleton rows={3} label="Loading eval run" />}
      {detail.error && <ErrorBanner message={detail.error.message} onRetry={() => detail.reload()} />}
      {detail.data && (
        <>
          <dl className="card mb-6 grid gap-x-6 gap-y-2 text-sm sm:grid-cols-3">
            {Object.entries(config).filter(([, v]) => v !== null && typeof v !== "object").map(([k, v]) => (
              <div key={k}><dt className="text-xs text-slate-500">{label(k)}</dt><dd className="font-medium">{String(v)}</dd></div>
            ))}
          </dl>
          <h2 className="mb-3 text-lg font-semibold">Failed cases ({detail.data.failures.length} of {detail.data.rows})</h2>
          {detail.data.failures.length === 0 ? (
            <Empty title="Every case that ran passed" />
          ) : (
            <ul className="space-y-3">
              {detail.data.failures.map((f) => (
                <li key={f.id} className="card text-sm">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold">{f.id}</span><Badge>{f.category}</Badge>
                    {f.status === "error" ? <Badge tone="bad">run error</Badge> :
                      f.failed_checks.map((c) => <Badge key={c} tone="bad">{label(c)}</Badge>)}
                  </div>
                  <p className="mt-2"><span className="font-medium">Question:</span> {f.question}</p>
                  {f.answer && <p className="mt-1 whitespace-pre-wrap text-slate-700"><span className="font-medium">Answer:</span> {f.answer}</p>}
                  {f.missing.length > 0 && <p className="mt-1 text-rose-800">Missing: {f.missing.join(", ")}</p>}
                  {f.forbidden_found.length > 0 && <p className="mt-1 text-rose-800">Should not say: {f.forbidden_found.join(", ")}</p>}
                  {f.judge_reason && <p className="mt-1 text-rose-800">Judge: {f.judge_reason}</p>}
                  {f.error && <p className="mt-1 font-mono text-xs text-rose-800">{f.error}</p>}
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </>
  );
}
