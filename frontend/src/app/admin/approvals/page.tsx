"use client";
import { useState } from "react";
import Transcript from "@/components/admin/transcript";
import { Empty, ErrorBanner, PageHeader, Skeleton, StatusBadge } from "@/components/ui";
import { post, useApi } from "@/lib/api";
import { dateTime, timeAgo } from "@/lib/format";
import type { AdminRefund } from "@/lib/types";

const TABS = [
  { key: "pending", label: "Pending" },
  { key: "decided", label: "Decided" },
] as const;

export default function ApprovalsPage() {
  const [tab, setTab] = useState<"pending" | "decided">("pending");
  const refunds = useApi<AdminRefund[]>(`admin/refunds?status=${tab === "pending" ? "pending_approval" : ""}`);
  const shown = refunds.data?.filter((r) => (tab === "pending") === (r.status === "pending_approval"));
  const [busy, setBusy] = useState<number | null>(null);
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);

  async function decide(r: AdminRefund, approve: boolean) {
    setBusy(r.id);
    setNotice(null);
    try {
      await post(`admin/refunds/${r.id}/decision`, { approve });
      setNotice({ ok: true, text: `Refund #${r.id} for ${r.customer_name} was ${approve ? "approved" : "rejected"}.` });
    } catch (e) {
      setNotice({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(null);
      void refunds.reload(true);
    }
  }

  return (
    <>
      <PageHeader title="Refund approvals">
        <div role="group" aria-label="Show" className="inline-flex rounded-md border border-slate-300 bg-white p-0.5">
          {TABS.map((t) => (
            <button key={t.key} type="button" aria-pressed={tab === t.key} onClick={() => setTab(t.key)}
              className={`rounded px-3 py-1.5 text-sm font-medium ${tab === t.key ? "bg-indigo-600 text-white" : "text-slate-700 hover:bg-slate-100"}`}>
              {t.label}
            </button>
          ))}
        </div>
      </PageHeader>

      <div aria-live="polite">
        {notice && (
          <p role={notice.ok ? "status" : "alert"}
            className={`mb-4 rounded-md px-4 py-2 text-sm ${notice.ok ? "bg-emerald-50 text-emerald-900" : "bg-rose-50 text-rose-900"}`}>
            {notice.text}
          </p>
        )}
      </div>

      {refunds.loading && <Skeleton rows={2} label="Loading refund requests" />}
      {refunds.error && <ErrorBanner message={refunds.error.message} onRetry={() => refunds.reload()} />}
      {shown && shown.length === 0 && (
        <Empty title={tab === "pending" ? "No refunds waiting for approval" : "No decided refunds yet"}>
          New requests from the chat appear here.
        </Empty>
      )}

      <ul className="space-y-4">
        {shown?.map((r) => (
          <li key={r.id} className="card">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h2 className="font-semibold">Refund #{r.id} · {r.customer_name}</h2>
                <p className="text-sm text-slate-600">
                  Order {r.order_id} · <span className="font-medium text-slate-900">${r.amount}</span> · requested {timeAgo(r.created_at)}
                </p>
              </div>
              <StatusBadge status={r.status} />
            </div>

            <p className="mt-3 text-sm"><span className="font-medium">Reason:</span> “{r.reason}”</p>

            {r.order && (
              <div className="mt-3 rounded-md bg-slate-50 p-3 text-sm">
                <p>
                  <span className="font-medium">Order:</span> {r.order.status}
                  {r.order.delivered_on && <> on {r.order.delivered_on}</>} · placed {r.order.placed_on} · total ${r.order.order_total}
                </p>
                <ul className="mt-1 text-slate-700">
                  {r.order.items.map((i) => <li key={i.name}>{i.quantity}× {i.name} (${i.unit_price})</li>)}
                </ul>
              </div>
            )}

            {r.conversation_id && <div className="mt-3"><Transcript conversationId={r.conversation_id} /></div>}

            {r.status === "pending_approval" ? (
              <div className="mt-4 flex flex-wrap items-center gap-2">
                <button type="button" className="btn-primary" disabled={busy !== null} onClick={() => decide(r, true)}>
                  {busy === r.id ? "Saving…" : "Approve"}
                </button>
                <button type="button" className="btn-danger" disabled={busy !== null} onClick={() => decide(r, false)}>
                  Reject
                </button>
                <span className="text-xs text-slate-500">Recorded under your name. A decision can&apos;t be changed.</span>
              </div>
            ) : (
              <p className="mt-3 text-xs text-slate-600">Decided by {r.decided_by} · {dateTime(r.decided_at)}</p>
            )}
          </li>
        ))}
      </ul>
    </>
  );
}
