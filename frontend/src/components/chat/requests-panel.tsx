import { ErrorBanner, Skeleton, StatusBadge } from "@/components/ui";
import type { ApiError } from "@/lib/api";
import { timeAgo } from "@/lib/format";
import type { MyRequests } from "@/lib/types";

export default function RequestsPanel({ data, error, loading, onRetry }: {
  data: MyRequests | undefined; error: ApiError | undefined; loading: boolean; onRetry: () => void;
}) {
  if (loading && !data) return <Skeleton rows={2} label="Loading your requests" />;
  if (error && !data) return <ErrorBanner message={error.message} onRetry={onRetry} />;
  if (!data || (data.refunds.length === 0 && data.tickets.length === 0)) {
    return <p className="text-sm text-slate-600">No refund requests or tickets yet. Ask in the chat and they&apos;ll show up here.</p>;
  }
  return (
    <ul className="space-y-2" aria-live="polite">
      {data.refunds.map((r) => (
        <li key={r.ref} className="rounded-md border border-slate-200 bg-white p-3 text-sm">
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium">Refund {r.ref}</span>
            <span className="text-xs text-slate-500">{timeAgo(r.created_at)}</span>
          </div>
          <p className="text-slate-700">Order {r.order_id} · ${r.amount}</p>
          <div className="mt-1"><StatusBadge status={r.status} /></div>
        </li>
      ))}
      {data.tickets.map((t) => (
        <li key={t.ref} className="rounded-md border border-slate-200 bg-white p-3 text-sm">
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium">Ticket {t.ref}</span>
            <span className="text-xs text-slate-500">{timeAgo(t.created_at)}</span>
          </div>
          <p className="text-slate-700">{t.subject}</p>
          <div className="mt-1"><StatusBadge status={t.status} /></div>
        </li>
      ))}
    </ul>
  );
}
