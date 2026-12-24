// Small shared pieces: status badges and the loading / empty / error states.
import type { ReactNode } from "react";

const TONES = {
  neutral: "bg-slate-100 text-slate-700 ring-slate-300",
  info: "bg-sky-50 text-sky-800 ring-sky-300",
  warn: "bg-amber-50 text-amber-900 ring-amber-300",
  good: "bg-emerald-50 text-emerald-800 ring-emerald-300",
  bad: "bg-rose-50 text-rose-800 ring-rose-300",
} as const;
export type Tone = keyof typeof TONES;

export function Badge({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${TONES[tone]}`}>
      {children}
    </span>
  );
}

// One wording for every status, so customers and admins see the same thing.
const STATUS: Record<string, { text: string; tone: Tone; icon?: string }> = {
  pending_approval: { text: "Waiting for approval", tone: "warn", icon: "⏳" },
  approved: { text: "Approved", tone: "good", icon: "✓" },
  rejected: { text: "Not approved", tone: "bad", icon: "✕" },
  open: { text: "Open", tone: "info" },
  closed: { text: "Closed", tone: "neutral" },
  processing: { text: "Processing", tone: "info" },
  shipped: { text: "Shipped", tone: "info" },
  delivered: { text: "Delivered", tone: "good" },
  cancelled: { text: "Cancelled", tone: "neutral" },
};

export function StatusBadge({ status }: { status: string }) {
  const s = STATUS[status] ?? { text: status, tone: "neutral" as Tone };
  return (
    <Badge tone={s.tone}>
      {s.icon && <span aria-hidden="true">{s.icon}</span>}
      {s.text}
    </Badge>
  );
}

export function UrgencyBadge({ urgency }: { urgency: string | null }) {
  if (!urgency) return <Badge>—</Badge>;
  const tone: Tone = urgency === "high" ? "bad" : urgency === "medium" ? "warn" : "neutral";
  return <Badge tone={tone}>{urgency}</Badge>;
}

export function Skeleton({ rows = 3, label = "Loading" }: { rows?: number; label?: string }) {
  return (
    <div role="status" aria-live="polite" className="space-y-3">
      <span className="sr-only">{label}…</span>
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="h-16 animate-pulse rounded-lg bg-slate-200/70 motion-reduce:animate-none" />
      ))}
    </div>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-900">
      <span>{message}</span>
      {onRetry && (
        <button type="button" onClick={onRetry} className="btn-secondary">
          Try again
        </button>
      )}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-slate-300 bg-white px-6 py-10 text-center">
      <p className="font-medium text-slate-800">{title}</p>
      {children && <div className="mt-1 text-sm text-slate-600">{children}</div>}
    </div>
  );
}

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
      <h1 className="text-2xl font-semibold text-slate-900">{title}</h1>
      {children}
    </div>
  );
}
