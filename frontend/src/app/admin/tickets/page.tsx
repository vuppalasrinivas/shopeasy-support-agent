"use client";
import Link from "next/link";
import { useState } from "react";
import { Empty, ErrorBanner, PageHeader, Skeleton, StatusBadge, UrgencyBadge } from "@/components/ui";
import { useApi } from "@/lib/api";
import { label, timeAgo } from "@/lib/format";
import type { Ticket } from "@/lib/types";

const TOPICS = ["order", "shipping", "returns", "billing", "product", "account", "other"];
const URGENCIES = ["high", "medium", "low"];
const STATUSES = ["open", "closed"];

function Filter({ id, name, value, options, onChange }: {
  id: string; name: string; value: string; options: string[]; onChange: (v: string) => void;
}) {
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-xs font-medium text-slate-600">{name}</label>
      <select id={id} className="input w-36" value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">All</option>
        {options.map((o) => <option key={o} value={o}>{label(o)}</option>)}
      </select>
    </div>
  );
}

export default function TicketsPage() {
  const [topic, setTopic] = useState("");
  const [urgency, setUrgency] = useState("");
  const [status, setStatus] = useState("open");
  const query = new URLSearchParams(Object.entries({ topic, urgency, status }).filter(([, v]) => v)).toString();
  const tickets = useApi<Ticket[]>(`admin/tickets${query ? `?${query}` : ""}`);

  return (
    <>
      <PageHeader title="Tickets" />
      <div className="mb-4 flex flex-wrap gap-3" role="group" aria-label="Filters">
        <Filter id="topic" name="Topic" value={topic} options={TOPICS} onChange={setTopic} />
        <Filter id="urgency" name="Urgency" value={urgency} options={URGENCIES} onChange={setUrgency} />
        <Filter id="status" name="Status" value={status} options={STATUSES} onChange={setStatus} />
      </div>

      {tickets.loading && <Skeleton rows={3} label="Loading tickets" />}
      {tickets.error && <ErrorBanner message={tickets.error.message} onRetry={() => tickets.reload()} />}
      {tickets.data && tickets.data.length === 0 && <Empty title="No tickets match these filters" />}

      {tickets.data && tickets.data.length > 0 && (
        <>
          <p className="mb-2 text-sm text-slate-600" aria-live="polite">{tickets.data.length} ticket{tickets.data.length === 1 ? "" : "s"}</p>
          {/* Table on wider screens, stacked cards on phones. */}
          <div className="hidden overflow-x-auto rounded-lg border border-slate-200 bg-white md:block">
            <table className="table">
              <caption className="sr-only">Support tickets</caption>
              <thead>
                <tr><th scope="col">Ticket</th><th scope="col">Customer</th><th scope="col">Subject</th><th scope="col">Topic</th>
                  <th scope="col">Urgency</th><th scope="col">Status</th><th scope="col">Created</th></tr>
              </thead>
              <tbody>
                {tickets.data.map((t) => (
                  <tr key={t.id}>
                    <td className="whitespace-nowrap font-medium">
                      {t.conversation_id ? <Link className="link" href={`/admin/conversations/${t.conversation_id}`}>{t.ref}</Link> : t.ref}
                    </td>
                    <td>{t.customer_name}</td>
                    <td><span className="font-medium">{t.subject}</span><p className="text-xs text-slate-600">{t.description}</p></td>
                    <td>{label(t.topic)}</td>
                    <td><UrgencyBadge urgency={t.urgency} /></td>
                    <td><StatusBadge status={t.status} /></td>
                    <td className="whitespace-nowrap text-slate-600">{timeAgo(t.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="space-y-3 md:hidden">
            {tickets.data.map((t) => (
              <li key={t.id} className="card text-sm">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold">{t.ref}</span><StatusBadge status={t.status} />
                </div>
                <p className="mt-1 font-medium">{t.subject}</p>
                <p className="text-slate-600">{t.customer_name} · {label(t.topic)} · {timeAgo(t.created_at)}</p>
                <div className="mt-2 flex items-center justify-between">
                  <UrgencyBadge urgency={t.urgency} />
                  {t.conversation_id && <Link className="link" href={`/admin/conversations/${t.conversation_id}`}>Conversation</Link>}
                </div>
              </li>
            ))}
          </ul>
        </>
      )}
    </>
  );
}
