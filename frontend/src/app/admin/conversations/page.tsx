"use client";
import Link from "next/link";
import { Empty, ErrorBanner, PageHeader, Skeleton } from "@/components/ui";
import { useApi } from "@/lib/api";
import { label, timeAgo, usd } from "@/lib/format";
import type { ConversationSummary } from "@/lib/types";

export default function ConversationsPage() {
  const list = useApi<ConversationSummary[]>("admin/conversations");
  return (
    <>
      <PageHeader title="Conversations">
        <button type="button" className="btn-secondary" onClick={() => list.reload()}>Refresh</button>
      </PageHeader>
      {list.loading && <Skeleton rows={4} label="Loading conversations" />}
      {list.error && <ErrorBanner message={list.error.message} onRetry={() => list.reload()} />}
      {list.data && list.data.length === 0 && <Empty title="No conversations yet">Customer chats appear here.</Empty>}
      {list.data && list.data.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
          <table className="table">
            <caption className="sr-only">Latest 100 conversations</caption>
            <thead>
              <tr><th scope="col">Customer</th><th scope="col">Last message</th><th scope="col">Turns</th>
                <th scope="col">Last outcome</th><th scope="col">Cost</th><th scope="col">Feedback</th></tr>
            </thead>
            <tbody>
              {list.data.map((c) => (
                <tr key={c.id}>
                  <td><Link className="link" href={`/admin/conversations/${c.id}`}>{c.customer_name}</Link></td>
                  <td className="whitespace-nowrap text-slate-600">{timeAgo(c.last_message_at ?? c.created_at)}</td>
                  <td>{c.turns}</td>
                  <td>{label(c.last_outcome)}</td>
                  <td>{usd(c.cost_usd)}</td>
                  <td className="whitespace-nowrap">
                    <span aria-label={`${c.thumbs_up} helpful`}>👍 {c.thumbs_up}</span>{" "}
                    <span aria-label={`${c.thumbs_down} not helpful`}>👎 {c.thumbs_down}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
