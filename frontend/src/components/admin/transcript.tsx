"use client";
import Link from "next/link";
import { useState } from "react";
import { ErrorBanner, Skeleton } from "@/components/ui";
import { useApi } from "@/lib/api";
import type { ConversationDetail } from "@/lib/types";

// What the customer and the assistant said, loaded only when opened.
export default function Transcript({ conversationId }: { conversationId: string }) {
  const [open, setOpen] = useState(false);
  const convo = useApi<ConversationDetail>(open ? `admin/conversations/${encodeURIComponent(conversationId)}` : null);

  return (
    <details onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)} className="rounded-md border border-slate-200">
      <summary className="cursor-pointer px-3 py-2 text-sm font-medium">Conversation</summary>
      <div className="border-t border-slate-200 px-3 py-3">
        {convo.loading && <Skeleton rows={2} label="Loading conversation" />}
        {convo.error && <ErrorBanner message={convo.error.message} onRetry={() => convo.reload()} />}
        {convo.data && (
          <>
            <ol className="space-y-2 text-sm">
              {convo.data.turns.map((turn) => (
                <li key={turn.message_id} className="space-y-1">
                  <p><span className="font-medium">Customer:</span> {turn.text}</p>
                  {turn.answer && <p className="text-slate-700"><span className="font-medium">Assistant:</span> {turn.answer.text}</p>}
                </li>
              ))}
            </ol>
            <Link href={`/admin/conversations/${conversationId}`} className="link mt-3 inline-block text-sm">
              See every LLM and tool call →
            </Link>
          </>
        )}
      </div>
    </details>
  );
}
