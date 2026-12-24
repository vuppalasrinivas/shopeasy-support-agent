"use client";
import Link from "next/link";
import { use } from "react";
import { Badge, ErrorBanner, PageHeader, Skeleton } from "@/components/ui";
import { useApi } from "@/lib/api";
import { dateTime, label, ms, usd } from "@/lib/format";
import type { ConversationDetail, LlmCall, Step } from "@/lib/types";

function CallMeta({ call }: { call: LlmCall | null }) {
  if (!call) return null;
  return (
    <span className="text-xs text-slate-600">
      {call.model} ({call.tier}) · {ms(call.latency_ms)} · {call.input_tokens.toLocaleString()} in / {call.output_tokens.toLocaleString()} out · {usd(call.cost_usd)}
      {call.error && <span className="text-rose-700"> · {call.error}</span>}
    </span>
  );
}

function Json({ value }: { value: unknown }) {
  return (
    <pre className="mt-1 max-h-64 overflow-auto rounded bg-slate-900 p-2 text-xs text-slate-100">
      {typeof value === "string" ? value : JSON.stringify(value, null, 2)}
    </pre>
  );
}

function StepRow({ step }: { step: Step }) {
  switch (step.kind) {
    case "classify":
      return (
        <>
          <p><span className="font-medium">Classifier</span>{" "}
            {step.result ? <>topic <b>{step.result.topic}</b>, urgency <b>{step.result.urgency}</b>{!step.result.valid && <Badge tone="warn">fallback</Badge>}</> : "—"}</p>
          {step.calls.map((c, i) => <div key={i}><CallMeta call={c} /></div>)}
        </>
      );
    case "retrieve":
      return <p><span className="font-medium">Sources attached</span>{" "}{step.sources.length ? step.sources.map((s, i) => `[${i + 1}] ${s}`).join(" · ") : "none above the threshold"}</p>;
    case "route":
      return <p><span className="font-medium">Route</span> {step.tier} model {step.model}{step.reason && <span className="text-slate-600"> — {step.reason}</span>}</p>;
    case "llm":
      return (
        <>
          <p><span className="font-medium">LLM call</span> <CallMeta call={step.call} /></p>
          {step.text && <p className="mt-1 whitespace-pre-wrap rounded bg-slate-50 p-2">{step.text}</p>}
          {step.tool_calls.map((t, i) => <p key={i} className="mt-1 text-slate-700">→ asks for <code className="font-mono">{t.name}</code></p>)}
        </>
      );
    case "tool":
      return (
        <>
          <p><span className="font-medium">Tool</span> <code className="font-mono">{step.name}</code>{" "}
            <Badge tone={step.ok ? "good" : "bad"}>{step.ok ? "ok" : "error"}</Badge></p>
          <details className="mt-1"><summary className="cursor-pointer text-xs text-slate-600">Input and result</summary>
            <Json value={step.input} /><Json value={step.result} /></details>
        </>
      );
  }
}

export default function ConversationPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const convo = useApi<ConversationDetail>(`admin/conversations/${encodeURIComponent(id)}`);

  return (
    <>
      <Link href="/admin/conversations" className="link text-sm">← All conversations</Link>
      <PageHeader title={convo.data ? `Conversation with ${convo.data.customer_name}` : "Conversation"} />
      {convo.loading && <Skeleton rows={3} label="Loading conversation" />}
      {convo.error && <ErrorBanner message={convo.error.message} onRetry={() => convo.reload()} />}
      {convo.data && convo.data.turns.length === 0 && <p className="text-sm text-slate-600">This conversation has no messages.</p>}
      <ol className="space-y-6">
        {convo.data?.turns.map((turn, n) => (
          <li key={turn.message_id} className="card">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="font-semibold">Turn {n + 1}: “{turn.text}”</h2>
              <span className="text-xs text-slate-500">{dateTime(turn.created_at)}</span>
            </div>
            {turn.request && (
              <p className="mt-1 text-xs text-slate-600">
                {label(turn.request.outcome)} · {ms(turn.request.latency_ms)} total ·{" "}
                {(turn.request.input_tokens + turn.request.output_tokens).toLocaleString()} tokens · {usd(turn.request.cost_usd)}
              </p>
            )}
            <ol className="mt-3 space-y-2 border-l-2 border-slate-200 pl-4 text-sm">
              {turn.steps.map((step, i) => <li key={i}><StepRow step={step} /></li>)}
              {turn.answer && (
                <li>
                  <p className="font-medium">Answer shown to the customer{" "}
                    {turn.answer.feedback === 1 && <Badge tone="good">👍 helpful</Badge>}
                    {turn.answer.feedback === -1 && <Badge tone="bad">👎 not helpful</Badge>}</p>
                  <p className="mt-1 whitespace-pre-wrap rounded bg-indigo-50 p-2">{turn.answer.text}</p>
                </li>
              )}
            </ol>
          </li>
        ))}
      </ol>
    </>
  );
}
