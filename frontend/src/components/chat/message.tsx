"use client";
import { useState } from "react";
import { post } from "@/lib/api";
import { ms } from "@/lib/format";
import type { ChatDone, Citation, MyRequests } from "@/lib/types";
import Cards from "./cards";

export type Item = {
  id: string;
  role: "user" | "assistant";
  text: string;
  status?: string; // what the agent is doing, while pending
  pending?: boolean;
  done?: ChatDone;
  error?: string;
};

const CITATION = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

// Turns "[1]" markers into buttons that open the source. Only citations the API checked
// against the retrieved sources become buttons.
function WithCitations({ text, citations, onOpen }: { text: string; citations: Citation[]; onOpen: (c: Citation) => void }) {
  const parts: React.ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    parts.push(text.slice(last, match.index));
    for (const n of match[1].split(",").map((x) => Number(x.trim()))) {
      const c = citations.find((x) => x.number === n);
      parts.push(c ? (
        <button key={`${match.index}-${n}`} type="button" onClick={() => onOpen(c)}
          className="mx-0.5 rounded bg-indigo-50 px-1 text-xs font-semibold text-indigo-700 ring-1 ring-indigo-200 hover:bg-indigo-100"
          aria-label={`Source ${n}: ${c.title}`}>
          [{n}]
        </button>
      ) : `[${n}]`);
    }
    last = (match.index ?? 0) + match[0].length;
  }
  parts.push(text.slice(last));
  return <>{parts}</>;
}

function Feedback({ messageId }: { messageId: number }) {
  const [rating, setRating] = useState(0);
  const [error, setError] = useState<string | null>(null);

  async function vote(value: 1 | -1) {
    const previous = rating;
    const next = rating === value ? 0 : value; // pressing the same thumb again removes the vote
    setRating(next);
    setError(null);
    try {
      await post("me/feedback", { message_id: messageId, rating: next });
    } catch (e) {
      setRating(previous);
      setError((e as Error).message);
    }
  }

  const style = (active: boolean) =>
    `rounded px-1.5 py-0.5 text-base ${active ? "bg-indigo-100 ring-1 ring-indigo-300" : "opacity-70 hover:opacity-100"}`;
  return (
    <span role="group" aria-label="Was this answer helpful?" className="inline-flex items-center gap-1">
      <button type="button" aria-label="Helpful" aria-pressed={rating === 1} className={style(rating === 1)} onClick={() => vote(1)}>👍</button>
      <button type="button" aria-label="Not helpful" aria-pressed={rating === -1} className={style(rating === -1)} onClick={() => vote(-1)}>👎</button>
      {error && <span role="alert" className="text-xs text-rose-700">{error}</span>}
    </span>
  );
}

export default function Message({ item, requests, onOpenSource }: {
  item: Item; requests: MyRequests | undefined; onOpenSource: (c: Citation) => void;
}) {
  if (item.role === "user") {
    return (
      <li className="flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2 text-white">
          <span className="sr-only">You said: </span>{item.text}
        </div>
      </li>
    );
  }

  const done = item.done;
  return (
    <li className="flex justify-start" aria-busy={item.pending ? true : undefined}>
      <div className="w-full max-w-[90%] rounded-2xl rounded-bl-sm border border-slate-200 bg-white px-4 py-3 shadow-sm">
        <span className="sr-only">Support assistant said: </span>
        {item.pending && item.status && (
          <p className="mb-1 flex items-center gap-2 text-xs text-slate-600">
            <span className="size-2 animate-pulse rounded-full bg-indigo-500 motion-reduce:animate-none" aria-hidden="true" />
            {item.status}…
          </p>
        )}
        {item.error ? (
          <p role="alert" className="text-sm text-rose-800">{item.error}</p>
        ) : (
          <p className="whitespace-pre-wrap leading-relaxed">
            {done ? <WithCitations text={item.text} citations={done.citations} onOpen={onOpenSource} /> : item.text}
          </p>
        )}
        {done && <Cards cards={done.cards} requests={requests} />}
        {done && (
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500">
            {done.message_id !== null && <Feedback messageId={done.message_id} />}
            <span>
              {done.route.tier ? `${done.route.tier} model` : null}
              {done.route.tier ? " · " : null}{ms(done.latency_ms)}
              {" · "}{(done.usage.input_tokens + done.usage.output_tokens).toLocaleString()} tokens
            </span>
          </div>
        )}
      </div>
    </li>
  );
}
