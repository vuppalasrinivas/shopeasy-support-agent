"use client";
import { useEffect, useRef, useState } from "react";
import { ApiError, chatStream, useApi } from "@/lib/api";
import type { ChatEvent, Citation, MyRequests } from "@/lib/types";
import Message, { type Item } from "./message";
import RequestsPanel from "./requests-panel";
import SourceDialog from "./source-dialog";

const SUGGESTIONS: Record<string, string[]> = {
  "CUST-001": ["Where is my order ORD-10004?", "I'd like a refund for ORD-10001, the headphones stopped working.",
    "How long do I have to return an item?"],
  "CUST-002": ["Where is my order ORD-10002?", "Can I get a refund for ORD-10006?", "Do you ship internationally?"],
};
const DEFAULT_SUGGESTIONS = ["How long do I have to return an item?", "How do I track my order?"];
const REFRESH_MS = 15_000;

let counter = 0;
const nextId = () => `m${++counter}`;

export default function ChatApp({ firstName, customerId }: { firstName: string; customerId: string }) {
  const [items, setItems] = useState<Item[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [source, setSource] = useState<Citation | null>(null);
  const requests = useApi<MyRequests>("me/requests");
  const { reload } = requests;
  const bottom = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  // Keep refund and ticket statuses fresh: every 15 s, and when the tab is shown again.
  useEffect(() => {
    const timer = setInterval(() => { if (!document.hidden) void reload(true); }, REFRESH_MS);
    const onVisible = () => { if (!document.hidden) void reload(true); };
    document.addEventListener("visibilitychange", onVisible);
    return () => { clearInterval(timer); document.removeEventListener("visibilitychange", onVisible); };
  }, [reload]);

  useEffect(() => { bottom.current?.scrollIntoView({ block: "end" }); }, [items]);

  function update(id: string, change: (item: Item) => Item) {
    setItems((all) => all.map((item) => (item.id === id ? change(item) : item)));
  }

  function apply(id: string, event: ChatEvent) {
    switch (event.type) {
      case "status": return update(id, (m) => ({ ...m, status: event.text }));
      case "step": return update(id, (m) => ({ ...m, text: "" })); // earlier text was a draft
      case "delta": return update(id, (m) => ({ ...m, text: m.text + event.text }));
      case "error": return update(id, (m) => ({ ...m, pending: false, error: event.detail }));
      case "done":
        setConversationId(event.conversation_id);
        if (event.cards.length > 0) void reload(true);
        return update(id, (m) => ({ ...m, pending: false, text: event.reply, done: event }));
    }
  }

  async function send(text: string) {
    const message = text.trim();
    if (!message || busy) return;
    const replyId = nextId();
    setItems((all) => [...all, { id: nextId(), role: "user", text: message },
      { id: replyId, role: "assistant", text: "", pending: true, status: "Sending" }]);
    setInput("");
    setBusy(true);
    try {
      for await (const event of chatStream(message, conversationId)) apply(replyId, event);
      update(replyId, (m) => (m.pending ? { ...m, pending: false, error: m.error ?? "The reply was cut off. Please try again." } : m));
    } catch (e) {
      update(replyId, (m) => ({ ...m, pending: false, error: e instanceof ApiError ? e.message : "Something went wrong." }));
    } finally {
      setBusy(false);
      inputRef.current?.focus();
    }
  }

  function newConversation() {
    setItems([]);
    setConversationId(null);
    inputRef.current?.focus();
  }

  const pendingCount = requests.data?.refunds.filter((r) => r.status === "pending_approval").length ?? 0;
  const panel = <RequestsPanel data={requests.data} error={requests.error} loading={requests.loading} onRetry={() => reload()} />;

  return (
    <div className="mx-auto grid max-w-7xl gap-4 px-4 py-4 lg:grid-cols-[1fr_20rem]">
      <main id="main" className="flex h-[calc(100dvh-5.5rem)] min-h-[28rem] flex-col rounded-lg border border-slate-200 bg-slate-100/60">
        <div className="flex items-center justify-between gap-2 border-b border-slate-200 bg-white px-4 py-2 rounded-t-lg">
          <h1 className="font-semibold">Chat with support</h1>
          <button type="button" className="btn-secondary min-h-9 px-3 py-1" onClick={newConversation} disabled={busy || items.length === 0}>
            New conversation
          </button>
        </div>

        <details className="border-b border-slate-200 bg-white px-4 py-2 lg:hidden">
          <summary className="cursor-pointer text-sm font-medium">
            Your requests{pendingCount > 0 && ` (${pendingCount} waiting for approval)`}
          </summary>
          <div className="mt-2 max-h-64 overflow-y-auto">{panel}</div>
        </details>

        <div className="flex-1 overflow-y-auto px-3 py-4 sm:px-4">
          {items.length === 0 ? (
            <div className="mx-auto max-w-md py-8 text-center">
              <p className="text-lg font-medium">Hi {firstName}, how can we help?</p>
              <p className="mt-1 text-sm text-slate-600">Ask about an order, a refund, or our policies.</p>
              <div className="mt-4 flex flex-col gap-2">
                {(SUGGESTIONS[customerId] ?? DEFAULT_SUGGESTIONS).map((s) => (
                  <button key={s} type="button" className="btn-secondary justify-start text-left" onClick={() => send(s)}>{s}</button>
                ))}
              </div>
            </div>
          ) : (
            <ol role="log" aria-label="Conversation" className="space-y-4">
              {items.map((item) => <Message key={item.id} item={item} requests={requests.data} onOpenSource={setSource} />)}
            </ol>
          )}
          <div ref={bottom} />
        </div>

        <form className="flex items-end gap-2 border-t border-slate-200 bg-white p-3 rounded-b-lg"
          onSubmit={(e) => { e.preventDefault(); void send(input); }}>
          <label htmlFor="message" className="sr-only">Your message</label>
          <textarea id="message" ref={inputRef} rows={1} maxLength={2000} value={input} disabled={busy}
            placeholder="Type your message…" className="input max-h-40 resize-none"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void send(input); } }} />
          <button type="submit" className="btn-primary" disabled={busy || !input.trim()}>
            {busy ? "Sending…" : "Send"}
          </button>
        </form>
      </main>

      <aside aria-labelledby="requests-title" className="hidden lg:block">
        <h2 id="requests-title" className="mb-3 font-semibold">Your requests</h2>
        {panel}
        <p className="mt-3 text-xs text-slate-500">Updates every 15 seconds.</p>
      </aside>

      <SourceDialog source={source} onClose={() => setSource(null)} />
    </div>
  );
}
