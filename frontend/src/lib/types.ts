export type User = {
  id: number;
  email: string;
  name: string;
  role: "customer" | "admin";
  customer_id: string | null;
};

export type Citation = { number: number; chunk_id: string; title: string; text: string };

export type OrderCard = {
  type: "order";
  order_id: string;
  status: string;
  placed_on: string | null;
  shipped_on: string | null;
  delivered_on: string | null;
  tracking_number: string | null;
  items: { name: string; quantity: number; unit_price: string }[];
  order_total: string;
};
export type TicketCard = { type: "ticket"; ticket_id: string; status: string; subject?: string; category?: string };
export type RefundCard = {
  type: "refund";
  refund_request_id: string;
  order_id?: string;
  status: string;
  amount?: string;
};
export type Card = OrderCard | TicketCard | RefundCard;

export type Usage = { input_tokens: number; output_tokens: number; cost_usd: number | null };

export type ChatDone = {
  conversation_id: string;
  message_id: number | null;
  reply: string;
  outcome: string;
  citations: Citation[];
  cards: Card[];
  route: { tier?: string; model?: string; reason?: string };
  latency_ms: number;
  usage: Usage;
};

export type ChatEvent =
  | { type: "status"; text: string }
  | { type: "step" }
  | { type: "delta"; text: string }
  | ({ type: "done" } & ChatDone)
  | { type: "error"; status: number; detail: string };

export type MyRefund = {
  id: number;
  ref: string;
  order_id: string;
  amount: string;
  status: string;
  created_at: string;
  decided_at: string | null;
};
export type MyTicket = {
  id: number;
  ref: string;
  subject: string;
  category: string;
  order_id: string | null;
  status: string;
  created_at: string;
};
export type MyRequests = { refunds: MyRefund[]; tickets: MyTicket[] };

export type Order = {
  order_id: string;
  status: string;
  placed_on: string | null;
  delivered_on: string | null;
  items: { name: string; quantity: number; unit_price: string }[];
  items_total: string;
  order_total: string;
};

export type AdminRefund = {
  id: number;
  order_id: string;
  customer_id: string;
  customer_name: string;
  amount: string;
  reason: string;
  status: string;
  created_at: string;
  decided_by: string | null;
  decided_at: string | null;
  conversation_id: string | null;
  order: Order | null;
};

export type Ticket = {
  id: number;
  ref: string;
  customer_id: string;
  customer_name: string;
  order_id: string | null;
  topic: string;
  urgency: string | null;
  status: string;
  subject: string;
  description: string;
  conversation_id: string | null;
  created_at: string;
};

export type ConversationSummary = {
  id: string;
  customer_id: string;
  customer_name: string;
  created_at: string;
  last_message_at: string | null;
  turns: number;
  last_outcome: string | null;
  cost_usd: number | null;
  thumbs_up: number;
  thumbs_down: number;
};

export type LlmCall = {
  kind: string;
  tier: string;
  model: string;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number | null;
  error: string | null;
};

export type Step =
  | { kind: "classify"; result: { topic: string; urgency: string; valid: boolean } | null; calls: LlmCall[] }
  | { kind: "retrieve"; sources: string[] }
  | { kind: "route"; tier: string | null; model: string | null; reason: string | null }
  | { kind: "llm"; call: LlmCall | null; text: string; tool_calls: { name: string; input: unknown }[] }
  | { kind: "tool"; name: string; input: unknown; ok: boolean; result: unknown };

export type Turn = {
  message_id: number;
  text: string | null;
  created_at: string;
  request: {
    route: string | null;
    model: string | null;
    outcome: string | null;
    latency_ms: number;
    input_tokens: number;
    output_tokens: number;
    cost_usd: number | null;
    error: string | null;
  } | null;
  steps: Step[];
  answer: { message_id: number; text: string; feedback: number | null } | null;
};

export type ConversationDetail = {
  id: string;
  customer_id: string;
  customer_name: string;
  created_at: string;
  turns: Turn[];
};

export type SeriesPoint = {
  t: string;
  requests: number;
  errors: number;
  p50_ms: number | null;
  p95_ms: number | null;
  cost_usd: number;
  thumbs_up: number;
  thumbs_down: number;
};

export type Metrics = {
  hours: number;
  requests: number;
  errors: number;
  error_rate: number | null;
  latency_ms: { p50: number | null; p95: number | null };
  tokens: { input: number; output: number };
  cost_usd: number;
  requests_without_price: number;
  feedback: { up: number; down: number; up_rate: number | null };
  series: { unit: "hour" | "day"; points: SeriesPoint[] };
  by_route: { route: string; model: string; requests: number; errors: number; p50_ms: number | null; tokens: number; cost_usd: number | null }[];
  recent: { id: number; created_at: string; customer_id: string; route: string | null; model: string | null; outcome: string | null; latency_ms: number; tokens: number; cost_usd: number | null; error: string | null }[];
};

export type Rate = { rate: number | null; n: number } | null | undefined;

export type EvalRun = {
  run: string;
  created_at: string | null;
  system: string | null;
  llm: string | null;
  small_llm: string | null;
  routing: boolean | null;
  judge: string | null;
  cases: { total: number; run: number; pending?: number; errors?: number } | null;
  code_graders_pass: Rate;
  judge_pass: Rate;
  retrieval_hit: Rate;
  latency_s: { p50: number | null; p95: number | null } | null;
  usage: Usage | null;
};

export type EvalFailure = {
  id: string;
  category: string;
  question: string;
  status: string;
  outcome: string | null;
  answer: string | null;
  error: string | null;
  failed_checks: string[];
  missing: string[];
  forbidden_found: string[];
  judge_reason: string | null;
};

export type EvalRunDetail = { run: string; summary: Record<string, unknown> & { config?: Record<string, unknown> }; rows: number; failures: EvalFailure[] };
