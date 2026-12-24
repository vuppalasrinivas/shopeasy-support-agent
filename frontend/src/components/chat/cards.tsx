import { StatusBadge } from "@/components/ui";
import type { Card, MyRequests } from "@/lib/types";

// Cards come from the agent's tool results, not from the model's text. A refund card shows
// the live status from the requests panel when it has one, so an approval shows up here too.
export default function Cards({ cards, requests }: { cards: Card[]; requests: MyRequests | undefined }) {
  if (cards.length === 0) return null;
  return (
    <div className="mt-3 space-y-2">
      {cards.map((card, i) => {
        if (card.type === "order") {
          return (
            <section key={i} aria-label={`Order ${card.order_id}`} className="rounded-md border border-slate-200 bg-slate-50 p-3 text-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold">Order {card.order_id}</span>
                <StatusBadge status={card.status} />
              </div>
              <ul className="mt-2 space-y-0.5 text-slate-700">
                {card.items.map((item) => (
                  <li key={item.name}>{item.quantity}× {item.name} <span className="text-slate-500">${item.unit_price}</span></li>
                ))}
              </ul>
              <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-0.5 text-xs text-slate-600 sm:grid-cols-4">
                <div><dt className="inline">Placed: </dt><dd className="inline">{card.placed_on ?? "—"}</dd></div>
                <div><dt className="inline">Shipped: </dt><dd className="inline">{card.shipped_on ?? "—"}</dd></div>
                <div><dt className="inline">Delivered: </dt><dd className="inline">{card.delivered_on ?? "—"}</dd></div>
                <div><dt className="inline">Total: </dt><dd className="inline">${card.order_total}</dd></div>
              </dl>
              {card.tracking_number && <p className="mt-1 text-xs text-slate-600">Tracking: {card.tracking_number}</p>}
            </section>
          );
        }
        if (card.type === "ticket") {
          const live = requests?.tickets.find((t) => t.ref === card.ticket_id);
          return (
            <section key={i} aria-label={`Ticket ${card.ticket_id}`} className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-slate-200 bg-slate-50 p-3 text-sm">
              <span><span className="font-semibold">Ticket {card.ticket_id}</span>{card.subject && <> · {card.subject}</>}</span>
              <StatusBadge status={live?.status ?? card.status} />
            </section>
          );
        }
        const live = requests?.refunds.find((r) => r.ref === card.refund_request_id);
        const status = live?.status ?? card.status;
        return (
          <section key={i} aria-label={`Refund request ${card.refund_request_id}`}
            className={`rounded-md border p-3 text-sm ${status === "pending_approval" ? "border-amber-300 bg-amber-50" : "border-slate-200 bg-slate-50"}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold">Refund {card.refund_request_id}</span>
              <StatusBadge status={status} />
            </div>
            <p className="mt-1 text-slate-700">
              {card.order_id && <>Order {card.order_id} · </>}{card.amount && <>${card.amount}</>}
            </p>
            {status === "pending_approval" && (
              <p className="mt-1 text-xs text-amber-900">A ShopEasy team member reviews every refund. No money moves until it is approved.</p>
            )}
          </section>
        );
      })}
    </div>
  );
}
