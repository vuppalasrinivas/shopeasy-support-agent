"""Admin: approve or reject refund requests, and watch latency, tokens, cost and errors."""

import streamlit as st

from api_client import ApiError
from client import get_client


def refunds_tab() -> None:
    reviewer = st.text_input("Your name (recorded with each decision)", key="reviewer").strip()
    pending = get_client().refunds("pending_approval")
    if not pending:
        st.info("No refund requests are waiting.")
    for r in pending:
        info, approve, reject = st.columns([6, 1, 1], vertical_alignment="center")
        info.write(f"**#{r['id']}** · {r['order_id']} · {r['customer_name']} · **${r['amount']}**  \n{r['reason']}")
        for column, label, is_approve in ((approve, "Approve", True), (reject, "Reject", False)):
            if column.button(label, key=f"{label}-{r['id']}", disabled=not reviewer,
                             type="primary" if is_approve else "secondary"):
                try:
                    result = get_client().decide(r["id"], is_approve, reviewer)
                    st.toast(f"Refund #{r['id']} {result['status']}")
                except ApiError as e:
                    st.toast(f"Refund #{r['id']}: {e.detail}")
                st.rerun()
    if pending and not reviewer:
        st.caption("Enter your name to approve or reject.")

    decided = [r for r in get_client().refunds("") if r["status"] != "pending_approval"]
    if decided:
        st.subheader("Decided")
        st.dataframe([{k: r[k] for k in ("id", "order_id", "customer_name", "amount", "status", "decided_by")}
                      for r in decided], hide_index=True)


def metrics_tab() -> None:
    hours = st.selectbox("Period", [1, 24, 24 * 7], index=1, format_func=lambda h: f"last {h} hours")
    m = get_client().metrics(hours)
    if not m["requests"]:
        st.info("No customer messages in this period.")
        return
    cols = st.columns(6)
    cols[0].metric("Messages", m["requests"])
    cols[1].metric("Error rate", f"{m['error_rate']:.1%}")
    cols[2].metric("p50 latency", f"{m['latency_ms']['p50'] / 1000:.1f}s")
    cols[3].metric("p95 latency", f"{m['latency_ms']['p95'] / 1000:.1f}s")
    cols[4].metric("Tokens", f"{m['tokens']['input'] + m['tokens']['output']:,}")
    cols[5].metric("Cost", f"${m['cost_usd']:.4f}",
                   help="Local Ollama models cost $0. Messages using a model with no known price "
                        "are not counted.")
    if m["requests_without_price"]:
        st.warning(f"{m['requests_without_price']} messages used a model with no known price.")
    st.subheader("By route")
    st.dataframe(m["by_route"], hide_index=True)
    st.subheader("Latest messages")
    st.dataframe(m["recent"], hide_index=True)


def render() -> None:
    st.title("Admin")
    try:
        approvals, usage = st.tabs(["Refund approvals", "Metrics"])
        with approvals:
            refunds_tab()
        with usage:
            metrics_tab()
    except ApiError as e:
        st.error(str(e) if e.status != 503 else f"{e.detail} (same value for the API and the UI)")
