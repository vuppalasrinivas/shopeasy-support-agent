"""Customer chat. Picking a customer stands in for logging in (demo only)."""

import streamlit as st

from api_client import ApiError
from app.store.seed import CUSTOMERS
from client import get_client


def render_meta(meta: dict) -> None:
    route, usage = meta["route"], meta["usage"]
    cost = "cost unknown" if usage["cost_usd"] is None else f"${usage['cost_usd']:.4f}"
    st.caption(f"{meta['outcome']} · {route['tier']} model ({route['model']}) · "
               f"{meta['latency_ms'] / 1000:.1f}s · {usage['input_tokens'] + usage['output_tokens']} tokens · {cost}")
    with st.expander("Details"):
        c = meta["classification"]
        st.write(f"**Classified as** {c['topic']} / {c['urgency']}"
                 + ("" if c.get("valid", True) else " (fallback: classifier output was invalid)"))
        st.write(f"**Route:** {route['reason']}")
        if meta["tool_calls"]:
            st.write("**Tools:** " + ", ".join(f"{t['name']} ({'ok' if t['ok'] else 'error'})"
                                               for t in meta["tool_calls"]))
        for cit in meta["citations"]:
            st.write(f"[{cit['number']}] {cit['title']} (`{cit['chunk_id']}`)")


def render() -> None:
    st.title("ShopEasy support")
    names = {cid: f"{name} ({cid})" for cid, name, _ in CUSTOMERS}
    customer_id = st.sidebar.selectbox("Signed in as (demo)", list(names), format_func=names.get)
    chats = st.session_state.setdefault("chats", {})
    if st.sidebar.button("New conversation"):
        chats.pop(customer_id, None)
    chat = chats.setdefault(customer_id, {"conversation_id": None, "messages": []})

    for m in chat["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["text"])
            if "meta" in m:
                render_meta(m["meta"])

    if prompt := st.chat_input("Ask about an order, returns, shipping..."):
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"), st.spinner("Thinking..."):
            try:
                reply = get_client().chat(customer_id, prompt, chat["conversation_id"])
            except ApiError as e:
                st.error(f"Sorry, something went wrong: {e}")
                return
        chat["conversation_id"] = reply["conversation_id"]
        chat["messages"] += [{"role": "user", "text": prompt},
                             {"role": "assistant", "text": reply["reply"], "meta": reply}]
        st.rerun()
