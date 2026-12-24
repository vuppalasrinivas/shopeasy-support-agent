"""Streamlit UI: a customer chat page and an admin page.

    streamlit run ui/streamlit_app.py      (the API must be running; see README)
"""

import streamlit as st

import admin_page
import chat_page

st.set_page_config(page_title="ShopEasy Support", layout="wide")
st.navigation([
    st.Page(chat_page.render, title="Customer chat", url_path="chat", default=True),
    st.Page(admin_page.render, title="Admin", url_path="admin"),
]).run()
