"""One shared API client for both pages."""

import streamlit as st

from api_client import ApiClient
from app.config import get_settings


@st.cache_resource
def get_client() -> ApiClient:
    s = get_settings()
    return ApiClient(s.api_url, s.admin_token)
