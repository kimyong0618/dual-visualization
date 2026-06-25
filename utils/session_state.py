from __future__ import annotations

import streamlit as st


DEFAULT_PAGE = "overview"


def ensure_session_defaults() -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = DEFAULT_PAGE
