from __future__ import annotations

import streamlit as st


def status_badge(label: str, tone: str = "cyan") -> str:
    return f"<span class='badge badge-{tone}'>{label}</span>"


def render_status_list(items: list[tuple[str, str, str]]) -> None:
    rows = "".join(
        f"<div class='status-row'><span>{name}</span>{status_badge(label, tone)}</div>"
        for name, label, tone in items
    )
    st.markdown(f"<div class='status-list'>{rows}</div>", unsafe_allow_html=True)


def render_alert_list(items: list[tuple[str, str]]) -> None:
    rows = "".join(
        f"<div class='alert-row'><span class='alert-level'>{level}</span><span>{message}</span></div>"
        for level, message in items
    )
    st.markdown(f"<div class='alert-list'>{rows}</div>", unsafe_allow_html=True)
