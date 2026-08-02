from __future__ import annotations

import streamlit as st


def render_section_header(title: str, subtitle: str | None = None) -> None:
    subtitle_html = f"<span>{subtitle}</span>" if subtitle else ""
    st.markdown(
        f"""
        <div class="section-header-card">
            <div class="panel-title">{title}</div>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel_start(title: str, subtitle: str | None = None) -> None:
    render_section_header(title, subtitle)


def render_placeholder_panel(title: str, hint: str = "运行监测", height: int = 180) -> None:
    st.markdown(
        f"""
        <div class="glow-panel" style="min-height:{height}px;">
            <div class="panel-title-row">
                <div class="panel-title">{title}</div>
                <span>MONITOR</span>
            </div>
            <div class="placeholder-box">
                <div class="placeholder-icon">◇</div>
                <div>{hint}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_note(text: str) -> None:
    st.markdown(f"<div class='section-note'>{text}</div>", unsafe_allow_html=True)
