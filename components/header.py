from __future__ import annotations

from pathlib import Path

import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT_DIR / "assets"
STYLE_PATH = ASSETS_DIR / "style.css"


def load_global_style() -> None:
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-inline-header">
            <div class="hero-inline-brand">
                <div class="hero-logo">⚡</div>
                <div class="hero-inline-text">
                    <div class="hero-kicker">DUAL NETWORK LOW-CARBON TRANSPORTATION</div>
                    <h1>双网平衡低碳交通智能调度平台</h1>
                </div>
            </div>
            <div class="hero-status compact">
                <span class="status-dot"></span>
                <span>系统运行中</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
