from __future__ import annotations

import streamlit as st


def metric_card(label: str, value: str = "--", unit: str = "", trend: str = "运行监测", live: bool = False, render_key: str = "") -> None:
    card_class = "metric-card metric-card-live" if live else "metric-card"
    st.markdown(
        f"""
        <div class="{card_class}" data-render-key="{render_key}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}<span>{unit}</span></div>
            <div class="metric-trend">{trend}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_grid(items: list[dict], live: bool = False, render_key: str = "") -> None:
    cols = st.columns(2, gap="small")
    for index, item in enumerate(items):
        with cols[index % 2]:
            metric_card(
                item.get("label", "指标"),
                item.get("value", "--"),
                item.get("unit", ""),
                item.get("trend", "运行监测"),
                item.get("live", live),
                f"{render_key}-{index}-{item.get('value', '--')}",
            )
