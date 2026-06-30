import streamlit as st


PAGE_LABELS = [
    "综合态势",
    "能耗预测",
    "站点规划",
    "电价调控与交通流调度",
]

PAGE_ICONS = ["●", "◈", "◆", "⚡"]


def render_navigation_tabs() -> list:
    labels = [f"{icon} {label}" for icon, label in zip(PAGE_ICONS, PAGE_LABELS)]
    return st.tabs(labels)
