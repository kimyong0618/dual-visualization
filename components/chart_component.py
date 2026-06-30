from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.mock_generator import build_time_series


PLOT_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"


def _base_layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"color": "#d9f7ff", "size": 15}},
        height=height,
        margin=dict(l=10, r=10, t=44, b=20),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#b9dfff"),
        xaxis=dict(gridcolor="rgba(85, 210, 255, 0.10)", zeroline=False),
        yaxis=dict(gridcolor="rgba(85, 210, 255, 0.10)", zeroline=False),
    )
    return fig


def render_line_placeholder(title: str, height: int = 220) -> None:
    frame = build_time_series()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame["time"],
            y=frame["value"],
            mode="lines",
            line=dict(color="#28d7ff", width=3),
            fill="tozeroy",
            fillcolor="rgba(40, 215, 255, 0.10)",
            name="趋势分析",
        )
    )
    st.plotly_chart(_base_layout(fig, title, height), use_container_width=True, config={"displayModeBar": False})


def render_bar_placeholder(title: str, height: int = 220) -> None:
    frame = pd.DataFrame({"name": ["中心", "北部", "东部", "南部", "西部"], "value": [42, 36, 50, 28, 33]})
    fig = go.Figure(go.Bar(x=frame["name"], y=frame["value"], marker_color="#2be4d0"))
    st.plotly_chart(_base_layout(fig, title, height), use_container_width=True, config={"displayModeBar": False})


def render_gauge_placeholder(title: str, height: int = 220) -> None:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=0,
            number={"suffix": "%", "font": {"color": "#d9f7ff"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#89acc5"},
                "bar": {"color": "#28d7ff"},
                "bgcolor": "rgba(8, 32, 62, 0.55)",
                "bordercolor": "rgba(40, 215, 255, 0.5)",
            },
        )
    )
    st.plotly_chart(_base_layout(fig, title, height), use_container_width=True, config={"displayModeBar": False})
