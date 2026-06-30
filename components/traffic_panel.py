from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.metric_card import metric_grid
from components.panel import render_section_header

PLOT_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"


def _chart_layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"color": "#d9f7ff", "size": 14}},
        height=height,
        margin=dict(l=8, r=8, t=42, b=28),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#b9dfff", size=11),
        xaxis=dict(gridcolor="rgba(85, 210, 255, 0.10)", zeroline=False),
        yaxis=dict(gridcolor="rgba(85, 210, 255, 0.10)", zeroline=False),
        showlegend=False,
    )
    return fig


def render_traffic_summary_panel(snapshot: dict[str, pd.DataFrame | pd.Series | int]) -> None:
    summary = snapshot["summary"]
    metrics = [
        {"label": "当前小时", "value": f"{int(snapshot['hour']):02d}:00", "unit": "", "trend": "24小时仿真"},
        {"label": "活跃车辆", "value": f"{int(summary['active_vehicles']):,}", "unit": "辆", "trend": "OD最短路径"},
        {"label": "充电车辆", "value": f"{int(summary['charging_vehicles']):,}", "unit": "辆", "trend": "路径内站点"},
        {"label": "最忙道路", "value": str(summary["busiest_edge"]), "unit": "", "trend": f"{int(summary['busiest_edge_count'])} 辆"},
        {"label": "最忙站点", "value": str(summary["busiest_station"]), "unit": "", "trend": f"{int(summary['busiest_station_count'])} 辆"},
        {"label": "拥挤道路", "value": str((snapshot["edge_metrics"]["load_level"] == "拥挤").sum()), "unit": "条", "trend": "实时负载"},
    ]
    metric_grid(metrics, live=True)
    st.caption(f"当前实时快照：{int(snapshot['hour']):02d}:00")


def render_edge_flow_histogram(histogram: pd.DataFrame, height: int = 190) -> None:
    fig = go.Figure(
        go.Bar(
            x=histogram["flow_bucket"].astype(str),
            y=histogram["road_count"],
            marker=dict(color="#28d7ff", line=dict(color="rgba(216, 247, 255, 0.55)", width=1)),
            hovertemplate="车辆区间 %{x}<br>道路数量 %{y}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="道路车辆数")
    fig.update_yaxes(title_text="道路数量")
    st.plotly_chart(_chart_layout(fig, "道路车流分布", height), use_container_width=True, config={"displayModeBar": False})


def render_top_edges(edge_metrics: pd.DataFrame, height: int = 210) -> None:
    top_edges = edge_metrics.sort_values("vehicle_count", ascending=False).head(8).sort_values("vehicle_count")
    fig = go.Figure(
        go.Bar(
            x=top_edges["vehicle_count"],
            y=top_edges["edge_id"].astype(str),
            orientation="h",
            marker=dict(color=top_edges["vehicle_count"], colorscale="Tealrose", line=dict(width=0)),
            hovertemplate="道路 %{y}<br>车辆数 %{x}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="车辆数")
    fig.update_yaxes(title_text="道路ID")
    st.plotly_chart(_chart_layout(fig, "Top 道路实时流量", height), use_container_width=True, config={"displayModeBar": False})


def render_realtime_traffic_panel(snapshot: dict[str, pd.DataFrame | pd.Series | int]) -> None:
    with st.container(border=True):
        render_section_header("道路实时信息", "REALTIME")
        render_traffic_summary_panel(snapshot)
        render_edge_flow_histogram(snapshot["histogram"])
        render_top_edges(snapshot["edge_metrics"])
