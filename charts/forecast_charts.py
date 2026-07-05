from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PLOT_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"
COLORS = {
    "A": "#28d7ff",
    "B": "#32f6a7",
    "C": "#ffbc57",
    "D": "#ff7a90",
    "text": "#d9f7ff",
    "muted": "#89acc5",
    "grid": "rgba(85, 210, 255, 0.10)",
}


def _layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"color": COLORS["text"], "size": 15}},
        height=height,
        margin=dict(l=10, r=10, t=46, b=34),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#b9dfff", size=11),
        xaxis=dict(gridcolor=COLORS["grid"], zeroline=False),
        yaxis=dict(gridcolor=COLORS["grid"], zeroline=False),
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def render_long_term_forecast(trend: pd.DataFrame, height: int = 360) -> None:
    fig = go.Figure()
    for region, part in trend.groupby("region"):
        fig.add_trace(go.Scatter(
            x=part["day"],
            y=part["predicted_load_mw"],
            mode="lines+markers",
            name=str(part["region_label"].iloc[0]),
            line=dict(width=3, color=COLORS.get(region, "#28d7ff")),
            marker=dict(size=6),
            hovertemplate="第%{x}天<br>%{y:.1f} MW<extra></extra>",
        ))
    fig.update_xaxes(title_text="预测天数")
    fig.update_yaxes(title_text="区域充电需求 (MW)")
    st.plotly_chart(_layout(fig, "长期预测：区域充电需求演化", height), use_container_width=True, config={"displayModeBar": False})


def render_region_growth(region_summary: pd.DataFrame, height: int = 300) -> None:
    df = region_summary.sort_values("growth_pct")
    colors = [COLORS.get(region, "#28d7ff") for region in df["region"]]
    fig = go.Figure(go.Bar(
        x=df["growth_pct"],
        y=df["region_label"],
        orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(217,247,255,0.35)", width=1)),
        customdata=df[["station_count", "horizon_load_mw", "priority"]].to_numpy(),
        hovertemplate="%{y}<br>增长 %{x:.1f}%<br>站点 %{customdata[0]}<br>预测需求 %{customdata[1]:.1f} MW<br>%{customdata[2]}<extra></extra>",
    ))
    fig.add_vline(x=24, line_dash="dash", line_color="#ffbc57", annotation_text="候选阈值")
    fig.update_xaxes(title_text="增长率 (%)")
    fig.update_yaxes(title_text="")
    st.plotly_chart(_layout(fig, "长期结论：新增站点候选区域识别", height), use_container_width=True, config={"displayModeBar": False})


def render_city_demand_map(city_points: pd.DataFrame, height: int = 430) -> None:
    fig = go.Figure()
    for region, part in city_points.groupby("region"):
        fig.add_trace(go.Scattergl(
            x=part["lon"],
            y=part["lat"],
            mode="markers",
            name=str(part["region_label"].iloc[0]),
            marker=dict(
                size=(part["predicted_load_mw"] / max(city_points["predicted_load_mw"].max(), 1) * 18 + 5),
                color=COLORS.get(region, "#28d7ff"),
                opacity=0.72,
                line=dict(width=0.8, color="rgba(217,247,255,0.55)"),
            ),
            customdata=part[["station_id", "predicted_load_mw", "growth_pct"]].to_numpy(),
            hovertemplate="站点 %{customdata[0]}<br>预测需求 %{customdata[1]:.2f} MW<br>增长 %{customdata[2]:.1f}%<extra></extra>",
        ))
    fig.update_layout(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
    )
    st.plotly_chart(_layout(fig, "城市级动态展示：高需求站点空间分布", height), use_container_width=True, config={"displayModeBar": False, "scrollZoom": True})


def render_short_term_forecast(timeline: pd.DataFrame, height: int = 360) -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timeline["minute"],
        y=timeline["station_load_ratio"],
        mode="lines+markers",
        name="站点负荷率",
        line=dict(color="#28d7ff", width=3),
        fill="tozeroy",
        fillcolor="rgba(40,215,255,0.10)",
    ))
    fig.add_trace(go.Scatter(
        x=timeline["minute"],
        y=timeline["road_congestion_risk"],
        mode="lines+markers",
        name="道路拥堵风险",
        line=dict(color="#ffbc57", width=3),
    ))
    fig.add_trace(go.Scatter(
        x=timeline["minute"],
        y=timeline["dispatch_threshold"],
        mode="lines",
        name="调度阈值",
        line=dict(color="#ff7a90", width=2, dash="dash"),
    ))
    fig.update_xaxes(title_text="未来分钟")
    fig.update_yaxes(title_text="风险指数", range=[0, 1.12])
    st.plotly_chart(_layout(fig, "短时预测：30-120分钟站点与道路风险", height), use_container_width=True, config={"displayModeBar": False})


def render_station_risk(station_rank: pd.DataFrame, height: int = 300) -> None:
    df = station_rank.sort_values("load_ratio")
    fig = go.Figure(go.Bar(
        x=df["load_ratio"],
        y=df["station_id"],
        orientation="h",
        marker=dict(color=df["load_ratio"], colorscale="Tealrose", cmin=0.65, cmax=1.0),
        customdata=df[["region_label", "predicted_load_mw", "status"]].to_numpy(),
        hovertemplate="站点 %{y}<br>%{customdata[0]}<br>预测负荷 %{customdata[1]:.2f} MW<br>%{customdata[2]}<extra></extra>",
    ))
    fig.add_vline(x=0.82, line_dash="dash", line_color="#ff7a90")
    fig.update_xaxes(title_text="负荷率", range=[0.6, 1.02])
    fig.update_yaxes(title_text="")
    st.plotly_chart(_layout(fig, "短时结论：高负荷站点队列", height), use_container_width=True, config={"displayModeBar": False})


def render_model_confidence(height: int = 210) -> None:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=6.3,
        delta={"reference": 5.0, "suffix": "%"},
        number={"suffix": "%", "font": {"color": COLORS["text"], "size": 28}},
        title={"text": "较基线误差改善", "font": {"color": COLORS["text"], "size": 14}},
        gauge={
            "axis": {"range": [0, 10], "tickcolor": COLORS["muted"]},
            "bar": {"color": "#28d7ff"},
            "bgcolor": "rgba(8,32,62,0.55)",
            "bordercolor": "rgba(40,215,255,0.45)",
            "steps": [
                {"range": [0, 5], "color": "rgba(255,122,144,0.18)"},
                {"range": [5, 10], "color": "rgba(50,246,167,0.16)"},
            ],
            "threshold": {"line": {"color": "#ffbc57", "width": 3}, "value": 5},
        },
    ))
    st.plotly_chart(_layout(fig, "预测精度目标", height), use_container_width=True, config={"displayModeBar": False})
