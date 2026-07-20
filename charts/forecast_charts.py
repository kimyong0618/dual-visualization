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
            mode="lines",
            name=str(part["region_label"].iloc[0]),
            line=dict(width=3, color=COLORS.get(region, "#28d7ff")),
            hovertemplate="第%{x}天<br>日均负荷 %{y:.1f} MW<extra></extra>",
        ))
    fig.update_xaxes(title_text="趋势推演天数")
    fig.update_yaxes(title_text="区域日均负荷 (MW)")
    st.plotly_chart(
        _layout(fig, "Tri_Mamba 长期区域负荷趋势", height),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def render_region_growth(region_summary: pd.DataFrame, height: int = 300) -> None:
    df = region_summary.sort_values("growth_pct")
    colors = [COLORS.get(region, "#28d7ff") for region in df["region"]]
    fig = go.Figure(go.Bar(
        x=df["growth_pct"],
        y=df["region_label"],
        orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(217,247,255,0.35)", width=1)),
        customdata=df[["bus_count", "horizon_load_mw", "priority"]].to_numpy(),
        hovertemplate=(
            "%{y}<br>变化 %{x:.1f}%<br>节点 %{customdata[0]}"
            "<br>预测负荷 %{customdata[1]:.1f} MW<br>%{customdata[2]}<extra></extra>"
        ),
    ))
    fig.add_vline(x=8, line_dash="dash", line_color="#ffbc57", annotation_text="规划关注线")
    fig.update_xaxes(title_text="较当前日变化率 (%)")
    fig.update_yaxes(title_text="")
    st.plotly_chart(
        _layout(fig, "长期结果：区域负荷变化", height),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def render_city_demand_map(city_points: pd.DataFrame, height: int = 430) -> None:
    fig = go.Figure()
    size_denominator = max(float(city_points["predicted_load_mw"].max()), 1.0)
    for region, part in city_points.groupby("region"):
        fig.add_trace(go.Scattergl(
            x=part["lon"],
            y=part["lat"],
            mode="markers",
            name=str(part["region_label"].iloc[0]),
            marker=dict(
                size=(part["predicted_load_mw"] / size_denominator * 18 + 5),
                color=COLORS.get(region, "#28d7ff"),
                opacity=0.72,
                line=dict(width=0.8, color="rgba(217,247,255,0.55)"),
            ),
            customdata=part[["node_id", "predicted_load_mw", "growth_pct"]].to_numpy(),
            hovertemplate=(
                "节点 %{customdata[0]}<br>预测负荷 %{customdata[1]:.2f} MW"
                "<br>变化 %{customdata[2]:.1f}%<extra></extra>"
            ),
        ))
    fig.update_layout(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
    )
    st.plotly_chart(
        _layout(fig, "147 节点预测负荷空间分布", height),
        use_container_width=True,
        config={"displayModeBar": False, "scrollZoom": True},
    )


def render_short_term_forecast(timeline: pd.DataFrame, height: int = 360) -> None:
    timeline = timeline.copy()
    timeline["timestamp"] = pd.to_datetime(timeline["timestamp"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timeline["timestamp"],
        y=timeline["predicted_city_load_mw"],
        mode="lines+markers",
        name="Tri_Mamba 预测",
        line=dict(color="#28d7ff", width=3),
        fill="tozeroy",
        fillcolor="rgba(40,215,255,0.10)",
        hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.1f} MW<extra></extra>",
    ))
    if "actual_city_load_mw" in timeline and timeline["actual_city_load_mw"].notna().any():
        fig.add_trace(go.Scatter(
            x=timeline["timestamp"],
            y=timeline["actual_city_load_mw"],
            mode="lines+markers",
            name="历史真实值",
            line=dict(color="#ffbc57", width=2, dash="dash"),
            hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.1f} MW<extra></extra>",
        ))
    fig.update_xaxes(title_text="预测时刻")
    fig.update_yaxes(title_text="城市电网负荷 (MW)")
    st.plotly_chart(
        _layout(fig, "Tri_Mamba 短时负荷预测", height),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def render_bus_risk(bus_rank: pd.DataFrame, height: int = 320) -> None:
    df = bus_rank.sort_values("load_index")
    fig = go.Figure(go.Bar(
        x=df["load_index"],
        y=df["bus_id"],
        orientation="h",
        marker=dict(color=df["load_index"], colorscale="Tealrose", cmin=0.65, cmax=1.1),
        customdata=df[["region_label", "predicted_load_mw", "reference_load_mw", "status"]].to_numpy(),
        hovertemplate=(
            "节点 %{y}<br>%{customdata[0]}<br>预测峰值 %{customdata[1]:.2f} MW"
            "<br>历史参考 %{customdata[2]:.2f} MW<br>%{customdata[3]}<extra></extra>"
        ),
    ))
    fig.add_vline(x=1.0, line_dash="dash", line_color="#ff7a90", annotation_text="历史高负荷参考")
    fig.update_xaxes(title_text="负荷指数")
    fig.update_yaxes(title_text="")
    st.plotly_chart(
        _layout(fig, "短时结果：高负荷节点队列", height),
        use_container_width=True,
        config={"displayModeBar": False},
    )
