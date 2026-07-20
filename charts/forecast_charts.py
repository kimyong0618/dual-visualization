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
    df = region_summary.sort_values("high_load_ratio_pct")
    priority_colors = {
        "重点校核": "#ff7a90",
        "规划关注": "#ffbc57",
        "常规监测": "#32f6a7",
    }
    label_positions = {
        "A": "bottom right",
        "B": "top center",
        "C": "top center",
        "D": "top left",
    }
    colors = [priority_colors.get(value, "#28d7ff") for value in df["priority"]]
    fig = go.Figure(go.Scatter(
        x=df["growth_pct"],
        y=df["high_load_ratio_pct"],
        mode="markers+text",
        text=df["region_label"],
        textposition=[label_positions.get(region, "top center") for region in df["region"]],
        marker=dict(
            color=colors,
            size=16,
            line=dict(color="rgba(217,247,255,0.65)", width=1),
        ),
        customdata=df[[
            "region_label",
            "bus_count",
            "high_load_nodes",
            "horizon_load_mw",
            "priority",
        ]].to_numpy(),
        hovertemplate=(
            "%{customdata[0]}<br>长期变化 %{x:.1f}%"
            "<br>持续高负荷节点占比 %{y:.1f}%"
            "<br>高负荷节点 %{customdata[2]} / %{customdata[1]}"
            "<br>预测负荷 %{customdata[3]:.1f} MW"
            "<br>%{customdata[4]}<extra></extra>"
        ),
    ))
    fig.add_vline(
        x=8,
        line_dash="dash",
        line_color="#ffbc57",
        annotation_text="增长率 8%",
        annotation_position="top left",
    )
    fig.add_hline(
        y=25,
        line_dash="dash",
        line_color="#ff7a90",
        annotation_text="高负荷节点 25%",
        annotation_position="bottom right",
    )
    fig.update_xaxes(
        title_text="末日均负荷变化率 (%)",
        range=[
            min(float(df["growth_pct"].min()) - 3, -5),
            max(float(df["growth_pct"].max()) + 3, 11),
        ],
    )
    fig.update_yaxes(
        title_text="持续高负荷节点占比 (%)",
        range=[0, max(float(df["high_load_ratio_pct"].max()) + 8, 32)],
    )
    st.plotly_chart(
        _layout(fig, "长期结果：区域规划判定矩阵", height),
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


def render_short_term_forecast(
    history_timeline: pd.DataFrame,
    timeline: pd.DataFrame,
    height: int = 360,
) -> None:
    history_timeline = history_timeline.copy()
    timeline = timeline.copy()
    history_timeline["timestamp"] = pd.to_datetime(history_timeline["timestamp"])
    timeline["timestamp"] = pd.to_datetime(timeline["timestamp"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history_timeline["timestamp"],
        y=history_timeline["city_load_mw"],
        mode="lines",
        name="预测前24小时",
        line=dict(color="#89acc5", width=2),
        hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.1f} MW<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=timeline["timestamp"],
        y=timeline["predicted_city_load_mw"],
        mode="lines+markers",
        name="Tri_Mamba未来预测",
        line=dict(color="#28d7ff", width=3),
        fill="tozeroy",
        fillcolor="rgba(40,215,255,0.10)",
        hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.1f} MW<extra></extra>",
    ))
    forecast_start = timeline["timestamp"].iloc[0]
    fig.add_shape(
        type="line",
        x0=forecast_start,
        x1=forecast_start,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="#ffbc57", width=2, dash="dash"),
    )
    fig.add_annotation(
        x=forecast_start,
        y=1,
        yref="paper",
        text="预测起点",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font=dict(color="#ffbc57", size=11),
    )
    fig.update_xaxes(title_text="预测时刻")
    fig.update_yaxes(title_text="城市电网负荷 (MW)")
    st.plotly_chart(
        _layout(fig, "预测前后：城市电网负荷", height),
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


def render_bus_change_rank(change_rank: pd.DataFrame, height: int = 330) -> None:
    df = change_rank.sort_values("change_pct")
    colors = ["#ff7a90" if value < 0 else "#32f6a7" for value in df["change_pct"]]
    fig = go.Figure(go.Bar(
        x=df["change_pct"],
        y=df["bus_id"],
        orientation="h",
        marker=dict(color=colors),
        customdata=df[["region_label", "recent_load_mw", "predicted_load_mw", "load_index"]].to_numpy(),
        hovertemplate=(
            "节点 %{y}<br>%{customdata[0]}<br>近期负荷 %{customdata[1]:.2f} MW"
            "<br>预测峰值 %{customdata[2]:.2f} MW<br>变化 %{x:.1f}%"
            "<br>负荷指数 %{customdata[3]:.2f}<extra></extra>"
        ),
    ))
    fig.add_vline(x=0, line_color="rgba(217,247,255,0.45)", line_width=1)
    fig.update_xaxes(title_text="较近期负荷变化率 (%)")
    fig.update_yaxes(title_text="")
    st.plotly_chart(
        _layout(fig, "高负荷节点变化榜", height),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def render_grid_topology(
    topology_nodes: pd.DataFrame,
    topology_edges: pd.DataFrame,
    height: int = 620,
) -> None:
    edge_lon: list[float | None] = []
    edge_lat: list[float | None] = []
    for edge in topology_edges.itertuples(index=False):
        edge_lon.extend([edge.source_lon, edge.target_lon, None])
        edge_lat.extend([edge.source_lat, edge.target_lat, None])

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=edge_lon,
        y=edge_lat,
        mode="lines",
        line=dict(color="rgba(124,231,255,0.22)", width=1),
        hoverinfo="skip",
        name="电网线路",
    ))
    marker_size = 7 + topology_nodes["predicted_load_mw"] / max(
        float(topology_nodes["predicted_load_mw"].max()),
        1.0,
    ) * 16
    fig.add_trace(go.Scattergl(
        x=topology_nodes["lon"],
        y=topology_nodes["lat"],
        mode="markers",
        name="电网节点",
        marker=dict(
            size=marker_size,
            color=topology_nodes["load_index"],
            colorscale=[
                [0.0, "#28d7ff"],
                [0.65, "#32f6a7"],
                [0.85, "#ffbc57"],
                [1.0, "#ff5f78"],
            ],
            cmin=0.55,
            cmax=max(float(topology_nodes["load_index"].max()), 1.0),
            colorbar=dict(title="负荷指数", thickness=10),
            line=dict(color="rgba(217,247,255,0.7)", width=0.7),
        ),
        customdata=topology_nodes[[
            "bus_id",
            "bus_type",
            "region_label",
            "current_load_mw",
            "predicted_load_mw",
            "status",
        ]].to_numpy(),
        hovertemplate=(
            "%{customdata[0]}<br>%{customdata[1]} · %{customdata[2]}"
            "<br>近期负荷 %{customdata[3]:.2f} MW"
            "<br>预测峰值 %{customdata[4]:.2f} MW"
            "<br>%{customdata[5]}<extra></extra>"
        ),
    ))
    fig.update_layout(
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
    )
    st.plotly_chart(
        _layout(fig, "番禺 147 节点电网拓扑负荷图", height),
        use_container_width=True,
        config={"displayModeBar": False, "scrollZoom": True},
    )
