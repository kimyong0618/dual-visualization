from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from data.pricing_data import get_average_snapshot, get_block_snapshot, get_peak_load_snapshot, get_price_snapshot, load_traffic_blocks


PYDECK_DARK_MAP_STYLE = "https://basemaps.cartocdn.com/gl/dark-matter-nolabels-gl-style/style.json"
PYDECK_NODE_COLOR = [122, 196, 228, 130]
UNIFORM_EDGE_WIDTH = 6.2
PLOT_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"


def _congestion_color(congestion_index: float) -> list[int]:
    ratio = min(max(float(congestion_index), 0.0), 1.0)
    stops = [
        (0.00, [35, 120, 84, 190]),
        (0.12, [45, 180, 105, 205]),
        (0.25, [98, 210, 86, 215]),
        (0.38, [170, 222, 74, 225]),
        (0.52, [245, 217, 72, 232]),
        (0.66, [255, 177, 65, 238]),
        (0.80, [255, 128, 58, 242]),
        (1.00, [235, 66, 66, 248]),
    ]
    for index in range(1, len(stops)):
        low_ratio, low_color = stops[index - 1]
        high_ratio, high_color = stops[index]
        if ratio <= high_ratio:
            scale = 0 if high_ratio == low_ratio else (ratio - low_ratio) / (high_ratio - low_ratio)
            return [
                int(low_color[channel] + (high_color[channel] - low_color[channel]) * scale)
                for channel in range(4)
            ]
    return stops[-1][1]


def _load_level(congestion_index: float) -> str:
    if congestion_index >= 0.75:
        return "拥挤"
    if congestion_index >= 0.45:
        return "繁忙"
    if congestion_index > 0:
        return "畅通"
    return "空闲"


def _format_number(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:.2f}"


def _compute_bounds(frame: pd.DataFrame) -> tuple[float, float, float, float]:
    lon_min = float(frame[["edge_u_lng", "edge_v_lng"]].min().min())
    lon_max = float(frame[["edge_u_lng", "edge_v_lng"]].max().max())
    lat_min = float(frame[["edge_u_lat", "edge_v_lat"]].min().min())
    lat_max = float(frame[["edge_u_lat", "edge_v_lat"]].max().max())
    lon_pad = max((lon_max - lon_min) * 0.025, 0.0009)
    lat_pad = max((lat_max - lat_min) * 0.025, 0.0009)
    return lon_min - lon_pad, lon_max + lon_pad, lat_min - lat_pad, lat_max + lat_pad


def _pydeck_edge_data(frame: pd.DataFrame) -> list[dict]:
    records: list[dict] = []
    for row in frame.itertuples(index=False):
        congestion = float(row.congestion_index)
        flow_count = float(row.flow_count)
        records.append(
            {
                "edge_id": str(row.edge_id),
                "path": [
                    [float(row.edge_u_lng), float(row.edge_u_lat)],
                    [float(row.edge_v_lng), float(row.edge_v_lat)],
                ],
                "type": "道路",
                "name": f"道路 {row.edge_id}",
                "color": _congestion_color(congestion),
                "width": UNIFORM_EDGE_WIDTH,
                "flow_count_text": _format_number(flow_count),
                "congestion_text": f"{congestion:.3f}",
                "load_level": _load_level(congestion),
                "block_id": int(row.block_id),
            }
        )
    return records


def _pydeck_base_edge_data(frame: pd.DataFrame) -> list[dict]:
    edge_frame = frame.drop_duplicates("edge_id")
    records: list[dict] = []
    for row in edge_frame.itertuples(index=False):
        records.append(
            {
                "edge_id": str(row.edge_id),
                "path": [
                    [float(row.edge_u_lng), float(row.edge_u_lat)],
                    [float(row.edge_v_lng), float(row.edge_v_lat)],
                ],
                "type": "道路",
                "name": f"道路 {row.edge_id}",
                "color": [82, 176, 214, 115],
                "width": 4.8,
                "flow_count_text": "-",
                "congestion_text": "-",
                "load_level": "待运行",
                "block_id": "-",
            }
        )
    return records


def _pydeck_node_data(frame: pd.DataFrame) -> list[dict]:
    nodes: dict[str, dict] = {}
    for row in frame.itertuples(index=False):
        nodes[str(row.edge_u)] = {
            "type": "节点",
            "name": f"节点 {row.edge_u}",
            "position": [float(row.edge_u_lng), float(row.edge_u_lat)],
        }
        nodes[str(row.edge_v)] = {
            "type": "节点",
            "name": f"节点 {row.edge_v}",
            "position": [float(row.edge_v_lng), float(row.edge_v_lat)],
        }
    return list(nodes.values())


def render_dispatch_map(
    network: str,
    scenario: str,
    rule: str,
    block_id: int,
    height: int = 420,
    key: str | None = None,
) -> None:
    snapshot = get_block_snapshot(network, scenario, rule, block_id)
    if snapshot.empty:
        st.warning("当前条件下没有可展示的路网数据。")
        return

    lon_min, lon_max, lat_min, lat_max = _compute_bounds(snapshot)
    edge_data = _pydeck_edge_data(snapshot)
    node_data = _pydeck_node_data(snapshot)

    road_layer = pdk.Layer(
        "PathLayer",
        data=edge_data,
        get_path="path",
        get_color="color",
        get_width="width",
        width_min_pixels=4,
        width_max_pixels=7,
        pickable=True,
        auto_highlight=True,
    )
    node_layer = pdk.Layer(
        "ScatterplotLayer",
        data=node_data,
        get_position="position",
        get_fill_color=PYDECK_NODE_COLOR,
        get_radius=18,
        radius_min_pixels=3,
        radius_max_pixels=6,
        pickable=False,
    )
    view_state = pdk.ViewState(
        latitude=(lat_min + lat_max) / 2,
        longitude=(lon_min + lon_max) / 2,
        zoom=10.7,
        pitch=28,
    )
    tooltip = {
        "html": (
            "<div style='font-family: Inter, Microsoft YaHei, sans-serif; border: 1px solid rgba(40,215,255,.35); border-radius: 10px; padding: 8px 10px; background: rgba(3,16,32,.94); box-shadow: 0 0 18px rgba(40,215,255,.18);'>"
            "<b style='color:#7ce7ff;'>{type}</b><br/><span style='color:#d9f7ff;'>{name}</span>"
            "<br/><span style='color:#89acc5;'>车流量: </span>{flow_count_text}"
            "<br/><span style='color:#89acc5;'>拥堵指数: </span>{congestion_text}"
            "<br/><span style='color:#89acc5;'>负载等级: </span>{load_level}"
            "<br/><span style='color:#89acc5;'>时间块: </span>{block_id}</div>"
        ),
        "style": {"backgroundColor": "transparent", "color": "#d9f7ff"},
    }
    deck = pdk.Deck(
        layers=[road_layer, node_layer],
        initial_view_state=view_state,
        map_style=PYDECK_DARK_MAP_STYLE,
        tooltip=tooltip,
    )
    st.pydeck_chart(deck, use_container_width=True, height=height, key=key)


def render_base_network_map(
    network: str,
    scenario: str,
    rule: str,
    height: int = 430,
    key: str | None = None,
) -> None:
    blocks = load_traffic_blocks(network, scenario)
    rule_blocks = blocks[blocks["rule"] == rule]
    block_id = int(rule_blocks["block_id"].min()) if not rule_blocks.empty else 0
    frame = get_block_snapshot(network, scenario, rule, block_id)
    if frame.empty:
        st.warning("当前条件下没有可展示的路网数据。")
        return

    lon_min, lon_max, lat_min, lat_max = _compute_bounds(frame)
    edge_data = _pydeck_base_edge_data(frame)
    node_data = _pydeck_node_data(frame)

    road_layer = pdk.Layer(
        "PathLayer",
        data=edge_data,
        get_path="path",
        get_color="color",
        get_width="width",
        width_min_pixels=3,
        width_max_pixels=5,
        pickable=True,
        auto_highlight=True,
    )
    node_layer = pdk.Layer(
        "ScatterplotLayer",
        data=node_data,
        get_position="position",
        get_fill_color=PYDECK_NODE_COLOR,
        get_radius=18,
        radius_min_pixels=3,
        radius_max_pixels=6,
        pickable=False,
    )
    view_state = pdk.ViewState(
        latitude=(lat_min + lat_max) / 2,
        longitude=(lon_min + lon_max) / 2,
        zoom=10.7,
        pitch=28,
    )
    tooltip = {
        "html": (
            "<div style='font-family: Inter, Microsoft YaHei, sans-serif; border: 1px solid rgba(40,215,255,.35); border-radius: 10px; padding: 8px 10px; background: rgba(3,16,32,.94);'>"
            "<b style='color:#7ce7ff;'>{type}</b><br/><span style='color:#d9f7ff;'>{name}</span>"
            "<br/><span style='color:#89acc5;'>状态: </span>{load_level}</div>"
        ),
        "style": {"backgroundColor": "transparent", "color": "#d9f7ff"},
    }
    deck = pdk.Deck(
        layers=[road_layer, node_layer],
        initial_view_state=view_state,
        map_style=PYDECK_DARK_MAP_STYLE,
        tooltip=tooltip,
    )
    st.pydeck_chart(deck, use_container_width=True, height=height, key=key)


def _chart_layout(fig: go.Figure, title: str, height: int, showlegend: bool = True) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"color": "#d9f7ff", "size": 14}},
        height=height,
        margin=dict(l=10, r=10, t=42, b=30),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#d9f7ff", size=11),
        xaxis=dict(gridcolor="rgba(85, 210, 255, 0.10)", zeroline=False, tickfont=dict(color="#f4fbff"), title_font=dict(color="#f4fbff")),
        yaxis=dict(gridcolor="rgba(85, 210, 255, 0.10)", zeroline=False, tickfont=dict(color="#f4fbff"), title_font=dict(color="#f4fbff")),
        legend=dict(
            orientation="h",
            y=1.55,
            x=0.98,
            yanchor="top",
            xanchor="right",
            bgcolor="rgba(3, 16, 32, 0.78)",
            bordercolor="rgba(124, 231, 255, 0.35)",
            borderwidth=1,
            font=dict(color="#ffffff", size=12),
        ),
        showlegend=showlegend,
    )
    return fig


def _time_tick_labels(steps: list[int] | None, start_hour: int | None) -> tuple[list[int], list[str]]:
    if steps is None or start_hour is None:
        return [], []
    tickvals = [int(step) for step in steps]
    ticktext = []
    for index, _ in enumerate(tickvals, start=1):
        minutes_from_start = index * 10
        hour = start_hour + minutes_from_start // 60
        minute = minutes_from_start % 60
        ticktext.append(f"{hour:02d}:{minute:02d}")
    return tickvals, ticktext


def _time_label_for_step(steps: list[int] | None, block_id: int, start_hour: int | None) -> str:
    if steps is None or start_hour is None:
        return f"Block {block_id:02d}"
    normalized_steps = [int(step) for step in steps]
    try:
        index = normalized_steps.index(int(block_id)) + 1
    except ValueError:
        index = int(block_id)
    minutes_from_start = index * 10
    hour = start_hour + minutes_from_start // 60
    minute = minutes_from_start % 60
    return f"{hour:02d}:{minute:02d}"


def render_price_curve(
    network: str,
    scenario: str,
    rule: str,
    block_id: int | None = None,
    height: int = 420,
    steps: list[int] | None = None,
    start_hour: int | None = None,
) -> None:
    frame = get_price_snapshot(network, scenario, rule)
    if steps is not None:
        frame = frame[frame["step"].isin([int(step) for step in steps])].copy()
    if frame.empty:
        st.warning("当前路网没有电价曲线数据。")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame["step"], y=frame["before_price"], mode="lines", name="nearest", line=dict(color="#7ce7ff", width=2)))
    fig.add_trace(go.Scatter(x=frame["step"], y=frame["after_price"], mode="lines", name="soc_adaptive", line=dict(color="#ffbc57", width=3)))
    if block_id is not None:
        marker_step = min(int(block_id), int(frame["step"].max()))
        current = frame[frame["step"] == marker_step]
        if not current.empty:
            fig.add_trace(go.Scatter(x=current["step"], y=current["after_price"], mode="markers", name="当前时间", marker=dict(color="#32f6a7", size=10)))
    tickvals, ticktext = _time_tick_labels(steps, start_hour)
    fig.update_xaxes(title_text="时间", tickmode="array", tickvals=tickvals, ticktext=ticktext)
    fig.update_yaxes(title_text="电价 / 元kWh")
    st.plotly_chart(_chart_layout(fig, "电价曲线", height), use_container_width=True, config={"displayModeBar": False})


def render_peak_load_curve(
    network: str,
    scenario: str,
    rule: str,
    block_id: int | None = None,
    height: int = 250,
    steps: list[int] | None = None,
    start_hour: int | None = None,
) -> None:
    frame = get_peak_load_snapshot(network, scenario, rule)
    if steps is not None:
        frame = frame[frame["step"].isin([int(step) for step in steps])].copy()
    if frame.empty:
        st.warning("当前路网没有峰值片区负荷曲线数据。")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame["step"], y=frame["before_load"], mode="lines", name="nearest", line=dict(color="#7ce7ff", width=2), fill="tozeroy", fillcolor="rgba(124, 231, 255, 0.08)"))
    fig.add_trace(go.Scatter(x=frame["step"], y=frame["after_load"], mode="lines", name="soc_adaptive", line=dict(color="#32f6a7", width=3), fill="tozeroy", fillcolor="rgba(50, 246, 167, 0.08)"))
    if block_id is not None:
        marker_step = min(int(block_id), int(frame["step"].max()))
        current = frame[frame["step"] == marker_step]
        if not current.empty:
            fig.add_trace(
                go.Scatter(
                    x=current["step"],
                    y=current["after_load"],
                    mode="markers",
                    name="当前时间",
                    marker=dict(color="#ffbc57", size=10),
                )
            )
    tickvals, ticktext = _time_tick_labels(steps, start_hour)
    fig.update_xaxes(title_text="时间", tickmode="array", tickvals=tickvals, ticktext=ticktext)
    fig.update_yaxes(title_text="片区负荷")
    st.plotly_chart(_chart_layout(fig, "峰值片区负荷曲线", height), use_container_width=True, config={"displayModeBar": False})


def _current_snapshot(network: str, scenario: str, rule: str, block_id: int) -> pd.DataFrame:
    return get_block_snapshot(network, scenario, rule, block_id)


def render_flow_histogram(network: str, scenario: str, rule: str, block_id: int, height: int = 180) -> None:
    snapshot = _current_snapshot(network, scenario, rule, block_id)
    bins = [-1, 0, 10, 25, 50, 100, math.inf]
    labels = ["0", "1-10", "11-25", "26-50", "51-100", "100+"]
    histogram = (
        snapshot.assign(flow_bucket=pd.cut(snapshot["flow_count"], bins=bins, labels=labels))
        .groupby("flow_bucket", observed=False)
        .size()
        .reset_index(name="road_count")
    )
    fig = go.Figure(
        go.Bar(
            x=histogram["flow_bucket"].astype(str),
            y=histogram["road_count"],
            marker=dict(color="#28d7ff", line=dict(color="rgba(216, 247, 255, 0.55)", width=1)),
            hovertemplate="车流区间 %{x}<br>道路数量 %{y}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="道路车辆数")
    fig.update_yaxes(title_text="道路数量")
    st.plotly_chart(_chart_layout(fig, "道路车流分布", height, showlegend=False), use_container_width=True, config={"displayModeBar": False})


def render_top_flow_edges(network: str, scenario: str, rule: str, block_id: int, height: int = 200) -> None:
    snapshot = _current_snapshot(network, scenario, rule, block_id)
    top_edges = snapshot.sort_values("flow_count", ascending=False).head(8).sort_values("flow_count")
    fig = go.Figure(
        go.Bar(
            x=top_edges["flow_count"],
            y=top_edges["edge_id"].astype(str),
            orientation="h",
            marker=dict(color=top_edges["flow_count"], colorscale="Tealrose", line=dict(width=0)),
            hovertemplate="道路 %{y}<br>车流量 %{x}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="车辆数")
    fig.update_yaxes(title_text="道路ID")
    st.plotly_chart(_chart_layout(fig, "Top 道路实时流量", height, showlegend=False), use_container_width=True, config={"displayModeBar": False})


def build_dispatch_summary(
    network: str,
    scenario: str,
    rule: str,
    block_id: int,
    steps: list[int] | None = None,
    start_hour: int | None = None,
) -> str:
    snapshot = get_block_snapshot(network, scenario, rule, block_id)
    avg_snapshot = get_average_snapshot(network, scenario, rule)
    total_flow = float(snapshot["flow_count"].sum()) if not snapshot.empty else 0.0
    avg_congestion = float(snapshot["congestion_index"].mean()) if not snapshot.empty else 0.0
    high_edges = int((snapshot["congestion_index"] >= 0.45).sum()) if not snapshot.empty else 0
    full_avg = float(avg_snapshot["congestion_index"].mean()) if not avg_snapshot.empty else 0.0
    time_label = _time_label_for_step(steps, block_id, start_hour)
    return f"时间 {time_label} 总车流 {total_flow:,.0f}，平均拥堵指数 {avg_congestion:.3f}，中高拥堵边 {high_edges} 条；全局平均拥堵指数 {full_avg:.3f}。"
