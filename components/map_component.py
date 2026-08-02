from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
BOUNDARY_PATH = ROOT_DIR / "assets" / "panyu_boundary.json"
OSM_ROADS_PATH = ROOT_DIR / "assets" / "panyu_osm_roads.geojson"
BG_COLOR = "rgba(4, 14, 32, 0.98)"
GRID_COLOR = "rgba(76, 170, 210, 0.06)"
OSM_MAJOR_COLOR = "rgba(64, 132, 182, 0.18)"
OSM_MINOR_COLOR = "rgba(66, 116, 154, 0.08)"
EDGE_COLOR = "rgba(82, 176, 214, 0.74)"
EDGE_GLOW = "rgba(82, 176, 214, 0.14)"
NODE_COLOR = "rgba(122, 196, 228, 0.82)"
NODE_OUTLINE = "rgba(8, 20, 40, 0.88)"
STATION_COLOR = "rgba(244, 177, 92, 0.82)"
STATION_HOT_COLOR = "rgba(255, 138, 101, 0.90)"
STATION_LINE = "rgba(255, 232, 200, 0.70)"
BOUNDARY_LINE = "rgba(78, 160, 194, 0.30)"
BOUNDARY_FILL = "rgba(16, 80, 126, 0.08)"
MAJOR_HIGHWAYS = {"motorway", "trunk", "primary", "secondary", "tertiary"}
EDGE_LOAD_COLORS = {
    "空闲": "rgba(66, 124, 162, 0.58)",
    "畅通": "rgba(82, 176, 214, 0.72)",
    "繁忙": "rgba(94, 201, 173, 0.80)",
    "拥挤": "rgba(188, 101, 126, 0.86)",
}
PYDECK_LOAD_COLORS = {
    "空闲": [66, 124, 162, 125],
    "畅通": [82, 176, 214, 180],
    "繁忙": [94, 201, 173, 200],
    "拥挤": [188, 101, 126, 220],
}
PYDECK_NODE_COLOR = [122, 196, 228, 150]
PYDECK_STATION_COLOR = [244, 177, 92, 175]
PYDECK_STATION_HOT_COLOR = [255, 138, 101, 205]
PYDECK_DARK_MAP_STYLE = "https://basemaps.cartocdn.com/gl/dark-matter-nolabels-gl-style/style.json"
STATION_LOAD_COLORS = [
    [0.0, "rgba(244, 177, 92, 0.58)"],
    [0.55, "rgba(255, 159, 92, 0.74)"],
    [1.0, "rgba(255, 138, 101, 0.88)"],
]


@st.cache_data(show_spinner=False)
def _load_boundary() -> tuple[list[float], list[float]]:
    if not BOUNDARY_PATH.exists():
        return [], []
    payload = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
    polyline = payload["districts"][0]["polyline"].split("|")[0]
    lon_values: list[float] = []
    lat_values: list[float] = []
    for point in polyline.split(";"):
        lon_str, lat_str = point.split(",")
        lon_values.append(float(lon_str))
        lat_values.append(float(lat_str))
    return lon_values, lat_values


@st.cache_data(show_spinner=False)
def _load_osm_roads() -> dict[str, tuple[list[float | None], list[float | None]]]:
    result = {
        "major": ([], []),
        "minor": ([], []),
    }
    if not OSM_ROADS_PATH.exists():
        return result

    payload = json.loads(OSM_ROADS_PATH.read_text(encoding="utf-8"))
    for feature in payload.get("features", []):
        geometry = feature.get("geometry", {})
        coordinates = geometry.get("coordinates", [])
        if geometry.get("type") != "LineString" or len(coordinates) < 2:
            continue

        highway = feature.get("properties", {}).get("highway", "")
        bucket = "major" if highway in MAJOR_HIGHWAYS else "minor"
        lon_values, lat_values = result[bucket]
        for lon, lat in coordinates:
            lon_values.append(float(lon))
            lat_values.append(float(lat))
        lon_values.append(None)
        lat_values.append(None)

    return result


def _build_edge_segments(nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[list[float | None], list[float | None]]:
    node_pos = nodes.set_index("node_id")[["lon", "lat"]].to_dict("index")
    lon_values: list[float | None] = []
    lat_values: list[float | None] = []

    for row in edges.itertuples(index=False):
        start = str(row.node_id1)
        end = str(row.node_id2)
        if start not in node_pos or end not in node_pos:
            continue
        start_pos = node_pos[start]
        end_pos = node_pos[end]
        lon_values.extend([start_pos["lon"], end_pos["lon"], None])
        lat_values.extend([start_pos["lat"], end_pos["lat"], None])

    return lon_values, lat_values


def _edge_metric_lookup(edge_metrics: pd.DataFrame | None) -> dict[str, dict]:
    if edge_metrics is None or edge_metrics.empty:
        return {}
    return edge_metrics.set_index(edge_metrics["edge_id"].astype(str)).to_dict("index")


def _station_metric_lookup(station_metrics: pd.DataFrame | None) -> dict[str, dict]:
    if station_metrics is None or station_metrics.empty:
        return {}
    return station_metrics.set_index(station_metrics["station_id"].astype(str)).to_dict("index")


def _edge_visual_weight(vehicle_count: int, max_count: int, selected_hour: int | None = None) -> float:
    if max_count <= 0:
        load_ratio = 0.0
    else:
        load_ratio = min(vehicle_count / max_count, 1.0)
    pulse = 0.0 if selected_hour is None else ((selected_hour % 6) / 5) * 0.24
    return min(load_ratio + pulse, 1.0)


def _edge_width(vehicle_count: int, max_count: int, selected_hour: int | None = None) -> float:
    return 2.4 + _edge_visual_weight(vehicle_count, max_count, selected_hour) * 7.4


def _add_dynamic_edges(fig: go.Figure, nodes: pd.DataFrame, edges: pd.DataFrame, edge_metrics: pd.DataFrame | None, selected_hour: int | None = None) -> None:
    node_pos = nodes.set_index("node_id")[["lon", "lat"]].to_dict("index")
    metrics_by_edge = _edge_metric_lookup(edge_metrics)
    grouped_lines = {level: {"lon": [], "lat": []} for level in EDGE_LOAD_COLORS}
    grouped_glows = {level: {"lon": [], "lat": []} for level in EDGE_LOAD_COLORS}
    hover_lon: list[float] = []
    hover_lat: list[float] = []
    hover_custom: list[list] = []
    hover_sizes: list[float] = []
    max_count = max((int(metrics.get("vehicle_count", 0)) for metrics in metrics_by_edge.values()), default=0)

    for row in edges.itertuples(index=False):
        edge_id = str(row.edge_id)
        start = str(row.node_id1)
        end = str(row.node_id2)
        if start not in node_pos or end not in node_pos:
            continue
        metrics = metrics_by_edge.get(edge_id, {})
        vehicle_count = int(metrics.get("vehicle_count", 0))
        charging_count = int(metrics.get("charging_vehicle_count", 0))
        load_level = str(metrics.get("load_level", "空闲"))
        length_km = float(metrics.get("length_km", 0))
        start_pos = node_pos[start]
        end_pos = node_pos[end]
        line_group = grouped_lines.setdefault(load_level, {"lon": [], "lat": []})
        glow_group = grouped_glows.setdefault(load_level, {"lon": [], "lat": []})
        line_group["lon"].extend([start_pos["lon"], end_pos["lon"], None])
        line_group["lat"].extend([start_pos["lat"], end_pos["lat"], None])
        glow_group["lon"].extend([start_pos["lon"], end_pos["lon"], None])
        glow_group["lat"].extend([start_pos["lat"], end_pos["lat"], None])
        hover_lon.append((start_pos["lon"] + end_pos["lon"]) / 2)
        hover_lat.append((start_pos["lat"] + end_pos["lat"]) / 2)
        hover_custom.append([edge_id, vehicle_count, charging_count, load_level, length_km])
        hover_sizes.append(_edge_width(vehicle_count, max_count, selected_hour) + 8)

    glow_phase = 0 if selected_hour is None else selected_hour % 4
    glow_width = 4.4 + glow_phase * 0.7

    for load_level, positions in grouped_glows.items():
        if not positions["lon"]:
            continue
        fig.add_trace(
            go.Scattergl(
                x=positions["lon"],
                y=positions["lat"],
                mode="lines",
                line=dict(width=glow_width + 2.2, color=EDGE_GLOW),
                hoverinfo="skip",
                name=f"道路{load_level}光晕",
                showlegend=False,
            )
        )

    for load_level, positions in grouped_lines.items():
        if not positions["lon"]:
            continue
        fig.add_trace(
            go.Scattergl(
                x=positions["lon"],
                y=positions["lat"],
                mode="lines",
                line=dict(width=glow_width, color=EDGE_LOAD_COLORS.get(load_level, EDGE_COLOR)),
                hoverinfo="skip",
                name=f"道路{load_level}",
                showlegend=False,
            )
        )

    if hover_lon:
        fig.add_trace(
            go.Scattergl(
                x=hover_lon,
                y=hover_lat,
                mode="markers",
                marker=dict(size=hover_sizes, color="rgba(255,255,255,0.01)", line=dict(width=0)),
                customdata=hover_custom,
                hovertemplate=(
                    "道路 %{customdata[0]}<br>车辆数 %{customdata[1]}<br>充电车辆 %{customdata[2]}"
                    "<br>负载等级 %{customdata[3]}<br>长度 %{customdata[4]:.2f} km<extra></extra>"
                ),
                name="道路车辆数",
                showlegend=False,
            )
        )


def _rgba_to_hex(rgba: str) -> str:
    values = rgba.removeprefix("rgba(").removesuffix(")").split(",")[:3]
    red, green, blue = [int(float(value.strip())) for value in values]
    return f"#{red:02x}{green:02x}{blue:02x}"


def _format_number(value: object) -> str:
    if value is None:
        return "0"
    if isinstance(value, str) and value.strip() == "":
        return "0"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:.2f}"


def _road_color_by_level(level: str) -> list[int]:
    return PYDECK_LOAD_COLORS.get(level, PYDECK_LOAD_COLORS["畅通"])


def _pydeck_edge_data(nodes: pd.DataFrame, edges: pd.DataFrame, edge_metrics: pd.DataFrame | None, selected_hour: int | None = None) -> list[dict]:
    node_pos = nodes.set_index("node_id")[["lon", "lat"]].to_dict("index")
    metrics_by_edge = _edge_metric_lookup(edge_metrics)
    max_count = max((int(metrics.get("vehicle_count", 0)) for metrics in metrics_by_edge.values()), default=0)
    records: list[dict] = []

    for row in edges.itertuples(index=False):
        edge_id = str(row.edge_id)
        start = str(row.node_id1)
        end = str(row.node_id2)
        if start not in node_pos or end not in node_pos:
            continue
        metrics = metrics_by_edge.get(edge_id, {})
        vehicle_count = int(metrics.get("vehicle_count", 0))
        charging_count = int(metrics.get("charging_vehicle_count", 0))
        load_level = str(metrics.get("load_level", "空闲"))
        length_km = float(metrics.get("length_km", 0))
        records.append(
            {
                "edge_id": edge_id,
                "path": [
                    [float(node_pos[start]["lon"]), float(node_pos[start]["lat"])],
                    [float(node_pos[end]["lon"]), float(node_pos[end]["lat"])],
                ],
                "type": "道路",
                "name": f"道路 {edge_id}",
                "color": _road_color_by_level(load_level),
                "width": 2.8 + _edge_visual_weight(vehicle_count, max_count, selected_hour) * 9.2,
                "vehicle_count": vehicle_count,
                "vehicle_count_text": _format_number(vehicle_count),
                "charging_vehicle_count": charging_count,
                "charging_vehicle_count_text": _format_number(charging_count),
                "load_level": load_level,
                "length_km": round(length_km, 2),
                "length_text": f"{length_km:.2f} km",
                "detail_label_1": "负载等级",
                "detail_value_1": load_level,
                "detail_label_2": "长度",
                "detail_value_2": f"{length_km:.2f} km",
            }
        )
    return records


def _pydeck_station_data(stations: pd.DataFrame, station_metrics: pd.DataFrame | None) -> list[dict]:
    station_lookup = _station_metric_lookup(station_metrics)
    records: list[dict] = []
    for row in stations.itertuples(index=False):
        station_id = str(row.station_id)
        metrics = station_lookup.get(station_id, {})
        vehicle_count = int(metrics.get("vehicle_count", 0))
        charging_count = int(metrics.get("charging_vehicle_count", 0))
        occupancy = float(metrics.get("occupancy_ratio", 0))
        records.append(
            {
                "type": "充电站",
                "name": f"站点 {station_id}",
                "position": [float(row.lon), float(row.lat)],
                "station_edge": str(row.edge),
                "vehicle_count": vehicle_count,
                "vehicle_count_text": _format_number(vehicle_count),
                "charging_vehicle_count": charging_count,
                "charging_vehicle_count_text": _format_number(charging_count),
                "occupancy_ratio": round(occupancy, 2),
                "occupancy_text": f"{occupancy:.0%}",
                "detail_label_1": "所属道路",
                "detail_value_1": str(row.edge),
                "detail_label_2": "占用率",
                "detail_value_2": f"{occupancy:.0%}",
                "radius": 35 + min(vehicle_count, 80) * 2.2,
                "color": [
                    int(PYDECK_STATION_COLOR[0] + min(occupancy, 1.0) * (PYDECK_STATION_HOT_COLOR[0] - PYDECK_STATION_COLOR[0])),
                    int(PYDECK_STATION_COLOR[1] + min(occupancy, 1.0) * (PYDECK_STATION_HOT_COLOR[1] - PYDECK_STATION_COLOR[1])),
                    int(PYDECK_STATION_COLOR[2] + min(occupancy, 1.0) * (PYDECK_STATION_HOT_COLOR[2] - PYDECK_STATION_COLOR[2])),
                    225,
                ],
            }
        )
    return records


def render_pydeck_traffic_map(
    network_data: dict[str, pd.DataFrame | str | int],
    height: int = 680,
    edge_metrics: pd.DataFrame | None = None,
    station_metrics: pd.DataFrame | None = None,
    selected_hour: int | None = None,
    key: str | None = None,
) -> None:
    nodes = network_data["nodes"]
    edges = network_data["edges"]
    stations = network_data["stations"]
    label = str(network_data["label"])
    lon_min, lon_max, lat_min, lat_max = _compute_bounds(nodes)
    edge_data = _pydeck_edge_data(nodes, edges, edge_metrics, selected_hour)
    station_data = _pydeck_station_data(stations, station_metrics) if not stations.empty else []

    pulse_phase = 0 if selected_hour is None else selected_hour % 4
    station_radius = 1.0 + pulse_phase * 0.08
    road_layer = pdk.Layer(
        "PathLayer",
        data=edge_data,
        get_path="path",
        get_color="color",
        get_width="width",
        width_min_pixels=2,
        width_max_pixels=9,
        pickable=True,
        auto_highlight=True,
    )
    station_layer = pdk.Layer(
        "ScatterplotLayer",
        data=station_data,
        get_position="position",
        get_fill_color="color",
        get_radius=f"radius * {station_radius:.2f}",
        radius_min_pixels=5,
        radius_max_pixels=18,
        pickable=True,
        auto_highlight=True,
    )
    node_layer = pdk.Layer(
        "ScatterplotLayer",
        data=[
            {
                "type": "节点",
                "name": f"节点 {row.node_id}",
                "position": [float(row.lon), float(row.lat)],
                "vehicle_count_text": "-",
                "charging_vehicle_count_text": "-",
                "detail_label_1": "节点类型",
                "detail_value_1": "路网节点",
                "detail_label_2": "状态",
                "detail_value_2": "拓扑参考",
            }
            for row in nodes.itertuples(index=False)
        ],
        get_position="position",
        get_fill_color=PYDECK_NODE_COLOR,
        get_radius=18,
        radius_min_pixels=3,
        radius_max_pixels=7,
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
            "<br/><span style='color:#89acc5;'>车辆：</span>{vehicle_count_text}<br/><span style='color:#89acc5;'>充电车辆：</span>{charging_vehicle_count_text}"
            "<br/><span style='color:#89acc5;'>{detail_label_1}：</span>{detail_value_1}<br/><span style='color:#89acc5;'>{detail_label_2}：</span>{detail_value_2}</div>"
        ),
        "style": {"backgroundColor": "transparent", "color": "#d9f7ff"},
    }
    deck = pdk.Deck(
        layers=[road_layer, station_layer, node_layer],
        initial_view_state=view_state,
        map_style=PYDECK_DARK_MAP_STYLE,
        tooltip=tooltip,
    )
    st.caption(f"{label} · {selected_hour:02d}:00 实时态势" if selected_hour is not None else f"{label} · 实时态势")
    st.pydeck_chart(deck, use_container_width=True, height=height, key=key)


def _compute_bounds(nodes: pd.DataFrame) -> tuple[float, float, float, float]:
    lon_min = float(nodes["lon"].min())
    lon_max = float(nodes["lon"].max())
    lat_min = float(nodes["lat"].min())
    lat_max = float(nodes["lat"].max())

    lon_pad = max((lon_max - lon_min) * 0.025, 0.0009)
    lat_pad = max((lat_max - lat_min) * 0.025, 0.0009)
    return lon_min - lon_pad, lon_max + lon_pad, lat_min - lat_pad, lat_max + lat_pad


def _grid_lines(lon_min: float, lon_max: float, lat_min: float, lat_max: float, segments: int = 5) -> list[go.Scattergl]:
    traces: list[go.Scattergl] = []
    lon_step = (lon_max - lon_min) / segments
    lat_step = (lat_max - lat_min) / segments

    for index in range(segments + 1):
        lon = lon_min + lon_step * index
        traces.append(
            go.Scattergl(
                x=[lon, lon],
                y=[lat_min, lat_max],
                mode="lines",
                line=dict(width=1, color=GRID_COLOR),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        lat = lat_min + lat_step * index
        traces.append(
            go.Scattergl(
                x=[lon_min, lon_max],
                y=[lat, lat],
                mode="lines",
                line=dict(width=1, color=GRID_COLOR),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    return traces


def render_road_network_map(
    network_data: dict[str, pd.DataFrame | str | int],
    height: int = 560,
    edge_metrics: pd.DataFrame | None = None,
    station_metrics: pd.DataFrame | None = None,
    selected_hour: int | None = None,
    key: str | None = None,
) -> None:
    nodes = network_data["nodes"]
    edges = network_data["edges"]
    stations = network_data["stations"]
    label = network_data["label"]

    edge_lon, edge_lat = _build_edge_segments(nodes, edges)
    lon_min, lon_max, lat_min, lat_max = _compute_bounds(nodes)
    boundary_lon, boundary_lat = _load_boundary()
    osm_roads = _load_osm_roads()

    fig = go.Figure()

    if boundary_lon and boundary_lat:
        fig.add_trace(
            go.Scattergl(
                x=boundary_lon,
                y=boundary_lat,
                mode="lines",
                fill="toself",
                fillcolor=BOUNDARY_FILL,
                line=dict(width=1.4, color=BOUNDARY_LINE),
                hoverinfo="skip",
                name="区域边界",
                showlegend=False,
            )
        )

    for trace in _grid_lines(lon_min, lon_max, lat_min, lat_max):
        fig.add_trace(trace)

    minor_lon, minor_lat = osm_roads["minor"]
    if minor_lon:
        fig.add_trace(
            go.Scattergl(
                x=minor_lon,
                y=minor_lat,
                mode="lines",
                line=dict(width=0.8, color=OSM_MINOR_COLOR),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    major_lon, major_lat = osm_roads["major"]
    if major_lon:
        fig.add_trace(
            go.Scattergl(
                x=major_lon,
                y=major_lat,
                mode="lines",
                line=dict(width=1.3, color=OSM_MAJOR_COLOR),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scattergl(
            x=edge_lon,
            y=edge_lat,
            mode="lines",
            line=dict(width=5, color=EDGE_GLOW),
            hoverinfo="skip",
            name="道路连接光晕",
            showlegend=False,
        )
    )
    if edge_metrics is None:
        fig.add_trace(
            go.Scattergl(
                x=edge_lon,
                y=edge_lat,
                mode="lines",
                line=dict(width=2.2, color=EDGE_COLOR),
                hoverinfo="skip",
                name="道路连接",
            )
        )
    else:
        _add_dynamic_edges(fig, nodes, edges, edge_metrics, selected_hour)
        fig.add_trace(
            go.Scattergl(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(width=4, color=EDGE_COLOR),
                hoverinfo="skip",
                name="实时道路流量",
            )
        )
    fig.add_trace(
        go.Scattergl(
            x=nodes["lon"],
            y=nodes["lat"],
            mode="markers",
            marker=dict(size=7, color=NODE_COLOR, line=dict(width=0.8, color="rgba(40, 215, 255, 0.85)")),
            text=nodes["node_id"],
            hovertemplate="节点 %{text}<extra></extra>",
            name="路网节点",
        )
    )

    if not stations.empty:
        station_lookup = _station_metric_lookup(station_metrics)
        station_custom = []
        station_sizes = []
        station_colors = []
        for row in stations.itertuples(index=False):
            station_id = str(row.station_id)
            metrics = station_lookup.get(station_id, {})
            vehicle_count = int(metrics.get("vehicle_count", 0))
            charging_count = int(metrics.get("charging_vehicle_count", 0))
            occupancy = float(metrics.get("occupancy_ratio", 0))
            station_custom.append([station_id, str(row.edge), vehicle_count, charging_count, occupancy])
            station_sizes.append(12 + min(vehicle_count, 80) * 0.18)
            station_colors.append(occupancy)
        fig.add_trace(
            go.Scattergl(
                x=stations["lon"],
                y=stations["lat"],
                mode="markers",
                marker=dict(
                    size=station_sizes,
                    color=station_colors,
                    colorscale=STATION_LOAD_COLORS,
                    cmin=0,
                    cmax=1,
                    symbol="diamond",
                    line=dict(width=1.2, color=STATION_LINE),
                ),
                customdata=station_custom,
                hovertemplate=(
                    "站点 %{customdata[0]}<br>所属道路 %{customdata[1]}<br>车辆数 %{customdata[2]}"
                    "<br>充电车辆 %{customdata[3]}<br>占用率 %{customdata[4]:.0%}<extra></extra>"
                ),
                name="充电站点",
            )
        )

    title_suffix = " · 实时态势" if selected_hour is not None else " · 道路网络与站点分布"
    hour_phase = 0 if selected_hour is None else selected_hour % 4
    hour_bg = [
        BG_COLOR,
        "rgba(3, 19, 37, 0.96)",
        "rgba(5, 22, 40, 0.96)",
        "rgba(7, 20, 36, 0.96)",
    ][hour_phase]

    fig.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=34, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=hour_bg,
        font=dict(color="#f4fbff"),
        showlegend=True,
        legend=dict(font=dict(color="#ffffff", size=13), orientation="h", y=1.03, x=0.01, bgcolor="rgba(0,0,0,0)"),
        title={"text": f"{label}{title_suffix}", "font": {"size": 16, "color": "#ffffff"}},
        xaxis=dict(visible=False, range=[lon_min, lon_max], fixedrange=False),
        yaxis=dict(visible=False, range=[lat_min, lat_max], scaleanchor="x", scaleratio=1, fixedrange=False),
        hovermode="closest",
        dragmode="pan",
        datarevision=selected_hour,
        transition={"duration": 450, "easing": "cubic-in-out"},
    )
    config = {"displayModeBar": False, "scrollZoom": True}
    st.plotly_chart(fig, use_container_width=True, config=config, key=key)
