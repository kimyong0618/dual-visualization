from __future__ import annotations

import pandas as pd
import pydeck as pdk
import streamlit as st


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
