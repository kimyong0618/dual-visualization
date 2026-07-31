from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial import ConvexHull

from data.station_planning_data import LEVEL_DARK_COLORS, STATION_LEVELS, get_area_positions


def prepare_station_groups(
    filtered_df: pd.DataFrame,
) -> dict[int, pd.DataFrame]:
    """按所属服务区分组充电站."""
    return {
        int(area_id): group
        for area_id, group in filtered_df.groupby("所属服务区")
    }


def get_station_color(
    charger_count: int,
    is_selected: bool,
) -> tuple[str, float, float]:
    """按充电桩数量和选中状态返回 (颜色, 半径, 透明度)."""
    if is_selected:
        return "#FFD700", 3.5, 0.92

    if charger_count >= STATION_LEVELS["level1"]["min"]:
        return LEVEL_DARK_COLORS["level1"], 3.2, 0.7
    if charger_count >= STATION_LEVELS["level2"]["min"]:
        return LEVEL_DARK_COLORS["level2"], 2.9, 0.6
    if charger_count >= STATION_LEVELS["level3"]["min"]:
        return LEVEL_DARK_COLORS["level3"], 2.6, 0.5
    if charger_count >= STATION_LEVELS["level4"]["min"]:
        return LEVEL_DARK_COLORS["level4"], 2.3, 0.4

    return "#00e5ff", 2.0, 0.3


def _compact_range(range_text: str) -> str:

    return (
        range_text
        .replace(" 个充电桩", "桩")
        .replace(" ~ ", "-")
    )


def build_dark_legend_html(levels: list[dict] | None = None) -> str:
    """暗色主题地图图例 HTML (用于 Folium 叠加层).

    Parameters
    ----------
    levels
        可选的等级描述列表, 每项含 ``name``/``color``/``range_text``。
        缺省时回退到 STATION_LEVELS 硬编码, 保证 PyDeck 路径兼容。
    """
    if levels is None:
        levels = [
            {"name": "一级充电站", "color": LEVEL_DARK_COLORS["level1"],
             "range_text": "≥301桩"},
            {"name": "二级充电站", "color": LEVEL_DARK_COLORS["level2"],
             "range_text": "151-300桩"},
            {"name": "三级充电站", "color": LEVEL_DARK_COLORS["level3"],
             "range_text": "51-150桩"},
            {"name": "四级充电站", "color": LEVEL_DARK_COLORS["level4"],
             "range_text": "3-50桩"},
        ]

    rows = "".join(
        '<div style="display:flex;align-items:center;'
        f'margin-bottom:{"5px" if i < len(levels) - 1 else "0"};">'
        f'<div style="width:14px;height:14px;border-radius:50%;'
        f'background-color:{lv["color"]};margin-right:8px;'
        f'box-shadow:0 0 6px {lv["color"]};"></div>'
        # 图例采用与旧项目一致的紧凑格式 (≥301桩 / 151-300桩)
        f'<span>{lv["name"]} ({_compact_range(lv["range_text"])})</span></div>'
        for i, lv in enumerate(levels)
    )
    return (
        '<div style="'
        "position:fixed; top:20px; left:20px; z-index:1000; "
        "background-color:rgba(4,14,32,0.88); color:#d9f7ff; "
        "padding:12px 15px; border-radius:10px; font-family:Arial,sans-serif; "
        "font-size:13px; border:1px solid rgba(40,215,255,0.35); "
        "box-shadow:0 0 18px rgba(40,215,255,0.18);"
        '">'
        '<div style="font-weight:bold;margin-bottom:8px;text-align:center;'
        f'color:#28d7ff;">⚡ 充电站等级</div>{rows}</div>'
    )


def compute_convex_hull_polygon(
    group: pd.DataFrame,
) -> list[tuple[float, float]] | None:
    """对一组站点坐标计算 ConvexHull 多边形顶点 [(lon, lat), ...].

    少于3个点返回 None.
    """
    points = group[["lon", "lat"]].values
    if len(points) < 3:
        return None
    try:
        hull = ConvexHull(points)
        return [(float(p[0]), float(p[1])) for p in points[hull.vertices]]
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def compute_area_hulls(
    filtered_df: pd.DataFrame,
) -> dict[int, list[tuple[float, float]]]:
    """缓存: 按服务区计算凸包顶点 {服务区ID: [(lon, lat), ...]}.

    供 folium 多边形层与点击命中测试共用, 避免每次 rerun 重复 groupby + ConvexHull。
    """
    groups = prepare_station_groups(filtered_df)
    out: dict[int, list[tuple[float, float]]] = {}
    for area_id, group in groups.items():
        hull = compute_convex_hull_polygon(group)
        if hull is not None:
            out[area_id] = hull
    return out


def _point_in_convex_polygon(
    point: tuple[float, float],
    vertices: list[tuple[float, float]],
) -> bool:
    n = len(vertices)
    if n < 3:
        return False
    px, py = point
    sign = 0
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if cross == 0:
            continue
        cur = 1 if cross > 0 else -1
        if sign == 0:
            sign = cur
        elif sign != cur:
            return False
    return True


def find_area_by_point(
    filtered_df: pd.DataFrame,
    display_df: pd.DataFrame,
    click_lat: float,
    click_lng: float,
) -> int | None:
    """通过点-在-凸包内测试定位点击点所属服务区.

    优先用缓存凸包的纯几何包含测试; 无凸包的服务区回退到最近中心匹配.
    """
    hulls = compute_area_hulls(filtered_df)

    # ── 1. 凸包包含测试 (使用缓存顶点, 无需重算 ConvexHull) ──
    for area_id, vertices in hulls.items():
        if _point_in_convex_polygon((click_lng, click_lat), vertices):
            return int(area_id)

    # ── 2. 回退: 最近服务区中心 (带阈值) ──
    area_positions = get_area_positions(display_df)
    min_dist = float("inf")
    nearest_area = None
    for area_id, (a_lat, a_lng) in area_positions.items():
        dist = (a_lat - click_lat) ** 2 + (a_lng - click_lng) ** 2
        if dist < min_dist:
            min_dist = dist
            nearest_area = area_id

    # 阈值: 约 500m (0.0045 平方度)
    if nearest_area is not None and min_dist < 0.0045:
        return nearest_area

    return None
