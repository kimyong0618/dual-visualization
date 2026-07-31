"""充电站地图 — Folium 版本.

交互: 地图点击 → 选中服务区 → 右侧详情面板更新。
底图: CartoDB dark_all (免费, 无需 API Key).

切换方式: 在 pages/station_planning.py 中 import 本文件:
    from components.station_map_folium import render_station_map, handle_map_click
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import folium
from folium.plugins import Fullscreen, HeatMap, MarkerCluster
from streamlit_folium import st_folium

from data.station_planning_data import (
    MAP_ZOOM,
    PHASE_COLORS,
    POLYGON_COLORS_DARK,
    get_area_positions,
)
from components.station_map_shared import (
    build_dark_legend_html,
    compute_area_hulls,
    find_area_by_point,
    get_station_color,
    prepare_station_groups,
)

# ---------------------------------------------------------------------------
# 底图 URL
# ---------------------------------------------------------------------------
# 主底图: GeoQ PurplishBlue (国内可访问的深色底图, 解决 CartoDB 国内被墙/超时
# 导致的大片白空白)。ArcGIS 瓦片 URL 顺序为 {z}/{y}/{x}。
GEOQ_DARK_TILE_URL = (
    "https://map.geoq.cn/ArcGIS/rest/services/ChinaOnlineStreetPurplishBlue"
    "/MapServer/tile/{z}/{y}/{x}"
)
GEOQ_DARK_TILE_ATTR = '&copy; <a href="https://www.geoq.cn/">GeoQ</a>'

# 备用底图: CartoDB dark (海外快速, 国内可能超时)
DARK_TILE_URL = (
    "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
)
DARK_TILE_ATTR = (
    '&copy; <a href="https://www.openstreetmap.org/copyright">OSM</a> '
    '&copy; <a href="https://carto.com/">CARTO</a>'
)

# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------

def render_station_map(
    data: dict,
    view_mode: str,
    center: list[float],
    map_height: int,
    selected_area: int | None,
    key: str = "station_folium_map",
) -> dict | None:
    """渲染 Folium 充电站地图.

    Returns
    -------
    dict | None
        st_folium 返回的点击数据, 包含 "last_object_clicked" 键.
    """
    display_df = data.get("_display_df")
    filtered_df = data.get("_filtered_df")
    level_data = data.get("_level_data")

    if display_df is None or filtered_df is None:
        return None

    phase_config = PHASE_COLORS.get(view_mode, PHASE_COLORS["优化阶段一"])
    phase_color = phase_config["main"]
    heat_gradient = phase_config["heat_gradient"]

    m = folium.Map(
        location=center,
        zoom_start=MAP_ZOOM,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
        width="100%",
        height=map_height,
    )

    # ── 深色底色: 瓦片未加载/被墙时避免浅色空白 ──
    # CartoDB 瓦片在国内可能加载缓慢或失败, Leaflet 默认 .leaflet-container
    # 背景为 #ddd (浅灰), 会在深色页面中形成大片白空白。强制深色底, 保证
    # 站点/服务区多边形/热力图始终可见。
    m.get_root().html.add_child(
        folium.Element(
            "<style>"
            "html,body{margin:0;padding:0;background:#030b16 !important;}"
            ".leaflet-container{background:#061426 !important;}"
            ".leaflet-tile-pane{background:#061426;}"
            ".leaflet-control-zoom a,.leaflet-control-layers-toggle{"
            "background:rgba(4,20,40,0.92)!important;color:#7ce7ff!important;"
            "border-color:rgba(40,215,255,0.35)!important;}"
            "</style>"
        )
    )

    # ── 底图: 主用 GeoQ 深色 (国内可访问), 备用 CartoDB ──
    main_tile = folium.TileLayer(
        tiles=GEOQ_DARK_TILE_URL,
        attr=GEOQ_DARK_TILE_ATTR,
        name="深色底图 (GeoQ)",
        overlay=False,
        control=False,
    )
    main_tile.add_to(m)
    # 备用底图 (海外/网络好时可切换)
    folium.TileLayer(
        tiles=DARK_TILE_URL,
        attr=DARK_TILE_ATTR,
        name="CartoDB Dark (备用)",
        overlay=False,
        control=True,
    ).add_to(m)

    # ── 站点层 ──
    _add_station_layer(m, filtered_df, view_mode, selected_area)

    # ── 服务区边界 ──
    _add_polygon_layer(m, filtered_df, selected_area)

    # ── 热力图 ──
    _add_heatmap_layer(m, filtered_df, heat_gradient)

    # ── 服务区中心标记 (MarkerCluster + disableClusteringAtZoom=1,
    #    视觉上无聚合效果, 但保留 SVG 渲染确保 tooltip 正常) ──
    _add_service_area_markers(m, display_df, phase_color, selected_area)

    # ── 图例 (优先用与顶部 chip 一致的等级数据) ──
    m.get_root().html.add_child(folium.Element(build_dark_legend_html(level_data)))

    # ── 控件 ──
    Fullscreen(position="topright").add_to(m)
    folium.LayerControl().add_to(m)

    # ── Leaflet 尺寸修正: 强制触发 resize + invalidateSize ──
    # try/catch 包裹: streamlit-folium rerun 时旧 map 可能已被销毁,
    # 对其调用 invalidateSize() 会触发 "getZoom on undefined" 控制台错误;
    # 逐次守卫可避免单个陈旧实例中断整个尺寸修正流程。
    m.get_root().html.add_child(
        folium.Element(
            "<script>"
            "setTimeout(function(){"
            "  try{window.dispatchEvent(new Event('resize'));}catch(e){}"
            "  for(const k in window){"
            "    try{"
            "      var mk=window[k];"
            "      if(mk&&mk instanceof L.Map&&typeof mk.invalidateSize==='function'){"
            "        mk.invalidateSize();"
            "      }"
            "    }catch(e){}"
            "  }"
            "},200);"
            "</script>"
        )
    )

    # ── 渲染 ──
    map_data = st_folium(
        m,
        width=None,
        height=map_height,
        returned_objects=["last_clicked"],
        key=key,
    )

    return map_data


def handle_map_click(
    map_data: dict | None,
    display_df: pd.DataFrame,
    filtered_df: pd.DataFrame | None = None,
) -> bool:
    """处理 Folium 地图点击, 匹配服务区.

    监听 last_clicked (地图任意位置点击, 含服务区中心圆点).
    MarkerCluster 在当前 streamlit-folium 版本下可能拦截要素 click 事件
    导致 last_object_clicked 不更新, 改用 last_clicked 确保点击可靠触发。
    去重用简单 dict 比较; 匹配优先凸包包含测试, 回退最近中心。

    Returns
    -------
    bool
        True 表示匹配成功 (需要 st.rerun()).
    """
    import streamlit as st

    if map_data is None:
        return False

    current_click = map_data.get("last_clicked")
    if current_click is None:
        return False

    # 去重 (与旧项目对齐: 直接比较 dict)
    last = st.session_state.get("last_processed_click")
    if last is not None and last == current_click:
        return False
    st.session_state["last_processed_click"] = current_click

    try:
        click_lat = float(current_click["lat"])
        click_lng = float(current_click["lng"])
    except (KeyError, TypeError, ValueError):
        return False

    # 匹配服务区: 优先凸包包含测试, 回退最近中心
    if filtered_df is not None:
        matched = find_area_by_point(filtered_df, display_df, click_lat, click_lng)
    else:
        matched = _nearest_area_by_center(display_df, click_lat, click_lng)

    if matched is not None and st.session_state.get("selected_area") != matched:
        st.session_state["selected_area"] = matched
        return True

    return False


def _nearest_area_by_center(
    display_df: pd.DataFrame,
    click_lat: float,
    click_lng: float,
    threshold: float = 0.0045,
) -> int | None:
    """回退: 最近服务区中心匹配 (带阈值, 约 500m)."""
    area_positions = get_area_positions(display_df)
    min_dist = float("inf")
    nearest_area = None
    for area_id, (a_lat, a_lng) in area_positions.items():
        dist = (a_lat - click_lat) ** 2 + (a_lng - click_lng) ** 2
        if dist < min_dist:
            min_dist = dist
            nearest_area = area_id
    if nearest_area is not None and min_dist < threshold:
        return nearest_area
    return None


# ---------------------------------------------------------------------------
# 内部实现
# ---------------------------------------------------------------------------

def _capacity_field_for(view_mode: str) -> str:
    return {
        "优化阶段一": "CapacityS1",
        "优化阶段二": "CapacityS2",
        "扩容演化": "CapacityExpansion",
    }[view_mode]


def _add_station_layer(
    m: folium.Map,
    filtered_df: pd.DataFrame,
    view_mode: str,
    selected_area: int | None,
) -> None:
    """添加充电站 CircleMarker 层."""
    layer = folium.FeatureGroup(name="充电站位置", show=True)
    cap_field = _capacity_field_for(view_mode)

    for _, row in filtered_df.iterrows():
        charger_count = int(row.get(cap_field, 0))
        is_selected = (
            selected_area is not None
            and int(row["所属服务区"]) == selected_area
        )
        color, radius, opacity = get_station_color(charger_count, is_selected)

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=radius,
            stroke=False,
            fill=True,
            fill_color=color,
            fill_opacity=opacity,
            interactive=False,
        ).add_to(layer)

    layer.add_to(m)


def _add_polygon_layer(
    m: folium.Map,
    filtered_df: pd.DataFrame,
    selected_area: int | None,
) -> None:
    """添加服务区 ConvexHull 边界 (默认隐藏, 在 LayerControl 中可开启)."""
    layer = folium.FeatureGroup(name="服务区边界", show=False)
    groups = prepare_station_groups(filtered_df)
    hulls = compute_area_hulls(filtered_df)  # 缓存顶点, 避免重复 ConvexHull

    for idx, (area_id, group) in enumerate(groups.items()):
        hull_coords = hulls.get(area_id)
        if hull_coords is None:
            continue

        polygon_coords = [(p[1], p[0]) for p in hull_coords]  # (lat, lon)

        if area_id == selected_area:
            border_color = "#FFD700"
            border_weight = 4
            border_opacity = 1.0
            fill_color = "#ffbc57"  # amber, 与设计系统强调色一致
            fill_opacity = 0.10
        else:
            border_color = POLYGON_COLORS_DARK[idx % len(POLYGON_COLORS_DARK)]
            border_weight = 1.8
            border_opacity = 0.65
            fill_color = border_color
            fill_opacity = 0.05

        folium.Polygon(
            locations=polygon_coords,
            color=border_color,
            weight=border_weight,
            opacity=border_opacity,
            fill=True,
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            tooltip=f"服务区 {area_id}<br>充电站数量: {len(group)}",
        ).add_to(layer)

    layer.add_to(m)


def _add_heatmap_layer(
    m: folium.Map,
    filtered_df: pd.DataFrame,
    heat_gradient: dict,
) -> None:
    """添加充电站密度热力图."""
    heat_data = [
        [row["lat"], row["lon"], 1]
        for _, row in filtered_df.iterrows()
    ]
    HeatMap(
        heat_data,
        radius=16,
        blur=10,
        min_opacity=0.12,
        gradient=heat_gradient,
        overlay=True,
        control=True,
        show=True,
        name="热力图",
    ).add_to(m)


def _add_service_area_markers(
    m: folium.Map,
    display_df: pd.DataFrame,
    phase_color: str,
    selected_area: int | None,
) -> None:
    """添加服务区中心标记 (与旧项目对齐).

    使用 MarkerCluster 但设置 disableClusteringAtZoom=1, 即 z≥1 时不聚合,
    视觉上等同于关闭聚合簇; 同时 MarkerCluster 内部走 SVG 渲染 (不受
    prefer_canvas=True 影响), 确保 CircleMarker 的 tooltip 正常触发。
    CircleMarker 的 radius 为像素, 不随 zoom 变化, 放大时不会变大。
    """
    cluster = MarkerCluster(
        name="服务区中心",
        spiderfyOnMaxZoom=True,
        showCoverageOnHover=False,
        zoomToBoundsOnClick=True,
        disableClusteringAtZoom=1,
    ).add_to(m)

    for _, row in display_df.iterrows():
        area_id = int(row["服务区ID"])
        seed = area_id * 0.00001
        jlat = row["lat"] + np.sin(seed * 1000) * 0.00015
        jlng = row["lon"] + np.cos(seed * 1000) * 0.00015

        radius = max(6, row["显示充电桩数"] / 120)

        if selected_area == area_id:
            bd_color, bd_width = "#FFD700", 5
        else:
            bd_color, bd_width = "white", 2

        tooltip_html = (
            f'<div style="width:280px;font-family:Arial,sans-serif;'
            f'color:#d9f7ff;background:rgba(3,16,32,0.94);'
            f'border:1px solid rgba(40,215,255,0.35);border-radius:10px;'
            f'padding:10px 12px;box-shadow:0 0 18px rgba(40,215,255,0.18);">'
            f'<h4 style="margin:0 0 8px;color:#7ce7ff;">📍 服务区 {area_id}</h4>'
            f"<span style='color:#89acc5;'>PDN节点：</span>{row['PDN节点']}<br>"
            f"<span style='color:#89acc5;'>当前阶段充电桩总数：</span>{row['显示充电桩数']} 个<br>"
            f"<span style='color:#89acc5;'>包含充电站数：</span>{row['充电站数量']} 个<br>"
            f"<span style='color:#89acc5;'>总充电功率：</span>{row['总充电功率']:.1f} kW<br></div>"
        )

        folium.CircleMarker(
            location=[jlat, jlng],
            radius=radius,
            color=bd_color,
            weight=bd_width,
            fill=True,
            fill_color=phase_color,
            fill_opacity=0.95,
            tooltip=folium.Tooltip(tooltip_html, sticky=True),
        ).add_to(cluster)
