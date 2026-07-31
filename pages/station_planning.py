from __future__ import annotations

import streamlit as st
from pathlib import Path

from components.panel import (
    render_section_header
)
from components.station_panels import (
    DISPLAY_MODE_OPTIONS,
    PHASE_OPTIONS,
    render_kpi_group,
    render_level_legend,
    render_phase_selector,
    render_service_area_detail,
    render_service_area_selector,
)
from charts.station_charts import (
    render_station_level_pie,
)
from data.station_planning_data import (
    EXCEL_PATH,
    MAP_CENTER,
    MAP_HEIGHT,
    compute_all_metrics,
    get_phase_data,
    load_station_data,
)

# ═══════════════════════════════════════════════════════════════════════
# 地图引擎切换: 修改 USE_FOLIUM 即可
# ═══════════════════════════════════════════════════════════════════════
USE_FOLIUM = True

if USE_FOLIUM:
    from components.station_map_folium import render_station_map, handle_map_click
else:
    from components.station_map_pydeck import render_station_map

    def handle_map_click(*_args, **_kwargs) -> bool:
        return False  # PyDeck 无点击回传


_PAGE_CSS_PATH = Path(__file__).resolve().parents[1] / "assets" / "station_planning.css"


def _load_page_style() -> None:
    """加载站点规划页面专属样式."""
    css = _PAGE_CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session 初始化
# ---------------------------------------------------------------------------
def _init_session() -> None:
    defaults = {
        "selected_area": None,
        "last_processed_click": None,
        "display_mode": "chart",
        "station_view_mode": PHASE_OPTIONS[0],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ---------------------------------------------------------------------------
# 主渲染入口
# ---------------------------------------------------------------------------
def render() -> None:
    _init_session()
    _load_page_style()

    # ── 加载数据 ──
    try:
        data = load_station_data()
    except FileNotFoundError:
        st.warning("未找到充电站数据文件 (data/大型案例.xlsx)，请确认文件已复制。")
        return

    # ── 阶段选择 ──
    view_mode = render_phase_selector(st.session_state["station_view_mode"])
    st.session_state["station_view_mode"] = view_mode

    src_mtime = EXCEL_PATH.stat().st_mtime
    filtered_df, display_df = get_phase_data(data, view_mode, src_mtime)

    metrics = compute_all_metrics(filtered_df, display_df, view_mode, src_mtime)
    kpi = metrics["kpi"]
    level_data = metrics["level_data"]

    # ── 验证选中状态 ──
    display_areas = display_df["服务区ID"].unique().tolist()
    if st.session_state["selected_area"] is not None:
        if st.session_state["selected_area"] not in display_areas:
            st.session_state["selected_area"] = None

    selected_area: int | None = st.session_state["selected_area"]

    # ── 地图中心 ──
    map_center = list(MAP_CENTER)
    if selected_area is not None:
        area_row = display_df[display_df["服务区ID"] == selected_area]
        if not area_row.empty:
            map_center = [
                float(area_row.iloc[0]["lat"]),
                float(area_row.iloc[0]["lon"]),
            ]

    render_level_legend(level_data)

    left, center, right = st.columns([1.1, 2.1, 1.5], gap="medium")

    # ── 左侧面板 ──
    with left:
        with st.container(border=True):
            render_section_header("站点信息", "INFO")

            render_kpi_group(
                total_stations=kpi["total_stations"],
                total_power_kw=kpi["total_power_kw"],
                total_areas=kpi["total_areas"],
                total_chargers=kpi["total_chargers"],
            )

        # PyDeck 模式下的服务区选择器
        if not USE_FOLIUM:
            with st.container(border=True):
                render_section_header("服务区选择", "SELECT")
                chosen = render_service_area_selector(display_df, selected_area)
                if chosen != selected_area:
                    st.session_state["selected_area"] = chosen
                    st.rerun()
                selected_area = st.session_state["selected_area"]

    # ── 中间面板(地图) ──
    with center:
        with st.container(border=True):
            chart_title = {
                "优化阶段一": "优化阶段一布局",
                "优化阶段二": "优化阶段二布局",
                "扩容演化": "扩容演化分析",
            }.get(view_mode, view_mode)

            render_section_header(f"充电站选址 · {chart_title}", "MAP")

            map_data_bundle = {
                "_display_df": display_df,
                "_filtered_df": filtered_df,
                "_level_data": level_data,
            }

            map_result = render_station_map(
                data=map_data_bundle,
                view_mode=view_mode,
                center=map_center,
                map_height=MAP_HEIGHT,
                selected_area=selected_area,
                key=f"station_map_{view_mode}",
            )

            if USE_FOLIUM and map_result is not None:
                if handle_map_click(map_result, display_df, filtered_df):
                    st.rerun()

    # ── 右侧面板 ──
    with right:
        mode = st.segmented_control(
            "显示模式",
            options=DISPLAY_MODE_OPTIONS,
            selection_mode="single",
            default=st.session_state["display_mode"],
            key="station_display_mode_seg",
            format_func=lambda x: "📊 等级分布" if x == "chart" else "🎯 服务区详情",
            label_visibility="collapsed",
        )
        st.session_state["display_mode"] = mode or "chart"
        display_mode = st.session_state["display_mode"]

        if display_mode == "chart":
            with st.container(border=True):
                render_section_header("充电站等级分布", "PIE")
                render_station_level_pie(filtered_df, view_mode)
        else:
            with st.container(border=True):
                render_section_header("服务区详情", "DETAIL")
                if selected_area is not None:
                    area_row = display_df[display_df["服务区ID"] == selected_area]
                    if not area_row.empty:
                        stations_in_area = filtered_df[
                            filtered_df["所属服务区"] == selected_area
                        ]
                        render_service_area_detail(
                            area_row.iloc[0],
                            stations_in_area,
                            view_mode,
                        )
                    else:
                        st.info("未找到该服务区数据。")
                else:
                    msg = (
                        "点击地图中的服务区以查看详情。"
                        if USE_FOLIUM
                        else "在左侧下拉框中选择服务区以查看详情。"
                    )
                    st.info(msg)
