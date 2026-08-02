from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import pickle

from openpyxl import load_workbook

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
EXCEL_PATH = ROOT_DIR / "data" / "大型案例.xlsx"
# 磁盘缓存路径：Excel 未变时跳过解析，重启后 < 50 ms 加载
CACHE_PATH = ROOT_DIR / "data" / ".station_data_cache.pkl"

# ---------------------------------------------------------------------------
# 地图常量
# ---------------------------------------------------------------------------
MAP_CENTER: list[float] = [22.93, 113.45]
MAP_ZOOM: int = 11
MAP_HEIGHT: int = 680

# ---------------------------------------------------------------------------
# 充电桩功率 (kW/桩)
# ---------------------------------------------------------------------------
CHARGER_POWER: float = 7.7

# ---------------------------------------------------------------------------
# 充电站等级定义
# ---------------------------------------------------------------------------
STATION_LEVELS: dict = {
    "level4": {"min": 3, "max": 50, "name": "四级充电站"},
    "level3": {"min": 51, "max": 150, "name": "三级充电站"},
    "level2": {"min": 151, "max": 300, "name": "二级充电站"},
    "level1": {"min": 301, "max": float("inf"), "name": "一级充电站"},
}

# ---------------------------------------------------------------------------
# 暗色主题等级颜色 (与 style.css 的 cyan/green/amber 体系一致)
# ---------------------------------------------------------------------------
LEVEL_DARK_COLORS: dict[str, str] = {
    "level1": "#ff6b6b",  # 珊瑚红 — 一级（最高等级，警示）
    "level2": "#ffbc57",  # 琥珀 — 二级（var(--amber)）
    "level3": "#28d7ff",  # 青 — 三级（var(--cyan)）
    "level4": "#32f6a7",  # 绿 — 四级（var(--green)）
}

# ---------------------------------------------------------------------------
# 饼图等级颜色 (与 LEVEL_DARK_COLORS 保持一致)
# ---------------------------------------------------------------------------
PIE_LEVEL_COLORS: list[str] = [
    "#ff6b6b",  # 一级
    "#ffbc57",  # 二级
    "#28d7ff",  # 三级
    "#32f6a7",  # 四级
]

# ---------------------------------------------------------------------------
# 服务区多边形边界色 (暗色主题青色系)
# ---------------------------------------------------------------------------
POLYGON_COLORS_DARK: list[str] = [
    "#28d7ff",
    "#22c4e8",
    "#1cb0d1",
    "#169dba",
    "#1089a3",
    "#0a768c",
    "#046275",
    "#004f5e",
]

# ---------------------------------------------------------------------------
# 阶段配色
# ---------------------------------------------------------------------------
PHASE_COLORS: dict[str, dict] = {
    "优化阶段一": {
        "main": "#28d7ff",
        "heat_gradient": {
            0.2: "#00ffff",
            0.4: "#00bfff",
            0.6: "#1e90ff",
            0.8: "#4169e1",
            1.0: "#7b68ee",
        },
    },
    "优化阶段二": {
        "main": "#32f6a7",
        "heat_gradient": {
            0.2: "#ccffcc",
            0.4: "#99ff99",
            0.6: "#66ff66",
            0.8: "#33ff33",
            1.0: "#00cc00",
        },
    },
    "扩容演化": {
        "main": "#ffbc57",
        "heat_gradient": {
            0.2: "#fff7bc",
            0.4: "#fee391",
            0.6: "#fec44f",
            0.8: "#fe9929",
            1.0: "#d95f0e",
        },
    },
}

# ---------------------------------------------------------------------------
# Excel 列映射 (0-indexed)
# ---------------------------------------------------------------------------
EXCEL_COLUMNS: dict[str, int] = {
    "station_id": 0,   # A列：充电站ID
    "pdn_node": 5,     # F列：PDN节点
    "capacity_s1": 6,  # G列：CapacityS1（阶段一充电桩数）
    "capacity_s2": 7,  # H列：CapacityS2（阶段二充电桩数）
    "selected": 8,     # I列：选中标记
}

# ---------------------------------------------------------------------------
# 缓存数据加载
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="正在加载充电站数据…")
def load_station_data() -> dict:
    """读取大型案例.xlsx 多 Sheet 数据.

    Returns
    -------
    dict
        all_charging_stations : DataFrame
            所有充电站基础位置 (充电站ID, lon, lat, 所属服务区).
        selected_charging_stations : DataFrame
            合并容量信息后的选中充电站.
        all_service_areas : DataFrame
            服务区汇总信息.
    """
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"未找到数据文件: {EXCEL_PATH}")

    # ── 优先读取磁盘缓存（Excel 未改动时跳过解析）──
    excel_mtime = EXCEL_PATH.stat().st_mtime
    if CACHE_PATH.exists() and CACHE_PATH.stat().st_mtime >= excel_mtime:
        with open(CACHE_PATH, "rb") as _f:
            return pickle.load(_f)

    # read_only=True 跳过预加载整个 XML 树，打开速度约快 10-13×
    wb = load_workbook(str(EXCEL_PATH), data_only=True, read_only=True)

    # ── 读取服务区与充电站总表 ──
    ws_main = wb["充电服务区分区情况"]
    charging_stations_base: list[dict] = []

    for row in ws_main.iter_rows(min_row=2, values_only=True):
        try:
            station_id, lng, lat, cluster = row[:4]
            if all(v is not None for v in [station_id, lng, lat, cluster]):
                charging_stations_base.append({
                    "充电站ID": int(station_id),
                    "lon": float(lng),
                    "lat": float(lat),
                    "所属服务区": int(cluster),
                })
        except Exception:
            continue

    stations_base_df = pd.DataFrame(charging_stations_base)

    # ── 读取每个服务区 Sheet ──
    all_stations_detail: list[dict] = []
    service_info_list: list[dict] = []
    service_sheets = [s for s in wb.sheetnames if re.match(r"服务区\d+$", s)]

    for sheet_name in service_sheets:
        try:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if len(rows) < 2:
                continue

            basic_row = rows[1]
            area_id = int(basic_row[0])
            area_lng = float(basic_row[1])
            area_lat = float(basic_row[2])
            pdn_node = (
                str(basic_row[EXCEL_COLUMNS["pdn_node"]]).strip()
                if basic_row[EXCEL_COLUMNS["pdn_node"]] is not None
                else "未配置"
            )

            area_stations: list[int] = []
            area_total_s1 = 0
            area_total_s2 = 0

            for r in rows[4:]:
                try:
                    if r[EXCEL_COLUMNS["station_id"]] is None:
                        continue
                    station_id = int(r[EXCEL_COLUMNS["station_id"]])

                    selected_flag = (
                        str(r[EXCEL_COLUMNS["selected"]]).strip()
                        if r[EXCEL_COLUMNS["selected"]] is not None
                        else ""
                    )
                    if selected_flag != "选中":
                        continue

                    capacity_s1 = (
                        int(r[EXCEL_COLUMNS["capacity_s1"]])
                        if r[EXCEL_COLUMNS["capacity_s1"]] is not None
                        else 0
                    )
                    capacity_s2 = (
                        int(r[EXCEL_COLUMNS["capacity_s2"]])
                        if r[EXCEL_COLUMNS["capacity_s2"]] is not None
                        else 0
                    )

                    all_stations_detail.append({
                        "充电站ID": station_id,
                        "CapacityS1": capacity_s1,
                        "CapacityS2": capacity_s2,
                        "CapacityExpansion": capacity_s2 - capacity_s1,
                    })

                    area_total_s1 += capacity_s1
                    area_total_s2 += capacity_s2
                    area_stations.append(station_id)

                except Exception:
                    continue

            service_info_list.append({
                "服务区ID": area_id,
                "lon": area_lng,
                "lat": area_lat,
                "充电站数量": len(area_stations),
                "充电桩数_阶段1": area_total_s1,
                "充电桩数_阶段2": area_total_s2,
                "充电桩扩容数": area_total_s2 - area_total_s1,
                "PDN节点": pdn_node,
            })

        except Exception:
            continue

    stations_detail_df = pd.DataFrame(all_stations_detail)

    selected_charging_stations = pd.merge(
        stations_base_df,
        stations_detail_df,
        on="充电站ID",
        how="inner",
    ).reset_index(drop=True)

    all_service_areas = (
        pd.DataFrame(service_info_list)
        .sort_values("服务区ID")
        .reset_index(drop=True)
    )

    wb.close()

    result = {
        "all_charging_stations": stations_base_df,
        "selected_charging_stations": selected_charging_stations,
        "all_service_areas": all_service_areas,
    }
    # ── 写入磁盘缓存（下次重启直接读取，跳过 Excel 解析）──
    try:
        with open(CACHE_PATH, "wb") as _f:
            pickle.dump(result, _f)
    except Exception:
        pass
    return result


# ---------------------------------------------------------------------------
# 阶段过滤
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_phase_data(
    _data: dict,
    view_mode: str,
    src_mtime: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """根据阶段过滤充电站和服务区数据.

    缓存键: (view_mode, src_mtime). ``_data`` 加下划线前缀不参与 hash,
    避免对包含 DataFrame 的 dict 做值哈希; 文件 mtime 变化时自动失效。

    Returns
    -------
    (filtered_stations_df, display_df)
    """
    selected = _data["selected_charging_stations"]
    areas = _data["all_service_areas"]

    if view_mode == "优化阶段一":
        phase_stations = selected[selected["CapacityS1"] > 0].copy()
        display_df = areas[areas["充电桩数_阶段1"] > 0].copy()
        display_df["显示充电桩数"] = display_df["充电桩数_阶段1"]
    elif view_mode == "优化阶段二":
        phase_stations = selected[selected["CapacityS2"] > 0].copy()
        display_df = areas[areas["充电桩数_阶段2"] > 0].copy()
        display_df["显示充电桩数"] = display_df["充电桩数_阶段2"]
    else:  # 扩容演化
        phase_stations = selected[selected["CapacityExpansion"] > 0].copy()
        display_df = areas[areas["充电桩扩容数"] > 0].copy()
        display_df["显示充电桩数"] = display_df["充电桩扩容数"]

    display_df["总充电功率"] = display_df["显示充电桩数"] * CHARGER_POWER

    display_areas = display_df["服务区ID"].unique().tolist()
    filtered = phase_stations[
        phase_stations["所属服务区"].isin(display_areas)
    ].copy()

    return filtered, display_df


def _capacity_field_for(view_mode: str) -> str:
    return {
        "优化阶段一": "CapacityS1",
        "优化阶段二": "CapacityS2",
        "扩容演化": "CapacityExpansion",
    }[view_mode]


# ---------------------------------------------------------------------------
# 等级分类
# ---------------------------------------------------------------------------
def classify_station_level(charger_count: int) -> str | None:
    """返回等级键 ('level1'..'level4') 或 None."""
    for key in ["level1", "level2", "level3", "level4"]:
        cfg = STATION_LEVELS[key]
        if charger_count >= cfg["min"] and charger_count < cfg["max"]:
            return key
    return None


def compute_level_distribution(
    filtered_df: pd.DataFrame,
    view_mode: str,
) -> list[dict]:
    """计算四级充电站数量分布."""
    cap_field = _capacity_field_for(view_mode)
    results: list[dict] = []

    for level_key in ["level1", "level2", "level3", "level4"]:
        cfg = STATION_LEVELS[level_key]
        if level_key == "level1":
            count = len(filtered_df[filtered_df[cap_field] >= cfg["min"]])
            range_text = f"≥{cfg['min']} 个充电桩"
        else:
            count = len(
                filtered_df[
                    (filtered_df[cap_field] >= cfg["min"])
                    & (filtered_df[cap_field] < cfg["max"])
                ]
            )
            range_text = f"{cfg['min']} ~ {cfg['max']} 个充电桩"

        results.append({
            "name": cfg["name"],
            "level_key": level_key,
            "count": int(count),
            "color": LEVEL_DARK_COLORS[level_key],
            "range_text": range_text,
            "color_key": f"station_{level_key}",
        })

    return results


# ---------------------------------------------------------------------------
# KPI 计算
# ---------------------------------------------------------------------------
def compute_kpi_values(
    filtered_df: pd.DataFrame,
    display_df: pd.DataFrame,
) -> dict:
    """从过滤后的数据计算核心 KPI."""
    return {
        "total_stations": len(filtered_df),
        "total_power_kw": float(display_df["总充电功率"].sum()),
        "total_areas": len(display_df),
        "total_chargers": float(display_df["显示充电桩数"].sum()),
    }


# ---------------------------------------------------------------------------
# 服务区位置 (用于点击匹配)
# ---------------------------------------------------------------------------
def get_area_positions(display_df: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """返回 {服务区ID: (lat, lng)} 加微抖动."""
    positions: dict[int, tuple[float, float]] = {}
    for _, row in display_df.iterrows():
        area_id = int(row["服务区ID"])
        seed = area_id * 0.00001
        jlat = row["lat"] + np.sin(seed * 1000) * 0.00015
        jlng = row["lon"] + np.cos(seed * 1000) * 0.00015
        positions[area_id] = (jlat, jlng)
    return positions


# ---------------------------------------------------------------------------
# 指标聚合 (单点缓存, 避免地图点击 rerun 时重算 2 项)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def compute_all_metrics(
    _filtered_df: pd.DataFrame,
    _display_df: pd.DataFrame,
    view_mode: str,
    src_mtime: float,
) -> dict:
    """一次性计算 KPI / 等级分布.

    缓存键: (view_mode, src_mtime). DataFrame 参数加 ``_`` 前缀不参与 hash
    (其内容由 get_phase_data 确定, 对相同 (view_mode, src_mtime) 是确定性的)。
    """
    return {
        "kpi": compute_kpi_values(_filtered_df, _display_df),
        "level_data": compute_level_distribution(_filtered_df, view_mode),
    }
