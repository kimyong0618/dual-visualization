from __future__ import annotations

import math

import numpy as np
import pandas as pd

from data.road_network_loader import get_network_options, load_road_network
from data.tri_mamba_artifacts import artifacts_available, load_long_result, load_short_result


SCENARIO_OPTIONS = ["常规增长", "早晚高峰增强", "异常天气扰动"]
LONG_HORIZONS = [30, 60, 90]
SHORT_HORIZONS = [30, 60, 120]

REGION_LABELS = {
    "A": "区域A 中心城区",
    "B": "区域B 北部园区",
    "C": "区域C 东部物流",
    "D": "区域D 南部居住区",
}

SCENARIO_FACTORS = {
    "常规增长": {"demand": 1.00, "volatility": 1.00, "risk": 1.00},
    "早晚高峰增强": {"demand": 1.14, "volatility": 1.18, "risk": 1.15},
    "异常天气扰动": {"demand": 1.28, "volatility": 1.36, "risk": 1.32},
}


def get_forecast_dataset_options() -> dict[str, str]:
    return get_network_options()


def _region_codes(stations: pd.DataFrame) -> pd.Series:
    lon_mid = float(stations["lon"].median())
    lat_mid = float(stations["lat"].median())

    def resolve(row: pd.Series) -> str:
        if row["lon"] <= lon_mid and row["lat"] <= lat_mid:
            return "A"
        if row["lon"] <= lon_mid and row["lat"] > lat_mid:
            return "B"
        if row["lon"] > lon_mid and row["lat"] > lat_mid:
            return "C"
        return "D"

    return stations.apply(resolve, axis=1)


def _station_base_load(stations: pd.DataFrame) -> pd.Series:
    capacity = pd.to_numeric(stations.get("nums", 10), errors="coerce").fillna(10).clip(lower=4)
    lon_rank = stations["lon"].rank(pct=True)
    lat_rank = stations["lat"].rank(pct=True)
    spatial_factor = 0.84 + 0.22 * np.sin(lon_rank * math.pi) + 0.18 * np.cos(lat_rank * math.pi / 2)
    return (capacity * spatial_factor * 0.38).round(2)


def _prepare_station_frame(dataset_key: str, scenario: str) -> pd.DataFrame:
    network_data = load_road_network(dataset_key)
    stations = network_data["stations"].copy()
    if stations.empty:
        return pd.DataFrame(columns=["station_id", "lat", "lon", "nums", "region", "region_label", "base_load_mw", "predicted_load_mw"])

    stations["station_id"] = stations["station_id"].astype(str)
    stations["region"] = _region_codes(stations)
    stations["region_label"] = stations["region"].map(REGION_LABELS)
    stations["base_load_mw"] = _station_base_load(stations)
    factor = SCENARIO_FACTORS[scenario]["demand"]
    region_growth = {"A": 1.22, "B": 1.10, "C": 1.27, "D": 1.08}
    stations["predicted_load_mw"] = stations.apply(
        lambda row: row["base_load_mw"] * factor * region_growth[row["region"]], axis=1
    ).round(2)
    return stations


def build_long_term_forecast(dataset_key: str, scenario: str, horizon_days: int) -> dict[str, pd.DataFrame | dict]:
    if dataset_key == "road" and artifacts_available():
        return load_long_result(horizon_days, SCENARIO_FACTORS[scenario]["demand"])

    stations = _prepare_station_frame(dataset_key, scenario)
    network_data = load_road_network(dataset_key)
    days = np.arange(0, horizon_days + 1, max(horizon_days // 12, 1))
    factor = SCENARIO_FACTORS[scenario]

    region_summary = (
        stations.groupby(["region", "region_label"], as_index=False)
        .agg(
            station_count=("station_id", "count"),
            current_load_mw=("base_load_mw", "sum"),
            horizon_load_mw=("predicted_load_mw", "sum"),
            center_lat=("lat", "mean"),
            center_lon=("lon", "mean"),
        )
        .sort_values("region")
    )
    region_summary["growth_pct"] = (
        (region_summary["horizon_load_mw"] - region_summary["current_load_mw"])
        / region_summary["current_load_mw"].replace(0, np.nan)
        * 100
    ).round(1)
    region_summary["priority"] = np.where(region_summary["growth_pct"] >= 24, "新增候选", "持续观测")

    trend_rows: list[dict] = []
    for day in days:
        progress = day / max(horizon_days, 1)
        for row in region_summary.itertuples(index=False):
            seasonal = 1 + 0.035 * np.sin(progress * math.pi * 2 + ord(row.region) * 0.13)
            value = row.current_load_mw + (row.horizon_load_mw - row.current_load_mw) * (progress ** 1.08) * seasonal
            trend_rows.append({"day": int(day), "region": row.region, "region_label": row.region_label, "predicted_load_mw": round(value, 2)})
    trend = pd.DataFrame(trend_rows)

    city_points = stations.nlargest(min(len(stations), 220), "predicted_load_mw")[
        ["station_id", "lat", "lon", "region", "region_label", "base_load_mw", "predicted_load_mw"]
    ].copy()
    city_points["growth_pct"] = (
        (city_points["predicted_load_mw"] - city_points["base_load_mw"])
        / city_points["base_load_mw"].replace(0, np.nan)
        * 100
    ).round(1)

    hot_regions = region_summary.sort_values("growth_pct", ascending=False).head(2)
    hot_names = "、".join(hot_regions["region"].tolist())
    conclusion = (
        f"{hot_names}未来{horizon_days}天充电需求增长明显，"
        "建议纳入新增站点候选区域，并将高增长片区同步到站点规划模块开展容量优化。"
    )

    metrics = {
        "dataset_label": str(network_data["label"]),
        "city_peak_load": float(region_summary["horizon_load_mw"].sum()),
        "growth_max": float(region_summary["growth_pct"].max()),
        "candidate_regions": int((region_summary["priority"] == "新增候选").sum()),
        "station_count": int(network_data["station_count"]),
        "conclusion": conclusion,
    }
    return {"trend": trend, "region_summary": region_summary, "city_points": city_points, "metrics": metrics}


def build_short_term_forecast(dataset_key: str, scenario: str, horizon_minutes: int) -> dict[str, pd.DataFrame | dict]:
    if dataset_key == "road" and artifacts_available():
        return load_short_result(horizon_minutes, SCENARIO_FACTORS[scenario]["risk"])

    stations = _prepare_station_frame(dataset_key, scenario)
    network_data = load_road_network(dataset_key)
    edges = network_data["edges"].copy()
    factor = SCENARIO_FACTORS[scenario]
    minutes = np.arange(0, horizon_minutes + 1, 5)

    preferred_station = "S12" if "S12" in set(stations["station_id"]) else str(stations.iloc[min(len(stations) - 1, 12)]["station_id"])
    station_row = stations[stations["station_id"] == preferred_station].iloc[0]
    road_alias = "R8"
    raw_edge_id = str(edges.iloc[min(len(edges) - 1, 8)]["edge_id"]) if not edges.empty else "E8"

    short_rows: list[dict] = []
    for minute in minutes:
        progress = minute / max(horizon_minutes, 1)
        surge = 1 / (1 + np.exp(-(minute - 28) / 7))
        wave = 0.035 * np.sin(progress * math.pi * 3)
        station_load = min(0.42 + 0.48 * surge * factor["risk"] + wave, 1.08)
        road_risk = min(0.36 + 0.50 * surge * factor["volatility"] + 0.04 * np.cos(progress * math.pi * 2), 1.08)
        city_load = station_row["predicted_load_mw"] * (0.74 + station_load * 0.52)
        short_rows.append({
            "minute": int(minute),
            "station_load_ratio": round(station_load, 3),
            "road_congestion_risk": round(road_risk, 3),
            "predicted_station_load_mw": round(city_load, 2),
            "dispatch_threshold": 0.82,
        })
    timeline = pd.DataFrame(short_rows)

    station_rank = stations.nlargest(min(len(stations), 10), "predicted_load_mw")[
        ["station_id", "region_label", "nums", "predicted_load_mw"]
    ].copy()
    station_rank["load_ratio"] = np.linspace(0.96, 0.72, len(station_rank)).round(2)
    station_rank["status"] = np.where(station_rank["load_ratio"] >= 0.88, "高负荷", "关注")

    road_rank = pd.DataFrame({
        "road_id": [road_alias, "R16", "R23", "R31", "R42"],
        "source_edge_id": [raw_edge_id, "E16", "E23", "E31", "E42"],
        "congestion_risk": [0.91, 0.84, 0.79, 0.73, 0.68],
        "action": ["调度绕行", "削峰引导", "提高监测", "保持关注", "保持关注"],
    })

    threshold_hits = timeline[timeline["station_load_ratio"] >= 0.82]
    if threshold_hits.empty:
        warning_minute = int(timeline.loc[timeline["station_load_ratio"].idxmax(), "minute"])
        warning_status = "观察"
        conclusion = (
            f"未来{horizon_minutes}分钟内站点{preferred_station}未越过高负荷阈值，"
            f"但{warning_minute}分钟附近负荷达到窗口峰值，道路{road_alias}仍需保持拥堵风险监测。"
        )
    else:
        warning_minute = int(threshold_hits["minute"].iloc[0])
        warning_status = "预警"
        conclusion = (
            f"预计{warning_minute}分钟后站点{preferred_station}进入高负荷状态，道路{road_alias}拥堵风险升高，"
            "建议将短时预测结果同步到实时调度模块，触发车辆调度与动态电价联动。"
        )

    metrics = {
        "station_id": preferred_station,
        "road_id": road_alias,
        "raw_edge_id": raw_edge_id,
        "peak_load_ratio": float(timeline["station_load_ratio"].max()),
        "peak_road_risk": float(timeline["road_congestion_risk"].max()),
        "warning_minute": warning_minute,
        "warning_status": warning_status,
        "conclusion": conclusion,
    }
    return {"timeline": timeline, "station_rank": station_rank, "road_rank": road_rank, "metrics": metrics}


def build_forecast_metrics(long_result: dict, short_result: dict) -> list[dict]:
    long_metrics = long_result["metrics"]
    short_metrics = short_result["metrics"]
    return [
        {"label": "长期峰值需求", "value": f"{long_metrics['city_peak_load']:.0f}", "unit": "MW", "trend": "城市级需求预测"},
        {"label": "最高增长区域", "value": f"{long_metrics['growth_max']:.1f}", "unit": "%", "trend": "辅助站点规划"},
        {"label": "短时高负荷站", "value": str(short_metrics["station_id"]), "unit": "", "trend": f"{short_metrics['warning_minute']}分钟{short_metrics.get('warning_status', '预警')}"},
        {"label": "拥堵风险道路", "value": str(short_metrics["road_id"]), "unit": "", "trend": "辅助实时调度"},
    ]
