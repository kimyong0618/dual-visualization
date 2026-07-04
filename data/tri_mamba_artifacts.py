
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT_DIR / "data" / "tri_mamba_artifacts"
REQUIRED_FILES = [
    "model_metadata.json",
    "short_term_forecast.csv",
    "long_term_forecast.csv",
    "region_summary.csv",
    "city_points.csv",
    "bus_risk_rank.csv",
    "road_risk_rank.csv",
]


@st.cache_data(show_spinner=False)
def artifacts_available() -> bool:
    return ARTIFACT_DIR.exists() and all((ARTIFACT_DIR / name).exists() for name in REQUIRED_FILES)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict[str, Any]:
    if not (ARTIFACT_DIR / "model_metadata.json").exists():
        return {}
    return json.loads((ARTIFACT_DIR / "model_metadata.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_long_result(horizon_days: int, scenario_factor: float) -> dict[str, pd.DataFrame | dict]:
    trend = pd.read_csv(ARTIFACT_DIR / "long_term_forecast.csv")
    summary = pd.read_csv(ARTIFACT_DIR / "region_summary.csv")
    city_points = pd.read_csv(ARTIFACT_DIR / "city_points.csv")
    trend = trend[trend["horizon_days"] == horizon_days].copy()
    summary = summary[summary["horizon_days"] == horizon_days].copy()

    for frame, columns in [
        (trend, ["predicted_load_mw"]),
        (summary, ["current_load_mw", "horizon_load_mw"]),
        (city_points, ["base_load_mw", "predicted_load_mw"]),
    ]:
        for column in columns:
            if column in frame.columns:
                frame[column] = frame[column] * scenario_factor

    summary["growth_pct"] = (
        (summary["horizon_load_mw"] - summary["current_load_mw"])
        / summary["current_load_mw"].replace(0, np.nan)
        * 100
    ).round(1)
    summary["priority"] = np.where(summary["growth_pct"] >= 8, "新增候选", "持续观测")
    city_points["growth_pct"] = (
        (city_points["predicted_load_mw"] - city_points["base_load_mw"])
        / city_points["base_load_mw"].replace(0, np.nan)
        * 100
    ).round(1)

    hot_regions = summary.sort_values("growth_pct", ascending=False).head(2)
    hot_names = "、".join(hot_regions["region"].astype(str).tolist())
    metadata = load_metadata()
    conclusion = (
        f"{hot_names}未来{horizon_days}天电网负荷增长明显，"
        "建议纳入新增站点候选区域，并将高增长片区同步到站点规划模块开展容量优化。"
    )
    metrics = {
        "dataset_label": "番禺电网负荷 · Tri_Mamba",
        "city_peak_load": float(summary["horizon_load_mw"].sum()),
        "growth_max": float(summary["growth_pct"].max()),
        "candidate_regions": int((summary["priority"] == "新增候选").sum()),
        "station_count": int(len(city_points)),
        "conclusion": conclusion,
        "model_label": metadata.get("model", "Tri_Mamba"),
    }
    return {"trend": trend, "region_summary": summary, "city_points": city_points, "metrics": metrics}


@st.cache_data(show_spinner=False)
def load_short_result(horizon_minutes: int, scenario_risk_factor: float) -> dict[str, pd.DataFrame | dict]:
    timeline = pd.read_csv(ARTIFACT_DIR / "short_term_forecast.csv")
    station_rank = pd.read_csv(ARTIFACT_DIR / "bus_risk_rank.csv")
    road_path = ARTIFACT_DIR / "road_risk_rank.csv"
    road_rank = pd.read_csv(road_path) if road_path.exists() else pd.DataFrame()

    timeline = timeline[timeline["horizon_minutes"] == horizon_minutes].copy()
    station_rank = station_rank[station_rank["horizon_minutes"] == horizon_minutes].copy()
    if not road_rank.empty:
        road_rank = road_rank[road_rank["horizon_minutes"] == horizon_minutes].copy()

    timeline["station_load_ratio"] = (timeline["station_load_ratio"] * scenario_risk_factor).clip(upper=1.08)
    timeline["road_congestion_risk"] = (timeline["road_congestion_risk"] * scenario_risk_factor).clip(upper=1.08)
    station_rank["load_ratio"] = (station_rank["load_ratio"] * scenario_risk_factor).clip(upper=1.0)
    station_rank["status"] = np.where(station_rank["load_ratio"] >= 0.88, "高负荷", "关注")
    if not road_rank.empty:
        road_rank["congestion_risk"] = (road_rank["congestion_risk"] * scenario_risk_factor).clip(upper=1.0)

    threshold_hits = timeline[timeline["station_load_ratio"] >= 0.82]
    station_id = str(timeline["station_id"].iloc[-1]) if not timeline.empty else "Bus-未知"
    road_id = str(timeline["road_id"].iloc[-1]) if not timeline.empty else "R8"
    raw_edge_id = str(timeline["raw_edge_id"].iloc[-1]) if not timeline.empty and "raw_edge_id" in timeline.columns else "E8"
    if threshold_hits.empty:
        warning_minute = int(timeline.loc[timeline["station_load_ratio"].idxmax(), "minute"]) if not timeline.empty else horizon_minutes
        warning_status = "观察"
        conclusion = f"未来{horizon_minutes}分钟内{station_id}未越过高负荷阈值，但窗口峰值仍需保持监测。"
    else:
        warning_minute = int(threshold_hits["minute"].iloc[0])
        warning_status = "预警"
        conclusion = f"预计{warning_minute}分钟后{station_id}进入高负荷状态，道路{road_id}拥堵风险升高，建议同步到实时调度模块。"

    metrics = {
        "station_id": station_id,
        "road_id": road_id,
        "raw_edge_id": raw_edge_id,
        "peak_load_ratio": float(timeline["station_load_ratio"].max()) if not timeline.empty else 0.0,
        "peak_road_risk": float(timeline["road_congestion_risk"].max()) if not timeline.empty else 0.0,
        "warning_minute": warning_minute,
        "warning_status": warning_status,
        "conclusion": conclusion,
    }
    return {"timeline": timeline, "station_rank": station_rank, "road_rank": road_rank, "metrics": metrics}
