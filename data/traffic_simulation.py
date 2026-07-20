from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SIMULATION_ROOT = ROOT_DIR / "data" / "generated_traffic"


def _simulation_dir(network_key: str, vehicle_count: int, hours: int, seed: int) -> Path:
    return SIMULATION_ROOT / f"{network_key}_{vehicle_count}_{hours}h_seed{seed}"


@st.cache_data(show_spinner=False)
def load_network_simulation(
    network_key: str,
    vehicle_count: int = 10000,
    hours: int = 24,
    seed: int = 42,
) -> dict[str, pd.DataFrame | int | float | str]:
    input_dir = _simulation_dir(network_key, vehicle_count, hours, seed)
    metadata_path = input_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"离线交通仿真数据不存在：{input_dir}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {
        "network_key": metadata["network_key"],
        "vehicle_count": int(metadata["vehicle_count"]),
        "hours": int(metadata["hours"]),
        "seed": int(metadata["seed"]),
        "charging_probability": float(metadata["charging_probability"]),
        "hourly_edge_metrics": pd.read_csv(input_dir / "edge_metrics.csv", dtype={"edge_id": str}),
        "hourly_station_metrics": pd.read_csv(input_dir / "station_metrics.csv", dtype={"station_id": str}),
        "hourly_summary": pd.read_csv(input_dir / "summary.csv", dtype={"busiest_edge": str, "busiest_station": str}),
    }


def build_network_simulation(
    network_key: str,
    vehicle_count: int = 10000,
    hours: int = 24,
    seed: int = 42,
) -> dict[str, pd.DataFrame | int | float | str]:
    return load_network_simulation(network_key, vehicle_count, hours, seed)


def get_hour_snapshot(simulation: dict[str, pd.DataFrame | int | float | str], hour: int) -> dict[str, pd.DataFrame | pd.Series | int]:
    safe_hour = int(hour) % int(simulation["hours"])
    edge_frame = simulation["hourly_edge_metrics"]
    station_frame = simulation["hourly_station_metrics"]
    summary_frame = simulation["hourly_summary"]
    edge_metrics = edge_frame[edge_frame["hour"] == safe_hour].copy()
    station_metrics = station_frame[station_frame["hour"] == safe_hour].copy()
    summary = summary_frame[summary_frame["hour"] == safe_hour].iloc[0]
    bins = [-1, 0, 10, 25, 50, 100, math.inf]
    labels = ["0", "1-10", "11-25", "26-50", "51-100", "100+"]
    histogram = (
        edge_metrics.assign(flow_bucket=pd.cut(edge_metrics["vehicle_count"], bins=bins, labels=labels))
        .groupby("flow_bucket", observed=False)
        .size()
        .reset_index(name="road_count")
    )
    return {
        "hour": safe_hour,
        "edge_metrics": edge_metrics,
        "station_metrics": station_metrics,
        "summary": summary,
        "histogram": histogram,
    }
