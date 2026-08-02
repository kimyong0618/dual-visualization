from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from data.road_network_loader import load_road_network
from utils.pathfinding import _edge_aliases, prepare_network_graph, sample_od_pairs, select_charging_station_for_path, shortest_path_edges

ROOT_DIR = Path(__file__).resolve().parents[1]
SIMULATION_ROOT = ROOT_DIR / "data" / "generated_traffic"


def _hourly_weights(hours: int) -> np.ndarray:
    hour_values = np.arange(hours)
    morning_peak = np.exp(-0.5 * ((hour_values - 8) / 2.2) ** 2)
    evening_peak = np.exp(-0.5 * ((hour_values - 18) / 2.8) ** 2)
    base = np.full(hours, 0.35)
    weights = base + morning_peak + evening_peak * 1.15
    return weights / weights.sum()


def _hourly_vehicle_counts(vehicle_count: int, hours: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multinomial(vehicle_count, _hourly_weights(hours)).astype(int)


def _load_level(value: int, p75: float, p92: float) -> str:
    if value <= 0:
        return "空闲"
    if value >= p92:
        return "拥挤"
    if value >= p75:
        return "繁忙"
    return "畅通"


def _simulation_dir(network_key: str, vehicle_count: int, hours: int, seed: int) -> Path:
    return SIMULATION_ROOT / f"{network_key}_{vehicle_count}_{hours}h_seed{seed}"


def generate_network_simulation(
    network_key: str,
    vehicle_count: int = 10000,
    hours: int = 24,
    seed: int = 42,
    charging_probability: float = 0.2,
) -> dict[str, pd.DataFrame | int | float | str]:
    network_data = load_road_network(network_key)
    nodes = network_data["nodes"]
    edges = network_data["edges"]
    stations = network_data["stations"]
    prepared = prepare_network_graph(nodes, edges, stations)
    graph = prepared["graph"]
    station_edge_map = prepared["station_edge_map"]
    edge_lengths = prepared["edge_lengths"]
    rng = np.random.default_rng(seed)

    edge_ids = edges["edge_id"].astype(str).tolist()
    station_ids = stations["station_id"].astype(str).tolist() if not stations.empty else []
    edge_counts: dict[tuple[int, str], dict[str, int]] = defaultdict(lambda: {"vehicle_count": 0, "charging_vehicle_count": 0})
    station_counts: dict[tuple[int, str], dict[str, int]] = defaultdict(lambda: {"vehicle_count": 0, "charging_vehicle_count": 0})
    path_cache: dict[tuple[str, str], list[str]] = {}
    hourly_counts = _hourly_vehicle_counts(vehicle_count, hours, rng)

    for hour, count in enumerate(hourly_counts):
        od_pairs = sample_od_pairs(nodes, int(count), rng)
        for origin, destination in od_pairs:
            cache_key = (origin, destination)
            path_edge_ids = path_cache.get(cache_key)
            if path_edge_ids is None:
                path_edge_ids = shortest_path_edges(graph, origin, destination)
                path_cache[cache_key] = path_edge_ids
            if not path_edge_ids:
                continue

            station_id = select_charging_station_for_path(path_edge_ids, station_edge_map, rng) if rng.random() < charging_probability else None
            for edge_id in path_edge_ids:
                metrics = edge_counts[(hour, edge_id)]
                metrics["vehicle_count"] += 1
                if station_id and any(station_id in station_edge_map.get(alias, []) for alias in _edge_aliases(edge_id)):
                    metrics["charging_vehicle_count"] += 1
            if station_id:
                metrics = station_counts[(hour, station_id)]
                metrics["vehicle_count"] += 1
                metrics["charging_vehicle_count"] += 1

    edge_rows: list[dict] = []
    for hour in range(hours):
        for edge_id in edge_ids:
            metrics = edge_counts[(hour, edge_id)]
            edge_rows.append(
                {
                    "hour": hour,
                    "edge_id": edge_id,
                    "vehicle_count": metrics["vehicle_count"],
                    "charging_vehicle_count": metrics["charging_vehicle_count"],
                    "length_km": round(float(edge_lengths.get(edge_id, 0)), 3),
                }
            )
    edge_frame = pd.DataFrame(edge_rows)
    positive_counts = edge_frame.loc[edge_frame["vehicle_count"] > 0, "vehicle_count"]
    p75 = float(positive_counts.quantile(0.75)) if not positive_counts.empty else 0
    p92 = float(positive_counts.quantile(0.92)) if not positive_counts.empty else 0
    edge_frame["load_level"] = edge_frame["vehicle_count"].apply(lambda value: _load_level(int(value), p75, p92))

    station_rows: list[dict] = []
    station_capacity = stations.set_index(stations["station_id"].astype(str))["nums"].to_dict() if not stations.empty else {}
    for hour in range(hours):
        for station_id in station_ids:
            metrics = station_counts[(hour, station_id)]
            capacity = max(float(station_capacity.get(station_id, 10)), 1.0)
            occupancy = min(metrics["charging_vehicle_count"] / max(capacity * 1.5, 1), 1.0)
            station_rows.append(
                {
                    "hour": hour,
                    "station_id": station_id,
                    "vehicle_count": metrics["vehicle_count"],
                    "charging_vehicle_count": metrics["charging_vehicle_count"],
                    "occupancy_ratio": occupancy,
                }
            )
    station_frame = pd.DataFrame(station_rows)

    summary_rows: list[dict] = []
    for hour in range(hours):
        edge_hour = edge_frame[edge_frame["hour"] == hour]
        station_hour = station_frame[station_frame["hour"] == hour]
        busiest_edge = edge_hour.sort_values("vehicle_count", ascending=False).head(1)
        busiest_station = station_hour.sort_values("charging_vehicle_count", ascending=False).head(1)
        total_charging = int(station_hour["charging_vehicle_count"].sum()) if not station_hour.empty else 0
        summary_rows.append(
            {
                "hour": hour,
                "active_vehicles": int(hourly_counts[hour]),
                "charging_vehicles": total_charging,
                "busiest_edge": str(busiest_edge.iloc[0]["edge_id"]) if not busiest_edge.empty else "--",
                "busiest_edge_count": int(busiest_edge.iloc[0]["vehicle_count"]) if not busiest_edge.empty else 0,
                "busiest_station": str(busiest_station.iloc[0]["station_id"]) if not busiest_station.empty else "--",
                "busiest_station_count": int(busiest_station.iloc[0]["charging_vehicle_count"]) if not busiest_station.empty else 0,
            }
        )

    return {
        "network_key": network_key,
        "vehicle_count": vehicle_count,
        "hours": hours,
        "seed": seed,
        "charging_probability": charging_probability,
        "hourly_edge_metrics": edge_frame,
        "hourly_station_metrics": station_frame,
        "hourly_summary": pd.DataFrame(summary_rows),
    }


def write_network_simulation(simulation: dict[str, pd.DataFrame | int | float | str]) -> Path:
    output_dir = _simulation_dir(
        str(simulation["network_key"]),
        int(simulation["vehicle_count"]),
        int(simulation["hours"]),
        int(simulation["seed"]),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    simulation["hourly_edge_metrics"].to_csv(output_dir / "edge_metrics.csv", index=False, encoding="utf-8-sig")
    simulation["hourly_station_metrics"].to_csv(output_dir / "station_metrics.csv", index=False, encoding="utf-8-sig")
    simulation["hourly_summary"].to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "network_key": simulation["network_key"],
        "vehicle_count": int(simulation["vehicle_count"]),
        "hours": int(simulation["hours"]),
        "seed": int(simulation["seed"]),
        "charging_probability": float(simulation["charging_probability"]),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_dir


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
