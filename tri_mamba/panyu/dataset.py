
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANYU_DATA_DIR = PROJECT_ROOT / "data" / "panyu_grid"
LOAD_FILE = PANYU_DATA_DIR / "generated_loads_district_level_new.csv"
BUS_FILE = PANYU_DATA_DIR / "buses.csv"
LINE_FILE = PANYU_DATA_DIR / "line.csv"

TRAIN_START = pd.Timestamp("2023-06-01 00:00:00")
TRAIN_END = pd.Timestamp("2023-10-31 23:59:59")


@dataclass(frozen=True)
class PanyuDataConfig:
    load_path: Path = LOAD_FILE
    bus_path: Path = BUS_FILE
    line_path: Path = LINE_FILE


@dataclass
class PanyuPreparedData:
    times: pd.Series
    bus_cols: list[str]
    features: np.ndarray
    targets_raw: np.ndarray
    adj_matrix: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(col).replace("\ufeff", "").strip() for col in df.columns]
    return df


def _parse_geo(value: str) -> tuple[float, float]:
    try:
        geo = json.loads(value)
        lon, lat = geo.get("coordinates", [np.nan, np.nan])
        return float(lon), float(lat)
    except Exception:
        return np.nan, np.nan


def load_panyu_load_frame(load_path: Path = LOAD_FILE) -> pd.DataFrame:
    df = _read_csv(load_path)
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)
    bus_cols = [col for col in df.columns if str(col).startswith("Bus_")]
    df[bus_cols] = df[bus_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df


def load_panyu_buses(bus_path: Path = BUS_FILE) -> pd.DataFrame:
    buses = _read_csv(bus_path)
    buses["bus_pp_id"] = pd.to_numeric(buses["bus_pp_id"], errors="coerce").astype("Int64")
    buses["original_bus_no"] = pd.to_numeric(buses["original_bus_no"], errors="coerce").astype("Int64")
    coords = buses["geo"].apply(_parse_geo)
    buses["lon"] = coords.apply(lambda item: item[0])
    buses["lat"] = coords.apply(lambda item: item[1])
    buses["bus_col"] = "Bus_" + buses["original_bus_no"].astype(str)
    buses["type"] = buses["type"].fillna("Unknown").astype(str)
    return buses


def build_panyu_adjacency(bus_cols: list[str], bus_path: Path = BUS_FILE, line_path: Path = LINE_FILE) -> np.ndarray:
    buses = load_panyu_buses(bus_path)
    lines = _read_csv(line_path)
    pp_to_original = {
        int(row.bus_pp_id): int(row.original_bus_no)
        for row in buses.dropna(subset=["bus_pp_id", "original_bus_no"]).itertuples(index=False)
    }
    col_to_idx = {col: idx for idx, col in enumerate(bus_cols)}
    adj = np.zeros((len(bus_cols), len(bus_cols)), dtype=np.float32)
    for row in lines.itertuples(index=False):
        from_pp = int(getattr(row, "from_bus"))
        to_pp = int(getattr(row, "to_bus"))
        from_col = f"Bus_{pp_to_original.get(from_pp)}"
        to_col = f"Bus_{pp_to_original.get(to_pp)}"
        if from_col in col_to_idx and to_col in col_to_idx:
            i = col_to_idx[from_col]
            j = col_to_idx[to_col]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    return adj


def _time_features(times: pd.Series) -> tuple[np.ndarray, list[str]]:
    hour = times.dt.hour.to_numpy(dtype=np.float32) + times.dt.minute.to_numpy(dtype=np.float32) / 60.0
    dow = times.dt.dayofweek.to_numpy(dtype=np.float32)
    weekend = (dow >= 5).astype(np.float32)
    features = np.stack([
        np.sin(2 * math.pi * hour / 24.0),
        np.cos(2 * math.pi * hour / 24.0),
        np.sin(2 * math.pi * dow / 7.0),
        np.cos(2 * math.pi * dow / 7.0),
        weekend,
    ], axis=1).astype(np.float32)
    return features, ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend"]


def _bus_type_features(bus_cols: list[str], bus_path: Path) -> np.ndarray:
    buses = load_panyu_buses(bus_path).set_index("bus_col")
    types = buses.reindex(bus_cols)["type"].fillna("Unknown").astype(str)
    type_values = sorted(types.unique().tolist())
    feature = np.zeros((len(bus_cols), len(type_values)), dtype=np.float32)
    type_to_idx = {value: idx for idx, value in enumerate(type_values)}
    for row_idx, value in enumerate(types):
        feature[row_idx, type_to_idx[value]] = 1.0
    return feature


def prepare_panyu_data(config: PanyuDataConfig) -> PanyuPreparedData:
    load_df = load_panyu_load_frame(config.load_path)
    times = load_df["Time"]
    bus_cols = [col for col in load_df.columns if col.startswith("Bus_")]
    raw_loads = load_df[bus_cols].to_numpy(dtype=np.float32)

    train_mask = (times >= TRAIN_START) & (times <= TRAIN_END)
    train_values = raw_loads[train_mask.to_numpy()]
    target_mean = train_values.mean(axis=0).astype(np.float32)
    target_std = train_values.std(axis=0).astype(np.float32)
    target_std[target_std < 1e-6] = 1.0
    scaled_loads = ((raw_loads - target_mean[None, :]) / target_std[None, :]).astype(np.float32)

    time_values, _ = _time_features(times)
    repeated_time = np.repeat(time_values[:, None, :], len(bus_cols), axis=1)
    bus_type_values = _bus_type_features(bus_cols, config.bus_path)
    repeated_types = np.repeat(bus_type_values[None, :, :], len(times), axis=0)
    features = np.concatenate(
        [scaled_loads[:, :, None], repeated_time, repeated_types],
        axis=2,
    ).astype(np.float32)
    adj = build_panyu_adjacency(bus_cols, config.bus_path, config.line_path)

    return PanyuPreparedData(
        times=times,
        bus_cols=bus_cols,
        features=features,
        targets_raw=raw_loads.astype(np.float32),
        adj_matrix=adj,
        target_mean=target_mean,
        target_std=target_std,
    )


def unscale_targets(values: np.ndarray, data: PanyuPreparedData) -> np.ndarray:
    return values * data.target_std[None, None, :] + data.target_mean[None, None, :]
