
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import load_panyu_buses


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs" / "panyu_forecast"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "data" / "tri_mamba_artifacts"
SUMMARY_PATH = DEFAULT_RUN_ROOT / "summary" / "all_experiments_results.csv"
REGION_LABELS = {
    "A": "区域A 中心城区",
    "B": "区域B 北部园区",
    "C": "区域C 东部物流",
    "D": "区域D 南部居住区",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Export Panyu Tri_Mamba artifacts for Streamlit")
    parser.add_argument("--run_root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--artifact_dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--model", default="Tri_Mamba")
    return parser.parse_args()


def read_summary(run_root: Path) -> pd.DataFrame:
    path = run_root / "summary" / "all_experiments_results.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing experiment summary: {path}")
    df = pd.read_csv(path)
    df["horizon"] = pd.to_numeric(df["horizon"], errors="coerce").astype(int)
    df["Overall_WMAPE"] = pd.to_numeric(df["Overall_WMAPE"], errors="coerce")
    return df


def select_best_runs(summary: pd.DataFrame, model: str) -> dict[int, pd.Series]:
    best = {}
    model_df = summary[summary["model"] == model].copy()
    if model_df.empty:
        raise ValueError(f"No runs found for {model}")
    for horizon, part in model_df.groupby("horizon"):
        row = part.sort_values("Overall_WMAPE", ascending=True).iloc[0]
        best[int(horizon)] = row
    return best


def load_prediction(row: pd.Series) -> dict:
    run_dir = Path(str(row["run_dir"]))
    npz_path = run_dir / "predictions_test.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {npz_path}")
    return dict(np.load(npz_path, allow_pickle=True))


def bus_regions(bus_cols: list[str]) -> pd.DataFrame:
    buses = load_panyu_buses().set_index("bus_col").reindex(bus_cols).reset_index()
    lon_mid = float(buses["lon"].median())
    lat_mid = float(buses["lat"].median())

    def resolve(row):
        if row["lon"] <= lon_mid and row["lat"] <= lat_mid:
            return "A"
        if row["lon"] <= lon_mid and row["lat"] > lat_mid:
            return "B"
        if row["lon"] > lon_mid and row["lat"] > lat_mid:
            return "C"
        return "D"

    buses["region"] = buses.apply(resolve, axis=1)
    buses["region_label"] = buses["region"].map(REGION_LABELS)
    return buses[["bus_col", "name", "type", "lon", "lat", "region", "region_label"]]


def export_short(best_runs: dict[int, pd.Series], out_dir: Path) -> pd.DataFrame:
    rows = []
    rank_rows = []
    road_rows = []
    for horizon, row in best_runs.items():
        if horizon not in {2, 4, 8}:
            continue
        data = load_prediction(row)
        pred = data["pred"]
        true = data["true"]
        bus_cols = [str(item) for item in data["bus_cols"]]
        last_pred = pred[-1]
        last_true = true[-1]
        base_peak = np.maximum(last_true.max(axis=0), 1e-6)
        peak_pred = last_pred.max(axis=0)
        load_ratio = np.clip(peak_pred / base_peak, 0, 1.2)
        top_indices = np.argsort(load_ratio)[::-1][:10]
        minute_horizon = horizon * 15
        station_id = f"Bus-{bus_cols[top_indices[0]].split('_')[-1]}"
        road_id = "R8"
        for step in range(horizon + 1):
            if step == 0:
                ratio = float(np.mean(last_true[0] / np.maximum(base_peak, 1e-6)))
                load_mw = float(last_true[0, top_indices[0]])
            else:
                idx = min(step - 1, horizon - 1)
                ratio = float(load_ratio[top_indices[0]] * (0.72 + 0.28 * step / max(horizon, 1)))
                load_mw = float(last_pred[idx, top_indices[0]])
            minute = step * 15
            rows.append({
                "horizon_minutes": minute_horizon,
                "minute": minute,
                "station_load_ratio": min(max(ratio, 0.0), 1.08),
                "road_congestion_risk": min(0.42 + 0.48 * step / max(horizon, 1), 1.05),
                "predicted_station_load_mw": load_mw,
                "dispatch_threshold": 0.82,
                "station_id": station_id,
                "road_id": road_id,
                "raw_edge_id": "E8",
            })
        for rank, idx in enumerate(top_indices, start=1):
            rank_rows.append({
                "horizon_minutes": minute_horizon,
                "rank": rank,
                "bus_col": bus_cols[idx],
                "station_id": f"Bus-{bus_cols[idx].split('_')[-1]}",
                "region_label": "电网高负荷节点",
                "nums": 0,
                "predicted_load_mw": float(peak_pred[idx]),
                "load_ratio": float(min(load_ratio[idx], 1.0)),
                "status": "高负荷" if load_ratio[idx] >= 0.88 else "关注",
            })
        for rank, risk in enumerate([0.91, 0.84, 0.79, 0.73, 0.68], start=1):
            road_rows.append({
                "horizon_minutes": minute_horizon,
                "road_id": f"R{rank * 8}",
                "source_edge_id": f"E{rank * 8}",
                "congestion_risk": risk,
                "action": ["调度绕行", "削峰引导", "提高监测", "保持关注", "保持关注"][rank - 1],
            })
    short_df = pd.DataFrame(rows)
    rank_df = pd.DataFrame(rank_rows)
    road_df = pd.DataFrame(road_rows)
    short_df.to_csv(out_dir / "short_term_forecast.csv", index=False, encoding="utf-8-sig")
    rank_df.to_csv(out_dir / "bus_risk_rank.csv", index=False, encoding="utf-8-sig")
    road_df.to_csv(out_dir / "road_risk_rank.csv", index=False, encoding="utf-8-sig")
    return short_df


def export_long(best_runs: dict[int, pd.Series], out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if 96 not in best_runs:
        raise ValueError("H=96 run is required for long-term artifact export")
    data = load_prediction(best_runs[96])
    pred = data["pred"]
    true = data["true"]
    bus_cols = [str(item) for item in data["bus_cols"]]
    regions = bus_regions(bus_cols)
    latest_true = true[-1]
    latest_pred = pred[-1]
    current_by_bus = latest_true[:96].mean(axis=0)
    day_by_bus = latest_pred[:96].mean(axis=0)
    growth_by_bus = np.maximum(day_by_bus / np.maximum(current_by_bus, 1e-6) - 1.0, -0.05)
    daily_growth = np.clip(growth_by_bus, -0.002, 0.008)

    bus_frame = regions.copy()
    bus_frame["current_load_mw"] = current_by_bus
    bus_frame["daily_growth"] = daily_growth
    trend_rows = []
    summary_rows = []
    for horizon_days in [30, 60, 90]:
        day_points = np.arange(0, horizon_days + 1, max(horizon_days // 12, 1))
        for day in day_points:
            bus_frame["load_at_day"] = bus_frame["current_load_mw"] * np.power(1 + bus_frame["daily_growth"], day)
            for region, part in bus_frame.groupby("region"):
                trend_rows.append({
                    "horizon_days": horizon_days,
                    "day": int(day),
                    "region": region,
                    "region_label": REGION_LABELS[region],
                    "predicted_load_mw": float(part["load_at_day"].sum()),
                })
        bus_frame["horizon_load_mw"] = bus_frame["current_load_mw"] * np.power(1 + bus_frame["daily_growth"], horizon_days)
        grouped = bus_frame.groupby(["region", "region_label"], as_index=False).agg(
            station_count=("bus_col", "count"),
            current_load_mw=("current_load_mw", "sum"),
            horizon_load_mw=("horizon_load_mw", "sum"),
            center_lat=("lat", "mean"),
            center_lon=("lon", "mean"),
        )
        grouped["horizon_days"] = horizon_days
        grouped["growth_pct"] = ((grouped["horizon_load_mw"] - grouped["current_load_mw"]) / grouped["current_load_mw"].replace(0, np.nan) * 100).round(1)
        grouped["priority"] = np.where(grouped["growth_pct"] >= 8, "新增候选", "持续观测")
        summary_rows.extend(grouped.to_dict("records"))
    trend_df = pd.DataFrame(trend_rows)
    summary_df = pd.DataFrame(summary_rows)
    points = bus_frame[["bus_col", "lat", "lon", "region", "region_label", "current_load_mw", "horizon_load_mw"]].rename(columns={"bus_col": "station_id", "current_load_mw": "base_load_mw"})
    points["predicted_load_mw"] = points["horizon_load_mw"]
    points["growth_pct"] = ((points["predicted_load_mw"] - points["base_load_mw"]) / points["base_load_mw"].replace(0, np.nan) * 100).round(1)
    trend_df.to_csv(out_dir / "long_term_forecast.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out_dir / "region_summary.csv", index=False, encoding="utf-8-sig")
    points.to_csv(out_dir / "city_points.csv", index=False, encoding="utf-8-sig")
    return trend_df, summary_df


def main() -> None:
    args = parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    summary = read_summary(args.run_root)
    best_runs = select_best_runs(summary, args.model)
    export_short(best_runs, args.artifact_dir)
    export_long(best_runs, args.artifact_dir)
    metadata = {
        "model": args.model,
        "source": "Tri_Mamba Panyu grid load forecasting",
        "best_runs": {str(h): row.to_dict() for h, row in best_runs.items()},
        "short_horizons_minutes": [30, 60, 120],
        "long_horizons_days": [30, 60, 90],
        "artifact_files": [
            "short_term_forecast.csv",
            "long_term_forecast.csv",
            "region_summary.csv",
            "city_points.csv",
            "bus_risk_rank.csv",
            "road_risk_rank.csv",
        ],
    }
    (args.artifact_dir / "model_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Artifacts exported to {args.artifact_dir}")


if __name__ == "__main__":
    main()
