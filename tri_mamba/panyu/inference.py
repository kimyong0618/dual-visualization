from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

try:
    from .dataset import (
        TRAIN_END,
        TRAIN_START,
        PanyuDataConfig,
        _time_features,
        load_panyu_buses,
        prepare_panyu_data,
        unscale_targets,
    )
    from .models import build_model
except ImportError:
    from dataset import (
        TRAIN_END,
        TRAIN_START,
        PanyuDataConfig,
        _time_features,
        load_panyu_buses,
        prepare_panyu_data,
        unscale_targets,
    )
    from models import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "tri_mamba_panyu"
MANIFEST_PATH = MODEL_DIR / "model_manifest.json"
RUNTIME_ROOT = PROJECT_ROOT / "runtime" / "page1_runs"
SHORT_HORIZONS = {30: 2, 60: 4, 120: 8}
REGION_LABELS = {
    "A": "西南片区",
    "B": "西北片区",
    "C": "东北片区",
    "D": "东南片区",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_device(min_free_gb: float = 10.0) -> torch.device:
    requested = os.getenv("TRI_MAMBA_DEVICE")
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {requested} is unavailable")
        return device
    if not torch.cuda.is_available():
        if os.getenv("TRI_MAMBA_ALLOW_CPU") == "1":
            return torch.device("cpu")
        raise RuntimeError("No CUDA device is available for Tri_Mamba inference")

    candidates: list[tuple[int, int]] = []
    for index in range(torch.cuda.device_count()):
        free_bytes, _ = torch.cuda.mem_get_info(index)
        candidates.append((int(free_bytes), index))
    free_bytes, index = max(candidates)
    if free_bytes < min_free_gb * 1024**3:
        raise RuntimeError(
            f"Tri_Mamba requires at least {min_free_gb:.0f} GB free GPU memory; "
            f"best available device has {free_bytes / 1024**3:.1f} GB"
        )
    return torch.device(f"cuda:{index}")


class TriMambaPredictor:
    def __init__(self, device: torch.device | None = None):
        self.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.device = device or choose_device()
        self.data = prepare_panyu_data(PanyuDataConfig(horizon=2))
        self.models: dict[int, torch.nn.Module] = {}
        self.bus_metadata = self._prepare_bus_metadata()
        self.training_reference = self._prepare_training_reference()
        self.static_features = self.data.features[0, :, 6:].copy()
        self._verify_bundle()

    def _verify_bundle(self) -> None:
        for horizon, config in self.manifest["checkpoints"].items():
            checkpoint_path = MODEL_DIR / config["path"]
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Missing checkpoint for H={horizon}: {checkpoint_path}")
            if _sha256(checkpoint_path) != config["sha256"]:
                raise RuntimeError(f"Checkpoint hash mismatch for H={horizon}")

    def _prepare_bus_metadata(self) -> pd.DataFrame:
        buses = load_panyu_buses().set_index("bus_col").reindex(self.data.bus_cols).reset_index()
        lon_mid = float(buses["lon"].median())
        lat_mid = float(buses["lat"].median())
        buses["region"] = np.select(
            [
                (buses["lon"] <= lon_mid) & (buses["lat"] <= lat_mid),
                (buses["lon"] <= lon_mid) & (buses["lat"] > lat_mid),
                (buses["lon"] > lon_mid) & (buses["lat"] > lat_mid),
            ],
            ["A", "B", "C"],
            default="D",
        )
        buses["region_label"] = buses["region"].map(REGION_LABELS)
        return buses[["bus_col", "name", "type", "lon", "lat", "region", "region_label"]]

    def _prepare_training_reference(self) -> np.ndarray:
        train_mask = (self.data.times >= TRAIN_START) & (self.data.times <= TRAIN_END)
        return np.quantile(self.data.targets_raw[train_mask.to_numpy()], 0.95, axis=0).astype(np.float32)

    def metadata(self) -> dict[str, Any]:
        return {
            "model": self.manifest["model"],
            "version": self.manifest["version"],
            "device": str(self.device),
            "data_start": self.data.times.iloc[0].isoformat(),
            "data_end": self.data.times.iloc[-1].isoformat(),
            "builtin_start": self.data.times.iloc[96].isoformat(),
            "builtin_default": "2023-12-01T00:00:00",
            "bus_columns": self.data.bus_cols,
            "short_horizons_minutes": list(SHORT_HORIZONS),
            "long_horizons_days": [30, 60, 90],
            "manifest": self.manifest,
        }

    def _load_model(self, horizon: int) -> torch.nn.Module:
        if horizon in self.models:
            return self.models[horizon]
        config = self.manifest["checkpoints"][str(horizon)]
        architecture = self.manifest["architecture"]
        model = build_model(
            "Tri_Mamba",
            num_nodes=len(self.data.bus_cols),
            input_dim=self.data.features.shape[-1],
            horizon=horizon,
            lookback_window=96,
            adj_matrix=torch.from_numpy(self.data.adj_matrix).float(),
            device=self.device,
            **architecture,
        )
        state = torch.load(MODEL_DIR / config["path"], map_location=self.device)
        model.load_state_dict(state)
        model.eval()
        self.models[horizon] = model
        return model

    def _features_from_history(self, raw_loads: np.ndarray, times: pd.Series) -> np.ndarray:
        scaled = (
            (raw_loads - self.data.target_mean[None, :])
            / self.data.target_std[None, :]
        ).astype(np.float32)
        time_values, _ = _time_features(times.reset_index(drop=True))
        repeated_time = np.repeat(time_values[:, None, :], len(self.data.bus_cols), axis=1)
        repeated_static = np.repeat(self.static_features[None, :, :], len(times), axis=0)
        return np.concatenate([scaled[:, :, None], repeated_time, repeated_static], axis=2).astype(np.float32)

    def _predict_window(
        self,
        horizon: int,
        raw_history: np.ndarray,
        history_times: pd.Series,
    ) -> np.ndarray:
        if raw_history.shape != (96, len(self.data.bus_cols)):
            raise ValueError(f"Expected a [96, {len(self.data.bus_cols)}] load window")
        features = self._features_from_history(raw_history, history_times)
        batch = torch.from_numpy(features).unsqueeze(0).to(self.device)
        model = self._load_model(horizon)
        with torch.inference_mode():
            prediction = model(batch)
        raw_prediction = unscale_targets(
            prediction.detach().cpu().numpy(),
            self.data,
        )[0].astype(np.float32)
        # Electrical load is non-negative; enforce the physical boundary before recursive reuse.
        return np.maximum(raw_prediction, 0.0).astype(np.float32)

    def _resolve_input(self, request: dict[str, Any]) -> tuple[np.ndarray, pd.Series, pd.Timestamp]:
        mode = request.get("mode", "builtin")
        if mode == "builtin":
            origin = pd.Timestamp(request["origin"])
            matches = np.flatnonzero(self.data.times.to_numpy() == origin.to_datetime64())
            if not len(matches):
                raise ValueError(f"Origin {origin} is not present in the Panyu dataset")
            origin_index = int(matches[0])
            if origin_index < 96:
                raise ValueError("Origin does not have a complete 24-hour history")
            raw_history = self.data.targets_raw[origin_index - 96:origin_index].copy()
            history_times = self.data.times.iloc[origin_index - 96:origin_index].reset_index(drop=True)
            return raw_history, history_times, origin

        if mode != "upload":
            raise ValueError(f"Unsupported input mode: {mode}")
        times = pd.Series(pd.to_datetime(request.get("input_times", []), errors="coerce"))
        raw = np.asarray(request.get("input_loads", []), dtype=np.float32)
        if len(times) < 96 or raw.shape != (len(times), len(self.data.bus_cols)):
            raise ValueError(f"Uploaded data must contain at least 96 rows and {len(self.data.bus_cols)} Bus columns")
        if times.isna().any() or not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError("Uploaded data contains invalid time or load values")
        order = np.argsort(times.to_numpy())
        times = times.iloc[order].reset_index(drop=True)
        raw = raw[order]
        intervals = times.diff().dropna().dt.total_seconds().to_numpy() / 60
        if len(intervals) and not np.allclose(intervals[-95:], 15):
            raise ValueError("The latest 96 uploaded rows must use a continuous 15-minute interval")
        history_times = times.iloc[-96:].reset_index(drop=True)
        raw_history = raw[-96:].copy()
        origin = history_times.iloc[-1] + pd.Timedelta(minutes=15)
        return raw_history, history_times, origin

    def _topology_result(
        self,
        peak_load: np.ndarray,
        peak_index: np.ndarray,
        current_load: np.ndarray,
    ) -> dict[str, list[dict[str, Any]]]:
        nodes = []
        for index, bus in self.bus_metadata.iterrows():
            nodes.append({
                "bus_id": str(bus["bus_col"]),
                "bus_name": str(bus["name"]),
                "bus_type": str(bus["type"]),
                "region": str(bus["region"]),
                "region_label": str(bus["region_label"]),
                "lon": float(bus["lon"]),
                "lat": float(bus["lat"]),
                "current_load_mw": float(current_load[index]),
                "predicted_load_mw": float(peak_load[index]),
                "load_index": float(peak_index[index]),
                "status": "高负荷" if peak_index[index] >= 1.0 else "正常",
            })

        edges = []
        for source, target in np.argwhere(np.triu(self.data.adj_matrix, k=1) > 0):
            source_bus = self.bus_metadata.iloc[int(source)]
            target_bus = self.bus_metadata.iloc[int(target)]
            edges.append({
                "source": str(source_bus["bus_col"]),
                "target": str(target_bus["bus_col"]),
                "source_lon": float(source_bus["lon"]),
                "source_lat": float(source_bus["lat"]),
                "target_lon": float(target_bus["lon"]),
                "target_lat": float(target_bus["lat"]),
            })
        return {"nodes": nodes, "edges": edges}

    def _short_result(
        self,
        raw_history: np.ndarray,
        history_times: pd.Series,
        origin: pd.Timestamp,
        horizon_minutes: int,
    ) -> tuple[dict[str, Any], np.ndarray]:
        horizon = SHORT_HORIZONS[horizon_minutes]
        prediction = self._predict_window(horizon, raw_history, history_times)
        forecast_times = pd.date_range(origin, periods=horizon, freq="15min")

        load_index = prediction / np.maximum(self.training_reference[None, :], 1e-6)
        peak_index = load_index.max(axis=0)
        peak_load = prediction.max(axis=0)
        recent_load = raw_history[-4:].mean(axis=0)
        change_mw = peak_load - recent_load
        change_pct = change_mw / np.maximum(recent_load, 1.0) * 100
        top_indices = np.argsort(peak_index)[::-1][:10]
        top_bus_index = int(top_indices[0])

        history_timeline = [
            {
                "timestamp": timestamp.isoformat(),
                "city_load_mw": float(load.sum()),
            }
            for timestamp, load in zip(history_times, raw_history)
        ]
        timeline = []
        for step, timestamp in enumerate(forecast_times):
            timeline.append({
                "timestamp": timestamp.isoformat(),
                "minute": int((step + 1) * 15),
                "predicted_city_load_mw": float(prediction[step].sum()),
                "top_bus_load_index": float(load_index[step, top_bus_index]),
            })

        bus_rank = []
        for rank, index in enumerate(top_indices, start=1):
            bus_hits = np.flatnonzero(load_index[:, index] >= 1.0)
            bus = self.bus_metadata.iloc[int(index)]
            bus_rank.append({
                "rank": rank,
                "bus_id": str(bus["bus_col"]),
                "bus_name": str(bus["name"]),
                "bus_type": str(bus["type"]),
                "region": str(bus["region"]),
                "region_label": str(bus["region_label"]),
                "predicted_load_mw": float(peak_load[index]),
                "recent_load_mw": float(recent_load[index]),
                "change_mw": float(change_mw[index]),
                "change_pct": float(change_pct[index]),
                "reference_load_mw": float(self.training_reference[index]),
                "load_index": float(peak_index[index]),
                "first_warning_minute": int((bus_hits[0] + 1) * 15) if len(bus_hits) else None,
                "status": "高负荷" if peak_index[index] >= 1.0 else "关注",
            })

        change_rows = []
        for index, bus in self.bus_metadata.iterrows():
            change_rows.append({
                "bus_id": str(bus["bus_col"]),
                "bus_type": str(bus["type"]),
                "region_label": str(bus["region_label"]),
                "recent_load_mw": float(recent_load[index]),
                "predicted_load_mw": float(peak_load[index]),
                "change_mw": float(change_mw[index]),
                "change_pct": float(change_pct[index]),
                "load_index": float(peak_index[index]),
            })
        change_rank = sorted(
            change_rows,
            key=lambda row: abs(row["change_pct"]),
            reverse=True,
        )[:12]

        top_series = load_index[:, top_bus_index]
        hits = np.flatnonzero(top_series >= 1.0)
        warning_minute = int((hits[0] + 1) * 15) if len(hits) else horizon_minutes
        warning_status = "预警" if len(hits) else "观察"
        top_bus = str(self.data.bus_cols[top_bus_index])
        conclusion = (
            f"预计{warning_minute}分钟后{top_bus}达到高负荷水平，建议将节点供电压力同步到实时调度。"
            if len(hits)
            else f"未来{horizon_minutes}分钟内{top_bus}负荷指数最高，当前未越过历史高负荷参考线。"
        )
        city_prediction = prediction.sum(axis=1)
        current_city_load = float(raw_history[-1].sum())
        peak_step = int(np.argmax(city_prediction))
        valley_step = int(np.argmin(city_prediction))
        ramps = np.diff(np.concatenate([[current_city_load], city_prediction]))
        metrics = {
            "top_bus": top_bus,
            "warning_minute": warning_minute,
            "warning_status": warning_status,
            "peak_load_index": float(peak_index[top_bus_index]),
            "current_city_load_mw": current_city_load,
            "city_peak_load_mw": float(city_prediction[peak_step]),
            "city_peak_time": forecast_times[peak_step].isoformat(),
            "city_valley_load_mw": float(city_prediction[valley_step]),
            "city_valley_time": forecast_times[valley_step].isoformat(),
            "peak_valley_gap_mw": float(city_prediction.max() - city_prediction.min()),
            "max_ramp_mw_per_15min": float(np.max(np.abs(ramps))),
            "forecast_energy_mwh": float(city_prediction.sum() * 0.25),
            "high_load_bus_count": int(np.sum(peak_index >= 1.0)),
            "conclusion": conclusion,
        }
        topology = self._topology_result(peak_load, peak_index, recent_load)
        return {
            "history_timeline": history_timeline,
            "timeline": timeline,
            "bus_rank": bus_rank,
            "change_rank": change_rank,
            "topology": topology,
            "metrics": metrics,
        }, prediction

    def _long_result(
        self,
        raw_history: np.ndarray,
        history_times: pd.Series,
        horizon_days: int,
        progress: Callable[[int, str], None],
    ) -> tuple[dict[str, Any], np.ndarray]:
        baseline = raw_history.mean(axis=0)
        current_history = raw_history.copy()
        current_times = history_times.copy()
        daily_predictions = []

        for day in range(1, horizon_days + 1):
            prediction = self._predict_window(96, current_history, current_times)
            daily_predictions.append(prediction)
            next_start = current_times.iloc[-1] + pd.Timedelta(minutes=15)
            current_times = pd.Series(pd.date_range(next_start, periods=96, freq="15min"))
            current_history = prediction
            progress(35 + int(day / horizon_days * 50), f"正在推演第 {day}/{horizon_days} 天")

        prediction_array = np.stack(daily_predictions).astype(np.float32)
        daily_mean = prediction_array.mean(axis=1)
        interval_load_index = prediction_array / np.maximum(
            self.training_reference[None, None, :],
            1e-6,
        )
        long_peak_index = interval_load_index.max(axis=(0, 1))
        high_load_ratio = (interval_load_index >= 1.0).mean(axis=(0, 1))
        sustained_high_load = high_load_ratio >= 0.05
        trend = []
        region_summary = []
        metadata = self.bus_metadata

        for region, part in metadata.groupby("region"):
            indices = part.index.to_numpy()
            trend.append({
                "day": 0,
                "region": region,
                "region_label": REGION_LABELS[region],
                "predicted_load_mw": float(baseline[indices].sum()),
            })
            for day in range(horizon_days):
                trend.append({
                    "day": day + 1,
                    "region": region,
                    "region_label": REGION_LABELS[region],
                    "predicted_load_mw": float(daily_mean[day, indices].sum()),
                })

            current_load = float(baseline[indices].sum())
            horizon_load = float(daily_mean[-1, indices].sum())
            growth = (horizon_load - current_load) / max(current_load, 1e-6) * 100
            high_load_nodes = int(np.sum(sustained_high_load[indices]))
            high_load_share = high_load_nodes / max(len(indices), 1) * 100
            if high_load_share >= 25 or growth >= 8:
                priority = "重点校核"
                action = "校核新增站点接入容量与片区供电裕度"
            elif high_load_nodes:
                priority = "规划关注"
                action = "复核高负荷节点周边候选站点"
            else:
                priority = "常规监测"
                action = "保持负荷趋势监测"
            region_summary.append({
                "region": region,
                "region_label": REGION_LABELS[region],
                "bus_count": int(len(indices)),
                "current_load_mw": current_load,
                "horizon_load_mw": horizon_load,
                "growth_pct": float(growth),
                "high_load_nodes": high_load_nodes,
                "high_load_ratio_pct": float(high_load_share),
                "priority": priority,
                "planning_action": action,
                "center_lat": float(part["lat"].mean()),
                "center_lon": float(part["lon"].mean()),
            })

        final_mean = daily_mean[-1]
        city_points = []
        for index, bus in metadata.iterrows():
            growth = (float(final_mean[index]) - float(baseline[index])) / max(float(baseline[index]), 1e-6) * 100
            city_points.append({
                "node_id": str(bus["bus_col"]),
                "lat": float(bus["lat"]),
                "lon": float(bus["lon"]),
                "region": str(bus["region"]),
                "region_label": str(bus["region_label"]),
                "base_load_mw": float(baseline[index]),
                "predicted_load_mw": float(final_mean[index]),
                "growth_pct": float(growth),
                "peak_load_index": float(long_peak_index[index]),
                "high_load_ratio_pct": float(high_load_ratio[index] * 100),
                "status": "持续高负荷" if sustained_high_load[index] else "常规监测",
            })

        ranked_regions = sorted(
            region_summary,
            key=lambda row: (row["high_load_nodes"], row["growth_pct"]),
            reverse=True,
        )
        hot_regions = "、".join(row["region_label"] for row in ranked_regions[:2])
        maximum_growth = max(float(row["growth_pct"]) for row in region_summary)
        if maximum_growth > 0:
            conclusion = (
                f"{hot_regions}在未来{horizon_days}天趋势推演中负荷增长较明显，"
                "建议将高负荷节点纳入站点规划的供电能力校核。"
            )
        else:
            conclusion = (
                f"未来{horizon_days}天各片区总体负荷趋势平稳，"
                "建议持续跟踪高负荷节点并保留规划裕度。"
            )
        metrics = {
            "city_peak_load_mw": float(prediction_array.sum(axis=2).max()),
            "growth_max": maximum_growth,
            "candidate_regions": int(sum(row["priority"] == "重点校核" for row in region_summary)),
            "high_load_bus_count": int(np.sum(sustained_high_load)),
            "bus_count": len(self.data.bus_cols),
            "conclusion": conclusion,
        }
        return {
            "trend": trend,
            "region_summary": region_summary,
            "planning_recommendations": ranked_regions,
            "city_points": city_points,
            "metrics": metrics,
        }, prediction_array

    def run(
        self,
        run_id: str,
        request: dict[str, Any],
        progress: Callable[[int, str], None],
    ) -> dict[str, Any]:
        started = time.perf_counter()
        progress(5, "正在校验输入数据")
        raw_history, history_times, origin = self._resolve_input(request)
        short_minutes = int(request["short_horizon_minutes"])
        long_days = int(request["long_horizon_days"])
        if short_minutes not in SHORT_HORIZONS or long_days not in {30, 60, 90}:
            raise ValueError("Unsupported forecast horizon")

        progress(15, f"正在运行 {short_minutes} 分钟短时预测")
        short_result, short_prediction = self._short_result(
            raw_history,
            history_times,
            origin,
            short_minutes,
        )
        progress(30, f"正在启动 {long_days} 天趋势推演")
        long_result, long_prediction = self._long_result(
            raw_history,
            history_times,
            long_days,
            progress,
        )
        progress(88, "正在生成运行产物")

        generated_at = _utc_now()
        duration = time.perf_counter() - started
        result = {
            "run_id": run_id,
            "generated_at": generated_at,
            "origin": origin.isoformat(),
            "input_mode": request.get("mode", "builtin"),
            "short_horizon_minutes": short_minutes,
            "long_horizon_days": long_days,
            "input_start": history_times.iloc[0].isoformat(),
            "input_end": history_times.iloc[-1].isoformat(),
            "model": self.manifest["model"],
            "model_version": self.manifest["version"],
            "device": str(self.device),
            "duration_sec": float(duration),
            "short": short_result,
            "long": long_result,
            "model_runs": {
                "short": self.manifest["checkpoints"][str(SHORT_HORIZONS[short_minutes])],
                "long": self.manifest["checkpoints"]["96"],
            },
        }
        artifact_dir = self._write_artifacts(
            run_id,
            request,
            result,
            raw_history,
            history_times,
            short_prediction,
            long_prediction,
        )
        result["artifact_dir"] = str(artifact_dir)
        (artifact_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        progress(100, "预测完成")
        return result

    def _write_artifacts(
        self,
        run_id: str,
        request: dict[str, Any],
        result: dict[str, Any],
        raw_history: np.ndarray,
        history_times: pd.Series,
        short_prediction: np.ndarray,
        long_prediction: np.ndarray,
    ) -> Path:
        RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
        temp_dir = RUNTIME_ROOT / f".{run_id}.tmp"
        final_dir = RUNTIME_ROOT / run_id
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True)

        input_frame = pd.DataFrame(raw_history, columns=self.data.bus_cols)
        input_frame.insert(0, "Time", history_times.astype(str))
        input_frame.to_csv(temp_dir / "input_window.csv", index=False, encoding="utf-8-sig")

        short_frame = pd.DataFrame(short_prediction, columns=self.data.bus_cols)
        short_frame.insert(
            0,
            "Time",
            pd.date_range(result["origin"], periods=len(short_prediction), freq="15min").astype(str),
        )
        short_frame.to_csv(temp_dir / "short_prediction.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(result["short"]["bus_rank"]).to_csv(
            temp_dir / "short_bus_rank.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(result["short"]["change_rank"]).to_csv(
            temp_dir / "short_bus_change_rank.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(result["long"]["trend"]).to_csv(
            temp_dir / "long_region_trend.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(result["long"]["region_summary"]).to_csv(
            temp_dir / "long_region_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(result["long"]["planning_recommendations"]).to_csv(
            temp_dir / "planning_recommendations.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(result["long"]["city_points"]).to_csv(
            temp_dir / "long_bus_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        np.savez_compressed(temp_dir / "long_prediction.npz", prediction=long_prediction)

        request_summary = {
            key: value
            for key, value in request.items()
            if key not in {"input_times", "input_loads"}
        }
        (temp_dir / "request.json").write_text(
            json.dumps(request_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest = {
            "run_id": run_id,
            "generated_at": result["generated_at"],
            "model": result["model"],
            "model_version": result["model_version"],
            "device": result["device"],
            "duration_sec": result["duration_sec"],
            "input_rows": 96,
            "input_nodes": len(self.data.bus_cols),
            "model_runs": result["model_runs"],
        }
        (temp_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp_dir.rename(final_dir)
        return final_dir
