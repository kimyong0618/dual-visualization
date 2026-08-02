from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
PRICING_DATA_DIR = ROOT_DIR / "data" / "pricing_data"
PRICING_PROCESSED_DIR = PRICING_DATA_DIR / "processed"
DUALNET_DIR = ROOT_DIR / "dualnet"
DUALNET_PROCEED_DIR = DUALNET_DIR / "proceed"

PRICE_SOURCE_TABLES = {
    "large": "large_network_price.xlsx / Sheet1",
    "small": "samll_network.xlsx / 双网调控-动态电价曲线",
}

PEAK_LOAD_SOURCE = "peak_load.xlsx"

NETWORK_LABELS = {
    "large": "大路网",
    "small": "小路网",
}

SCENARIO_LABELS = {
    "flat": "平峰场景",
    "incident": "异常场景",
}

RULE_LABELS = {
    "ccrp": "CCRP",
    "gep": "GEP",
}


def _csv_path(network: str, suffix: str) -> Path:
    return PRICING_PROCESSED_DIR / f"{network}_{suffix}.csv"


def _dualnet_network_name(network: str) -> str:
    return {
        "large": "PANYU_LARGE",
        "small": "PANYU_SMALL",
    }.get(network, network)


def _scenario_candidates(scenario: str) -> list[str]:
    if scenario == "incident":
        return ["1peak", "2peak", "incident"]
    return [scenario]


def _dualnet_csv_path(prefix: str, network: str, scenario: str) -> Path:
    net_name = _dualnet_network_name(network)
    scenarios = _scenario_candidates(scenario)
    for scen in scenarios:
        filename = f"{prefix}_{net_name}_{scen}.csv"
        for directory in (PRICING_PROCESSED_DIR, DUALNET_PROCEED_DIR, DUALNET_DIR):
            path = directory / filename
            if path.exists():
                return path
    return DUALNET_PROCEED_DIR / f"{prefix}_{net_name}_{scenario}.csv"


def _dualnet_csv_path_candidates(prefixes: list[str], network: str, scenario: str) -> Path:
    for prefix in prefixes:
        path = _dualnet_csv_path(prefix, network, scenario)
        if path.exists():
            return path
    return _dualnet_csv_path(prefixes[0], network, scenario)


def _normalize_policy_curves(
    frame: pd.DataFrame,
    value_col: str,
    before_col: str,
    after_col: str,
    scenario: str,
) -> pd.DataFrame:
    frame = frame.copy()
    frame["rule"] = frame["rule"].astype(str)
    frame["station_policy"] = frame["station_policy"].astype(str)
    frame["block_id"] = frame["block_id"].astype(int)
    frame[value_col] = frame[value_col].fillna(0).astype(float)

    rows = []
    for (rule, block_id), group in frame.groupby(["rule", "block_id"], dropna=False):
        before = group[group["station_policy"] == "nearest"][value_col]
        after = group[group["station_policy"] == "soc_adaptive"][value_col]
        before_value = float(before.iloc[0]) if not before.empty else None
        after_value = float(after.iloc[0]) if not after.empty else None
        if before_value is None:
            before_value = after_value
        if after_value is None:
            after_value = before_value
        if before_value is None or after_value is None:
            continue
        rows.append(
            {
                "scenario": scenario,
                "rule": str(rule),
                "step": int(block_id),
                before_col: before_value,
                after_col: after_value,
            }
        )

    return pd.DataFrame(rows, columns=["scenario", "rule", "step", before_col, after_col])


def _safe_mean(series: pd.Series) -> float:
    value = series.mean(skipna=True)
    if pd.isna(value):
        return 0.0
    return float(value)


def _safe_reduction(before: object, after: object) -> float | None:
    try:
        before_value = float(before)
        after_value = float(after)
    except (TypeError, ValueError):
        return None
    if pd.isna(before_value) or pd.isna(after_value) or before_value == 0:
        return None
    return (before_value - after_value) / before_value


@st.cache_data(show_spinner=False)
def load_traffic_blocks(network: str, scenario: str) -> pd.DataFrame:
    frame = pd.read_csv(_dualnet_csv_path("road_flow_timeseries", network, scenario))
    frame["rule"] = frame["rule"].astype(str)
    frame["edge_id"] = frame["edge_id"].astype(str)
    frame["edge_u"] = frame["edge_u"].astype(str)
    frame["edge_v"] = frame["edge_v"].astype(str)
    frame["block_id"] = frame["block_id"].astype(int)
    frame["flow_count"] = frame["flow_count"].fillna(0).astype(float)
    frame["congestion_index"] = frame["congestion_index"].fillna(0).astype(float)
    return frame


@st.cache_data(show_spinner=False)
def load_traffic_average(network: str, scenario: str) -> pd.DataFrame:
    path = _dualnet_csv_path("road_flow_summary", network, scenario)
    if path.exists():
        frame = pd.read_csv(path)
    else:
        frame = (
            load_traffic_blocks(network, scenario)
            .groupby(["net", "rule", "edge_id", "edge_u", "edge_u_lng", "edge_u_lat", "edge_v", "edge_v_lng", "edge_v_lat"], as_index=False)
            .agg(avg_flow_per_block=("flow_count", "mean"), congestion_index=("congestion_index", "mean"))
        )
    frame["rule"] = frame["rule"].astype(str)
    frame["edge_id"] = frame["edge_id"].astype(str)
    frame["avg_flow_per_block"] = frame["avg_flow_per_block"].fillna(0).astype(float)
    frame["congestion_index"] = frame["congestion_index"].fillna(0).astype(float)
    return frame


@st.cache_data(show_spinner=False)
def load_price_curve(network: str, scenario: str | None = None) -> pd.DataFrame:
    scenario = scenario or "flat"
    frame = pd.read_csv(_dualnet_csv_path("electricity_price_blocks", network, scenario))
    result = _normalize_policy_curves(
        frame,
        value_col="electricity_price_yuan_per_kwh",
        before_col="before_price",
        after_col="after_price",
        scenario=scenario,
    )
    result["before_price"] = result["before_price"].astype(float)
    result["after_price"] = result["after_price"].astype(float)
    return result


@st.cache_data(show_spinner=False)
def load_peak_load_curve(network: str, scenario: str | None = None) -> pd.DataFrame:
    scenario = scenario or "flat"
    frame = pd.read_csv(
        _dualnet_csv_path_candidates(
            ["eval_region_worst_timeseries_40blocks", "eval_region_worst_timeseries_25blocks"],
            network,
            scenario,
        )
    )
    result = _normalize_policy_curves(
        frame,
        value_col="region_load_mw",
        before_col="before_load",
        after_col="after_load",
        scenario=scenario,
    )
    result["before_load"] = result["before_load"].astype(float)
    result["after_load"] = result["after_load"].astype(float)
    return result


@st.cache_data(show_spinner=False)
def load_summary_metrics() -> pd.DataFrame:
    rows = []
    for network in NETWORK_LABELS:
        for scenario in ("flat", "incident"):
            eval_path = _dualnet_csv_path("eval_results", network, scenario)
            if not eval_path.exists():
                continue
            eval_frame = pd.read_csv(eval_path)
            eval_frame["rule"] = eval_frame["rule"].astype(str)
            eval_frame["station_policy"] = eval_frame["station_policy"].astype(str)
            eval_frame["congestion_edge_time_norm"] = pd.to_numeric(
                eval_frame["congestion_edge_time_norm"], errors="coerce"
            )
            eval_frame["served_trips_per_vehicle"] = pd.to_numeric(
                eval_frame.get("served_trips_per_vehicle", 0.0), errors="coerce"
            )
            eval_frame["ev_stress_avg"] = pd.to_numeric(
                eval_frame.get("ev_stress_avg", 0.0), errors="coerce"
            )

            peak_by_rule_policy: dict[tuple[str, str], float] = {}
            peak_path = _dualnet_csv_path("eval_region_peak_results", network, scenario)
            if peak_path.exists():
                peak_frame = pd.read_csv(peak_path)
                peak_frame["rule"] = peak_frame["rule"].astype(str)
                peak_frame["station_policy"] = peak_frame["station_policy"].astype(str)
                peak_frame["worst_region_peak_mw"] = pd.to_numeric(
                    peak_frame["worst_region_peak_mw"], errors="coerce"
                )
                peak_by_rule_policy = (
                    peak_frame.groupby(["rule", "station_policy"])["worst_region_peak_mw"]
                    .mean()
                    .fillna(0.0)
                    .to_dict()
                )

            for (rule, station_policy), policy_group in eval_frame.groupby(["rule", "station_policy"], dropna=False):
                rows.append(
                    {
                        "network": network,
                        "scenario": scenario,
                        "rule": str(rule),
                        "station_policy": str(station_policy),
                        "avg_congestion_time": _safe_mean(policy_group["congestion_edge_time_norm"]),
                        "dispatch_efficiency": _safe_mean(policy_group["served_trips_per_vehicle"]),
                        "grid_local_pressure": _safe_mean(policy_group["ev_stress_avg"]),
                        "peak_area_load": float(peak_by_rule_policy.get((str(rule), str(station_policy)), 0.0)),
                    }
                )

    frame = pd.DataFrame(
        rows,
        columns=[
            "network",
            "scenario",
            "rule",
            "station_policy",
            "avg_congestion_time",
            "dispatch_efficiency",
            "grid_local_pressure",
            "peak_area_load",
        ],
    )
    if not frame.empty:
        frame["network"] = frame["network"].astype(str)
        frame["scenario"] = frame["scenario"].astype(str)
        frame["rule"] = frame["rule"].astype(str)
        frame["station_policy"] = frame["station_policy"].astype(str)
    return frame


@st.cache_data(show_spinner=False)
def load_summary_effects() -> pd.DataFrame:
    path = PRICING_PROCESSED_DIR / "summary_effects.csv"
    if path.exists():
        frame = pd.read_csv(path)
        frame["network"] = frame["network"].astype(str)
        frame["scenario"] = frame["scenario"].astype(str)
        if "station_policy" not in frame.columns:
            frame["station_policy"] = "nearest"
        frame["station_policy"] = frame["station_policy"].astype(str)
        return frame

    metrics = load_summary_metrics()
    rows: list[dict[str, float | str]] = []
    for (network, scenario), group in metrics.groupby(["network", "scenario"]):
        metric_lookup = group.set_index(["rule", "station_policy"])

        congestion_reductions = []
        for station_policy in ("nearest", "soc_adaptive"):
            ccrp_key = ("ccrp", station_policy)
            gep_key = ("gep", station_policy)
            if ccrp_key not in metric_lookup.index or gep_key not in metric_lookup.index:
                continue
            reduction = _safe_reduction(
                metric_lookup.loc[ccrp_key, "avg_congestion_time"],
                metric_lookup.loc[gep_key, "avg_congestion_time"],
            )
            if reduction is not None:
                congestion_reductions.append(reduction)

        peak_reductions = []
        for rule in ("ccrp", "gep"):
            nearest_key = (rule, "nearest")
            soc_key = (rule, "soc_adaptive")
            if nearest_key not in metric_lookup.index or soc_key not in metric_lookup.index:
                continue
            reduction = _safe_reduction(
                metric_lookup.loc[nearest_key, "peak_area_load"],
                metric_lookup.loc[soc_key, "peak_area_load"],
            )
            if reduction is not None:
                peak_reductions.append(reduction)

        congestion_value = float(sum(congestion_reductions) / len(congestion_reductions)) if congestion_reductions else 0.0
        peak_value = float(sum(peak_reductions) / len(peak_reductions)) if peak_reductions else 0.0

        for station_policy in ("nearest", "soc_adaptive"):
            rows.append(
                {
                    "network": str(network),
                    "scenario": str(scenario),
                    "station_policy": station_policy,
                    "congestion_time_reduction": congestion_value,
                    "peak_load_reduction": peak_value,
                }
            )

    frame = pd.DataFrame(
        rows,
        columns=["network", "scenario", "station_policy", "congestion_time_reduction", "peak_load_reduction"],
    )
    frame["network"] = frame["network"].astype(str)
    frame["scenario"] = frame["scenario"].astype(str)
    frame["station_policy"] = frame["station_policy"].astype(str)
    return frame


def get_network_options() -> list[str]:
    return [
        key for key in NETWORK_LABELS
        if _dualnet_csv_path("road_flow_timeseries", key, "flat").exists()
    ]


def get_rule_options(network: str, scenario: str) -> list[str]:
    return sorted(load_traffic_blocks(network, scenario)["rule"].dropna().unique().tolist())


def get_block_options(network: str, scenario: str) -> list[int]:
    return sorted(load_traffic_blocks(network, scenario)["block_id"].dropna().astype(int).unique().tolist())


def get_block_snapshot(network: str, scenario: str, rule: str, block_id: int) -> pd.DataFrame:
    frame = load_traffic_blocks(network, scenario)
    return frame[(frame["rule"] == rule) & (frame["block_id"] == int(block_id))].copy()


def get_average_snapshot(network: str, scenario: str, rule: str) -> pd.DataFrame:
    frame = load_traffic_average(network, scenario)
    return frame[frame["rule"] == rule].copy()


def get_price_snapshot(network: str, scenario: str, rule: str, step: int | None = None) -> pd.DataFrame:
    frame = load_price_curve(network, scenario)
    frame = frame[(frame["scenario"] == scenario) & (frame["rule"] == rule)].copy()
    if step is not None and not frame.empty:
        safe_step = min(max(int(step), int(frame["step"].min())), int(frame["step"].max()))
        frame = frame[frame["step"] <= safe_step].copy()
    return frame


def get_peak_load_snapshot(network: str, scenario: str, rule: str) -> pd.DataFrame:
    frame = load_peak_load_curve(network, scenario)
    return frame[(frame["scenario"] == scenario) & (frame["rule"] == rule)].copy()


def get_summary_metric_snapshot(network: str, scenario: str, rule: str, station_policy: str) -> dict[str, float]:
    frame = load_summary_metrics()
    row = frame[
        (frame["network"] == network)
        & (frame["scenario"] == scenario)
        & (frame["rule"] == rule)
        & (frame["station_policy"] == station_policy)
    ]
    if row.empty:
        return {
            "avg_congestion_time": 0.0,
            "dispatch_efficiency": 0.0,
            "grid_local_pressure": 0.0,
            "peak_area_load": 0.0,
        }
    return row.iloc[0].to_dict()


def get_summary_effect_snapshot(network: str, scenario: str, station_policy: str) -> dict[str, float]:
    frame = load_summary_effects()
    row = frame[
        (frame["network"] == network)
        & (frame["scenario"] == scenario)
        & (frame["station_policy"] == station_policy)
    ]
    if row.empty:
        return {
            "congestion_time_reduction": 0.0,
            "peak_load_reduction": 0.0,
        }
    return row.iloc[0].to_dict()


def build_metric_items(
    network: str,
    scenario: str,
    rule: str,
    block_id: int,
    station_policy: str = "nearest",
    show_effects: bool = True,
) -> dict:
    traffic = get_block_snapshot(network, scenario, rule, block_id)
    average = get_average_snapshot(network, scenario, rule)
    price = get_price_snapshot(network, scenario, rule)
    load = get_peak_load_snapshot(network, scenario, rule)
    summary = get_summary_metric_snapshot(network, scenario, rule, station_policy)
    effects = get_summary_effect_snapshot(network, scenario, station_policy)

    price_current = price[price["step"] == int(block_id)]
    if price_current.empty and not price.empty:
        price_current = price.iloc[[min(max(int(block_id) - 1, 0), len(price) - 1)]]
    load_current = load[load["step"] == int(block_id)]
    if load_current.empty and not load.empty:
        load_current = load.iloc[[min(max(int(block_id) - 1, 0), len(load) - 1)]]

    current_price = float(price_current["after_price"].iloc[0]) if not price_current.empty else 0.0
    before_price = float(price_current["before_price"].iloc[0]) if not price_current.empty else 0.0
    current_load = float(load_current["after_load"].iloc[0]) if not load_current.empty else 0.0
    before_load = float(load_current["before_load"].iloc[0]) if not load_current.empty else 0.0
    avg_congestion = float(traffic["congestion_index"].mean()) if not traffic.empty else 0.0
    high_edges = int((traffic["congestion_index"] >= 0.45).sum()) if not traffic.empty else 0
    congestion_drop_value = f"{float(effects['congestion_time_reduction']):.1%}" if show_effects else "--"
    peak_drop_value = f"{float(effects['peak_load_reduction']):.1%}" if show_effects else "--"
    effect_trend = "评估结果" if show_effects else "待运行"

    return {
        "cards": [
            {"label": "平均拥堵时间", "value": f"{summary['avg_congestion_time']:.3f}", "unit": "", "trend": SCENARIO_LABELS.get(scenario, scenario)},
            {"label": "峰值片区负荷", "value": f"{summary['peak_area_load']:.2f}", "unit": "", "trend": "总指标表均值"},
            {"label": "拥堵时间减少", "value": congestion_drop_value, "unit": "", "trend": effect_trend},
            {"label": "峰值负荷降低", "value": peak_drop_value, "unit": "", "trend": effect_trend},
        ],
        "side": {
            "total_flow": float(traffic["flow_count"].sum()) if not traffic.empty else 0.0,
            "avg_congestion": avg_congestion,
            "high_edges": high_edges,
            "global_avg_congestion": float(average["congestion_index"].mean()) if not average.empty else 0.0,
            "before_price": before_price,
            "current_price": current_price,
            "before_load": before_load,
            "current_load": current_load,
        },
    }
