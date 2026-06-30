from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
PRICING_DATA_DIR = ROOT_DIR / "data" / "pricing_data"
PRICING_PROCESSED_DIR = PRICING_DATA_DIR / "processed"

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


@st.cache_data(show_spinner=False)
def load_traffic_blocks(network: str, scenario: str) -> pd.DataFrame:
    frame = pd.read_csv(_csv_path(network, f"{scenario}_dynamic"))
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
    frame = pd.read_csv(_csv_path(network, f"{scenario}_average"))
    frame["rule"] = frame["rule"].astype(str)
    frame["edge_id"] = frame["edge_id"].astype(str)
    frame["avg_flow_per_block"] = frame["avg_flow_per_block"].fillna(0).astype(float)
    frame["congestion_index"] = frame["congestion_index"].fillna(0).astype(float)
    return frame


@st.cache_data(show_spinner=False)
def load_price_curve(network: str) -> pd.DataFrame:
    frame = pd.read_csv(_csv_path(network, "price_curve"))
    frame["scenario"] = frame["scenario"].astype(str)
    frame["rule"] = frame["rule"].astype(str)
    frame["step"] = frame["step"].astype(int)
    frame["before_price"] = frame["before_price"].astype(float)
    frame["after_price"] = frame["after_price"].astype(float)
    return frame


@st.cache_data(show_spinner=False)
def load_peak_load_curve(network: str) -> pd.DataFrame:
    frame = pd.read_csv(_csv_path(network, "peak_load_curve"))
    frame["scenario"] = frame["scenario"].astype(str)
    frame["rule"] = frame["rule"].astype(str)
    frame["step"] = frame["step"].astype(int)
    frame["before_load"] = frame["before_load"].astype(float)
    frame["after_load"] = frame["after_load"].astype(float)
    return frame


@st.cache_data(show_spinner=False)
def load_summary_metrics() -> pd.DataFrame:
    frame = pd.read_csv(PRICING_PROCESSED_DIR / "summary_metrics.csv")
    frame["network"] = frame["network"].astype(str)
    frame["scenario"] = frame["scenario"].astype(str)
    frame["rule"] = frame["rule"].astype(str)
    return frame


@st.cache_data(show_spinner=False)
def load_summary_effects() -> pd.DataFrame:
    frame = pd.read_csv(PRICING_PROCESSED_DIR / "summary_effects.csv")
    frame["network"] = frame["network"].astype(str)
    frame["scenario"] = frame["scenario"].astype(str)
    return frame


def get_network_options() -> list[str]:
    return [key for key in NETWORK_LABELS if _csv_path(key, "flat_dynamic").exists()]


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
    frame = load_price_curve(network)
    frame = frame[(frame["scenario"] == scenario) & (frame["rule"] == rule)].copy()
    if step is not None and not frame.empty:
        safe_step = min(max(int(step), int(frame["step"].min())), int(frame["step"].max()))
        frame = frame[frame["step"] <= safe_step].copy()
    return frame


def get_peak_load_snapshot(network: str, scenario: str, rule: str) -> pd.DataFrame:
    frame = load_peak_load_curve(network)
    return frame[(frame["scenario"] == scenario) & (frame["rule"] == rule)].copy()


def get_summary_metric_snapshot(network: str, scenario: str, rule: str) -> dict[str, float]:
    frame = load_summary_metrics()
    row = frame[(frame["network"] == network) & (frame["scenario"] == scenario) & (frame["rule"] == rule)]
    if row.empty:
        return {
            "avg_congestion_time": 0.0,
            "dispatch_efficiency": 0.0,
            "grid_local_pressure": 0.0,
            "peak_area_load": 0.0,
        }
    return row.iloc[0].to_dict()


def get_summary_effect_snapshot(network: str, scenario: str) -> dict[str, float]:
    frame = load_summary_effects()
    row = frame[(frame["network"] == network) & (frame["scenario"] == scenario)]
    if row.empty:
        return {
            "congestion_time_reduction": 0.0,
            "peak_load_reduction": 0.0,
        }
    return row.iloc[0].to_dict()


def build_metric_items(network: str, scenario: str, rule: str, block_id: int, show_effects: bool = True) -> dict:
    traffic = get_block_snapshot(network, scenario, rule, block_id)
    average = get_average_snapshot(network, scenario, rule)
    price = get_price_snapshot(network, scenario, rule)
    load = get_peak_load_snapshot(network, scenario, rule)
    summary = get_summary_metric_snapshot(network, scenario, rule)
    effects = get_summary_effect_snapshot(network, scenario)

    current_price = float(price["after_price"].iloc[min(block_id, len(price) - 1)]) if not price.empty else 0.0
    before_price = float(price["before_price"].iloc[min(block_id, len(price) - 1)]) if not price.empty else 0.0
    current_load = float(load["after_load"].iloc[min(block_id, len(load) - 1)]) if not load.empty else 0.0
    before_load = float(load["before_load"].iloc[min(block_id, len(load) - 1)]) if not load.empty else 0.0
    avg_congestion = float(traffic["congestion_index"].mean()) if not traffic.empty else 0.0
    high_edges = int((traffic["congestion_index"] >= 0.45).sum()) if not traffic.empty else 0
    congestion_drop_value = f"{float(effects['congestion_time_reduction']):.1%}" if show_effects else "--"
    peak_drop_value = f"{float(effects['peak_load_reduction']):.1%}" if show_effects else "--"
    effect_trend = "双规则运行完成" if show_effects else "等待 CCRP/GEP 完整运行"

    return {
        "cards": [
            {"label": "平均拥堵时间", "value": f"{summary['avg_congestion_time']:.3f}", "unit": "归一化", "trend": SCENARIO_LABELS.get(scenario, scenario)},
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
