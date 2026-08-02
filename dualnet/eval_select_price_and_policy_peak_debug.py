# eval_select_price_and_policy_peak_debug.py
"""
璋冭瘯 select_best_station 鐢典环椤?+ 鐗囧尯宄板€艰礋鑽枫€?
浣跨敤 experiment_config 璇诲彇缃戠粶/鍦烘櫙缁勫悎锛屾瘡涓粍鍚堢敓鎴愪竴涓?electricity_price_blocks 鏂囦欢銆?
鑷姩鍒嗗潡骞舵槧灏勪负鐣鍏呯數鐢典环銆?
"""

import os
import sys
import time
import argparse
import traceback
import csv
import ast
import math
from copy import deepcopy
from types import MethodType

import numpy as np
import pandas as pd
import pandapower as pp

# ============================================================
# 璺緞涓庨厤缃鍏?
# ============================================================
_ROOT = os.path.dirname(os.path.abspath(__file__))


def _find_power_dir():
    base_dir = os.path.join(_ROOT, "dual-network-main")
    for current_dir, _, files in os.walk(base_dir):
        if "power_manager.py" in files:
            return current_dir
    raise FileNotFoundError(f"power_manager.py not found under {base_dir}")


_POWER_DIR = _find_power_dir()
_POWER_DATA_DIR = os.path.join(_POWER_DIR, "panyu_data")

if _POWER_DIR not in sys.path:
    sys.path.insert(0, _POWER_DIR)

from NetworkData import PanyuSmallNet, PanyuLargeNet
from Utils import cn_net_2_eng
from ComparisonRules import DijRule, GreedyRule, CCRPRule, CASPERRule, get_multidim_rule
from power_manager import PowerGridSystem
from experiment_config import get_run_configs, build_output_path


# ============================================================
# 宸ュ叿鍑芥暟锛堜粠 generate 鑴氭湰杩佺Щ锛?
# ============================================================
def safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def safe_int(x, default=0):
    try:
        if pd.isna(x):
            return default
        return int(float(x))
    except Exception:
        return default


def clip01(x):
    return min(1.0, max(0.0, float(x)))


def write_csv(path, rows):
    if not rows:
        print(f"[SKIP] {path}: no rows")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[WRITE] {path}, rows={len(rows)}")


STREAMLIT_NET_NAMES = {
    "PANYU_SMALL": "small",
    "PANYU_LARGE": "large",
}

STREAMLIT_SCENARIO_NAMES = {
    "flat": "flat",
    "1peak": "incident",
    "2peak": "incident",
}


def _streamlit_output_dir(path=None):
    if path:
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(_ROOT, "..", "data", "pricing_data", "processed"))


def _streamlit_network_name(net_name):
    return STREAMLIT_NET_NAMES.get(net_name, str(net_name).lower())


def _streamlit_scenario_name(scenario):
    return STREAMLIT_SCENARIO_NAMES.get(scenario, str(scenario).lower())


def _policy_value(rows, rule, block_id, value_key, policy):
    matches = [
        r for r in rows
        if str(r.get("rule")) == str(rule)
        and int(r.get("block_id", -1)) == int(block_id)
        and str(r.get("station_policy", "")) == policy
    ]
    if not matches:
        return None
    return safe_float(matches[0].get(value_key), 0.0)


def build_streamlit_curve_rows(block_rows, scenario):
    if not block_rows:
        return [], []

    scenario_name = _streamlit_scenario_name(scenario)
    rules = sorted({str(row.get("rule")) for row in block_rows})
    blocks = sorted({int(row.get("block_id")) for row in block_rows})
    price_rows = []
    peak_rows = []

    for rule in rules:
        for block_id in blocks:
            before_price = _policy_value(block_rows, rule, block_id, "electricity_price_yuan_per_kwh", "nearest")
            after_price = _policy_value(block_rows, rule, block_id, "electricity_price_yuan_per_kwh", "soc_adaptive")
            if before_price is None:
                before_price = after_price
            if after_price is None:
                after_price = before_price
            if before_price is not None and after_price is not None:
                price_rows.append({
                    "scenario": scenario_name,
                    "rule": rule,
                    "step": block_id,
                    "before_price": round(before_price, 6),
                    "after_price": round(after_price, 6),
                })

            before_load = _policy_value(block_rows, rule, block_id, "worst_region_peak_mw", "nearest")
            after_load = _policy_value(block_rows, rule, block_id, "worst_region_peak_mw", "soc_adaptive")
            if before_load is None:
                before_load = after_load
            if after_load is None:
                after_load = before_load
            if before_load is not None and after_load is not None:
                peak_rows.append({
                    "scenario": scenario_name,
                    "rule": rule,
                    "step": block_id,
                    "before_load": round(before_load, 6),
                    "after_load": round(after_load, 6),
                })

    return price_rows, peak_rows


def _processed_output_base(output_dir, base_name):
    return os.path.join(_streamlit_output_dir(output_dir), base_name)


# ============================================================
# 鍒嗗潡涓庢槧灏勯€昏緫锛堜粠 generate 鑴氭湰杩佺Щ锛?
# ============================================================
def assign_blocks(df, num_blocks, block_size):
    if "time" not in df.columns:
        raise ValueError("Input data must include time column.")
    df = df.copy()
    df["time"] = df["time"].apply(safe_int)

    if block_size is None:
        t_min = int(df["time"].min())
        t_max = int(df["time"].max())
        if t_max <= t_min:
            block_size = 1
        else:
            block_size = math.ceil((t_max - t_min + 1) / num_blocks)
        df["_block_start_base"] = t_min
    else:
        block_size = float(block_size)
        if block_size <= 0:
            raise ValueError("block_size must be positive.")
        df["_block_start_base"] = 0

    df["block_id"] = ((df["time"] - df["_block_start_base"]) // block_size).astype(int)
    df["block_id"] = df["block_id"].clip(lower=0, upper=num_blocks - 1)
    df["block_start"] = df["_block_start_base"] + df["block_id"] * block_size
    df["block_end"] = df["block_start"] + block_size - 1
    return df, block_size


def selected_block_window(scenario, num_blocks, target_blocks=18):
    scenario = str(scenario or "flat").lower()
    if num_blocks < target_blocks:
        raise ValueError(
            f"not enough blocks for output: num_blocks={num_blocks}, "
            f"target_blocks={target_blocks}"
        )
    if scenario in {"2peak", "2_peak", "peak2", "twopeak"}:
        start = num_blocks - target_blocks
    else:
        start = 0
    return start, start + target_blocks - 1


def build_price_blocks_for_group(
    gdf,
    group_meta,
    raw_col,
    num_blocks,
    block_size,
    c_min,
    c_max,
    use_only_select_events,
    quantile_low,
    quantile_high,
):
    rows = []
    gdf = gdf.copy()
    gdf["_raw_price"] = gdf[raw_col].apply(safe_float)
    if "select_agent_count" in gdf.columns:
        gdf["_select_agent_count"] = gdf["select_agent_count"].apply(safe_int)
    else:
        gdf["_select_agent_count"] = 1

    block_rows = []
    for block_id in range(num_blocks):
        bdf = gdf[gdf["block_id"] == block_id].copy()
        if bdf.empty:
            block_start = block_id * block_size
            block_end = block_start + block_size - 1
            block_rows.append({
                "block_id": block_id,
                "block_start": block_start,
                "block_end": block_end,
                "time_point_count": 0,
                "select_event_time_count": 0,
                "select_agent_count_sum": 0,
                "mean_raw_price": 0.0,
            })
            continue
        block_start = int(bdf["block_start"].min())
        block_end = int(bdf["block_end"].max())
        if use_only_select_events:
            valid = bdf[bdf["_select_agent_count"] > 0]
        else:
            valid = bdf
        if valid.empty:
            mean_raw_price = 0.0
        else:
            mean_raw_price = float(valid["_raw_price"].mean())
        block_rows.append({
            "block_id": block_id,
            "block_start": block_start,
            "block_end": block_end,
            "time_point_count": int(len(bdf)),
            "select_event_time_count": int((bdf["_select_agent_count"] > 0).sum()),
            "select_agent_count_sum": int(bdf["_select_agent_count"].sum()),
            "mean_raw_price": mean_raw_price,
        })

    raw_values = np.array([r["mean_raw_price"] for r in block_rows], dtype=float)
    if use_only_select_events:
        valid_raw_values = np.array(
            [r["mean_raw_price"] for r in block_rows if r["select_event_time_count"] > 0],
            dtype=float,
        )
    else:
        valid_raw_values = raw_values
    valid_raw_values = valid_raw_values[np.isfinite(valid_raw_values)]

    if len(valid_raw_values) == 0:
        p_low = 0.0
        p_high = 1.0
    else:
        p_low = float(np.percentile(valid_raw_values, quantile_low))
        p_high = float(np.percentile(valid_raw_values, quantile_high))
    if not np.isfinite(p_low):
        p_low = 0.0
    if not np.isfinite(p_high):
        p_high = p_low + 1.0
    denom = p_high - p_low
    if abs(denom) < 1e-12:
        denom = 1.0

    for r in block_rows:
        raw_price = float(r["mean_raw_price"])
        pressure_index = clip01((raw_price - p_low) / denom)
        electricity_price = c_min + pressure_index * (c_max - c_min)

        out = {}
        out.update(group_meta)
        out.update({
            "block_id": int(r["block_id"]),
            "block_start": int(r["block_start"]),
            "block_end": int(r["block_end"]),
            "time_point_count": int(r["time_point_count"]),
            "select_event_time_count": int(r["select_event_time_count"]),
            "select_agent_count_sum": int(r["select_agent_count_sum"]),
            "raw_price_column": raw_col,
            "mean_raw_price": round(raw_price, 8),
            "raw_price_p_low": round(p_low, 8),
            "raw_price_p_high": round(p_high, 8),
            "price_pressure_index": round(pressure_index, 8),
            "electricity_price_yuan_per_kwh": round(electricity_price, 6),
            "price_min_yuan_per_kwh": round(c_min, 6),
            "price_max_yuan_per_kwh": round(c_max, 6),
            "mapping_method": "quantile_linear_clip",
            "quantile_low": quantile_low,
            "quantile_high": quantile_high,
            "scenario_note": (
                "Guangzhou Panyu EV charging price proxy; "
                "raw simulation price is treated as grid-pressure signal, "
                "then mapped to realistic yuan/kWh range."
            ),
        })
        rows.append(out)
    return rows


def generate_price_blocks_from_rows(price_ts_rows, net_name, num_blocks, block_size,
                                    price_min, price_max, quantile_low, quantile_high,
                                    use_only_select_events, raw_col):
    """
    浠?price_ts_rows 鍒楄〃鐢熸垚鍒嗗潡鐢典环琛屻€?
    杩斿洖 block_rows 鍒楄〃銆?
    """
    if not price_ts_rows:
        return []

    df = pd.DataFrame(price_ts_rows)
    # 纭繚鍒楀瓨鍦?
    if "time" not in df.columns:
        raise ValueError("price_ts_rows missing time column.")

    # 鍒嗛厤鍧?
    df, _ = assign_blocks(df, num_blocks, block_size)

    # 鍒嗙粍鍒楋細net, rule, eval_seed, station_policy, pf_interval (濡傛灉瀛樺湪)
    group_cols = [c for c in ["net", "rule", "eval_seed", "station_policy", "pf_interval"] if c in df.columns]
    if not group_cols:
        group_cols = []  # 鏃犲垎缁勫垯鍏ㄩ噺澶勭悊

    block_rows_all = []
    if group_cols:
        grouped = df.groupby(group_cols, dropna=False)
    else:
        grouped = [((), df)]

    for key, gdf in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        group_meta = {}
        for c, v in zip(group_cols, key):
            group_meta[c] = v
        rows = build_price_blocks_for_group(
            gdf=gdf,
            group_meta=group_meta,
            raw_col=raw_col,
            num_blocks=num_blocks,
            block_size=block_size,
            c_min=price_min,
            c_max=price_max,
            use_only_select_events=use_only_select_events,
            quantile_low=quantile_low,
            quantile_high=quantile_high,
        )
        block_rows_all.extend(rows)
    return block_rows_all


# ============================================================
# 鍒嗗尯琛ㄥ伐鍏凤紙鍘熸湁锛?
# ============================================================
def parse_bus_list(x):
    if isinstance(x, list):
        return [int(i) for i in x]
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return []
    s = str(x).strip()
    if not (s.startswith("[") and s.endswith("]")) and "," in s:
        return [int(p.strip()) for p in s.split(",") if p.strip()]
    arr = ast.literal_eval(s)
    return [int(i) for i in arr]


def load_partitions(partitions_csv_path):
    df = pd.read_csv(partitions_csv_path)
    df.columns = [c.strip("\ufeff") for c in df.columns]
    parts = []
    for _, row in df.iterrows():
        rid = int(row["power_bus_id"])
        bus_list = parse_bus_list(row["bus_list"])
        parts.append((rid, bus_list))
    return parts


def map_partition_buses_to_net_indices(net, bus_ids, verbose=False):
    idx_set = set(net.bus.index.astype(int).tolist())
    mapped = []
    unmatched = []
    for b in bus_ids:
        b = int(b)
        if b in idx_set:
            mapped.append(b)
        else:
            unmatched.append(b)
    mapped = sorted(set(mapped))
    if verbose and unmatched:
        print(f"[map] Warning: {len(unmatched)} unmatched bus ids: {unmatched[:20]}")
    return mapped


# ============================================================
# 鐢电綉鏋勫缓锛堝師鏈夛級
# ============================================================
def build_power_system():
    power_system = PowerGridSystem(data_dir=_POWER_DATA_DIR)
    power_system.build_network()
    net = power_system.get_net()
    bus_map = power_system.bus_map
    try:
        pp.runpp(net, algorithm="nr", init="flat", max_iteration=50)
        base_max = float(net.res_line.loading_percent.max())
        if base_max > 1.0:
            cap_scale = base_max / 70.0
            net.line["max_i_ka"] *= cap_scale
            print(f"[POWER] line capacity calibrated: x{cap_scale:.4f}, base max loading -> 70%")
    except Exception as e:
        print(f"[POWER] initial power flow failed, continuing: {e}")
    return net, bus_map


def build_ev_load_idx(net, bus_map, station_info):
    ev_load_idx = {}
    for sid, info in station_info.items():
        bus_id = int(info["bus_id"])
        if bus_id not in ev_load_idx and bus_id in net.bus.index:
            load_idx = pp.create_load(
                net,
                bus=bus_id,
                p_mw=0.0,
                q_mvar=0.0,
                name=f"EV_Load_Bus{bus_id}",
            )
            ev_load_idx[bus_id] = load_idx
    return ev_load_idx


def build_dynamic_load_tables(net, ev_load_idx):
    dyn_csv = os.path.join(_POWER_DATA_DIR, "generated_loads_district_level_new.csv")
    dyn_df = pd.read_csv(dyn_csv, index_col=0)
    ev_load_set = set(ev_load_idx.values())
    base_load_map = {}
    base_q_factor = {}
    for load_idx in net.load.index:
        if load_idx in ev_load_set:
            continue
        bus_pp = net.load.at[load_idx, "bus"]
        try:
            orig = int(net.bus.at[bus_pp, "original_bus_no"])
            base_load_map[orig] = load_idx
            p0 = float(net.load.at[load_idx, "p_mw"])
            q0 = float(net.load.at[load_idx, "q_mvar"])
            base_q_factor[orig] = q0 / p0 if p0 > 0 else 0.33
        except Exception:
            pass
    dyn_cols = {}
    dyn_bus_means = {}
    for col in dyn_df.columns:
        if str(col).startswith("Bus_"):
            try:
                orig = int(str(col).split("_")[1])
                if orig in base_load_map:
                    dyn_cols[orig] = col
                    dyn_bus_means[orig] = float(dyn_df[col].mean())
            except ValueError:
                pass
    return dyn_df, base_load_map, base_q_factor, dyn_cols, dyn_bus_means


# ============================================================
# PF callback锛氳褰曟瘡娆℃疆娴佹椂鐨勭墖鍖哄嘲鍊艰礋鑽凤紙鍘熸湁锛?
# ============================================================
def make_pf_callback_region_timeseries(
    net,
    ev_load_idx,
    pf_interval,
    dyn_tables,
    region_defs,
    pf_debug_store,
    pf_start_row=45,
):
    dyn_df, base_load_map, base_q_factor, dyn_cols, dyn_bus_means = dyn_tables
    q_ratio = float(np.tan(np.arccos(0.95)))
    pf_init_strategy = ["results"]
    pf_call_count = [pf_start_row]
    pf_index = [0]
    load_bus_series = net.load["bus"] if len(net.load) > 0 else pd.Series([], dtype=int)
    region_load_mask = []
    for rid, bus_indices in region_defs:
        s = set(int(x) for x in bus_indices)
        if len(load_bus_series):
            mask = load_bus_series.apply(lambda b: int(b) in s)
        else:
            mask = pd.Series([], dtype=bool)
        region_load_mask.append((rid, mask))

    def callback(charge_loads: dict) -> dict:
        step_idx = pf_call_count[0] % len(dyn_df)
        dyn_row = dyn_df.iloc[step_idx]
        # 1. 鍔ㄦ€佽儗鏅礋鑽?
        for orig, col in dyn_cols.items():
            csv_val = float(dyn_row[col])
            load_row = base_load_map[orig]
            p_mw = csv_val / 100.0
            net.load.at[load_row, "p_mw"] = p_mw
            net.load.at[load_row, "q_mvar"] = p_mw * base_q_factor.get(orig, q_ratio)
        # 2. EV 鍏呯數璐熻嵎
        for bus_id, kw_sum in charge_loads.items():
            bus_id = int(bus_id)
            if bus_id in ev_load_idx:
                mw = float(kw_sum) / 1000.0 / pf_interval
                net.load.at[ev_load_idx[bus_id], "p_mw"] = mw
                net.load.at[ev_load_idx[bus_id], "q_mvar"] = mw * q_ratio
        # 3. 缁熻鏈 PF 鍓嶇殑鐗囧尯璐熻嵎
        region_now = {}
        for rid, mask in region_load_mask:
            load_subset = net.load.loc[mask]
            total_p = float(load_subset["p_mw"].sum())
            ev_p = 0.0
            for load_idx in ev_load_idx.values():
                if load_idx in load_subset.index:
                    ev_p += float(load_subset.at[load_idx, "p_mw"])
            base_p = total_p - ev_p
            region_now[rid] = {"total": total_p, "base": base_p, "ev": ev_p}
        if region_now:
            worst_rid = max(region_now, key=lambda k: region_now[k]["ev"])
            worst_val = region_now[worst_rid]
            pf_debug_store["pf_region_rows"].append({
                "pf_index": pf_index[0],
                "pf_call_count": pf_call_count[0],
                "dyn_row_index": step_idx,
                "worst_region_id": worst_rid,
                "current_worst_region_peak_mw": round(worst_val["total"], 6),
                "current_worst_region_base_mw": round(worst_val["base"], 6),
                "current_worst_region_ev_mw": round(worst_val["ev"], 6),
            })
            if worst_val["ev"] > pf_debug_store.get("global_worst_region_ev_mw", -float("inf")):
                pf_debug_store["global_worst_region_ev_mw"] = worst_val["ev"]
                pf_debug_store["global_worst_region_peak_mw"] = worst_val["total"]
                pf_debug_store["global_worst_region_id"] = worst_rid
                pf_debug_store["global_worst_pf_index"] = pf_index[0]
        # 4. 娼祦璁＄畻
        result = {
            "converged": False,
            "overloaded_lines": 0,
            "max_loading_percent": 0.0,
            "voltage_violations": 0,
            "bus_loading": {},
        }
        try:
            pp.runpp(
                net,
                algorithm="nr",
                init=pf_init_strategy[0],
                max_iteration=30,
                tolerance_mva=1e-4,
            )
            pf_init_strategy[0] = "results"
            overloaded = int((net.res_line.loading_percent > 100).sum())
            max_loading = float(net.res_line.loading_percent.max())
            v_violations = int(
                ((net.res_bus.vm_pu > 1.05) | (net.res_bus.vm_pu < 0.95)).sum()
            )
            bus_loading = {}
            for bus_idx, _ in net.bus.iterrows():
                p_mw = net.load.loc[net.load["bus"] == bus_idx, "p_mw"].sum()
                bus_loading[int(bus_idx)] = float(p_mw)
            result.update({
                "converged": True,
                "overloaded_lines": overloaded,
                "max_loading_percent": max_loading,
                "voltage_violations": v_violations,
                "bus_loading": bus_loading,
            })
        except Exception as e:
            pf_init_strategy[0] = "flat"
            print(f"[POWER] non-converged at row={step_idx}: {e}")
        finally:
            for bus_id in charge_loads:
                bus_id = int(bus_id)
                if bus_id in ev_load_idx:
                    net.load.at[ev_load_idx[bus_id], "p_mw"] = 0.0
                    net.load.at[ev_load_idx[bus_id], "q_mvar"] = 0.0
            pf_call_count[0] += 1
            pf_index[0] += 1
        return result
    return callback


# ============================================================
# 璺敱瑙勫垯宸ュ巶锛堝師鏈夛級
# ============================================================
class AblatedMultiDimRule(object):
    def __init__(self, base_rule, x4_const=0.0, x5_const=0.0):
        self.base_rule = base_rule
        self.rule = getattr(base_rule, "rule", base_rule)
        self.arg_count = getattr(base_rule, "arg_count", 6)
        self.x4_const = float(x4_const)
        self.x5_const = float(x5_const)

    def __call__(self, net, agent):
        cur_node, dest_node = agent.current, agent.dest
        next_nodes = [i for i in net[cur_node]]
        v, value = cur_node, -float("inf")
        np.random.shuffle(next_nodes)
        for next_node in next_nodes:
            res = net.resource_btw(cur_node, next_node)
            if res.count >= res.capacity:
                continue
            rho = net.norm_density(cur_node, next_node)
            d = net.norm_distance(cur_node, next_node)
            s = net.norm_distance(next_node, dest_node)
            next_res = net.resource_of(next_node)
            node_rho = next_res.level / next_res.capacity if next_res.capacity > 0 else 0.0
            args = (rho, node_rho, d, s, self.x4_const, self.x5_const)
            tmp_value = self.rule(*args[:self.arg_count])
            if tmp_value > value:
                value = tmp_value
                v = next_node
        return v


def build_rule(rule_name: str, args):
    if rule_name == "dij":
        return DijRule()
    if rule_name == "greedy":
        return GreedyRule()
    if rule_name == "ccrp":
        return CCRPRule()
    if rule_name == "casper":
        return CASPERRule()
    if rule_name == "gep":
        rule = get_multidim_rule(args.gep_model, args.gep_train_net, seed=args.gep_seed)
        if args.ablate_grid_features == 1:
            rule = AblatedMultiDimRule(rule, x4_const=0.0, x5_const=0.0)
        return rule
    raise ValueError(f"unknown rule: {rule_name}")


# ============================================================
# select_best_station 璋冭瘯 monkey patch锛堝師鏈夛級
# ============================================================
def attach_station_price_debug(env, debug_store):
    original_select = env.select_best_station

    def debug_select_best_station(self, agent, bus_loading_dict, w_dist=0.01, w_load=0.5):
        if not self.station_info:
            return None
        policy = getattr(self, "station_policy", "nearest")
        lambda0 = float(getattr(self, "lambda_grid", 500.0))
        stress0 = float(getattr(self, "stress0", 0.05))

        def _stress(bus_id):
            try:
                if isinstance(bus_loading_dict, dict):
                    return float(bus_loading_dict.get(bus_id, 0.0))
                return float(bus_loading_dict[bus_id])
            except Exception:
                return 0.0

        def _penalty(stress):
            return max(0.0, stress - stress0) ** 2

        try:
            cap = float(getattr(agent, "battery_capacity", self._FULL_CHARGE))
            soc = float(agent.battery_level) / cap if cap > 0 else 0.0
        except Exception:
            soc = 0.0
        soc = min(1.0, max(0.0, soc))

        if policy == "soc_adaptive":
            lambda_grid_eff = lambda0 * soc
        elif policy == "grid_aware":
            lambda_grid_eff = lambda0
        else:
            lambda_grid_eff = lambda0 * soc

        sum_lambda0_penalty = 0.0
        sum_lambdagrid_penalty = 0.0
        station_detail = []
        for sid, info in self.station_info.items():
            bus_id = info["bus_id"]
            stress = _stress(bus_id)
            penalty = _penalty(stress)
            price_lambda0 = lambda0 * penalty
            price_lambdagrid = lambda_grid_eff * penalty
            sum_lambda0_penalty += price_lambda0
            sum_lambdagrid_penalty += price_lambdagrid
            station_detail.append({
                "station_id": sid,
                "bus_id": bus_id,
                "stress": stress,
                "penalty": penalty,
                "lambda0_penalty": price_lambda0,
                "lambdagrid_penalty": price_lambdagrid,
            })
        t = int(self.now)
        debug_store["station_price_events"].append({
            "time": t,
            "agent_id": getattr(agent, "idx", ""),
            "policy": policy,
            "soc": soc,
            "lambda0": lambda0,
            "lambda_grid_eff": lambda_grid_eff,
            "sum_lambda0_penalty": sum_lambda0_penalty,
            "sum_lambdagrid_penalty": sum_lambdagrid_penalty,
        })
        if debug_store.get("dump_station_detail", False):
            for d in station_detail:
                d.update({
                    "time": t,
                    "agent_id": getattr(agent, "idx", ""),
                    "policy": policy,
                    "soc": soc,
                    "lambda0": lambda0,
                    "lambda_grid_eff": lambda_grid_eff,
                })
                debug_store["station_price_detail_rows"].append(d)
        return original_select(agent, bus_loading_dict, w_dist=w_dist, w_load=w_load)

    env.select_best_station = MethodType(debug_select_best_station, env)


def build_price_timeseries_rows(debug_store, sim_end, meta):
    events = debug_store["station_price_events"]
    by_t = {}
    for e in events:
        t = int(e["time"])
        by_t.setdefault(t, []).append(e)
    rows = []
    for t in range(int(sim_end) + 1):
        es = by_t.get(t, [])
        if es:
            avg_lambda0 = sum(e["sum_lambda0_penalty"] for e in es) / len(es)
            avg_lambdagrid = sum(e["sum_lambdagrid_penalty"] for e in es) / len(es)
            cnt = len(es)
            avg_soc = sum(e["soc"] for e in es) / len(es)
        else:
            avg_lambda0 = 0.0
            avg_lambdagrid = 0.0
            cnt = 0
            avg_soc = 0.0
        row = dict(meta)
        row.update({
            "time": t,
            "select_agent_count": cnt,
            "avg_sum_lambda0_penalty": round(avg_lambda0, 8),
            "avg_sum_lambdagrid_penalty": round(avg_lambdagrid, 8),
            "avg_soc_of_select_agents": round(avg_soc, 8),
        })
        rows.append(row)
    return rows


# ============================================================
# 鍗曟杩愯锛堣繑鍥?price_ts_rows锛?
# ============================================================
def run_one_policy(
    net_name,
    exp_cfg,
    rule_name,
    eval_seed,
    station_policy,
    args,
    road_net_template,
    station_info,
    partitions_raw,
):
    debug_store = {
        "station_price_events": [],
        "station_price_detail_rows": [],
        "dump_station_detail": bool(args.dump_station_detail),
        "pf_region_rows": [],
        "global_worst_region_peak_mw": -float("inf"),
        "global_worst_region_id": "",
        "global_worst_pf_index": "",
    }

    try:
        road_net = deepcopy(road_net_template)
        scenario = exp_cfg['scenario']
        agents = road_net_template.benchmark_ods(scenario=scenario, config=exp_cfg)
        total_agents = len(agents) * road_net.agents_each_od

        pp_net, bus_map = build_power_system()
        ev_load_idx = build_ev_load_idx(pp_net, bus_map, station_info)
        dyn_tables = build_dynamic_load_tables(pp_net, ev_load_idx)

        region_defs = []
        for rid, bus_ids in partitions_raw:
            mapped = map_partition_buses_to_net_indices(pp_net, bus_ids)
            region_defs.append((rid, mapped))

        pf_cb = make_pf_callback_region_timeseries(
            net=pp_net,
            ev_load_idx=ev_load_idx,
            pf_interval=args.pf_interval,
            dyn_tables=dyn_tables,
            region_defs=region_defs,
            pf_debug_store=debug_store,
            pf_start_row=args.pf_start_row,
        )

        env = cn_net_2_eng(
            road_net,
            agents,
            station_info=station_info,
            power_flow_callback=pf_cb,
            scenario=scenario,
            config=exp_cfg,
            net_name=net_name,
        )
        env.POWER_FLOW_INTERVAL = args.pf_interval
        env.set_seed(eval_seed)
        if hasattr(env, "station_policy"):
            env.station_policy = station_policy
        attach_station_price_debug(env, debug_store)

        rule = build_rule(rule_name, args)
        t0 = time.time()
        completed = env.evaluate_run(rule, road_net.R_SIM_TIME)
        elapsed = time.time() - t0

        meta = {
            "net": net_name,
            "rule": rule_name,
            "eval_seed": eval_seed,
            "station_policy": station_policy,
            "pf_interval": args.pf_interval,
            "worst_region_peak_mw": round(safe_float(debug_store.get("global_worst_region_peak_mw"), 0.0), 6),
        }
        price_ts_rows = build_price_timeseries_rows(
            debug_store=debug_store,
            sim_end=road_net.R_SIM_TIME,
            meta=meta,
        )
        print(
            f"[DONE] net={net_name} rule={rule_name} policy={station_policy} "
            f"seed={eval_seed} completed={completed} time={elapsed:.1f}s"
        )
        return price_ts_rows
    except Exception as e:
        print(f"[ERROR] net={net_name} rule={rule_name} policy={station_policy} seed={eval_seed}")
        traceback.print_exc()
        return []


# ============================================================
# 鍙傛暟瑙ｆ瀽
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="Generate Streamlit price and peak-load curve CSVs.")
    p.add_argument("--nets", nargs="+", choices=["PANYU_SMALL", "PANYU_LARGE"], default=None)
    p.add_argument("--scenarios", nargs="+", choices=["flat", "1peak", "2peak"], default=None)
    p.add_argument("--rules", nargs="+", choices=["dij", "greedy", "ccrp", "casper", "gep"], default=["ccrp", "gep"])
    p.add_argument("--eval-seeds", nargs="+", type=int, default=[1])
    p.add_argument(
        "--station-policy",
        nargs="+",
        choices=["nearest", "grid_aware", "soc_adaptive"],
        default=["nearest", "soc_adaptive"],
    )
    p.add_argument("--pf-interval", type=int, default=25)
    p.add_argument("--pf-start-row", type=int, default=45)
    p.add_argument("--gep-model", default="BPR2_dual")
    p.add_argument("--gep-train-net", default="PANYU_SMALL")
    p.add_argument("--gep-seed", type=int, default=666)
    p.add_argument("--ablate-grid-features", type=int, choices=[0, 1], default=0)

    p.add_argument(
        "--partitions-small",
        default=os.path.join(_ROOT, "partitions_by_power_bus_small.csv"),
    )
    p.add_argument(
        "--partitions-large",
        default=os.path.join(_ROOT, "partitions_by_power_bus_large.csv"),
    )

    p.add_argument(
        "--output-price-blocks",
        default="electricity_price_blocks",
        help="Raw price block output base name.",
    )
    p.add_argument("--write-raw-price-blocks", action="store_true", help="Deprecated; raw price block CSVs are always written to processed.")
    p.add_argument("--streamlit-output-dir", default=None)

    p.add_argument("--price-min", type=float, default=0.30)
    p.add_argument("--price-max", type=float, default=1.10)
    p.add_argument("--quantile-low", type=float, default=5.0)
    p.add_argument("--quantile-high", type=float, default=95.0)
    p.add_argument(
        "--use-only-select-events",
        type=int,
        choices=[0, 1],
        default=1,
        help="Use only time points with station-selection events.",
    )
    p.add_argument(
        "--raw-price-col",
        default=None,
        help="Raw price column name.",
    )

    p.add_argument("--dump-station-detail", type=int, choices=[0, 1], default=0)
    p.add_argument("--config", default=None)
    return p.parse_args()


# ============================================================
# main
# ============================================================
def main():
    args = parse_args()
    t0 = time.time()

    run_configs = get_run_configs(
        networks=args.nets,
        scenarios=args.scenarios,
        path=args.config
    )

    total_runs = (
        len(run_configs)
        * len(args.rules)
        * len(args.station_policy)
        * len(args.eval_seeds)
    )

    print(f"[INFO] config combinations: {[(cfg['network'], cfg['scenario']) for cfg in run_configs]}")
    print(f"[INFO] total_runs={total_runs}")

    run_idx = 0

    for exp_cfg in run_configs:
        net_name = exp_cfg['network']
        scenario = exp_cfg['scenario']

        print(f"\n[NET] loading {net_name}, scenario={scenario}")

        # 閫夋嫨 block_size
        if net_name == "PANYU_SMALL":
            block_size = 25.0
        elif net_name == "PANYU_LARGE":
            block_size = 37.5
        else:
            raise ValueError(f"unknown road network: {net_name}")

        if net_name == "PANYU_SMALL":
            road_net_template = PanyuSmallNet.get_instance()
            station_info = PanyuSmallNet.get_station_info(road_net_template)
            partitions_path = args.partitions_small
        else:
            road_net_template = PanyuLargeNet.get_instance()
            station_info = PanyuLargeNet.get_station_info(road_net_template)
            partitions_path = args.partitions_large

        partitions_raw = load_partitions(partitions_path)

        agents_demo = road_net_template.benchmark_ods(scenario=scenario, config=exp_cfg)
        print(
            f"[ROAD] nodes={road_net_template.vcount()}, edges={road_net_template.ecount()}, "
            f"OD={len(agents_demo)}, total_agents={len(agents_demo) * road_net_template.agents_each_od}"
        )

        # 鏀堕泦璇ョ粍鍚堜笅鎵€鏈?price_ts_rows
        price_ts_all = []

        for rule_name in args.rules:
            for station_policy in args.station_policy:
                for eval_seed in args.eval_seeds:
                    run_idx += 1
                    print(
                        f"\n[{run_idx}/{total_runs}] "
                        f"net={net_name} scenario={scenario} rule={rule_name} "
                        f"policy={station_policy} seed={eval_seed}"
                    )
                    rows = run_one_policy(
                        net_name=net_name,
                        exp_cfg=exp_cfg,
                        rule_name=rule_name,
                        eval_seed=eval_seed,
                        station_policy=station_policy,
                        args=args,
                        road_net_template=road_net_template,
                        station_info=station_info,
                        partitions_raw=partitions_raw,
                    )
                    price_ts_all.extend(rows)

        # 鐢熸垚鐢典环鍧?
        if price_ts_all:
            # 纭畾鍘熷浠锋牸鍒?
            if args.raw_price_col:
                raw_col = args.raw_price_col
            else:
                # 浼樺厛浣跨敤 avg_sum_lambdagrid_penalty锛屽叾娆?avg_sum_lambda0_penalty
                sample = price_ts_all[0]
                if "avg_sum_lambdagrid_penalty" in sample:
                    raw_col = "avg_sum_lambdagrid_penalty"
                elif "avg_sum_lambda0_penalty" in sample:
                    raw_col = "avg_sum_lambda0_penalty"
                else:
                    raise ValueError("could not infer raw price column; please set --raw-price-col")

            block_rows = generate_price_blocks_from_rows(
                price_ts_rows=price_ts_all,
                net_name=net_name,
                num_blocks=40,
                block_size=block_size,
                price_min=args.price_min,
                price_max=args.price_max,
                quantile_low=args.quantile_low,
                quantile_high=args.quantile_high,
                use_only_select_events=bool(args.use_only_select_events),
                raw_col=raw_col,
            )

            # ---- 鏂板锛氳繃婊ゅ苟閲嶇紪鍙峰潡锛屽垹闄ゆ寚瀹氬垪 ----
            columns_to_drop = {
                "eval_seed", "pf_interval", "block_start", "block_end",
                "time_point_count", "select_event_time_count",
                "select_agent_count_sum", "raw_price_column",
                "mean_raw_price", "raw_price_p_low", "raw_price_p_high",
                "price_pressure_index", "price_min_yuan_per_kwh",
                "price_max_yuan_per_kwh", "mapping_method",
                "quantile_low", "quantile_high", "scenario_note"
            }
            # Keep 18 display blocks: flat uses the first 18, 2peak uses the last 18.
            block_start, block_end = selected_block_window(
                scenario,
                num_blocks=40,
                target_blocks=18,
            )
            filtered_blocks = []
            for row in block_rows:
                old_bid = row["block_id"]
                if block_start <= old_bid <= block_end:
                    new_row = {k: v for k, v in row.items() if k not in columns_to_drop}
                    new_row["block_id"] = old_bid - block_start + 1
                    filtered_blocks.append(new_row)
            # ---- 缁撴潫杩囨护 ----

            out_base = args.output_price_blocks
            if not os.path.dirname(out_base):
                out_base = _processed_output_base(args.streamlit_output_dir, out_base)
            out_path = build_output_path(out_base, net_name, scenario)
            write_csv(out_path, filtered_blocks)
        else:
            print(f"[WARN] {net_name}/{scenario} has no valid price data.")

    print(f"\n[DONE] elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
