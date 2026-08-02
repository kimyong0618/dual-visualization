# eval_all_road_flow_map.py
"""
输出所有双向合并路段的地图展示数据。

输出：
1. road_flow_timeseries_<net>_<scenario>.csv
   - 所有路段每个时间块的车流量和拥堵指数（剔除前3后4 block，重新编号1-18）
2. road_flow_summary_<net>_<scenario>.csv
   - 所有路段总仿真时长上的平均车流量和拥堵指数

路段合并规则：
- A->B 和 B->A 合并为 A-B
- flow_count = 两个方向 flow_count 相加
- congestion_index = 两个方向 congestion_index 取最大值
"""

import os
import sys
import time
import csv
import math
import argparse
import traceback
from copy import deepcopy
from types import MethodType

import numpy as np
import pandas as pd
import pandapower as pp

# ============================================================
# 路径与配置导入
# ============================================================
_ROOT = os.path.dirname(os.path.abspath(__file__))
_POWER_DIR = os.path.join(_ROOT, "dual-network-main", "电网")
_POWER_DATA_DIR = os.path.join(_POWER_DIR, "panyu_data")

_PANYU_SMALL_DATA_DIR = os.path.join(_ROOT, "dual-network-main", "小路网", "data")
_PANYU_LARGE_DATA_DIR = os.path.join(_ROOT, "dual-network-main", "路网", "data")

if _POWER_DIR not in sys.path:
    sys.path.insert(0, _POWER_DIR)

from NetworkData import PanyuSmallNet, PanyuLargeNet
from Utils import cn_net_2_eng
from ComparisonRules import (
    DijRule,
    GreedyRule,
    CCRPRule,
    CASPERRule,
    get_multidim_rule,
)
from power_manager import PowerGridSystem
from experiment_config import get_run_configs, build_output_path

# ============================================================
# 节点 / 边真实 ID 与经纬度工具
# ============================================================

def _get_graph_node_name_attr(graph):
    return "_nx_name" if "_nx_name" in graph.vs.attributes() else "name"


def make_road_id(u_name, v_name):
    a, b = sorted([str(u_name), str(v_name)])
    return a, b, f"{a}-{b}"


def _find_col(df, candidates):
    cols = {str(c).lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in cols:
            return cols[name.lower()]
    return None


def load_node_coord_map(data_dir):
    """
    尝试从节点 CSV 中读取真实节点经纬度。

    兼容常见字段：
    - node_id / id / name / osmid
    - lng / lon / longitude / x
    - lat / latitude / y

    返回：
    coord_map[node_id] = {"lng": ..., "lat": ...}
    """
    candidate_files = [
        "nodes.csv",
        "node.csv",
        "vertices.csv",
        "junctions.csv",
    ]

    csv_path = None
    for fn in candidate_files:
        p = os.path.join(data_dir, fn)
        if os.path.exists(p):
            csv_path = p
            break

    if csv_path is None:
        print(f"[WARN] node coordinate file not found: {data_dir}/nodes.csv")
        return {}

    df = pd.read_csv(csv_path, dtype=str)

    id_col = _find_col(df, ["node_id", "id", "name", "osmid", "node"])
    lng_col = _find_col(df, ["lng", "lon", "longitude", "x"])
    lat_col = _find_col(df, ["lat", "latitude", "y"])

    if id_col is None or lng_col is None or lat_col is None:
        print(
            f"[WARN] 节点文件缺少可识别字段: {csv_path}, "
            f"columns={list(df.columns)}"
        )
        return {}

    coord_map = {}

    for _, row in df.iterrows():
        node_id = str(row[id_col]).strip()
        try:
            lng = float(row[lng_col])
            lat = float(row[lat_col])
        except Exception:
            continue

        coord_map[node_id] = {
            "lng": lng,
            "lat": lat,
        }

    print(f"[INFO] loaded node coordinates: {csv_path}, count={len(coord_map)}")
    return coord_map


def load_external_edge_map(data_dir):
    """
    从真实数据表 edges.csv 中读取 edge_id。

    期望字段：
    - node_id1
    - node_id2
    - edge_id
    """
    csv_path = os.path.join(data_dir, "edges.csv")
    if not os.path.exists(csv_path):
        print(f"[WARN] edges.csv not found: {csv_path}")
        return {}

    df = pd.read_csv(csv_path, dtype=str)
    required = {"node_id1", "node_id2", "edge_id"}

    if not required.issubset(set(df.columns)):
        print(f"[WARN] edges.csv missing required columns: {csv_path}, columns={list(df.columns)}")
        return {}

    edge_map = {}

    for _, row in df.iterrows():
        u = str(row["node_id1"]).strip()
        v = str(row["node_id2"]).strip()
        eid = str(row["edge_id"]).strip()
        edge_map[(u, v)] = eid

    return edge_map


# ============================================================
# 电网构建：对齐 evaluate_rules.py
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
        bus_id = info["bus_id"]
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


def make_pf_callback(
    net,
    ev_load_idx,
    pf_interval,
    dyn_df,
    base_load_map,
    base_q_factor,
    dyn_cols,
    dyn_bus_means,
    pf_start_row=45,
):
    q_ratio = float(np.tan(np.arccos(0.95)))
    pf_init_strategy = ["results"]
    pf_call_count = [pf_start_row]

    def callback(charge_loads: dict) -> dict:
        step_idx = pf_call_count[0] % len(dyn_df)
        dyn_row = dyn_df.iloc[step_idx]

        for orig, col in dyn_cols.items():
            csv_val = float(dyn_row[col])
            load_row = base_load_map[orig]
            p_mw = csv_val / 100.0

            net.load.at[load_row, "p_mw"] = p_mw
            net.load.at[load_row, "q_mvar"] = p_mw * base_q_factor.get(orig, q_ratio)

        for bus_id, kw_sum in charge_loads.items():
            if bus_id in ev_load_idx:
                mw = float(kw_sum) / 1000.0 / pf_interval
                net.load.at[ev_load_idx[bus_id], "p_mw"] = mw
                net.load.at[ev_load_idx[bus_id], "q_mvar"] = mw * q_ratio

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
                bus_loading[bus_idx] = float(p_mw)

            result.update({
                "converged": True,
                "overloaded_lines": overloaded,
                "max_loading_percent": max_loading,
                "voltage_violations": v_violations,
                "bus_loading": bus_loading,
            })

        except Exception as e:
            pf_init_strategy[0] = "flat"
            print(f"  [POWER] non-converged at row={step_idx}: {e}")

        finally:
            for bus_id in charge_loads:
                if bus_id in ev_load_idx:
                    net.load.at[ev_load_idx[bus_id], "p_mw"] = 0.0
                    net.load.at[ev_load_idx[bus_id], "q_mvar"] = 0.0

            pf_call_count[0] += 1

        return result

    return callback


# ============================================================
# 规则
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
            node_rho = (
                next_res.level / next_res.capacity
                if next_res.capacity > 0 else 0.0
            )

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
        rule = get_multidim_rule(
            args.gep_model,
            args.gep_train_net,
            seed=args.gep_seed,
        )
        if args.ablate_grid_features == 1:
            rule = AblatedMultiDimRule(rule, x4_const=0.0, x5_const=0.0)
        return rule

    raise ValueError(f"unknown rule: {rule_name}")


# ============================================================
# 所有路段记录器：底层有向，输出无向合并
# ============================================================

class AllRoadFlowRecorder:
    def __init__(
        self,
        env,
        interval,
        debug_horizon,
        node_coord_map=None,
        external_edge_map=None,
    ):
        self.env = env
        self.graph = env.graph

        self.interval = float(interval)
        if self.interval <= 0:
            raise ValueError(f"interval must be positive, got {interval}")
        self.debug_horizon = int(debug_horizon)
        self.num_blocks = int(math.ceil(self.debug_horizon / self.interval))

        self.node_coord_map = node_coord_map or {}
        self.external_edge_map = external_edge_map or {}

        self.node_name_attr = _get_graph_node_name_attr(self.graph)

        self.edges = []
        self.edge_set = set()
        self.edge_node_names = {}
        self.edge_capacity = {}

        for u, v in self.graph.get_edgelist():
            u, v = int(u), int(v)

            try:
                res = self.graph.resource_btw(u, v)
                cap = float(res.capacity)
            except Exception:
                cap = 0.0

            if cap <= 0:
                continue

            u_name = str(self.graph.vs[u][self.node_name_attr])
            v_name = str(self.graph.vs[v][self.node_name_attr])

            e = (u, v)
            self.edges.append(e)
            self.edge_set.add(e)
            self.edge_node_names[e] = (u_name, v_name)
            self.edge_capacity[e] = cap

        self.block_flow = {
            e: [0 for _ in range(self.num_blocks)]
            for e in self.edges
        }

        self.block_congestion_sum = {
            e: [0.0 for _ in range(self.num_blocks)]
            for e in self.edges
        }

        self.block_sample_count = {
            e: [0 for _ in range(self.num_blocks)]
            for e in self.edges
        }

        self._original_logs = env._logs

        self._latency_at_one = self._safe_latency_multiplier(1.0)
        if self._latency_at_one <= 0:
            self._latency_at_one = 1.0

    def _block_id(self, t):
        t = float(t)
        if t < 0 or t >= self.debug_horizon:
            return None

        b = int(t // self.interval)
        if b < 0 or b >= self.num_blocks:
            return None

        return b

    def _safe_latency_multiplier(self, ratio):
        r = max(0.0, float(ratio))
        try:
            return float(self.graph.latency_func(r))
        except Exception:
            return 1.0 + 3.2 * (r ** 4)

    def _normalized_congestion_index(self, ratio):
        rho = max(0.0, min(1.0, float(ratio)))
        latency = self._safe_latency_multiplier(rho)
        ci = rho * latency / self._latency_at_one
        return max(0.0, min(1.0, ci))

    def _current_ratio(self, u, v):
        e = (int(u), int(v))
        cap = self.edge_capacity.get(e, 0.0)

        if cap <= 0:
            return 0.0

        try:
            res = self.graph.resource_btw(u, v)
            return float(res.count) / cap
        except Exception:
            return 0.0

    def install(self):
        recorder = self
        original_logs = self._original_logs

        def patched_logs(self_env, u, v, change: int):
            original_logs(u, v, change)

            u, v = int(u), int(v)

            if u == v:
                return

            e = (u, v)
            if e not in recorder.edge_set:
                return

            b = recorder._block_id(self_env.now)
            if b is None:
                return

            if change == 1:
                recorder.block_flow[e][b] += 1

            ratio = recorder._current_ratio(u, v)
            ci = recorder._normalized_congestion_index(ratio)

            recorder.block_congestion_sum[e][b] += ci
            recorder.block_sample_count[e][b] += 1

        self.env._logs = MethodType(patched_logs, self.env)

    def _road_groups(self):
        groups = {}

        for e in self.edges:
            u_name, v_name = self.edge_node_names[e]
            node_a, node_b, road_id = make_road_id(u_name, v_name)

            if road_id not in groups:
                groups[road_id] = {
                    "edge_id": road_id,
                    "edge_u": node_a,
                    "edge_v": node_b,
                    "edges": [],
                }

            groups[road_id]["edges"].append(e)

        return groups

    def _coord(self, node_id, key):
        info = self.node_coord_map.get(str(node_id), {})
        return info.get(key, "")

    def road_timeseries_rows(self, meta):
        rows = []
        groups = self._road_groups()

        for road_id, info in groups.items():
            edge_u = info["edge_u"]
            edge_v = info["edge_v"]
            edges = info["edges"]

            for b in range(self.num_blocks):
                start_t = b * self.interval
                end_t = min((b + 1) * self.interval, self.debug_horizon)

                flow_count = 0
                congestion_index = 0.0

                for e in edges:
                    flow_count += int(self.block_flow[e][b])

                    sample_count = self.block_sample_count[e][b]
                    if sample_count > 0:
                        dir_ci = self.block_congestion_sum[e][b] / sample_count
                    else:
                        dir_ci = 0.0

                    congestion_index = max(congestion_index, dir_ci)

                row = dict(meta)
                row.update({
                    "edge_id": road_id,
                    "edge_u": edge_u,
                    "edge_u_lng": self._coord(edge_u, "lng"),
                    "edge_u_lat": self._coord(edge_u, "lat"),
                    "edge_v": edge_v,
                    "edge_v_lng": self._coord(edge_v, "lng"),
                    "edge_v_lat": self._coord(edge_v, "lat"),

                    "block_id": b,
                    "block_start": start_t,
                    "block_end": end_t,

                    "flow_count": int(flow_count),
                    "congestion_index": round(max(0.0, min(1.0, congestion_index)), 8),
                })

                rows.append(row)

        return rows

    def road_summary_rows(self, meta):
        rows = []
        groups = self._road_groups()

        for road_id, info in groups.items():
            edge_u = info["edge_u"]
            edge_v = info["edge_v"]
            edges = info["edges"]

            total_flow_count = 0
            congestion_sum_by_block = 0.0

            for b in range(self.num_blocks):
                block_flow = 0
                block_ci = 0.0

                for e in edges:
                    block_flow += int(self.block_flow[e][b])

                    sample_count = self.block_sample_count[e][b]
                    if sample_count > 0:
                        dir_ci = self.block_congestion_sum[e][b] / sample_count
                    else:
                        dir_ci = 0.0

                    block_ci = max(block_ci, dir_ci)

                total_flow_count += block_flow
                congestion_sum_by_block += block_ci

            avg_flow_per_block = (
                total_flow_count / self.num_blocks
                if self.num_blocks > 0 else 0.0
            )

            avg_flow_rate_per_time = (
                total_flow_count / self.debug_horizon
                if self.debug_horizon > 0 else 0.0
            )

            avg_congestion_index = (
                congestion_sum_by_block / self.num_blocks
                if self.num_blocks > 0 else 0.0
            )

            row = dict(meta)
            row.update({
                "edge_id": road_id,
                "edge_u": edge_u,
                "edge_u_lng": self._coord(edge_u, "lng"),
                "edge_u_lat": self._coord(edge_u, "lat"),
                "edge_v": edge_v,
                "edge_v_lng": self._coord(edge_v, "lng"),
                "edge_v_lat": self._coord(edge_v, "lat"),

                "total_flow_count": int(total_flow_count),
                "avg_flow_per_block": round(avg_flow_per_block, 8),
                "avg_flow_rate_per_time": round(avg_flow_rate_per_time, 8),
                "congestion_index": round(max(0.0, min(1.0, avg_congestion_index)), 8),
            })

            rows.append(row)

        return rows

    def validate_flow_consistency(self):
        bad = []

        for e in self.edges:
            total = sum(self.block_flow[e])
            if total < 0:
                bad.append((e, total))

        if bad:
            print("[CHECK-ERROR] negative flow detected")
            for x in bad[:20]:
                print(x)
        else:
            print("[CHECK] directed edge flow records OK")


# ============================================================
# 单次仿真
# ============================================================

def run_one(
    net_name,
    exp_cfg,                     # 新增：实验配置 dict
    rule_name,
    eval_seed,
    station_policy,
    args,
    road_net_template,
    station_info,
):
    # 不再需要 run_row，但为保持内部逻辑不变，保留生成（但不会写入文件）
    run_row = {
        "net": net_name,
        "rule": rule_name,
        "eval_seed": eval_seed,
        "station_policy": station_policy,
        "eval_end": "",
        "debug_horizon": "",
        "interval": "",
        "num_blocks": "",
        "completed": "",
        "total_agents": "",
        "served_trips_per_vehicle": "",
        "power_flow_count": "",
        "error": "",
    }

    try:
        road_net = deepcopy(road_net_template)

        if net_name == "PANYU_SMALL":
            debug_horizon = int(args.small_sim_time)
            interval = float(args.small_interval)
            data_dir = _PANYU_SMALL_DATA_DIR
        elif net_name == "PANYU_LARGE":
            debug_horizon = int(args.large_sim_time)
            interval = float(args.large_interval)
            data_dir = _PANYU_LARGE_DATA_DIR
        else:
            raise ValueError(f"unknown road network: {net_name}")

        eval_end = int(road_net.R_SIM_TIME)
        # 根据场景生成 agents
        agents = road_net_template.benchmark_ods(
            scenario=exp_cfg['scenario'],
            config=exp_cfg
        )
        total_agents = len(agents) * road_net.agents_each_od

        node_coord_map = load_node_coord_map(data_dir)
        external_edge_map = load_external_edge_map(data_dir)

        pp_net, bus_map = build_power_system()
        ev_load_idx = build_ev_load_idx(pp_net, bus_map, station_info)
        dyn_tables = build_dynamic_load_tables(pp_net, ev_load_idx)

        pf_cb = make_pf_callback(
            pp_net,
            ev_load_idx,
            args.pf_interval,
            *dyn_tables,
            pf_start_row=args.pf_start_row,
        )

        env = cn_net_2_eng(
            road_net,
            agents,
            station_info=station_info,
            power_flow_callback=pf_cb,
            scenario=exp_cfg['scenario'],    # 传递场景
            config=exp_cfg,                  # 传递配置
            net_name=net_name,
        )
        env.POWER_FLOW_INTERVAL = args.pf_interval
        env.set_seed(eval_seed)

        if hasattr(env, "station_policy"):
            env.station_policy = station_policy

        recorder = AllRoadFlowRecorder(
            env=env,
            interval=interval,
            debug_horizon=debug_horizon,
            node_coord_map=node_coord_map,
            external_edge_map=external_edge_map,
        )
        recorder.install()

        rule = build_rule(rule_name, args)

        meta = {
            "net": net_name,
            "rule": rule_name,
            "eval_seed": eval_seed,
            "station_policy": station_policy,
            "eval_end": eval_end,
            "debug_horizon": debug_horizon,
            "interval": interval,
            "num_blocks": recorder.num_blocks,
            "congestion_index_definition": "road=max(two_direction_mean_ci); directed_ci=mean(clip(rho,0,1)*latency_func(clip(rho,0,1))/latency_func(1))",
            "road_merge_rule": "flow=sum(two_directions); congestion_index=max(two_directions)",
        }

        t0 = time.time()
        completed = env.evaluate_run(rule, eval_end)
        elapsed = time.time() - t0

        recorder.validate_flow_consistency()

        run_row.update(meta)
        run_row.update({
            "completed": completed,
            "total_agents": total_agents,
            "served_trips_per_vehicle": round(completed / max(1, total_agents), 8),
            "power_flow_count": getattr(env, "power_flow_count", ""),
        })

        # 生成时间序列并过滤/重编号/去列
        road_timeseries_rows = recorder.road_timeseries_rows(meta)
        # 剔除前3后4，保留 block_id 3~20（共18个），重新编号为 1~18
        block_start, block_end = _selected_block_window(
            exp_cfg.get("scenario"),
            recorder.num_blocks,
            target_blocks=18,
        )
        filtered_ts = []
        for row in road_timeseries_rows:
            old_bid = row["block_id"]
            if block_start <= old_bid <= block_end:
                new_row = {**row}
                new_row["block_id"] = old_bid - block_start + 1
                # 删除指定列
                for key_to_remove in [
                    "eval_seed", "station_policy",
                    "block_start", "block_end",
                    "congestion_index_definition",
                    "debug_horizon", "eval_end",
                    "interval", "num_blocks",
                    "road_merge_rule"
                ]:
                    new_row.pop(key_to_remove, None)
                filtered_ts.append(new_row)

        road_summary_rows = recorder.road_summary_rows(meta)
        # 删除 summary 中不需要的列
        for row in road_summary_rows:
            for key_to_remove in [
                "eval_seed", "station_policy",
                "congestion_index_definition",
                "debug_horizon", "eval_end",
                "interval", "num_blocks",
                "road_merge_rule",
                "total_flow_count",
                "avg_flow_rate_per_time",
            ]:
                row.pop(key_to_remove, None)

        print(
            f"[DONE] net={net_name}, rule={rule_name}, policy={station_policy}, "
            f"seed={eval_seed}, completed={completed}, roads={len(road_summary_rows)}, "
            f"timeseries_rows={len(filtered_ts)}, elapsed={elapsed:.1f}s"
        )

        return filtered_ts, road_summary_rows

    except Exception:
        run_row["error"] = traceback.format_exc().replace("\n", " | ")

        print(
            f"[ERROR] net={net_name}, rule={rule_name}, "
            f"policy={station_policy}, seed={eval_seed}"
        )
        print(run_row["error"])

        return [], []


# ============================================================
# CSV 写入
# ============================================================

def _selected_block_window(scenario, num_blocks, target_blocks=18):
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


def write_csv(path, rows):
    if not rows:
        print(f"[SKIP] {path}: no rows")
        return

    preferred = [
        "net", "rule", "eval_seed", "station_policy",
        "edge_id",
        "edge_u", "edge_u_lng", "edge_u_lat",
        "edge_v", "edge_v_lng", "edge_v_lat",
        "block_id", "block_start", "block_end",
        "flow_count", "total_flow_count",
        "avg_flow_per_block", "avg_flow_rate_per_time",
        "congestion_index",
    ]

    all_fields = sorted({k for r in rows for k in r.keys()})
    fieldnames = [c for c in preferred if c in all_fields]
    fieldnames += [c for c in all_fields if c not in fieldnames]

    with open(path, "w", newline="", encoding="utf-8") as f:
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


def _streamlit_output_dir(path):
    if path:
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(_ROOT, "..", "data", "pricing_data", "processed"))


def _processed_output_base(output_dir, base_name):
    return os.path.join(_streamlit_output_dir(output_dir), base_name)


# ============================================================
# 参数解析
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="输出所有双向合并路段的时序车流量和拥堵指数地图数据"
    )

    # 网络与场景（可被 config 覆盖）
    p.add_argument(
        "--nets",
        nargs="+",
        choices=["PANYU_SMALL", "PANYU_LARGE"],
        default=None,
        help="路网列表，若未指定则从 config 的 runs 读取",
    )
    p.add_argument(
        "--scenarios",
        nargs="+",
        choices=["flat", "1peak", "2peak"],
        default=None,
        help="场景列表，若未指定则从 config 的 runs 读取",
    )

    p.add_argument(
        "--rules",
        nargs="+",
        choices=["dij", "greedy", "ccrp", "casper", "gep"],
        default=["ccrp", "gep"],
    )

    p.add_argument("--eval-seeds", nargs="+", type=int, default=[1])

    p.add_argument(
        "--station-policy",
        nargs="+",
        choices=["nearest", "grid_aware", "soc_adaptive"],
        default=["soc_adaptive"],
    )

    p.add_argument("--small-sim-time", type=int, default=1000)
    p.add_argument("--small-interval", type=float, default=25.0)
    p.add_argument("--large-sim-time", type=int, default=1500)
    p.add_argument("--large-interval", type=float, default=37.5)

    p.add_argument("--pf-interval", type=int, default=25)
    p.add_argument("--pf-start-row", type=int, default=45)

    p.add_argument("--gep-model", default="BPR2_dual")
    p.add_argument("--gep-train-net", default="PANYU_SMALL")
    p.add_argument("--gep-seed", type=int, default=666)
    p.add_argument("--ablate-grid-features", type=int, choices=[0, 1], default=0)

    # 输出文件基名（不加网络/场景后缀，由程序自动添加）
    # 不再使用 --output-run-summary，但保留选项以兼容旧调用，但本程序不再生成该文件
    p.add_argument("--output-run-summary", default="flow_run_summary", help="(已弃用) 不再生成该文件")
    p.add_argument("--output-road-timeseries", default=None)
    p.add_argument("--output-road-summary", default=None)
    p.add_argument("--write-raw-road-flow", action="store_true", help="Deprecated; raw road CSVs are always written to processed.")
    p.add_argument("--streamlit-output-dir", default=None)

    p.add_argument("--config", default=None, help="统一实验配置文件路径")

    return p.parse_args()


# ============================================================
# main
# ============================================================

def main():
    args = parse_args()
    t0 = time.time()

    # 从 config 读取要运行的网络+场景组合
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
    idx = 0

    for exp_cfg in run_configs:
        net_name = exp_cfg['network']
        scenario = exp_cfg['scenario']

        print(f"\n[NET] loading {net_name}, scenario={scenario}")

        if net_name == "PANYU_SMALL":
            road_net_template = PanyuSmallNet.get_instance()
            station_info = PanyuSmallNet.get_station_info(road_net_template)
            expected_blocks = int(math.ceil(args.small_sim_time / args.small_interval))
        elif net_name == "PANYU_LARGE":
            road_net_template = PanyuLargeNet.get_instance()
            station_info = PanyuLargeNet.get_station_info(road_net_template)
            expected_blocks = int(math.ceil(args.large_sim_time / args.large_interval))
        else:
            raise ValueError(f"unknown road network: {net_name}")

        if expected_blocks != 40:
            print(f"[WARN] {net_name} is not configured for 40 blocks: blocks={expected_blocks}")

        # 预先获取 agents 仅用于显示（实际在 run_one 中重新生成）
        agents_demo = road_net_template.benchmark_ods(scenario=scenario, config=exp_cfg)
        print(
            f"[ROAD] nodes={road_net_template.vcount()}, "
            f"edges={road_net_template.ecount()}, "
            f"OD={len(agents_demo)}, "
            f"agents_each_od={road_net_template.agents_each_od}, "
            f"total_agents={len(agents_demo) * road_net_template.agents_each_od}, "
            f"R_SIM_TIME={road_net_template.R_SIM_TIME}"
        )

        # 收集本组合所有结果（仅时间序列和汇总）
        road_timeseries_all = []
        road_summary_all = []

        for rule_name in args.rules:
            for station_policy in args.station_policy:
                for eval_seed in args.eval_seeds:
                    idx += 1
                    print(
                        f"\n[{idx}/{total_runs}] "
                        f"net={net_name}, scenario={scenario}, rule={rule_name}, "
                        f"policy={station_policy}, seed={eval_seed}"
                    )

                    road_ts, road_sum = run_one(
                        net_name=net_name,
                        exp_cfg=exp_cfg,
                        rule_name=rule_name,
                        eval_seed=eval_seed,
                        station_policy=station_policy,
                        args=args,
                        road_net_template=road_net_template,
                        station_info=station_info,
                    )

                    road_timeseries_all.extend(road_ts)
                    road_summary_all.extend(road_sum)

        out_ts_base = args.output_road_timeseries or _processed_output_base(args.streamlit_output_dir, "road_flow_timeseries")
        out_sum_base = args.output_road_summary or _processed_output_base(args.streamlit_output_dir, "road_flow_summary")
        out_ts = build_output_path(out_ts_base, net_name, scenario)
        out_sum = build_output_path(out_sum_base, net_name, scenario)
        write_csv(out_ts, road_timeseries_all)
        write_csv(out_sum, road_summary_all)

        print(f"[COMBO DONE] {net_name}/{scenario} files generated")

    print(f"\n[DONE] elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
