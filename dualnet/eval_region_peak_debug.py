# eval_region_peak_debug.py
import os
import sys
import time
import argparse
import traceback
import csv
import ast
import math
import numpy as np
import pandas as pd
import pandapower as pp
from copy import deepcopy
# ========== 路径配置（按你的工程结构调整） ==========
_ROOT = os.path.dirname(os.path.abspath(__file__))
_POWER_DIR = os.path.join(_ROOT, "dual-network-main", "电网")
_POWER_DATA_DIR = os.path.join(_POWER_DIR, "panyu_data")
_OUTPUT_DIR = os.path.abspath(os.path.join(_ROOT, "..", "data", "pricing_data", "processed"))
if _POWER_DIR not in sys.path:
    sys.path.insert(0, _POWER_DIR)
from NetworkData import PanyuSmallNet, PanyuLargeNet
from Utils import cn_net_2_eng
from ComparisonRules import DijRule, GreedyRule, CCRPRule, CASPERRule, get_multidim_rule
from power_manager import PowerGridSystem
from experiment_config import get_run_configs, build_output_path
# ============================================================
# 分区表加载：power_bus_id -> bus_list
# bus_list 里 bus id 可能是字符串列表，如 ["24","27",...]
# ============================================================
def parse_bus_list(x):
    if isinstance(x, list):
        return [int(i) for i in x]
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return []
    s = str(x).strip()
    # 兼容 "27,28,29" 这种简单情况
    if not (s.startswith("[") and s.endswith("]")) and ("," in s):
        parts = [p.strip() for p in s.split(",")]
        return [int(p) for p in parts if p != ""]
    # 常规：["24","27",...]
    arr = ast.literal_eval(s)
    return [int(i) for i in arr]
def load_partitions(partitions_csv_path):
    df = pd.read_csv(partitions_csv_path)
    # 有些文件列名可能带 BOM
    df.columns = [c.strip("\ufeff") for c in df.columns]
    parts = []
    for _, row in df.iterrows():
        rid = int(row["power_bus_id"])
        bus_list = parse_bus_list(row["bus_list"])
        parts.append((rid, bus_list))
    return parts
def map_partition_buses_to_net_indices(net, bus_ids, verbose=True):
    """
    partitions/stations 的 id 就是 bus_pp_id，而 net.bus.index 也是 bus_pp_id，
    所以映射是直接的一一对应。
    """
    bus_ids_int = [int(b) for b in bus_ids]
    idx_set = set(net.bus.index.astype(int).tolist())
    
    mapped = []
    unmatched = []
    for b in bus_ids_int:
        if b in idx_set:
            mapped.append(b)
        else:
            unmatched.append(b)
    
    mapped = sorted(set(mapped))
    if verbose and unmatched:
        print(f"[map] Warning: {len(unmatched)} unmatched ids: {unmatched[:20]}")
    
    return mapped
# ============================================================
# 电网构建（复用 evaluate_rules 的逻辑）
# ============================================================
def build_power_system():
    power_system = PowerGridSystem(data_dir=_POWER_DATA_DIR)
    power_system.build_network()
    net = power_system.get_net()
    bus_map = power_system.bus_map
    # 容量标定：把基础最大负载率标到 70%附近（和 evaluate_rules 保持一致）
    try:
        pp.runpp(net, algorithm="nr", init="flat", max_iteration=50)
        _base_max = float(net.res_line.loading_percent.max())
        if _base_max > 1.0:
            _cap_scale = _base_max / 70.0
            net.line["max_i_ka"] *= _cap_scale
            print(f"[电网] 线路容量标定: ×{_cap_scale:.4f}, 基础max->70%")
    except Exception as e:
        print(f"[电网] 初始PF失败（仍继续）：{e}")
    return net, bus_map
def build_ev_load_idx(net, bus_map, station_info):
    ev_load_idx = {}
    #print("bus_map: ", bus_map)
    for sid, info in station_info.items():
        bus_id = info["bus_id"]  # stations_*_coupled.csv 里映射出来的 bus_id（original_bus_no）
        if bus_id not in ev_load_idx and bus_id in bus_map.values():
            load_idx = pp.create_load(
                net, bus=bus_id,
                p_mw=0.0, q_mvar=0.0,
                name=f"EV_Load_Bus{bus_id}"
            )
            ev_load_idx[bus_id] = load_idx
    return ev_load_idx
def build_dynamic_load_tables(net, ev_load_idx):
    dyn_csv = os.path.join(_POWER_DATA_DIR, "generated_loads_district_level_new.csv")
    _dyn_df = pd.read_csv(dyn_csv, index_col=0)
    # 不属于 EV bus 的静态负荷 -> 用来生成 Q
    _ev_load_set = set(ev_load_idx.values())
    _base_load_map = {}   # orig_bus_id -> load_idx
    _base_q_factor = {}  # orig_bus_id -> q/p
    for load_idx in net.load.index:
        if load_idx in _ev_load_set:
            continue
        bus_pp = net.load.at[load_idx, "bus"]
        try:
            orig = int(net.bus.at[bus_pp, "original_bus_no"])
            _base_load_map[orig] = load_idx
            p0 = float(net.load.at[load_idx, "p_mw"])
            q0 = float(net.load.at[load_idx, "q_mvar"])
            _base_q_factor[orig] = (q0 / p0) if p0 > 0 else 0.33
        except Exception:
            pass
    # 只保留 CSV 中能匹配到 base load 的列
    _dyn_cols = {}      # orig_bus_id -> CSV col
    _dyn_bus_means = {}  # orig_bus_id -> mean
    for col in _dyn_df.columns:
        if str(col).startswith("Bus_"):
            try:
                orig = int(str(col).split("_")[1])
                if orig in _base_load_map:
                    _dyn_cols[orig] = col
                    _dyn_bus_means[orig] = float(_dyn_df[col].mean())
            except ValueError:
                pass
    return _dyn_df, _base_load_map, _base_q_factor, _dyn_cols, _dyn_bus_means
# ============================================================
# PF 回调：每次 PF 之后/之前都能算 region loads（我们在 PF 前后都可，但用 PF 后 net.load 已更新了）
# ============================================================
def make_pf_callback_region_peak(
    net,
    ev_load_idx,
    pf_interval,
    dyn_tables,
    region_defs,          # [(rid, net_bus_indices_list), ...]
    region_stats,         # 外部字典：累计 peak/可选dump时序
    pf_start_row=45
):
    _dyn_df, _base_load_map, _base_q_factor, _dyn_cols, _dyn_bus_means = dyn_tables
    _Q_RATIO = float(np.tan(np.arccos(0.95)))
    _pf_init_strategy = ["results"]
    _pf_call_count = [pf_start_row]
    # 预先把每个 region 对应的 net.load 行索引集合缓存一下，加速
    # region总负荷 = sum(net.load.p_mw for loads whose bus in that region)
    # 用 net.load[bus] 比对
    load_bus_series = net.load["bus"] if len(net.load) > 0 else pd.Series([], dtype=int)
    region_load_mask = []
    for (rid, bus_indices) in region_defs:
        s = set(bus_indices)
        # boolean mask
        mask = load_bus_series.apply(lambda b: int(b) in s) if len(load_bus_series) else pd.Series([], dtype=bool)
        region_load_mask.append((rid, mask))
    def callback(charge_loads: dict) -> dict:
        step_idx = _pf_call_count[0] % len(_dyn_df)
        dyn_row = _dyn_df.iloc[step_idx]
        # 1) 更新背景负荷（注意：这里和你现有 evaluate_rules / dual_gep_main 的量纲实现保持一致）
        bg = {}
        for orig, col in _dyn_cols.items():
            csv_val = float(dyn_row[col])
            load_row = _base_load_map[orig]
            # 单位换算：如果csv_val为kW，则需除以1000得到MW
            p_new = csv_val / 100.0  # <<< 单位换算，确保p_mw为MW？？？？？？？？
            net.load.at[load_row, "p_mw"] = p_new
            net.load.at[load_row, "q_mvar"] = p_new * _base_q_factor.get(orig, _Q_RATIO)
            bg[orig] = p_new
        # 2) 叠加 EV 充电
        # charge_loads: bus_id -> kw_sum（你现有逻辑用 kw_sum / 1000 / pf_interval）
        ev_mw_total = 0.0
        for bus_id, kw_sum in charge_loads.items():
            if bus_id in ev_load_idx:
                mw = kw_sum / 1000.0 / pf_interval
                net.load.at[ev_load_idx[bus_id], "p_mw"] = mw
                net.load.at[ev_load_idx[bus_id], "q_mvar"] = mw * _Q_RATIO
                ev_mw_total += mw
        # 3) 计算各片区当前总有功负荷（MW）
        # ====================== 【新增】分区负荷分段统计 ======================
        region_now = {}  # 最终输出：{rid: {'total': 总, 'base': 背景, 'ev': EV}}
        for rid, mask in region_load_mask:
            # 该分区下所有负荷的 DataFrame
            load_subset = net.load.loc[mask]
            # 1. 总负荷（原来就有的）
            total_p = load_subset["p_mw"].sum()
            # 2. 筛选 EV 负荷（根据你的 ev_load_idx）
            ev_p = 0.0
            for load_idx in ev_load_idx.values():
                if load_idx in load_subset.index:
                    ev_p += load_subset.at[load_idx, "p_mw"]
            # 3. 背景负荷 = 总 - EV
            base_p = total_p - ev_p
            # 存入结果
            region_now[rid] = {
                "total": round(total_p, 4),
                "base": round(base_p, 4),
                "ev": round(ev_p, 4)
            }
        #print("\n===== 分区负荷明细（total=背景+EV） =====")
        #for rid, val in region_now.items():
        #    print(f"分区 {rid:3d} | 总 {val['total']:6.3f} | 背景 {val['base']:6.3f} | EV {val['ev']:6.3f}")
        # 累积峰值
        # ====================== 【只修bug，原有逻辑完全不变】 ======================
        # 累积峰值
        for rid, val in region_now.items():
            # 👇 只加这一句：取出数字 total，其他完全不动
            current_total = val["total"] if isinstance(val, dict) else val
            
            prev = region_stats["region_peak"].get(rid, -float("inf"))
            if current_total > prev:
                region_stats["region_peak"][rid] = current_total
                region_stats["region_peak_base"][rid] = val["base"]
                region_stats["region_peak_ev"][rid] = val["ev"]
                region_stats["region_peak_time"][rid] = _pf_call_count[0]
        #  Dump 记录（也修复成数字）
        for rid, val in region_now.items():
            current_total = val["total"] if isinstance(val, dict) else val
            region_stats["times_dump"].append((_pf_call_count[0], rid, current_total, val["base"], val["ev"]))
        # 4) PF 求解 + 返回给 env（如果你只为峰值服务，返回的字段可精简，但兼容 env 最好维持）
        result = {
            "converged": False,
            "overloaded_lines": 0,
            "max_loading_percent": 0.0,
            "voltage_violations": 0,
            "bus_loading": {},
        }
        try:
            pp.runpp(net, algorithm="nr", init=_pf_init_strategy[0], max_iteration=30, tolerance_mva=1e-4)
            _pf_init_strategy[0] = "results"
            overloaded = int((net.res_line.loading_percent > 100).sum())
            max_loading = float(net.res_line.loading_percent.max())
            v_violations = int(((net.res_bus.vm_pu > 1.05) | (net.res_bus.vm_pu < 0.95)).sum())
            # bus_loading 复用你的原逻辑（ev_stress_avg 等可能用得到）
            """
            bus_loading = {}
            norm_denom = max_loading if max_loading > 0 else 1.0
            for _, line_row in net.line.iterrows():
                loading = net.res_line.at[line_row.name, "loading_percent"] / norm_denom
                for bus_pp in (line_row["from_bus"], line_row["to_bus"]):
                    orig = int(net.bus.at[bus_pp, "original_bus_no"])
                    bus_loading[orig] = max(bus_loading.get(orig, 0.0), loading)
            """
            bus_loading = {}
            for bus_idx, bus_row in net.bus.iterrows():
                #orig = int(bus_row["original_bus_no"])
                #print(f"Bus {bus_idx} (orig {orig}): ", end="")
                # 取该bus的总有功负荷
                p_mw = net.load.loc[net.load["bus"] == bus_idx, "p_mw"].sum()
                # 如果有最大允许负荷（如 bus_row["max_p_mw"]），可归一化
                # max_p_mw = bus_row.get("max_p_mw", 1.0)
                # bus_loading[orig] = p_mw / max_p_mw
                bus_loading[bus_idx] = p_mw  # 或直接用MW
            result.update({
                "converged": True,
                "overloaded_lines": overloaded,
                "max_loading_percent": max_loading,
                "voltage_violations": v_violations,
                "bus_loading": bus_loading,
            })
        except Exception as e:
            _pf_init_strategy[0] = "flat"
            # PF 不收敛时仍继续统计（region_now 已有）
        finally:
            # 清空 EV 负荷，避免污染
            for bus_id in charge_loads:
                if bus_id in ev_load_idx:
                    net.load.at[ev_load_idx[bus_id], "p_mw"] = 0.0
                    net.load.at[ev_load_idx[bus_id], "q_mvar"] = 0.0
            _pf_call_count[0] += 1
        return result
    return callback
# ============================================================
# 规则工厂（和 evaluate_rules 一致）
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
    raise ValueError(f"未知规则: {rule_name}")
# ============================================================
# 主程序：单次/批量都可，但这里做成和 evaluate_rules 相同的批量形式
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--nets", nargs="+", choices=["PANYU_SMALL", "PANYU_LARGE"], 
                   default=["PANYU_SMALL"])
    p.add_argument("--rules", nargs="+", choices=["dij", "greedy", "ccrp", "casper", "gep"], 
                   default=["ccrp", "gep"])
    p.add_argument("--station-policy", nargs="+", choices=["nearest", "grid_aware", "soc_adaptive"], 
                   default=["nearest", "soc_adaptive"])
    p.add_argument("--eval-seeds", nargs="+", type=int, default=[1])
    p.add_argument("--pf-interval", type=int, default=25)
    p.add_argument("--gep-model", default="BPR2_dual")
    p.add_argument("--gep-train-net", default="PANYU_SMALL")
    p.add_argument("--gep-seed", type=int, default=666)
    p.add_argument("--ablate-grid-features", type=int, choices=[0, 1], default=0)
    # 分区表路径：你上传的是这两个文件名，建议放在 _POWER_DIR 或脚本同级
    p.add_argument("--partitions-small", default=os.path.join(_ROOT, "partitions_by_power_bus_small.csv"))
    p.add_argument("--partitions-large", default=os.path.join(_ROOT, "partitions_by_power_bus_large.csv"))
    p.add_argument("--output", default=os.path.join(_OUTPUT_DIR, "eval_region_peak_results.csv"))
    p.add_argument("--dump-times", type=int, choices=[0, 1], default=1)
    p.add_argument("--scenarios", nargs="+", choices=["flat", "1peak", "2peak"],
                   default=None)
    p.add_argument("--config", default=None)
    # 是否生成压缩后的片区峰值时序文件
    p.add_argument("--no-compress", action="store_true",
                   help="不生成压缩后的片区峰值时序文件（默认生成）")
    return p.parse_args()

def write_results_csv(results, base_path, net_name=None, scenario=None):
    """按单个组合写入独立 CSV，并自动添加网络/场景后缀。"""
    output_path = build_output_path(base_path, net_name, scenario)
    if not output_path:
        return None
    fieldnames = [name for name in [
        "net", "rule", "station_policy",
        "completed", "served_trips_per_vehicle", "worst_region_id",
        "worst_region_peak_mw", "worst_region_peak_base_mw", "worst_region_peak_ev_mw",
        "error"
    ] if name != "gep_train_net"]
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            filtered_row = {k: row.get(k, "") for k in fieldnames}
            writer.writerow(filtered_row)
    return output_path

# ============================================================
# 压缩 worst 时序数据（直接从列表压缩，不写中间文件）
# ============================================================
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


def compress_worst_data(worst_rows, output_path, target_blocks=40, pf_interval=25, pf_start_row=45, scenario=None):
    """
    输入 worst_rows 列表（每项含 net, rule, station_policy, time_step_pf_call, region_load_mw），
    按 (net, rule, station_policy) 分组，将每个组的 region_load_mw 按真实时间压缩为 target_blocks 个块，每块取最大值。
    真实时间 = (time_step - pf_start_row + 1) * pf_interval
    输出长格式：net, rule, station_policy, block_id (1~18), region_load_mw。
    剔除原始 block 0~2 和 21~24，只保留 3~20，并重新编号为1~18。
    """
    if not worst_rows:
        print("[WARN] 无 worst 数据，跳过压缩")
        return None
    df = pd.DataFrame(worst_rows)
    if df.empty:
        print("[WARN] worst 数据为空，跳过压缩")
        return None

    # 确保列存在
    required = ["net", "rule", "station_policy", "time_step_pf_call", "region_load_mw"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"worst 数据缺少列: {c}")

    # 将 time_step_pf_call 转为整数
    df["time_step_pf_call"] = pd.to_numeric(df["time_step_pf_call"], errors="coerce")
    df["region_load_mw"] = pd.to_numeric(df["region_load_mw"], errors="coerce")
    df = df.dropna(subset=["time_step_pf_call", "region_load_mw"])

    # 获取每个 net 对应的 sim_time
    net_sim_map = {
        "PANYU_SMALL": 1000,
        "PANYU_LARGE": 1500,
    }
    def get_sim_time(net):
        for key in net_sim_map:
            if key in net:
                return net_sim_map[key]
        return None

    # 按组合分组（忽略 eval_seed）
    groups = df.groupby(["net", "rule", "station_policy"], as_index=False)
    long_rows = []
    for (net, rule, sp), g in groups:
        # 按时间步排序
        g = g.sort_values("time_step_pf_call")
        # 计算每个点对应的真实仿真时间
        times = []
        for _, row in g.iterrows():
            tstep = row["time_step_pf_call"]
            # 真实时间 = (tstep - pf_start_row + 1) * pf_interval
            real_time = (tstep - pf_start_row + 1) * pf_interval
            times.append(real_time)
        values = g["region_load_mw"].values
        n = len(values)
        if n == 0:
            continue
        # 确定 sim_time
        sim_time = get_sim_time(net)
        if sim_time is None:
            # 根据点数推断
            if n <= 45:
                sim_time = 1000
            else:
                sim_time = 1500
        # 压缩
        block_width = sim_time / target_blocks
        blocks = [[] for _ in range(target_blocks)]
        for t, v in zip(times, values):
            bid = int(math.floor(t / block_width))
            if bid < 0:
                bid = 0
            elif bid >= target_blocks:
                bid = target_blocks - 1
            blocks[bid].append(float(v))
        # 取每块最大值，只保留原始块 3~20（共18个），重新编号1~18
        # Keep 18 display blocks: flat uses the first 18, 2peak uses the last 18.
        block_start, block_end = selected_block_window(
            scenario,
            num_blocks=target_blocks,
            target_blocks=18,
        )
        for old_bid, vals in enumerate(blocks):
            if block_start <= old_bid <= block_end:
                new_bid = old_bid - block_start + 1
                if vals:
                    max_val = max(vals)
                else:
                    max_val = np.nan
                long_rows.append({
                    "net": net,
                    "rule": rule,
                    "station_policy": sp,
                    "block_id": new_bid,
                    "region_load_mw": max_val
                })

    if not long_rows:
        print("[WARN] 没有有效压缩数据，文件未生成")
        return None

    out_df = pd.DataFrame(long_rows)
    out_df = out_df.sort_values(["net", "rule", "station_policy", "block_id"])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"[压缩完成] {target_blocks} source blocks -> 18 display blocks 已写入: {output_path}")
    return output_path

def main():
    args = parse_args()
    t0 = time.time()
    run_configs = get_run_configs(networks=args.nets, scenarios=args.scenarios, path=args.config)
    total_runs = len(run_configs) * len(args.rules) * len(args.station_policy) * len(args.eval_seeds)
    run_idx = 0
    print(f"[INFO] total_runs={total_runs}")
    for cfg in run_configs:
        net_name = cfg['network']
        scenario = cfg['scenario']
        print(f"\n[NET] {net_name} [{scenario}]")
        combo_results = []
        combo_times = []  # 保存所有时序数据，用于后续提取 worst 时序
        if net_name == "PANYU_SMALL":
            road_net_template = PanyuSmallNet.get_instance()
            station_info = PanyuSmallNet.get_station_info(road_net_template)
            partitions_path = args.partitions_small
        else:
            road_net_template = PanyuLargeNet.get_instance()
            station_info = PanyuLargeNet.get_station_info(road_net_template)
            partitions_path = args.partitions_large
        partitions_raw = load_partitions(partitions_path)
        exp_cfg = cfg
        agents = road_net_template.benchmark_ods(scenario=exp_cfg['scenario'], config=exp_cfg)
        for rule_name in args.rules:
            for station_policy in args.station_policy:
                for eval_seed in args.eval_seeds:
                    run_idx += 1
                    print(f"\n[{run_idx}/{total_runs}] net={net_name} scenario={scenario} rule={rule_name} policy={station_policy} seed={eval_seed}")
                    row = {
                        "net": net_name,
                        "rule": rule_name,
                        "gep_seed": args.gep_seed if rule_name == "gep" else "",
                        "eval_seed": eval_seed,
                        "station_policy": station_policy,
                        "pf_interval": args.pf_interval,
                        "completed": "",
                        "served_trips_per_vehicle": "",
                        "worst_region_id": "",
                        "worst_region_peak_mw": "",
                        "worst_region_peak_base_mw": "",
                        "worst_region_peak_ev_mw": "",
                    }
                    try:
                        road_net = deepcopy(road_net_template)
                        total_agents = len(agents) * road_net.agents_each_od
                        net, bus_map = build_power_system()
                        ev_load_idx = build_ev_load_idx(net, bus_map, station_info)
                        dyn_tables = build_dynamic_load_tables(net, ev_load_idx)
                        region_defs = []
                        for rid, bus_ids in partitions_raw:
                            mapped = map_partition_buses_to_net_indices(net, bus_ids)
                            region_defs.append((rid, mapped))
                        region_stats = {
                            "region_peak": {},
                            "region_peak_time": {},
                            "region_peak_base": {},
                            "region_peak_ev": {},
                            "dump_times": bool(args.dump_times),
                            "times_dump": []
                        }
                        pf_cb = make_pf_callback_region_peak(
                            net=net,
                            ev_load_idx=ev_load_idx,
                            pf_interval=args.pf_interval,
                            dyn_tables=dyn_tables,
                            region_defs=region_defs,
                            region_stats=region_stats,
                            pf_start_row=45
                        )
                        env = cn_net_2_eng(
                            road_net, agents,
                            station_info=station_info,
                            power_flow_callback=pf_cb,
                            scenario=exp_cfg['scenario'],
                            config=exp_cfg,
                            net_name=net_name,
                        )
                        env.POWER_FLOW_INTERVAL = args.pf_interval
                        env.set_seed(eval_seed)
                        if hasattr(env, "station_policy"):
                            env.station_policy = station_policy
                        rule = build_rule(rule_name, args)
                        if rule_name == "gep":
                            rule = get_multidim_rule(
                                args.gep_model,
                                args.gep_train_net,
                                seed=args.gep_seed,
                                scenario=exp_cfg['scenario'],
                                config=exp_cfg,
                            )
                        completed = env.evaluate_run(rule, road_net.R_SIM_TIME)
                        row["completed"] = completed
                        row["served_trips_per_vehicle"] = float(completed / max(1, total_agents))
                        if len(region_stats["region_peak"]) > 0:
                            worst_rid = max(region_stats["region_peak_ev"], key=lambda k: region_stats["region_peak_ev"][k])
                            worst_peak = region_stats["region_peak"][worst_rid]
                            row["worst_region_id"] = worst_rid
                            row["worst_region_peak_mw"] = worst_peak
                            row["worst_region_peak_base_mw"] = region_stats["region_peak_base"].get(worst_rid, "")
                            row["worst_region_peak_ev_mw"] = region_stats["region_peak_ev"].get(worst_rid, "")
                        combo_results.append(row)
                        # 记录每个片区 peak 信息（用于后续，但可省略）
                        for rid, peak_mw in region_stats["region_peak"].items():
                            combo_times.append({
                                "net": net_name,
                                "rule": rule_name,
                                "gep_seed": row["gep_seed"],
                                "eval_seed": eval_seed,
                                "station_policy": station_policy,
                                "pf_interval": args.pf_interval,
                                "region_id": rid,
                                "region_peak_mw": peak_mw,
                                "region_peak_base_mw": region_stats["region_peak_base"].get(rid, ""),
                                "region_peak_ev_mw": region_stats["region_peak_ev"].get(rid, ""),
                                "region_peak_time_step": region_stats["region_peak_time"].get(rid, ""),
                                "type": "peak_summary",
                            })
                        # 记录全时序
                        if region_stats.get("dump_times", False):
                            for tstep, rid, val, base_mw, ev_mw in region_stats["times_dump"]:
                                combo_times.append({
                                    "net": net_name,
                                    "rule": rule_name,
                                    "gep_seed": row["gep_seed"],
                                    "eval_seed": eval_seed,
                                    "station_policy": station_policy,
                                    "pf_interval": args.pf_interval,
                                    "region_id": rid,
                                    "region_load_base_mw": base_mw,
                                    "region_load_ev_mw": ev_mw,
                                    "region_load_mw": val,
                                    "time_step_pf_call": tstep,
                                    "type": "timeseries",
                                })
                    except Exception:
                        row["error"] = traceback.format_exc().replace("\n", " | ")
                        combo_results.append(row)
                        print(row["error"])
        # 写入 summary 文件
        summary_path = write_results_csv(combo_results, args.output, net_name, scenario)
        print(f"\n[完成] 组合 {net_name}/{scenario} summary={summary_path}")

        # ============ 提取 worst 时序数据（不写入中间文件） ============
        worst_rows = []
        for res in combo_results:
            if not res.get("worst_region_id"):
                continue
            net_n = res["net"]
            rule_n = res["rule"]
            sp = res["station_policy"]
            worst_id = res["worst_region_id"]
            for trow in combo_times:
                if (trow.get("type") == "timeseries" and
                    trow.get("net") == net_n and
                    trow.get("rule") == rule_n and
                    trow.get("station_policy") == sp and
                    trow.get("region_id") == worst_id):
                    worst_rows.append({
                        "net": net_n,
                        "rule": rule_n,
                        "station_policy": sp,
                        "time_step_pf_call": trow.get("time_step_pf_call", ""),
                        "region_load_mw": trow.get("region_load_mw", ""),
                    })

        # ============ 压缩 worst 时序为 25 块 ============
        if not args.no_compress and worst_rows:
            # 使用 build_output_path 生成压缩文件路径
            compress_path = build_output_path(
                os.path.join(_OUTPUT_DIR, "eval_region_worst_timeseries_40blocks"),
                net_name,
                scenario,
            )
            if compress_path is None:
                # 备用路径
                compress_path = f"eval_region_worst_timeseries_40blocks_{net_name}_{scenario}.csv"
            compress_worst_data(
                worst_rows,
                compress_path,
                target_blocks=40,
                pf_interval=args.pf_interval,
                pf_start_row=45,
                scenario=scenario,
            )
        else:
            if args.no_compress:
                print("[INFO] 跳过生成压缩后的片区峰值时序文件（--no-compress）")
            elif not worst_rows:
                print("[INFO] 无 worst 数据，跳过压缩")
        # =============================================

    print(f"\n[完成] 全部组合已输出")
    print(f"[耗时] {time.time()-t0:.1f}s")
if __name__ == "__main__":
    main()
