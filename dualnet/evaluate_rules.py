"""缁熶竴璇勬祴鑴氭湰锛氬湪鎸囧畾璺綉涓婃壒閲忚瘎娴嬪绉嶈矾鐢辫鍒欍?

鐢ㄦ硶绀轰緥锛?
    python evaluate_rules.py \
        --net PANYU_LARGE \
        --rules dij greedy ccrp casper gep \
        --gep-model BPR2_dual \
        --gep-train-net PANYU_LARGE \
        --gep-seed 666 \
        --eval-seeds 0 1 2 3 4 \
        --pf-interval 50 \
        --output eval_results.csv
"""

import os
import sys
import time
import argparse
import traceback
import csv
import math                                        # 鈫?鏀瑰姩
import numpy as np
import pandas as pd
import pandapower as pp
from copy import deepcopy

# ---- 璺緞閰嶇疆锛堜笌 dual_gep_main.py 淇濇寔涓鑷达級----
_ROOT = os.path.dirname(os.path.abspath(__file__))

def _find_power_dir():
    base_dir = os.path.join(_ROOT, "dual-network-main")
    for current_dir, _, files in os.walk(base_dir):
        if "power_manager.py" in files:
            return current_dir
    raise FileNotFoundError(f"power_manager.py not found under {base_dir}")


_POWER_DIR = _find_power_dir()
_POWER_DATA_DIR = os.path.join(_POWER_DIR, 'panyu_data')

if _POWER_DIR not in sys.path:
    sys.path.insert(0, _POWER_DIR)

from NetworkData import PanyuSmallNet, PanyuLargeNet
from Utils import cn_net_2_eng
from ComparisonRules import (
    DijRule, GreedyRule, CCRPRule, CASPERRule, get_multidim_rule
)
from power_manager import PowerGridSystem
from experiment_config import get_run_configs, build_output_path

STREAMLIT_NET_NAMES = {
    'PANYU_SMALL': 'small',
    'PANYU_LARGE': 'large',
}

STREAMLIT_SCENARIO_NAMES = {
    'flat': 'flat',
    '1peak': 'incident',
    '2peak': 'incident',
}


def streamlit_output_dir(path=None):
    if path:
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(_ROOT, '..', 'data', 'pricing_data', 'processed'))


def processed_output_base(output_dir, base_name):
    return os.path.join(streamlit_output_dir(output_dir), base_name)


def streamlit_network_name(net_name):
    return STREAMLIT_NET_NAMES.get(net_name, str(net_name).lower())


def streamlit_scenario_name(scenario):
    return STREAMLIT_SCENARIO_NAMES.get(scenario, str(scenario).lower())


def numeric_or_zero(value):
    try:
        if value == '':
            return 0.0
        number = float(value)
        if math.isnan(number):
            return 0.0
        return number
    except (TypeError, ValueError):
        return 0.0


def write_streamlit_summary_metrics(output_dir, net_name, scenario, rows):
    if not rows:
        print(f'[SKIP] no evaluate rows for {net_name}/{scenario}')
        return None

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'summary_metrics.csv')
    existing_peak = {}
    if os.path.exists(output_path):
        try:
            existing = pd.read_csv(output_path)
            for row in existing.to_dict('records'):
                key = (str(row.get('network')), str(row.get('scenario')), str(row.get('rule')))
                existing_peak[key] = numeric_or_zero(row.get('peak_area_load'))
        except Exception:
            existing = pd.DataFrame()
    else:
        existing = pd.DataFrame()

    network = streamlit_network_name(net_name)
    scene = streamlit_scenario_name(scenario)
    metric_rows = []
    for rule in sorted({str(row.get('rule')) for row in rows if row.get('rule')}):
        rule_rows = [row for row in rows if str(row.get('rule')) == rule and not row.get('error')]
        if not rule_rows:
            continue
        key = (network, scene, rule)
        metric_rows.append({
            'network': network,
            'scenario': scene,
            'rule': rule,
            'avg_congestion_time': float(np.mean([numeric_or_zero(row.get('congestion_edge_time_norm')) for row in rule_rows])),
            'dispatch_efficiency': float(np.mean([numeric_or_zero(row.get('served_trips_per_vehicle')) for row in rule_rows])),
            'grid_local_pressure': float(np.mean([numeric_or_zero(row.get('ev_stress_avg')) for row in rule_rows])),
            'peak_area_load': existing_peak.get(key, 0.0),
        })

    if not metric_rows:
        print(f'[SKIP] no valid Streamlit summary rows for {net_name}/{scenario}')
        return None

    new_df = pd.DataFrame(metric_rows)
    if not existing.empty:
        existing = existing[
            ~(
                (existing['network'].astype(str) == network)
                & (existing['scenario'].astype(str) == scene)
                & (existing['rule'].astype(str).isin(new_df['rule'].astype(str)))
            )
        ]
        out_df = pd.concat([existing, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df = out_df.sort_values(['network', 'scenario', 'rule'])
    out_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f'[WRITE] {output_path}, rows={len(new_df)}')
    return output_path


# ============================================================
# 鍛戒护琛屽弬鏁?
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate routing rules and write raw eval CSVs for Streamlit.')
    parser.add_argument('--nets', nargs='+', choices=['PANYU_SMALL', 'PANYU_LARGE'], default=['PANYU_LARGE'])
    parser.add_argument('--rules', nargs='+', choices=['dij', 'greedy', 'ccrp', 'casper', 'gep'], default=['ccrp', 'gep'])
    parser.add_argument('--gep-model', default='BPR2_dual')
    parser.add_argument('--gep-train-net', default='PANYU_LARGE')
    parser.add_argument('--gep-seed', type=int, default=666)
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=[1])
    parser.add_argument('--pf-interval', type=int, default=25)
    parser.add_argument('--output', default=None)
    parser.add_argument('--station-policy', nargs='+', choices=['nearest', 'grid_aware', 'soc_adaptive'], default=['nearest', 'soc_adaptive'])
    parser.add_argument('--ablate-grid-features', type=int, choices=[0, 1], default=0)
    parser.add_argument('--scenarios', nargs='+', choices=['flat', '1peak', '2peak'], default=None)
    parser.add_argument('--config', default=None)
    parser.add_argument('--streamlit-output-dir', default=None)
    parser.add_argument('--write-raw-eval-results', action='store_true', help='Deprecated; raw eval CSVs are always written to processed.')
    return parser.parse_args()


# ============================================================
# 鐢电綉鏋勫缓锛堝畬鍏ㄥ鐢?dual_gep_main.py 閫昏緫锛屽皝瑁呮垚鍑芥暟锛?
# ============================================================

def build_power_system():
    """Build and return the initialized power grid."""
    power_system = PowerGridSystem(data_dir=_POWER_DATA_DIR)
    power_system.build_network()
    net = power_system.get_net()
    bus_map = power_system.bus_map

    try:
        pp.runpp(net, algorithm='nr', init='flat', max_iteration=50)
        _base_max = float(net.res_line.loading_percent.max())
        if _base_max > 1.0:
            _cap_scale = _base_max / 70.0
            net.line['max_i_ka'] *= _cap_scale
            print(f'[POWER] line capacity calibrated: x{_cap_scale:.4f}, base max loading -> 70%')
    except Exception as e:
        print(f'[POWER] initial power flow failed, continuing: {e}')

    return net, bus_map


def build_ev_load_idx(net, bus_map, station_info):
    """Create one EV load per station bus."""
    ev_load_idx = {}
    for sid, info in station_info.items():
        bus_id = info['bus_id']  # bus_id 鏄?pandapower bus index
        if bus_id not in ev_load_idx and bus_id in net.bus.index:
            load_idx = pp.create_load(
                net, bus=bus_id,
                p_mw=0.0, q_mvar=0.0,
                name=f'EV_Load_Bus{bus_id}'
            )
            ev_load_idx[bus_id] = load_idx
    return ev_load_idx


def build_dynamic_load_tables(net, ev_load_idx):
    _dyn_csv = os.path.join(_POWER_DATA_DIR, 'generated_loads_district_level_new.csv')
    _dyn_df = pd.read_csv(_dyn_csv, index_col=0)

    _ev_load_set = set(ev_load_idx.values())
    _base_load_map = {}
    _base_q_factor = {}
    for load_idx in net.load.index:
        if load_idx in _ev_load_set:
            continue
        bus_pp = net.load.at[load_idx, 'bus']
        try:
            orig = int(net.bus.at[bus_pp, 'original_bus_no'])
            _base_load_map[orig] = load_idx
            p0 = net.load.at[load_idx, 'p_mw']
            q0 = net.load.at[load_idx, 'q_mvar']
            _base_q_factor[orig] = (q0 / p0) if p0 > 0 else 0.33
        except (KeyError, ValueError):
            pass

    _dyn_cols = {}
    _dyn_bus_means = {}
    for col in _dyn_df.columns:
        if col.startswith('Bus_'):
            try:
                orig = int(col.split('_')[1])
                if orig in _base_load_map:
                    _dyn_cols[orig] = col
                    _dyn_bus_means[orig] = float(_dyn_df[col].mean())
            except ValueError:
                pass

    return _dyn_df, _base_load_map, _base_q_factor, _dyn_cols, _dyn_bus_means


def make_pf_callback(net, ev_load_idx, pf_interval,
                     _dyn_df, _base_load_map, _base_q_factor,
                     _dyn_cols, _dyn_bus_means,
                     pf_start_row=45):
    """Build the power-flow callback."""
    _Q_RATIO = float(np.tan(np.arccos(0.95)))
    _pf_init_strategy = ['results']
    _pf_call_count = [pf_start_row]

    def callback(charge_loads: dict) -> dict:
        # 1. 鍔ㄦ佽儗鏅礋鑽?
        step_idx = _pf_call_count[0] % len(_dyn_df)
        dyn_row = _dyn_df.iloc[step_idx]
        for orig, col in _dyn_cols.items():
            csv_val = float(dyn_row[col])
            load_row = _base_load_map[orig]
            p_mw = csv_val / 100.0  # CSV 涓殑璐熻嵎鍗曚綅鏄?kW锛岃浆鎹负 MW锛燂紵
            net.load.at[load_row, 'p_mw'] = p_mw
            net.load.at[load_row, 'q_mvar'] = p_mw * _base_q_factor.get(orig, _Q_RATIO)

        # 2. EV 鍏呯數鍙犲姞锛堜娇鐢ㄤ紶鍏ョ殑 pf_interval锛屼笉纭紪鐮?50锛?
        for bus_id, kw_sum in charge_loads.items():
            if bus_id in ev_load_idx:
                mw = kw_sum / 1000.0 / pf_interval
                net.load.at[ev_load_idx[bus_id], 'p_mw'] = mw
                net.load.at[ev_load_idx[bus_id], 'q_mvar'] = mw * _Q_RATIO

        result = {'converged': False, 'overloaded_lines': 0,
                  'max_loading_percent': 0.0, 'voltage_violations': 0,
                  'bus_loading': {}}
        try:
            pp.runpp(net, algorithm='nr', init=_pf_init_strategy[0],
                     max_iteration=30, tolerance_mva=1e-4)
            _pf_init_strategy[0] = 'results'

            overloaded = int((net.res_line.loading_percent > 100).sum())
            max_loading = float(net.res_line.loading_percent.max())
            v_violations = int(
                ((net.res_bus.vm_pu > 1.05) | (net.res_bus.vm_pu < 0.95)).sum()
            )

            """
            bus_loading = {}
            norm_denom = max_loading if max_loading > 0 else 1.0
            for _, line_row in net.line.iterrows():
                loading = net.res_line.at[line_row.name, 'loading_percent'] / norm_denom
                for bus_pp in (line_row['from_bus'], line_row['to_bus']):
                    orig = int(net.bus.at[bus_pp, 'original_bus_no'])
                    bus_loading[orig] = max(bus_loading.get(orig, 0.0), loading)
            """
            bus_loading = {}
            for bus_idx, bus_row in net.bus.iterrows():
                #orig = int(bus_row["original_bus_no"])
                #print(f"Bus {bus_idx} (orig {orig}): ", end="")
                # 鍙栬bus鐨勬绘湁鍔熻礋鑽?
                p_mw = net.load.loc[net.load["bus"] == bus_idx, "p_mw"].sum()
                # 濡傛灉鏈夋渶澶у厑璁歌礋鑽凤紙濡?bus_row["max_p_mw"]锛夛紝鍙綊涓鍖?
                # max_p_mw = bus_row.get("max_p_mw", 1.0)
                # bus_loading[orig] = p_mw / max_p_mw
                bus_loading[bus_idx] = p_mw  # 鎴栫洿鎺ョ敤MW

            result.update({
                'converged': True,
                'overloaded_lines': overloaded,
                'max_loading_percent': max_loading,
                'voltage_violations': v_violations,
                'bus_loading': bus_loading,
            })
        except Exception as e:
            _pf_init_strategy[0] = 'flat'
            print(f'  [power_flow] non-converged at row {step_idx}: {e}')
        finally:
            for bus_id in charge_loads:
                if bus_id in ev_load_idx:
                    net.load.at[ev_load_idx[bus_id], 'p_mw'] = 0.0
                    net.load.at[ev_load_idx[bus_id], 'q_mvar'] = 0.0
            _pf_call_count[0] += 1

        return result

    return callback


class AblatedMultiDimRule(object):
    def __init__(self, base_rule, x4_const=0.0, x5_const=0.0):
        self.base_rule = base_rule
        self.rule = getattr(base_rule, 'rule', base_rule)
        self.arg_count = getattr(base_rule, 'arg_count', 6)
        self.x4_const = float(x4_const)
        self.x5_const = float(x5_const)

    def __call__(self, net, agent):
        cur_node, dest_node = agent.current, agent.dest
        next_nodes = [i for i in net[cur_node]]
        v, value = cur_node, -float('inf')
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

            # 浠呰瘎娴嬫椂娑堣瀺锛歺4/x5 鍥哄畾锛屼笉鍐嶈鍙?bus_loading / battery_level
            args = (rho, node_rho, d, s, self.x4_const, self.x5_const)
            tmp_value = self.rule(*args[:self.arg_count])

            if tmp_value > value:
                value = tmp_value
                v = next_node
        return v

# ============================================================
# 瑙勫垯宸ュ巶
# ============================================================

def build_rule(rule_name: str, args):
    if rule_name == 'dij':
        return DijRule()
    elif rule_name == 'greedy':
        return GreedyRule()
    elif rule_name == 'ccrp':
        return CCRPRule()
    elif rule_name == 'casper':
        return CASPERRule()
    elif rule_name == 'gep':
        rule = get_multidim_rule(args.gep_model, args.gep_train_net, seed=args.gep_seed)
        if args.ablate_grid_features == 1:
            rule = AblatedMultiDimRule(rule, x4_const=0.0, x5_const=0.0)
        return rule
    else:
        raise ValueError(f'unknown rule: {rule_name}')


# ============================================================
# 鍗曟璇勬祴锛堟瘡娆＄嫭绔嬫瀯寤鸿矾缃?鐢电綉+env锛?
# ============================================================

# 杈撳嚭鏂囦欢鍙繚鐣欎互涓嬪垪
CSV_FIELDS = [
    'net', 'rule', 'station_policy', 'completed', 'total_agents',
    'served_trips_per_vehicle', 'congestion_edge_time_norm', 'ev_stress_avg'
]

# get_metrics() 鑳借繑鍥炵殑鎵鏈?key锛岀敤浜庤鐩?琛ュ厖 row
_METRICS_KEYS = {
    'completed', 'total_agents', 'served_trips_per_vehicle',
    'power_flow_count', 'total_overload_count',
    'avg_max_loading', 'max_loading_ever',
    'avg_voltage_violations','max_voltage_violations',
    'avg_travel_time', 'total_travel_time',
    'congestion_edge_time',
    'congestion_total_time_any',
    'congestion_fraction_time_p1',
    'congestion_fraction_time_p5',
    'congestion_edge_time_norm',
    'congestion_aot',
    'avg_edge_occupancy_ratio', 'max_edge_occupancy_ratio',
    'ev_hhi_avg', 'ev_hhi_max', 'ev_total_kw_avg',
    'ev_stress_avg', 'ev_stress_max',
    'station_choice_total', 'station_choice_topk',
    'station_policy',
}


def _safe(value):
    if value is None:
        return ''
    try:
        if math.isnan(float(value)):
            return ''
    except (TypeError, ValueError):
        pass
    return value

def write_results_csv(results, base_path, net_name=None, scenario=None):
    """Write one raw eval CSV per network/scenario."""
    output_path = build_output_path(base_path, net_name, scenario)
    if not output_path:
        return None

    fieldnames = [name for name in CSV_FIELDS if name != 'gep_train_net']
    if not results:
        fieldnames = [name for name in fieldnames if name != 'error']

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            filtered_row = {k: row.get(k, '') for k in fieldnames}
            writer.writerow(filtered_row)
    return output_path


def run_one(net_name, exp_cfg, rule_name, eval_seed, station_policy, args,
            road_net_template, agents, station_info):
    row = {f: '' for f in CSV_FIELDS}
    row.update({'net': net_name, 'rule': rule_name, 'eval_seed': eval_seed,
                'gep_seed': args.gep_seed if rule_name == 'gep' else '',
                'station_policy': station_policy,
                'ablate_grid_features': args.ablate_grid_features if rule_name == 'gep' else 0,})
    try:
        road_net = deepcopy(road_net_template)
        total_agents = len(agents) * road_net.agents_each_od
        row['total_agents'] = total_agents

        # 鐢电綉锛堟瘡娆＄嫭绔嬶紝閬垮厤鐘舵佹薄鏌擄級
        net, bus_map = build_power_system()
        ev_load_idx = build_ev_load_idx(net, bus_map, station_info)
        dyn_tables = build_dynamic_load_tables(net, ev_load_idx)
        pf_cb = make_pf_callback(net, ev_load_idx, args.pf_interval, *dyn_tables)

        # 浠跨湡鐜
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
        if hasattr(env, 'station_policy'):
            env.station_policy = station_policy
        
        # 瑙勫垯
        rule = build_rule(rule_name, args)
        if rule_name == 'gep':
            rule = get_multidim_rule(
                args.gep_model,
                args.gep_train_net,
                seed=args.gep_seed,
                scenario=exp_cfg['scenario'],
                config=exp_cfg,
            )

        # 杩愯
        t0 = time.time()
        completed = env.evaluate_run(rule, road_net.R_SIM_TIME)
        elapsed = time.time() - t0
        print(f'  [{rule_name}|seed={eval_seed}] completed={completed}, elapsed={elapsed:.1f}s')

        # ---- 浼樺厛浣跨敤 get_metrics()锛屽洖閫鍒伴愬瓧娈佃鍙?----
        if callable(getattr(env, 'get_metrics', None)):
            metrics = env.get_metrics()
            for key in _METRICS_KEYS:
                if key in metrics:
                    row[key] = _safe(metrics[key])
        else:
            # 鏃х増鍥為閫昏緫锛堜笌鍘熶唬鐮佸畬鍏ㄤ竴鑷达級
            pf_n = max(1, getattr(env, 'power_flow_count', 1))
            row.update({
                'completed': completed,
                'served_trips_per_vehicle': round(completed / max(1, total_agents), 6),
                'power_flow_count': getattr(env, 'power_flow_count', ''),
                'total_overload_count': getattr(env, 'total_overload_count', ''),
                'avg_max_loading': round(
                    getattr(env, 'total_loading_sum', 0.0) / pf_n, 4),
                'max_loading_ever': getattr(env, 'max_loading_ever', ''),
                'avg_voltage_violations':'',
                'max_voltage_violations':'',
                # 鏂板瀛楁鍦ㄦ棫鐗?env 閲屼笉瀛樺湪锛屽啓绌哄?
                'avg_travel_time': '',
                'total_travel_time': '',
                'congestion_edge_time': '',
                'congestion_total_time_any': '',
                'congestion_fraction_time_p1': '',
                'congestion_fraction_time_p5': '',
                'congestion_edge_time_norm': '',
                'congestion_aot': '',
                'avg_edge_occupancy_ratio': '',
                'max_edge_occupancy_ratio': '',
                'ev_hhi_avg':           '',
                'ev_hhi_max':           '',
                'ev_total_kw_avg':      '',
                'ev_stress_avg': '',
                'ev_stress_max': '',
                'station_choice_total': '',
                'station_choice_topk': '',
            })
        

    except Exception:
        row['error'] = traceback.format_exc().replace('\n', ' | ')
        print(f'  [{rule_name}|policy={station_policy}|seed={eval_seed}] run failed:\n{row["error"]}')

    return row


# ============================================================
# 涓绘祦绋?
# ============================================================

def main():
    t_eval0 = time.time()
    args = parse_args()

    run_configs = get_run_configs(networks=args.nets, scenarios=args.scenarios, path=args.config)
    total_runs = len(run_configs) * len(args.rules) * len(args.station_policy) * len(args.eval_seeds)
    results = []
    idx = 0

    print('=' * 60)
    print(f'[CONFIG] source={args.config or "experiment_config.json"}')
    print(f'[COMBOS] {[(cfg["network"], cfg["scenario"]) for cfg in run_configs]}')
    print(f'[POLICIES] {args.station_policy}')

    for cfg in run_configs:
        net_name = cfg['network']
        scenario = cfg['scenario']
        print('=' * 60)
        print(f'[ROAD] loading {net_name} ...')

        if net_name == 'PANYU_SMALL':
            road_net_template = PanyuSmallNet.get_instance()
            station_info = PanyuSmallNet.get_station_info(road_net_template)
        else:
            road_net_template = PanyuLargeNet.get_instance()
            station_info = PanyuLargeNet.get_station_info(road_net_template)

        exp_cfg = cfg
        agents = road_net_template.benchmark_ods(scenario=exp_cfg['scenario'], config=exp_cfg)
        print(f'[SCENARIO] {scenario}, rand_top={exp_cfg["benchmark_rand_top"]}, model_suffix={exp_cfg["multidim_model_suffix"]}')
        print(f'[ROAD] nodes={road_net_template.vcount()}, edges={road_net_template.ecount()}, '
              f'OD={len(agents)}, total_agents={len(agents)*road_net_template.agents_each_od}')

        per_run_results = []
        for rule_name in args.rules:
            for station_policy in args.station_policy:
                for eval_seed in args.eval_seeds:
                    idx += 1
                    print(f'\n[{idx}/{total_runs}] net={net_name}, scenario={scenario}, rule={rule_name}, '
                          f'station_policy={station_policy}, eval_seed={eval_seed}')
                    row = run_one(
                        net_name, exp_cfg, rule_name, eval_seed, station_policy, args,
                        road_net_template, agents, station_info,
                    )
                    per_run_results.append(row)

        out_base = args.output or processed_output_base(args.streamlit_output_dir, 'eval_results')
        out_path = write_results_csv(per_run_results, out_base, net_name, scenario)
        print(f'\n[WRITE] {out_path}, rows={len(per_run_results)}')
        results.extend(per_run_results)

    print(f'\n[DONE] rows={len(results)}')
    elapsed_total = time.time() - t_eval0
    print(f'[TIME] {elapsed_total:.1f}s')


if __name__ == '__main__':
    main()
