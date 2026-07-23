"""基于 GEP 的交通 routing 规则搜索主程序。

本版本采用最小双网解耦建模：
- GEP 只学习交通 routing 规则；
- 输入维度为 4 维交通特征，不再输入电网压力和 agent 电量；
- 电网侧仅作为仿真环境存在，由 Engine.py 中 station_policy/select_best_station 负责；
- fitness = completed，不再将 grid_score/overload_ratio 纳入训练目标；
- 评测阶段仍统计电网指标。
"""

import os
import sys
import random
import time
import argparse
from copy import deepcopy
import geppy as gep
import numpy as np
from deap import tools
from pathos.multiprocessing import ProcessPool
import dill
import networkx as nx
import pandapower as pp

from ComparisonRules import MyRule, ExpertRule, MultiDimRule
from Utils import cn_net_2_eng, get_roadnet_class, get_roadnet_instance
from NetworkData import PanyuSmallNet, PanyuLargeNet
from edflow import CNSimulator
from gp_entity.gep_module import Individual
from experiment_config import get_experiment_config, get_run_configs

# ---- 路径配置（电网模块） ----
_ROOT = os.path.dirname(os.path.abspath(__file__))
_POWER_DIR = os.path.join(_ROOT, 'dual-network-main', '电网')
_POWER_DATA_DIR = os.path.join(_POWER_DIR, 'panyu_data')
if _POWER_DIR not in sys.path:
    sys.path.insert(0, _POWER_DIR)

seed = 666
random.seed(seed)
np.random.seed(seed)

# ===== Multi-instance factors (仅训练期生效) =====
# instance seed 因子
seeds = [666]                   
# instance pf_start_row 因子
pf_start_rows = [45]        

MODEL = 'BPR2'
NETNAME = 'PANYU_LARGE'

# 当前版本 GEP 只优化交通完成数，不再使用电网得分作为训练目标, 故不使用交通权重
# ALPHA = 0.7

# 路网与充电站（主进程加载，子进程通过 dill 序列化传递）
def _init_runtime_state(exp_cfg):
    global MODEL, NETNAME, TNet, defaultG, agents, station_info
    NETNAME = exp_cfg['network']
    TNet = get_roadnet_class(MODEL)
    defaultG = get_roadnet_instance(TNet, NETNAME)
    agents = defaultG.benchmark_ods(scenario=exp_cfg['scenario'], config=exp_cfg)
    if NETNAME == 'PANYU_SMALL':
        station_info = PanyuSmallNet.get_station_info(defaultG)
    elif NETNAME == 'PANYU_LARGE':
        station_info = PanyuLargeNet.get_station_info(defaultG)
    else:
        raise ValueError(f'Unsupported network: {NETNAME}')
    return defaultG, agents, station_info


_default_exp_cfg = get_experiment_config()
TNet = get_roadnet_class(MODEL)
defaultG = get_roadnet_instance(TNet, _default_exp_cfg['network'])
agents = defaultG.benchmark_ods(scenario=_default_exp_cfg['scenario'], config=_default_exp_cfg)
if _default_exp_cfg['network'] == 'PANYU_SMALL':
    station_info = PanyuSmallNet.get_station_info(defaultG)
elif _default_exp_cfg['network'] == 'PANYU_LARGE':
    station_info = PanyuLargeNet.get_station_info(defaultG)
else:
    station_info = {}

# worker 全局状态（防 NameError；未初始化时由 _ensure_worker_state() 兜底）
_worker_net = None
_worker_ev_load_idx = {}
_worker_bus_map = {}
_worker_dyn_df = None
_worker_base_load_map = {}
_worker_dyn_cols = {}
_worker_base_q_factor = {}
_worker_dyn_bus_means = {}
_worker_base_static_p = {}


def _ensure_worker_state():
    """确保 worker 侧电网与动态负荷状态已初始化。"""
    global _worker_net, _worker_dyn_df
    if _worker_net is None or _worker_dyn_df is None:
        _worker_init()


class Config:
    """训练配置。

    交通 routing GEP，输入维度为 4：
        x0: 候选边拥堵率
        x1: 候选节点拥堵率
        x2: 当前节点到候选下一跳的归一化距离
        x3: 候选下一跳到目标节点的归一化距离

    电网压力和 agent 电量不再作为 GEP 输入。
    电网侧由 Engine.py 中 station_policy/select_best_station 处理。
    """
    input_dim = 4
    output_dim = 1
    input_names = [f'x{i}' for i in range(input_dim)]

    head_length = 16
    n_pop = 32
    n_gen = 100

    # 模型保存模式：
    # 'final'   : 只保存训练结束后的全局最优模型
    # 'per_gen' : 每一代结束后都保存当前全局最优模型
    save_mode = 'per_gen'


# ============================================================
# 子进程初始化：每个 worker 独立构建电网，避免共享状态
# ============================================================

def _worker_init():
    """子进程初始化函数，构建独立电网、标定容量、加载动态背景负荷。"""
    global _worker_net, _worker_ev_load_idx, _worker_bus_map
    global _worker_dyn_df, _worker_base_load_map, _worker_dyn_cols, _worker_base_q_factor
    global _worker_dyn_bus_means, _worker_base_static_p
    import pandas as pd
    from power_manager import PowerGridSystem
    ps = PowerGridSystem(data_dir=_POWER_DATA_DIR)
    ps.build_network()
    _worker_net = ps.get_net()
    _worker_bus_map = ps.bus_map

    # 初始化潮流 + 标定线路容量（基础最大负载率→70%）
    try:
        pp.runpp(_worker_net, algorithm='nr', init='flat', max_iteration=50)
        _base_max = float(_worker_net.res_line.loading_percent.max())
        if _base_max > 1.0:
            _worker_net.line['max_i_ka'] *= _base_max / 70.0
    except Exception:
        pass

    # 为充电站 bus 创建 EV 负荷元件（直接用 bus_id/pandapower bus index）
    _worker_ev_load_idx = {}
    for info in station_info.values():
        bus_id = info['bus_id']
        #print("[check]bus_id=", bus_id)
        if bus_id not in _worker_ev_load_idx and bus_id in _worker_net.bus.index:
            idx = pp.create_load(
                _worker_net, bus=bus_id,
                p_mw=0.0, q_mvar=0.0,
                name=f'EV_Load_Bus{bus_id}'
            )
            _worker_ev_load_idx[bus_id] = idx

    # 动态背景负荷
    _dyn_csv = os.path.join(_POWER_DATA_DIR, 'generated_loads_district_level_new.csv')
    _worker_dyn_df = pd.read_csv(_dyn_csv, index_col=0)

    _ev_set = set(_worker_ev_load_idx.values())
    _worker_base_load_map = {}
    _worker_base_q_factor = {}
    for load_idx in _worker_net.load.index:
        if load_idx in _ev_set:
            continue
        bus_pp = _worker_net.load.at[load_idx, 'bus']
        try:
            orig = int(_worker_net.bus.at[bus_pp, 'original_bus_no'])
            _worker_base_load_map[orig] = load_idx
            p0 = _worker_net.load.at[load_idx, 'p_mw']
            q0 = _worker_net.load.at[load_idx, 'q_mvar']
            _worker_base_q_factor[orig] = (q0 / p0) if p0 > 0 else 0.33
        except (KeyError, ValueError):
            pass

    _worker_dyn_cols = {}
    _worker_dyn_bus_means = {}   # orig_bus_id -> CSV列均值（相对缩放用）
    _worker_base_static_p = {}   # orig_bus_id -> 初始静态 p_mw
    for col in _worker_dyn_df.columns:
        if col.startswith('Bus_'):
            try:
                orig = int(col.split('_')[1])
                if orig in _worker_base_load_map:
                    _worker_dyn_cols[orig] = col
                    _worker_dyn_bus_means[orig] = float(_worker_dyn_df[col].mean())
                    _worker_base_static_p[orig] = float(
                        _worker_net.load.at[_worker_base_load_map[orig], 'p_mw'])
            except ValueError:
                pass
    """
    # 验证 bus_map 和 ev_load_idx 的一致性
    print(f"[CHECK] len_station_info: {len(station_info)}")
    print(f"[CHECK] bus_map: {_worker_bus_map}")
    print(f"[CHECK] len_ev_load_idx: {len(_worker_ev_load_idx)}")
    print(f"[CHECK] ev_load_idx: {_worker_ev_load_idx}")
    print(f"[CHECK] net.bus.index: {list(_worker_net.bus.index)}")
    print(f"[CHECK] net.bus['bus_pp_id'].unique(): {_worker_net.bus['bus_pp_id'].unique() if 'bus_pp_id' in _worker_net.bus.columns else 'N/A'}")

        # Debug: 检查所有充电站 bus 是否都创建了 EV 负荷
    station_bus_ids = set(info['bus_id'] for info in station_info.values())
    missed = station_bus_ids - set(_worker_ev_load_idx.keys())
    if missed:
        print(f"[WARN] 有 {len(missed)} 个充电站 bus 未创建 EV 负荷: {missed}")
    else:
        print("[CHECK] 所有充电站 bus 均已创建 EV 负荷")
    print(f"station_info bus_ids: {sorted(station_bus_ids)}")
    print(f"ev_load_idx bus_ids: {sorted(_worker_ev_load_idx.keys())}")
    print(f"missed bus_ids: {sorted(missed)}")
    print(f"len(station_info): {len(station_bus_ids)}, len(ev_load_idx): {len(_worker_ev_load_idx)}, len(missed): {len(missed)}")
    """

def _make_pf_callback(net, ev_load_idx, pf_interval_ref=(25,), pf_start_row=45):
    """构造潮流回调闭包：相对缩放动态背景负荷 + EV 累计量叠加。"""
    _Q_RATIO = float(np.tan(np.arccos(0.95)))
    init_strategy = ['results']
    #pf_start_row = 45
    call_count = [pf_start_row]

    def callback(charge_loads: dict) -> dict:
        # 1. 相对缩放动态背景负荷：p_dyn = p_static × (csv_val / csv_mean)
        step_idx = call_count[0] % len(_worker_dyn_df)
        dyn_row = _worker_dyn_df.iloc[step_idx]
        for orig, col in _worker_dyn_cols.items():
            csv_val = float(dyn_row[col])
            #csv_mean = _worker_dyn_bus_means.get(orig, 1.0)
            #p_new = _worker_base_static_p[orig] * (csv_val / csv_mean) if csv_mean > 0 else _worker_base_static_p[orig]
            p_mw = csv_val / 100.0
            row = _worker_base_load_map[orig]
            net.load.at[row, 'p_mw'] = p_mw  # <<< 单位换算，确保p_mw为MW？？？？？？？？
            net.load.at[row, 'q_mvar'] = p_mw * _worker_base_q_factor.get(orig, _Q_RATIO)

        # 2. 叠加 EV 累计充电负荷（kW-steps → MW，保留对电网的叠加强度）
        for bus_id, kw_sum in charge_loads.items():
            if bus_id in ev_load_idx:
                mw = kw_sum / 1000.0 / pf_interval_ref[0]
                #mw = kw_sum / 1000.0
                net.load.at[ev_load_idx[bus_id], 'p_mw'] = mw
                net.load.at[ev_load_idx[bus_id], 'q_mvar'] = mw * _Q_RATIO

        result = {'converged': False, 'overloaded_lines': 0,
                  'max_loading_percent': 0.0, 'bus_loading': {}}
        try:
            pp.runpp(net, algorithm='nr', init=init_strategy[0],
                     max_iteration=30, tolerance_mva=1e-4)
            init_strategy[0] = 'results'

            overloaded = int((net.res_line.loading_percent > 100).sum())
            max_loading = float(net.res_line.loading_percent.max())
            """
            bus_loading = {}
            denom = max_loading if max_loading > 0 else 1.0
            for _, line_row in net.line.iterrows():
                loading = net.res_line.at[line_row.name, 'loading_percent'] / denom
                for bus_pp in (line_row['from_bus'], line_row['to_bus']):
                    orig = int(net.bus.at[bus_pp, 'original_bus_no'])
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
                'converged': True,
                'overloaded_lines': overloaded,
                'max_loading_percent': max_loading,
                'bus_loading': bus_loading,
            })
        except Exception:
            init_strategy[0] = 'flat'
        finally:
            """
            print(f"[DEBUG] charge_loads keys: {list(charge_loads.keys())[:10]}")
            print(f"[DEBUG] ev_load_idx keys: {list(ev_load_idx.keys())[:10]}")
            print(f"[DEBUG] charge_loads 与 ev_load_idx 的匹配: ", 
                sum(1 for k in charge_loads.keys() if k in ev_load_idx))
            print("[CHECK-gepCrowdNet] station_info 样本:")
            for sid in list(station_info.items())[:5]:
                print(f"  {sid}")
            """
            for bus_id in charge_loads:
                if bus_id in ev_load_idx:
                    net.load.at[ev_load_idx[bus_id], 'p_mw'] = 0.0
                    net.load.at[ev_load_idx[bus_id], 'q_mvar'] = 0.0
            call_count[0] += 1
        return result

    return callback


# ============================================================
# 适应度评估
# ============================================================
"""
def evaluate(individual):
    评估单个 GEP 个体的交通 routing 适应度。

    当前版本：
        fitness = completed

    GEP 只学习 4D 交通 routing 规则。
    电网侧作为环境存在，充电站选择由 Engine.py 中的
    station_policy/select_best_station 处理，不进入 GEP 输入，不进入 fitness。
    
    _ensure_worker_state()

    func = toolbox.compile(individual)
    net_copy = deepcopy(defaultG)

    # 关键：pf_interval_ref 要传入闭包，否则回调里可能一直用默认值
    pf_interval_ref = [25]
    pf_callback = _make_pf_callback(_worker_net, _worker_ev_load_idx, pf_interval_ref)

    env = cn_net_2_eng(
        net_copy, agents,
        station_info=station_info,
        power_flow_callback=pf_callback,
    )

    # 训练阶段固定使用电网友好的充电站选择策略
    env.station_policy = "grid_aware"
    env.lambda_grid = 400.0
    env.stress0 = 0.6

    # 保证潮流回调中的 EV 负荷折算使用实际 env 间隔
    pf_interval_ref[0] = env.POWER_FLOW_INTERVAL

    completed = env.evaluate_run(MultiDimRule(func), env.graph.R_SIM_TIME)
    
    print(f"个体适应度 = {completed}")
    print("agents_each_od=", net_copy.agents_each_od)
    print("R_SIM_TIME=", net_copy.R_SIM_TIME)
    print("vcount/ecount=", net_copy.vcount(), net_copy.ecount())

    # 选几个固定点对（比如 0->1, 1->2）
    a,b,c = 0,1,2
    print("floyd_distance[a][b]=", net_copy.floyd_distance[a][b])
    print("norm_distance[a][b]=", net_copy.norm_distance(a,b))
    print("norm_density[a][b]=", net_copy.norm_density(a,b))
    
    return completed,
"""

def evaluate(individual):
    """评估单个 GEP 个体（多instance）。

    fitness = mean(completed_list), completed 来自 env.evaluate_run 返回值。
    instance 因子仅包含：
      - env 的随机种子 seed
      - 潮流动态背景负荷起点 pf_start_row（对齐：call_count=[pf_start_row]）
    """
    _ensure_worker_state()

    func = toolbox.compile(individual)

    instances = [(s, pr) for s in seeds for pr in pf_start_rows]

    completed_list = []
    for inst_seed, inst_pf_start_row in instances:
        net_copy = deepcopy(defaultG)

        # 给该 instance 的潮流回调设置 pf_start_row
        pf_interval_ref = [25]
        pf_callback = _make_pf_callback(
            _worker_net, _worker_ev_load_idx,
            pf_interval_ref=pf_interval_ref,
            pf_start_row=inst_pf_start_row,
        )

        env = cn_net_2_eng(
            net_copy, agents,
            station_info=station_info,
            power_flow_callback=pf_callback,
        )

        # 对齐评测/Engine：使用 instance seed
        if hasattr(env, "set_seed"):
            env.set_seed(inst_seed)

        # 保持与当前代码一致：用 env 的 POWER_FLOW_INTERVAL 对齐回调内换算
        pf_interval_ref[0] = env.POWER_FLOW_INTERVAL

        # 训练版本固定站点策略（不作为 GEP 输入）
        env.station_policy = "grid_aware"
        env.lambda_grid = 400.0
        env.stress0 = 0.6

        completed = env.evaluate_run(MultiDimRule(func), env.graph.R_SIM_TIME)
        completed_list.append(completed)

    mean_completed = float(np.mean(completed_list))

    """
    # ---- 日志增强（必须）：仅在发现更优 mean 时打印，避免刷屏 ----
    global _worker_best_mean
    try:
        _worker_best_mean
    except NameError:
        _worker_best_mean = -1e18

    if mean_completed > _worker_best_mean + 1e-9:
        _worker_best_mean = mean_completed
        print('[MI-TRAIN] best mean_completed found in this worker', flush=True)
        print('  instances(seeds,pf_start_rows)=', instances, flush=True)
        print('  completed_list=', completed_list, flush=True)
        print('  mean_completed=', mean_completed, flush=True)
    """

    return mean_completed,

# ============================================================
# GEP 搜索空间
# ============================================================

pset = gep.PrimitiveSet('Main', input_names=Config.input_names)

from gp_entity.GepFunc import func_list
for fun in func_list:
    pset.add_function(*fun)

const = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
for i in const:
    pset.add_constant_terminal(i)

toolbox = gep.Toolbox()
toolbox.register('gene_gen', gep.Gene, pset=pset, head_length=Config.head_length)
toolbox.register('individual', Individual, gene_gen=toolbox.gene_gen,
                 n_genes=Config.output_dim, linker=None)
toolbox.register('population', tools.initRepeat, list, toolbox.individual)
toolbox.register('compile', gep.compile_, pset=pset)

toolbox.register('select', tools.selTournament, tournsize=3)
toolbox.register('mut_uniform', gep.mutate_uniform, pset=pset)
toolbox.pbs['mut_uniform'] = 1
toolbox.register('mut_invert', gep.invert, pb=0.1)
toolbox.register('mut_is_transpose', gep.is_transpose, pb=0.1)
toolbox.register('mut_ris_transpose', gep.ris_transpose, pb=0.1)
toolbox.register('cx_1p', gep.crossover_one_point, pb=0.6)
toolbox.register('cx_2p', gep.crossover_two_point, pb=0.4)

stats = tools.Statistics(key=lambda ind: ind.fitness.values[0])
stats.register('avg', np.mean)
stats.register('std', np.std)
stats.register('min', np.min)
stats.register('max', np.max)

toolbox.register('evaluate', evaluate)


def save_best_model(best_ind, log_obj, save_dir, model_name, log_name=None):
    """
    保存当前最优个体。

    保存内容保持与原代码一致：
        - toolbox.compile(best_ind)
        - best_ind
        - toolbox
    """
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, model_name), 'wb') as f:
        dill.dump((toolbox.compile(best_ind), best_ind, toolbox), f)

    if log_obj is not None and log_name is not None:
        with open(os.path.join(save_dir, log_name), 'wb') as f:
            dill.dump(log_obj, f)


# ============================================================
# 主程序
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description='双网交通 GEP 训练')
    parser.add_argument('--net', choices=['PANYU_SMALL', 'PANYU_LARGE'], default=None,
                        help='训练使用的路网；不传则从配置文件读取')
    parser.add_argument('--scenario', choices=['flat', '1peak', '2peak'], default=None,
                        help='训练使用的场景；不传则从配置文件读取')
    parser.add_argument('--config', default=None,
                        help='统一实验配置文件路径，默认使用 experiment_config.json')
    parser.add_argument('--n-pop', type=int, default=None, help='种群大小')
    parser.add_argument('--n-gen', type=int, default=None, help='最大代数')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    exp_cfg = get_run_configs(
        networks=[args.net] if args.net else None,
        scenarios=[args.scenario] if args.scenario else None,
        path=args.config,
    )[0]
    _init_runtime_state(exp_cfg)

    if args.n_pop is not None:
        Config.n_pop = args.n_pop
    if args.n_gen is not None:
        Config.n_gen = args.n_gen

    t_train0 = time.time()
    pool = ProcessPool(nodes=os.cpu_count(), initializer=_worker_init)
    #pool = ProcessPool(nodes=10, initializer=_worker_init)
    toolbox.register('map', pool.map)

    pop = toolbox.population(n=Config.n_pop)

    print(f'[双网GEP | Model:{MODEL} | Net:{NETNAME} | Scenario:{exp_cfg["scenario"]} | station_policy=grid_aware] '
          f'开始: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'  输入维度: {Config.input_dim}  种群: {Config.n_pop}  代数: {Config.n_gen}')
    print(f'  配置来源: {args.config or "experiment_config.json"}')

    hof = tools.HallOfFame(1)
    save_path = os.path.join('results', NETNAME, f'{MODEL}_dual_{exp_cfg["scenario"]}')
    if Config.save_mode == 'final':
        # ============================================================
        # 模式一：保持原逻辑，只保存最终全局最优模型
        # ============================================================
        pop, log = gep.gep_simple(
            pop, toolbox,
            n_generations=Config.n_gen, n_elites=1,
            stats=stats, hall_of_fame=hof, verbose=True
        )

        print(f'[双网GEP] 结束: {time.strftime("%Y-%m-%d %H:%M:%S")}')
        best_ind = hof[0]
        print(f'最优适应度: {best_ind.fitness.values[0]:.4f}')
        print(best_ind)
        
        os.makedirs(save_path, exist_ok=True)
        #file_name = f'MultiDim4D_Traffic_{seed}.pkl'
        #log_name = f'log4D_Traffic_{seed}.pkl'
        model_suffix = exp_cfg.get('multidim_model_suffix', 'v4.1')
        file_name = f'MultiDim4D_Traffic_SI_{seeds[0]}_{model_suffix}_{NETNAME}_{exp_cfg["scenario"]}.pkl'
        log_name = f'log4D_Traffic_SI_{seeds[0]}_{model_suffix}_{NETNAME}_{exp_cfg["scenario"]}.pkl'
        with open(os.path.join(save_path, file_name), 'wb') as f:
            dill.dump((toolbox.compile(best_ind), best_ind, toolbox), f)
        with open(os.path.join(save_path, log_name), 'wb') as f:
            dill.dump(log, f)
        print(f'已保存至 {save_path}/{file_name}')

    elif Config.save_mode == 'per_gen':
        # ============================================================
        # 模式二：每一代结束后保存当前全局最优模型
        # ============================================================
        model_suffix = exp_cfg.get('multidim_model_suffix', 'v4.1')
        per_gen_save_path = os.path.join(save_path, f'{model_suffix}_per_generation_best')
        os.makedirs(per_gen_save_path, exist_ok=True)

        all_logs = []

        for gen_idx in range(1, Config.n_gen + 1):
            print(f'\n[双网GEP] 开始第 {gen_idx}/{Config.n_gen} 代训练')

            pop, gen_log = gep.gep_simple(
                pop, toolbox,
                n_generations=1,
                n_elites=1,
                stats=stats,
                hall_of_fame=hof,
                verbose=True
            )

            all_logs.append(gen_log)

            best_ind = hof[0]
            best_fitness = best_ind.fitness.values[0]

            gen_file_name = (
                f'MultiDim4D_Traffic_SI_{seeds[0]}_{model_suffix}_{NETNAME}_{exp_cfg["scenario"]}_'
                f'gen_{gen_idx:03d}_fitness_{best_fitness:.4f}.pkl'
            )

            save_best_model(
                best_ind=best_ind,
                log_obj=None,
                save_dir=per_gen_save_path,
                model_name=gen_file_name,
            )

            print(
                f'[双网GEP] 第 {gen_idx} 代当前全局最优适应度: {best_fitness:.4f}\n'
                f'{best_ind}\n'
                f'已保存至 {per_gen_save_path}/{gen_file_name}'
            )

        # 额外保存完整训练日志
        log_name = f'log4D_Traffic_SI_{seeds[0]}_{model_suffix}_{NETNAME}_{exp_cfg["scenario"]}_per_gen.pkl'
        with open(os.path.join(per_gen_save_path, log_name), 'wb') as f:
            dill.dump(all_logs, f)

        print(f'[双网GEP] 结束: {time.strftime("%Y-%m-%d %H:%M:%S")}')
        print(f'逐代最优模型已保存至 {per_gen_save_path}')

    else:
        raise ValueError(
            f"未知 Config.save_mode = {Config.save_mode}, "
            f"应为 'final' 或 'per_gen'"
        )

    pool.close()
    pool.join()

    elapsed_total = time.time() - t_train0
    print(f'[双网GEP] 总耗时: {elapsed_total:.1f}s')
