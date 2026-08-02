"""项目级辅助函数。

本文件主要负责：
1. 根据名称选择交通网络类；
2. 根据名称构建具体路网实例；
3. 将路网与 OD 对封装为可运行的仿真环境。
"""


import numpy as np
import igraph
import networkx as nx
from NetworkData import SFNet, Anaheim, EMANet, PanyuSmallNet, PanyuLargeNet
from edflow import FlowSimulator, CNSimulator
from RoadNets import *
from experiment_config import get_experiment_config
import pickle


def get_peak_delays(agents_each_od, sim_time, peak1=0.3, peak2=0.7, std=0.02):
    """生成带有早晚高峰的 agent 出发时间列表。"""
    #print("[Utils] Generating peak delays: ")
    if agents_each_od > 50:
        np.random.seed(23)
    else:
        np.random.seed(42)
    n1 = round(agents_each_od * 0.6)  # 60% 的 agent 在早高峰出发   
    n2 = agents_each_od - n1
    t1 = np.random.normal(loc=sim_time * peak1, scale=sim_time * std, size=n1)
    t2 = np.random.normal(loc=sim_time * peak2, scale=sim_time * std, size=n2)
    delays = np.concatenate([t1, t2])
    delays = np.clip(delays, 0, sim_time - 1).astype(int)
    np.random.shuffle(delays)
    return delays


def flat_delays(agents_each_od, sim_time, jitter=0.0, as_int=True, shuffle=False, seed=42):
    """
    生成平峰（均匀）出发时刻。
    参数:
    - agents_each_od: int, 每个 OD 对的 agent 数量
    - sim_time: int or float, 仿真总时长（时刻范围为 [0, sim_time-1]）
    - jitter: float, 可选的均匀抖动幅度（±jitter），默认 0（无抖动）
    - as_int: bool, 是否返回整数时刻（round 后 cast 为 int），默认 True
    - shuffle: bool, 是否在生成后随机打乱顺序，默认 True
    - seed: int|None, 随机种子（用于抖动与打乱），默认 None（不可复现）
    返回:
    - numpy.ndarray: 长度为 num_agents 的时刻数组
    """
    #print("[Utils] Generating flat delays:")
    if agents_each_od <= 0:
        return np.array([], dtype=int if as_int else float)

    rng = np.random.RandomState(seed) if seed is not None else np.random
    times = np.linspace(0, sim_time - 1, agents_each_od)

    if jitter and jitter > 0:
        times = times + rng.uniform(-jitter, jitter, size=agents_each_od)
    times = np.clip(times, 0, sim_time - 1)

    if as_int:
        times = np.round(times).astype(int)

    if shuffle:
        # 使用同一个 rng 保持可复现性（当 seed 非 None 时）
        if seed is not None:
            rng.shuffle(times)
        else:
            np.random.shuffle(times)

    return times


def get_train_net()->nx.Graph:
    """读取预先缓存的训练图。

    当前函数直接依赖仓库根目录下的 `graph/graph.pkl`。
    """
    with open('graph/graph.pkl', 'rb') as f:
        g = pickle.load(f)
    return g


def get_roadnet_class(name) -> LatencyNet:
    """根据字符串名称返回对应的路网延迟模型类。"""
    if name == 'BPR':
        return BPRNet
    elif name == 'BPR2':
        return BPR2Net
    elif name == 'Linear':
        return LinearNet
    elif name == 'Exp':
        return ExpNet
    elif name == 'Step':
        return StepNet
    elif name == 'Static':
        return StaticNet
    else:
        raise KeyError


def cn_net_2_eng(net: NodeFreeRuleAdaptNet, agents,
                 station_info: dict = None,
                 power_flow_callback=None,
                 scenario=None,
                 config=None,
                 net_name=None):
    """将图和 OD 对封装为 CNSimulator 仿真环境。

    参数
    ----
    net:
        已构建好的路网图对象。
    agents:
        OD 对列表。
    station_info:
        充电站信息字典，由 PanyuSmallNet.get_station_info() 生成。
    power_flow_callback:
        潮流回调函数，签名 callback(charge_loads: dict) -> dict。
        charge_loads: {bus_id: kW}
        返回: {'converged': bool, 'overloaded_lines': int}
    """
    if config is None:
        exp_cfg = get_experiment_config(
            net_name=net_name or getattr(net, 'network_name', None),
            scenario=scenario,
        )
    else:
        exp_cfg = config

    delay_mode = str(exp_cfg.get('delay_mode', 'flat')).lower()

    env = CNSimulator(net)
    if station_info:
        env.setup_stations(station_info)
        #print("[CHECK-Utils] station_info 样本:")
        #for sid in list(station_info.items())[:5]:
        #    print(f"  {sid}")
    if power_flow_callback is not None:
        env.power_flow_callback = power_flow_callback
    idx = 0
    sim_time = getattr(net, 'R_SIM_TIME', 1000)
    for o, d in agents:
        if delay_mode in {'2peak', '2_peak', 'peak2'}:
            delays = get_peak_delays(net.agents_each_od, sim_time)
        elif delay_mode in {'1peak', '1_peak', 'peak1'}:
            delays = list(range(net.agents_each_od))
        else:
            delays = flat_delays(net.agents_each_od, sim_time)
        for delay in delays:
            env.add_agent(idx, o, d, delay)
            idx += 1
        """
        for delay in range(net.agents_each_od):
            env.add_agent(idx, o, d, delay)
            idx += 1
        """
    return env


def nx_net_2_eng(net: NodeFreeRuleAdaptNet,agents, scenario=None, config=None, net_name=None):
    """将图和 OD 对转换为仿真引擎。

    参数
    ----
    net:
        已构建好的图对象，需兼容 `NodeFreeRuleAdaptNet` 接口。
    agents:
        OD 对列表，每个元素为 `(origin, destination)`。

    返回
    ----
    FlowSimulator
        已经注入所有 agent 的离散事件仿真环境。
    """
    if config is None:
        exp_cfg = get_experiment_config(
            net_name=net_name or getattr(net, 'network_name', None),
            scenario=scenario,
        )
    else:
        exp_cfg = config
    delay_mode = str(exp_cfg.get('delay_mode', 'flat')).lower()

    env = FlowSimulator(net)
    idx = 0
    sim_time = getattr(net, 'R_SIM_TIME', 1000)
    for o, d in agents:
        if delay_mode in {'2peak', '2_peak', 'peak2'}:
            delays = get_peak_delays(net.agents_each_od, sim_time)
        elif delay_mode in {'1peak', '1_peak', 'peak1'}:
            delays = list(range(net.agents_each_od))
        else:
            delays = flat_delays(net.agents_each_od, sim_time)
        for delay in delays:
            env.add_agent(idx, o, d, delay)
            idx += 1
    #   for delay in range(net.agents_each_od):
    return env


def get_roadnet_instance(TNet, name:str):
    """根据名称创建具体的路网实例。

    支持两类来源：
    1. 真实交通网络数据集或本地 CSV 路网，如 `Anaheim`、`SF`、`EMA`、`PANYU_SMALL`、`PANYU_LARGE`；
    2. 随机图或规则图，如 `WS_xxx`、`RG_xxx`、`BA_xxx`、`GRID`、`TRI`。
    """
    instance = None
    if name == 'Anaheim':
        instance = Anaheim.get_instance()
    elif name == 'SF':
        instance = SFNet.get_instance()
    elif name == 'EMA':
        instance = EMANet.get_instance()
    elif name == 'PANYU_SMALL':
        instance = PanyuSmallNet.get_instance()
    elif name == 'PANYU_LARGE':
        instance = PanyuLargeNet.get_instance()
    elif name.startswith('WS'):
        size = int(name.split('_')[-1])
        instance = TNet.from_networkx(
            nx.watts_strogatz_graph(size,4,0.25,seed=666),
            gen_attr=True
        )
    elif name.startswith('RG'):
        size = int(name.split('_')[-1])
        instance = TNet.from_networkx(
            nx.random_regular_graph(4, size, seed=666),
            gen_attr=True
        )
    elif name.startswith('BA'):
        size = int(name.split('_')[-1])
        instance = TNet.from_networkx(
            nx.barabasi_albert_graph(size, 4, seed=666),
            gen_attr=True
        )
    elif name == 'GRID':
        instance = TNet.from_networkx(
            nx.grid_graph(dim=[10, 10]),
            gen_attr=True
        )
    elif name == 'TRI':
        instance = TNet.from_networkx(
            nx.triangular_lattice_graph(16,16),
            gen_attr=True
        )
    # print(f'Total agents: {instance.agents_each_od*(instance.vcount()//5)}')
    return instance


