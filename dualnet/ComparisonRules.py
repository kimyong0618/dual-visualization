"""项目中使用的各类路由规则实现。

本文件同时承担两类职责：
1. 定义人工设计的基线规则；
2. 加载训练得到的规则函数，并包装成统一的 `Rule` 接口。
"""

from typing import List
import os
import dill
from RoadNets import NodeFreeRuleAdaptNet as CrowdNet
from edflow import CNSimulator, Agent
from RoutingRule import Rule, StaticRule, normalization, DynDDRule, StaticDDRule
from experiment_config import get_experiment_config
import numpy as np


def sigmoid(x):
    """将任意实数映射到 (0, 1) 区间。

    这里在结果末尾加一个极小值，避免后续除法时出现 0。
    """
    return 0.5 * (1 + np.tanh(0.5 * x)) + 1e-6


class DijRule(StaticRule):
    """基于最短路径思想的静态规则。"""
    def __init__(self):
        super().__init__()
        self.rule = lambda x: -x

    def get_attributes(self, net: CrowdNet,
                       cur_node,
                       dest_node,
                       next_nodes):
        """对每个候选边计算“当前边长度 + 剩余距离”特征。"""
        D = []
        for next_node in next_nodes:
            D.append(net.floyd_distance[next_node][dest_node]
                     + net.floyd_distance[cur_node][next_node])
        D = normalization(np.array(D))
        return D,


class GreedyRule(StaticRule):
    """贪心规则。

    只考虑那些不会让到终点距离变远的候选节点，
    并优先选择离当前节点最近的下一跳。
    """
    def get_attributes(self, net: CrowdNet, cur_node, dest_node, next_nodes: List):
        raise Exception

    def __call__(self, net: CrowdNet, agent: Agent):
        cur_node, dest_node = agent.current, agent.dest
        next_nodes = [i for i in net[cur_node]]
        v, d = cur_node, float('inf')
        for next_node in next_nodes:
            if net.floyd_distance[next_node][dest_node] \
                    > net.floyd_distance[cur_node][dest_node]:
                continue
            tmp_d = net.floyd_distance[cur_node][next_node]
            if tmp_d < d:
                d = tmp_d
                v = next_node
        return v


class CCRPRule(object):
    """容量受限的最短路径规则。

    若某条边已经达到容量上限，则直接跳过。
    """
    def __call__(self, net: CrowdNet, agent: Agent):
        cur_node, dest_node = agent.current, agent.dest
        next_nodes = [i for i in net[cur_node]]
        v, d = cur_node, float('inf')
        for next_node in next_nodes:

            res = net.resource_btw(cur_node, next_node)
            if res.count >= res.capacity: continue

            tmp_d = net.floyd_distance[next_node][dest_node] \
                    + net.floyd_distance[cur_node][next_node]
            if tmp_d < d:
                d = tmp_d
                v = next_node
        return v


class CASPERRule(Rule):
    """同时考虑容量与延迟比例的启发式规则。"""
    def __call__(self, net: CrowdNet, agent: Agent):
        cur_node, dest_node = agent.current, agent.dest
        next_nodes = [i for i in net[cur_node]]
        v, d = cur_node, float('inf')
        for next_node in next_nodes:

            res = net.resource_btw(cur_node, next_node)
            if res.count >= res.capacity: continue

            ratio = net.delay_ratio(cur_node, next_node)

            tmp_d = net.floyd_distance[next_node][dest_node] \
                    + net.floyd_distance[cur_node][next_node] / ratio
            if tmp_d < d:
                d = tmp_d
                v = next_node
        return v


class ExpertRule(Rule):
    """一维专家规则。

    规则函数只输入当前边的拥堵率，输出一个速度折减比例。
    """
    def __init__(self, rule):
        self.rule = rule

    def __call__(self, net: CrowdNet, agent: Agent):
        cur_node, dest_node = agent.current, agent.dest
        next_nodes = [i for i in net[cur_node]]
        v, d = cur_node, float('inf')
        # np.random.shuffle(next_nodes)
        for next_node in next_nodes:
            # if next_node in agent.path:
            #     continue

            ratio = sigmoid(self.rule(net.norm_density(cur_node, next_node)))

            tmp_d = net.floyd_distance[next_node][dest_node] \
                    + net.floyd_distance[cur_node][next_node] / ratio
            if tmp_d < d:
                d = tmp_d
                v = next_node
        return v


class MultiDimRule(Rule):
    """多维特征规则。

    兼容两类 GEP 规则：

    1. 当前 4D 交通 routing 规则：
        x0: 候选边拥堵率
        x1: 候选节点拥堵率
        x2: 当前节点到候选下一跳的归一化距离
        x3: 候选下一跳到目标节点的归一化距离

    2. 旧版 6D 双网规则：
        x4: 最近充电站 bus 归一化线路负载率
        x5: agent 归一化电量

    实际传入参数数量由 rule.__code__.co_argcount 自动判断。
    因此 4D 模型只会收到 rho, node_rho, d, s。
    """
    def __init__(self, rule):
        self.rule = rule


        # 【修改 1】：自动侦测传入的 lambda 函数到底有几个参数
        if hasattr(rule, '__code__'):
            self.arg_count = rule.__code__.co_argcount
        else:
            self.arg_count = 6  # 默认降级为 6 维


        # 缓存：igraph节点 -> 最近充电站bus_id，避免每步重复遍历100个站
        self._nearest_bus_cache: dict = {}

    def _get_nearest_bus(self, node, net, station_info):
        """返回距离 node 最近的充电站 bus_id，结果缓存到实例。"""
        if node in self._nearest_bus_cache:
            return self._nearest_bus_cache[node]
        best_dist, best_bus = float('inf'), None
        for info in station_info.values():
            d = net.floyd_distance[node][info['igraph_node']]
            if d < best_dist:
                best_dist = d
                best_bus = info['bus_id']
        self._nearest_bus_cache[node] = best_bus
        return best_bus

    def __call__(self, net: CrowdNet, agent: Agent):
        cur_node, dest_node = agent.current, agent.dest
        next_nodes = [i for i in net[cur_node]]
        v, value = cur_node, -float('inf')
        np.random.shuffle(next_nodes)

        battery_capacity = getattr(agent, 'battery_capacity', 40.0)
        x5 = getattr(agent, 'battery_level', battery_capacity) / max(1e-6, battery_capacity)

        sim = getattr(agent, '_sim', None)
        bus_loading_cache = getattr(sim, 'bus_loading', {}) if sim is not None else {}
        station_info = getattr(sim, 'station_info', {}) if sim is not None else {}

        for next_node in next_nodes:
            res = net.resource_btw(cur_node, next_node)
            if res.count >= res.capacity:
                continue

            rho = net.norm_density(cur_node, next_node)
            d = net.norm_distance(cur_node, next_node)
            s = net.norm_distance(next_node, dest_node)
            node_rho = net.resource_of(next_node).level \
                       / net.resource_of(next_node).capacity

            if station_info and bus_loading_cache:
                best_bus = self._get_nearest_bus(next_node, net, station_info)
                x4 = bus_loading_cache.get(best_bus, 0.0)
            else:
                x4 = 0.0

            # tmp_value = self.rule(rho, node_rho, d, s, x4, x5)
            args = (rho, node_rho, d, s, x4, x5)
            tmp_value = self.rule(*args[:self.arg_count])
            if tmp_value > value:
                value = tmp_value
                v = next_node
        return v


def get_multidim_rule(traffic_mode, net_name, seed=666, scenario=None, config=None) -> Rule:
    """从磁盘加载多维训练规则。

    默认优先加载当前 4D 交通 routing GEP：
        MultiDim4D_Traffic_{seed}.pkl

    若不存在，则回退到旧版 6D 模型，便于兼容历史实验。
    """
    if net_name[:2] in ['WS', 'RG']:
        net_name = net_name[:3] + '100'

    base_dir = f'results/{net_name}/{traffic_mode}'

    if config is None:
        exp_cfg = get_experiment_config(net_name=net_name, scenario=scenario)
    else:
        exp_cfg = config

    suffix = str(exp_cfg.get('multidim_model_suffix', 'v4.1')).strip()
    if suffix == 'v4.1':
        path_4d = os.path.join(base_dir, f'MultiDim4D_Traffic_SI_{seed}_v4.1.pkl')
    elif suffix == 'v1':
        path_4d = os.path.join(base_dir, f'MultiDim4D_Traffic_SI_{seed}_v1.pkl')
    elif suffix == 'v3-2.1':
        path_4d = os.path.join(base_dir, f'MultiDim4D_Traffic_SI_{seed}_v3-2.1.pkl')
    else:
        path_4d = os.path.join(base_dir, f'MultiDim4D_Traffic_SI_{seed}_{suffix}.pkl')

    path_6d = os.path.join(base_dir, f'MultiDim4D_Traffic_SI_{seed}.pkl')

    if os.path.exists(path_4d):
        path = path_4d
    elif os.path.exists(path_6d):
        path = path_6d
    else:
        raise FileNotFoundError(
            f'未找到 GEP 模型文件：\n'
            f'  4D: {path_4d}\n'
            f'  6D: {path_6d}'
        )

    print(f'[GEP] load model: {path}')
    with open(path, 'rb') as f:
        func, indv, toolbox = dill.load(f)
    if hasattr(toolbox, 'compile'):
        try:
            # Rebuild the executable function in the current Python environment.
            # Older dill-pickled code objects can fail at runtime across Python versions.
            func = toolbox.compile(indv)
        except Exception as exc:
            print(f'[GEP] recompile failed, fallback to saved func: {exc}')
    return MultiDimRule(func)


def get_expert_rule(traffic_mode, seed=None) -> Rule:
    """加载一维专家规则。"""
    if seed is None:
        if traffic_mode == 'CAR':
            seed = 43
        else:
            seed = 666
    path = f'results/{traffic_mode}/expert_{seed}.pkl'
    with open(path, 'rb') as f:
        func, indv, toolbox = dill.load(f)
    return ExpertRule(func)


class ForwardoneRule(Rule):
    """前瞻一步的规则。

    额外观察候选节点后继边的平均拥堵率，用于估计“往前走一步后”
    的局部交通状态。
    """
    def __init__(self, rule):
        self.rule = rule

    def _get_next_avg_density(self, net, next_node):
        """计算候选节点所有出边的平均拥堵率。"""
        return np.mean([net.norm_density(next_node, node)
                        for node in net[next_node]])

    def __call__(self, net: CrowdNet, agent: Agent):
        cur_node, dest_node = agent.current, agent.dest
        next_nodes = [i for i in net[cur_node]]
        v, d = cur_node, float('inf')
        for next_node in next_nodes:
            if next_node in agent.path:
                continue

            forward_density = self._get_next_avg_density(net, next_node)
            ratio = sigmoid(self.rule(net.norm_density(cur_node, next_node),
                                      forward_density))

            tmp_d = net.floyd_distance[next_node][dest_node] \
                    + net.floyd_distance[cur_node][next_node] / ratio
            if tmp_d < d:
                d = tmp_d
                v = next_node
        return v


def get_forwardone_rule(traffic_mode) -> Rule:
    """加载 forward-one 规则。"""
    # path = 'results/GP_CAP.pkl'
    path = f'forward_one_results/{traffic_mode}.pkl'
    with open(path, 'rb') as f:
        func, indv, toolbox = dill.load(f)
    return ForwardoneRule(func)


class CommuRule(Rule):
    """带隐状态传播的通信式规则。

    `hidden` 记录每个节点的聚合状态，表示局部路况通过图结构
    逐步向邻居传播后的一个近似量。
    """
    def __init__(self, rule, num_nodes):
        self.rule = rule
        self.hidden = np.ones((num_nodes,), float) * -1

    def _init_hidden(self, net):
        """首次调用时，用一轮邻居平均的方式初始化所有隐藏状态。"""
        for node in net.nodes:
            h = 0
            for next_node in net[node]:
                norm_rho = net.norm_density(node, next_node)
                ratio = sigmoid(self.rule(norm_rho, self.hidden[next_node]))
                h += ratio
            self.hidden[node] = h / len(net[node])

    def __call__(self, net: CrowdNet, agent: Agent):
        cur_node, dest_node, pre_node = agent.current, agent.dest, agent.pre
        next_nodes = [i for i in net[cur_node]]
        v, d = cur_node, float('inf')
        h = 0
        if self.hidden[cur_node] < 0:
            self._init_hidden(net)
        for next_node in next_nodes:
            norm_rho = net.norm_density(cur_node, next_node)
            ratio = sigmoid(self.rule(norm_rho, self.hidden[next_node]))
            h += ratio
            # if next_node in agent.path:
            #     continue

            tmp_d = net.floyd_distance[next_node][dest_node] \
                    + net.floyd_distance[cur_node][next_node] / ratio
            if tmp_d < d:
                d = tmp_d
                v = next_node
        self.hidden[cur_node] = h / len(next_nodes)

        if cur_node == pre_node:
            return v

        h = 0
        for pre_next_node in net[pre_node]:
            norm_rho = net.norm_density(pre_node, pre_next_node)
            ratio = sigmoid(self.rule(norm_rho, self.hidden[pre_next_node]))
            h += ratio
        self.hidden[pre_node] = h / len(net[pre_node])

        # print(self.hidden)
        return v


def get_commu_rule(traffic_mode, N):
    """加载带通信机制的规则。"""
    path = f'commu_rule_results/{traffic_mode}_res_as_number.pkl'
    # path = 'results/GP_CAP.pkl'
    with open(path, 'rb') as f:
        func, indv, toolbox = dill.load(f)
    return CommuRule(func, N)


class MyRule(DynDDRule):
    """项目中自定义的动态距离-密度规则。"""
    def __call__(self, net: CrowdNet, agent: Agent):
        cur_node, dest_node = agent.current, agent.dest

        next_nodes = self.get_next_nodes(net, cur_node)

        # next_nodes = [i for i in next_nodes if i not in agent.path]

        if len(next_nodes) == 0:
            return cur_node
        attrs = self.get_attributes(net, cur_node, dest_node, next_nodes)
        values = np.array([self.rule(*args) for args in zip(*attrs)])
        ind = np.random.choice((np.abs(values - values.max()) < 1e-6).nonzero()[0])
        # ind = np.argmax(values)
        return next_nodes[ind]


def get_my_rule(traffic_mode) -> Rule:
    """加载自定义规则。"""
    if traffic_mode.lower() == 'crowd':
        SIM_TIME = 6e5
    else:
        SIM_TIME = 36e2
    path = f'commu_rule_results/{traffic_mode}_7576.pkl'
    # path = 'results/GP_CAP.pkl'
    with open(path, 'rb') as f:
        func, indv, toolbox = dill.load(f)
    return MyRule(func)


if __name__ == '__main__':
    # 这里是一个本地调试入口，用来快速验证某条规则在缓存图上的表现。
    with open('graphs/Graph_100.pkl', 'rb') as f:
        netpkl, agents = dill.load(f)
    defaultG = CrowdNet.load_net_pickle(netpkl)
    env = CNSimulator(defaultG)

    idx = 0
    for i, j in agents:
        for _ in range(50):
            idx += 1
            env.add_agent(idx, i, j)

    env.next_to_go = CASPERRule()

    # import time
    # t = time.time()
    # pl.ion()
    # env.run(until=1e6)
    print(env.evaluate_run(GreedyRule(), 100000))
    # env.evaluate_run(lambda x, y: 1/(x+1), 12000, 40000)

    # print(time.time()-t)
    # print(env.now)

    # env.toJson('./sim.json')
