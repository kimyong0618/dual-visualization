"""交通网络模型定义。

本文件在 `edflow` 的基础图结构上增加了：
1. 边容量与边权重；
2. 最短路预处理；
3. 基于拥堵率的旅行时间函数；
4. 用于训练/评估的基准 OD 对生成逻辑。
"""

from edflow import FlowNet, NodeFreeFlowNet
import numpy as np
from abc import ABC

from experiment_config import get_experiment_config


def _benchmark_ods(self, rand_top=False, weights=None, distinct=True):
    """从图中选取一组代表性的 OD 对。

    默认策略是：
    1. 计算所有点对最短路；
    2. 选择上三角中距离最大的若干对；
    3. 通过 `distinct=True` 避免重复使用同一节点；
    4. 交替翻转起终点方向，避免 OD 全部朝同一方向。
    """
    assert self.is_connected()
    reserve_state = np.random.get_state()
    np.random.seed(self.vcount())

    n = self.vcount() // 5 # OD对数量
    print(f'Benchmark OD pairs: {n} pairs, distinct={distinct}, rand_top={rand_top}')
    M = np.array(self.shortest_paths(weights=weights))
    assert len(M.shape) == 2
    m = np.triu(M)
    ind = np.unravel_index(np.argsort(-m, axis=None), m.shape)
    print(f"【挑选前】所有可能的OD对总数 = {m.size}")
    print(f"最大距离 = {M[ind[0][0], ind[1][0]]}")
    print(f'Generated {len(ind[0])} candidate OD pairs.')
    results = []
    s = set()
    if rand_top:
        # 动态调整候选上限：默认小路网4500，大路网用节点数平方/2或全部候选
        total_candidates = len(ind[0])
        if self.vcount() <= 200:  # 小路网
            max_candidates = min(4500, total_candidates)
        else:  # 大路网
            #max_candidates = min(self.vcount() ** 2 // 2, total_candidates)
            max_candidates = min(180000, total_candidates)

        while n > 0:
            #cs = np.random.randint(np.prod(M.shape) // 2)
            cs = np.random.randint(max_candidates)
            x, y = ind[0][cs], ind[1][cs]
            if distinct:
                if x in s or y in s:
                    continue
            results.append((x, y))
            s.add(x)
            s.add(y)
            n -= 1

    else:
        i = 0
        while n > 0:
            x, y = ind[0][i], ind[1][i]
            i += 1
            if distinct:
                if x in s or y in s:
                    continue
            results.append((x, y))
            s.add(x)
            s.add(y)
            n -= 1
        print(f"i={i} pairs were checked to get {len(results)} valid OD pairs.")
    results = [(tuple(reversed(od)) if i&1 else od)
               for i,od in enumerate(results)]
    np.random.set_state(reserve_state)
    return results


class NodeFreeRuleAdaptNet(NodeFreeFlowNet, ABC):
    """适配路由规则的无节点容量约束网络。

    `NodeFreeFlowNet` 已经把节点容量定义为其所有出边容量之和。
    这里在此基础上进一步增加路由规则需要的距离、密度等特征接口。
    """
    WEIGTH_FIELD = '_length'

    def compile(self, *args, **kwargs):
        """在图与仿真引擎绑定时预计算最短路矩阵。"""
        super().compile(*args, **kwargs)
        self.floyd_distance = np.array(self.shortest_paths(weights=self.WEIGTH_FIELD))
        self.max_distance = np.max(self.floyd_distance)

    def norm_density(self, u, v):
        """返回边 `(u, v)` 上的归一化拥堵率。"""
        res = self.resource_btw(u, v)
        return res.count / res.capacity

    def norm_distance(self, u, v):
        """返回归一化最短路距离。"""
        return self.floyd_distance[u][v] / self.max_distance

    def benchmark_ods(self, rand_top=None, weights=None, distinct=True, scenario=None, config=None):
        """对外暴露统一的基准 OD 采样接口。"""
        if rand_top is None:
            if config is None:
                exp_cfg = get_experiment_config(
                    net_name=getattr(self, 'network_name', None),
                    scenario=scenario,
                )
            else:
                exp_cfg = config
            rand_top = bool(exp_cfg.get('benchmark_rand_top', False))
        return _benchmark_ods(self, rand_top, weights=weights, distinct=distinct)

    def delay_ratio(self, u, v):
        """返回边的速度折减比例或其等价量。"""
        raise NotImplementedError


class LatencyNet(NodeFreeRuleAdaptNet):
    """带拥堵延迟模型的路网基类。"""
    CAP_FIELD = '_capacity'

    R_SIM_TIME = 6e2
    # AGENTS_EACH_OD = 50

    def capacity_btw(self, u, v):
        """读取边容量。"""
        eid = self.get_eid(u, v)
        return self.es[eid][self.CAP_FIELD]

    def ett_seconds(self, u, v) -> int:
        """计算边的预计通行时间。"""
        return np.ceil(self.floyd_distance[u][v] * \
                       self.latency_func(self.norm_density(u, v)))

    @staticmethod
    def latency_func(v_c):
        """拥堵率到时间放大倍数的映射函数。"""
        raise NotImplementedError

    def edge_length(self, u, v):
        """返回边 (u, v) 的 _length 属性（路网缩放后的长度值）。"""
        eid = self.get_eid(u, v)
        return self.es[eid][self.WEIGTH_FIELD]

    def delay_ratio(self, u, v):
        """将延迟函数转换为”速度比例”形式，供部分规则使用。"""
        return 1 / self.latency_func(self.norm_density(u, v))

    @classmethod
    def from_networkx(cls, g, gen_attr=False):
        """从 networkx 图转换为 igraph 图，并补足实验所需属性。"""
        ig = super().from_networkx(g)
        reserve_state = np.random.get_state()
        np.random.seed(ig.vcount())
        if gen_attr:
            # 对随机生成图自动填充容量与长度，便于直接进入仿真。
            for edge in ig.es:
                edge[cls.CAP_FIELD] = np.random.randint(16, 32)
                edge[cls.WEIGTH_FIELD] = np.random.uniform(2, 8)
        np.random.set_state(reserve_state)
        if not ig.is_directed():
            ig = ig.as_directed()
        # 每个 OD 派生的 agent 数量按“总边容量 / 节点数”粗略估计。
        ig.agents_each_od = int(sum((i[ig.CAP_FIELD] for i in ig.es))
                /ig.vcount()*2)
        print(f'Generated graph with {ig.vcount()} nodes, {ig.ecount()} edges, '
              f'{ig.agents_each_od} agents per OD pair.')
        return ig

class BPRNet(LatencyNet):
    """经典 BPR 延迟函数。"""
    @staticmethod
    def latency_func(v_c):
        return 1 + 0.15 * v_c ** 4


class BPR2Net(LatencyNet):
    """放大版 BPR 延迟函数，拥堵惩罚更强。"""
    @staticmethod
    def latency_func(v_c):
        return 1 + 3.2 * v_c ** 4


class StaticNet(LatencyNet):
    """无拥堵效应的静态网络。"""
    @staticmethod
    def latency_func(v_c):
        return 1


class LinearNet(LatencyNet):
    """线性拥堵延迟模型。"""
    @staticmethod
    def latency_func(v_c):
        return 1 + 1.6 * v_c


class ExpNet(LatencyNet):
    """指数型拥堵延迟模型。"""
    @staticmethod
    def latency_func(v_c):
        return np.exp(1.6 * v_c)


class StepNet(LatencyNet):
    """分段阶梯型拥堵延迟模型。"""
    PARAM = 3.2
    @staticmethod
    def latency_func(v_c):
        return 1+np.select(
            [v_c<1/3, v_c<2/3, v_c<=1],
            [0,StepNet.PARAM/3,StepNet.PARAM*2/3]
        )


