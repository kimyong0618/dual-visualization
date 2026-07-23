"""底层图与资源模型。

这里把 igraph 图扩展成带 SimPy 资源对象的交通流网络：
1. 边使用 `Resource` 表示通道容量；
2. 节点使用 `Container` 表示可容纳的 agent 数量。
"""

from abc import ABC
import igraph
import numpy as np
from simpy import Resource, Container


class FlowNet(igraph.Graph):
    """带资源约束的基础图。"""
    RESOURCE_FIELD = '_resource'

    def __init__(self, *args, **kwargs):
        super(FlowNet, self).__init__(*args, **kwargs)

    @property
    def edges(self):
        """返回边列表，元素格式为 `(u, v)`。"""
        return self.get_edgelist()

    @property
    def nodes(self):
        """返回节点编号列表。"""
        return [i.index for i in self.vs]

    def __getitem__(self, item):
        """返回节点的所有出邻居。"""
        return self.neighbors(item, mode='out')

    def compile(self, eng):
        """将图与仿真引擎绑定，并为边/节点创建资源对象。"""
        for edge in self.es:
            edge[FlowNet.RESOURCE_FIELD] = \
                Resource(eng, capacity=self.capacity_btw(*edge.tuple))
        for node in self.vs:
            node[FlowNet.RESOURCE_FIELD] = \
                Container(eng, capacity=self.capacity_of(node.index))

    def number_btw(self, u, v):
        """当前边 `(u, v)` 上正在通行的 agent 数量。"""
        return self.resource_btw(u, v).count

    def resource_btw(self, u, v):
        """获取边 `(u, v)` 对应的 SimPy Resource。"""
        eid = self.get_eid(u, v)
        return self.es[eid][FlowNet.RESOURCE_FIELD]

    def capacity_btw(self, u, v) -> int:
        """返回边容量，需由子类实现。"""
        raise NotImplementedError

    def number_of(self, node):
        """当前停留在某个节点上的 agent 数量。"""
        return self.resource_of(node).level

    def resource_of(self, node):
        """获取节点对应的 SimPy Container。"""
        return self.vs[node][FlowNet.RESOURCE_FIELD]

    def capacity_of(self, node) -> int:
        """返回节点容量，需由子类实现。"""
        raise NotImplementedError

    def ett_seconds(self, u, v) -> int:
        """返回边 `(u, v)` 的预计旅行时间。"""
        raise NotImplementedError

    # 调试函数：统计整个网络里的 agent 数量分布。
    def agents_counts(self):
        r = 0
        for u, v in self.get_edgelist():
            r += self.number_btw(u, v)
        for node in self.nodes:
            r += self.resource_of(node).level
        # return r
        return [self.number_of(node) for node in self.nodes], r


class NodeFreeFlowNet(FlowNet, ABC):
    """无显式节点容量约束网络。

    这里把节点容量设置为其所有出边容量之和，
    等价于节点本身不成为独立瓶颈。
    """
    def capacity_of(self, node):
        return sum([self.capacity_btw(node,nbrs)
                    for nbrs in self[node]])



