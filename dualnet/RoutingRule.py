"""路由规则抽象层。

这里定义了：
1. 统一的 `Rule` 接口；
2. 基于函数打分的规则模板；
3. 若干常用特征组合方式。
"""

from abc import ABC

import numpy as np
from typing import Callable, List
from RoadNets import NodeFreeRuleAdaptNet as CrowdNet
from edflow import Agent


def normalization(x):
    """将向量缩放到 [0, 1] 区间。"""
    mn = np.min(x)
    return (x - mn) / (np.max(x) - mn + 1e-4)


class Rule(object):
    """所有路由规则的统一调用接口。"""
    def __call__(self, net: CrowdNet, agent: Agent):
        raise NotImplementedError


class FuncRule(Rule, ABC):
    """基于“特征提取 + 打分函数”的通用规则模板。"""
    def __init__(self, rule: Callable = None):
        self.rule: Callable = rule

    def __call__(self, net: CrowdNet, agent: Agent):
        """执行一步路由决策。"""
        cur_node, dest_node = agent.current, agent.dest

        next_nodes = self.get_next_nodes(net, cur_node)
        if len(next_nodes) == 0:
            return cur_node
        # 将每个候选节点的特征喂给规则函数，选择得分最高者。
        attrs = self.get_attributes(net, cur_node, dest_node, next_nodes)
        values = np.array([self.rule(*args) for args in zip(*attrs)])
        return next_nodes[np.argmax(values)]

    def get_next_nodes(self, net: CrowdNet, cur_node):
        raise NotImplementedError

    def get_attributes(self, net: CrowdNet,
                       cur_node,
                       dest_node,
                       next_nodes: List):
        raise NotImplementedError


class DynRule(FuncRule, ABC):
    """动态规则。

    只允许选择当前仍有剩余容量的边。
    """
    def get_next_nodes(self, net: CrowdNet, cur_node):
        res = [net.resource_btw(cur_node, i) for i in net[cur_node]]
        return [node for i, node in enumerate(net[cur_node])
                if res[i].count < res[i].capacity]


class StaticRule(FuncRule, ABC):
    """静态规则，不考虑实时容量约束。"""
    def get_next_nodes(self, net: CrowdNet, cur_node):
        return [i for i in net[cur_node]]


class DynDDRule(DynRule):
    """动态距离-密度特征规则。

    为每个候选边提供两个特征：
    1. 经过该边后的总归一化距离；
    2. 当前边的拥堵率。
    """
    def get_attributes(self, net: CrowdNet, cur_node, dest_node, next_nodes: List):
        D, RHO = [], []
        for next_node in next_nodes:
            D.append(net.norm_distance(next_node,dest_node)
                     + net.norm_distance(cur_node,next_node))
            RHO.append(net.norm_density(cur_node, next_node))
            # RHO.append(net.edge_cost(cur_node, next_node))

        D = np.array(D)
        RHO = np.array(RHO)
        return D, RHO

    # def get_attributes(self, net: CrowdNet, cur_node, dest_node, next_nodes: List):
    #     D, RHO = [], []
    #     for next_node in next_nodes:
    #         D.append(net.floyd_distance[next_node][dest_node])
    #         RHO.append(net.floyd_distance[cur_node][next_node]\
    #                    /net.edge_cost(cur_node,next_node))
    #     D = normalization(np.array(D))
    #     RHO = np.array(RHO)
    #     return D, RHO


class StaticDDRule(StaticRule):
    """静态距离-密度特征规则。"""
    def get_attributes(self, net: CrowdNet, cur_node, dest_node, next_nodes: List):
        D, RHO = [], []
        for next_node in next_nodes:
            D.append(net.floyd_distance[next_node][dest_node]
                     + net.floyd_distance[cur_node][next_node])
            RHO.append(net.norm_density(cur_node, next_node))
        D = normalization(np.array(D))
        RHO = np.array(RHO)
        return D, RHO


class DEDRule(DynRule):
    """动态距离-边长-密度三特征规则。"""
    def get_attributes(self, net: CrowdNet, cur_node, dest_node, next_nodes: List):
        D, ED, RHO = [], [], []
        for next_node in next_nodes:
            D.append(net.floyd_distance[next_node][dest_node]
                     + net.floyd_distance[cur_node][next_node])
            RHO.append(net.norm_density(cur_node, next_node))
            ED.append(net.floyd_distance[cur_node][next_node])
        D = normalization(np.array(D))
        ED = normalization(np.array(ED))
        RHO = np.array(RHO)
        return D, ED, RHO
