"""真实交通网络数据集的读取与封装。

这里将 TransportationNetworks 数据集中的 `.tntp` 文件
转换为项目内部使用的 `LatencyNet` 子类实例。
同时也提供对 `dual-network-main` 下本地 CSV 路网的适配。
"""

import pandas as pd
import os
import networkx as nx
import pylab as pl
import igraph
import numpy as np
from RoadNets import *

# 外部数据集根目录。当前写死为本地路径，运行前需要确保该目录存在。
_root = 'C:/workspace2022/TransportationNetworks'
_repo_root = os.path.dirname(os.path.abspath(__file__))
_panyu_small_root = os.path.join(_repo_root, 'dual-network-main', '小路网', 'data')
_panyu_large_root = os.path.join(_repo_root, 'dual-network-main', '路网', 'data')


def _build_scaled_csv_graph(data_dir, len_divisor, cap_divisor, keep_largest_scc=False):
    """从本地 CSV 路网数据构建缩放后的有向图。"""
    edges = pd.read_csv(os.path.join(data_dir, 'edges.csv'))
    edge_info = pd.read_csv(os.path.join(data_dir, 'edges_information.csv'))
    edge_info_map = edge_info.set_index('edge_id')

    nxg = nx.DiGraph()
    for _, row in edges.iterrows():
        edge_id = str(row['edge_id']).strip()
        info = edge_info_map.loc[edge_id]
        attr = {
            BPR2Net.WEIGTH_FIELD: float(info['length']) / len_divisor,
            BPR2Net.CAP_FIELD: max(1, int(round(float(info['capacity']) / cap_divisor))),
        }
        nxg.add_edge(str(row['node_id1']).strip(), str(row['node_id2']).strip(), **attr)

    if keep_largest_scc:
        main_nodes = max(nx.strongly_connected_components(nxg), key=len)
        nxg = nxg.subgraph(main_nodes).copy()

    return nxg

def get_net_dataframe(ddd, name=None):
    """读取单个交通网络的边表数据。"""
    if name is None:
        name = ddd
    netfile = os.path.join(_root, ddd, f'{name}_net.tntp')
    net = pd.read_csv(netfile, skiprows=8, sep='\t')

    trimmed = [s.strip().lower() for s in net.columns]
    net.columns = trimmed

    # And drop the silly first andlast columns
    net.drop(['~', ';'], axis=1, inplace=True)
    return net

# def get_real_net(name, TNet:LatencyNet):
#     net = get_net_dataframe(name)
#
#     nxg = nx.DiGraph()
#
#     for index, row in net.iterrows():
#         nxg.add_edge(row['init_node'], row['term_node'],
#                      _capacity=row['length']//100,
#                      _length=row['length']//1000)
#
#     return TNet.from_networkx(nxg)


class SFNet(BPR2Net):
    """Sioux Falls 路网。"""
    @classmethod
    def get_instance(cls):
        """从原始 TNTP 数据构建有向图。"""
        net = get_net_dataframe('SiouxFalls')
        nxg = nx.DiGraph()
        for index, row in net.iterrows():
            attr = {
                cls.WEIGTH_FIELD: row['length'],
                cls.CAP_FIELD: row['capacity']//100  # scale
            }
            nxg.add_edge(row['init_node'], row['term_node'],**attr)
        ig = cls.from_networkx(nxg)
        return ig


class EMANet(BPR2Net):
    """Eastern Massachusetts 路网。"""
    R_SIM_TIME = 1440
    def ett_seconds(self, u, v) -> int:
        """EMA 数据集使用自由流时间 `t0` 作为基础通行时间。"""
        eid = self.get_eid(u,v)
        return np.ceil(self.es[eid]['t0'] * \
                       self.latency_func(self.norm_density(u, v)))

    @classmethod
    def get_instance(cls):
        """从 EMA 数据构建有向图。"""
        net = get_net_dataframe('Eastern-Massachusetts', 'EMA')
        nxg = nx.DiGraph()
        for index, row in net.iterrows():
            attr = {
                cls.WEIGTH_FIELD: row['length'],
                cls.CAP_FIELD: row['capacity']//50, # scale
                't0': row['free_flow_time'] * 60    # scale
            }
            nxg.add_edge(row['init_node'], row['term_node'],**attr)
        ig = cls.from_networkx(nxg)
        return ig


class Anaheim(BPR2Net):
    """Anaheim 路网。"""
    R_SIM_TIME = 36e2

    def ett_seconds(self, u, v) -> int:
        """Anaheim 数据集同样使用 `t0` 作为基础通行时间。"""
        eid = self.get_eid(u,v)
        return np.ceil(self.es[eid]['t0'] * \
                       self.latency_func(self.norm_density(u, v)))

    @classmethod
    def get_instance(cls):
        """从 Anaheim 数据构建有向图。"""
        net = get_net_dataframe('Anaheim')
        nxg = nx.DiGraph()
        for index, row in net.iterrows():
            attr = {
                cls.WEIGTH_FIELD: row['length'],
                cls.CAP_FIELD: row['capacity'] // 100,
                't0': row['free_flow_time']*60
            }
            nxg.add_edge(row['init_node'], row['term_node'], **attr)
        ig = cls.from_networkx(nxg)
        return ig


class PanyuSmallNet(BPR2Net):
    """番禺小路网。

    数据来自 `dual-network-main/小路网/data`，通过缩放后的长度和容量
    适配到当前训练与仿真量级。
    """

    R_SIM_TIME = 1000
    LEN_DIVISOR = 50
    CAP_DIVISOR = 200

    @classmethod
    def get_instance(cls, data_dir=None):
        """从本地 CSV 数据构建有向图。"""
        if data_dir is None:
            data_dir = _panyu_small_root

        nxg = _build_scaled_csv_graph(
            data_dir=data_dir,
            len_divisor=cls.LEN_DIVISOR,
            cap_divisor=cls.CAP_DIVISOR,
        )
        ig = cls.from_networkx(nxg)
        ig.network_name = 'PANYU_SMALL'
        return ig

    @classmethod
    def get_station_info(cls, ig, stations_csv=None, edges_csv=None):
        """从 stations_small_coupled.csv 构建充电站信息字典。

        返回格式：
            {station_id: {'igraph_node': int, 'bus_id': int, 'nums': int,
                          'edge_id': str, 'node_str': str}}

        映射逻辑：
            edge_id (如 "E3") → edges.csv 中的 node_id2 (如 "J115")
            → igraph vs['name'] 反查整数索引
        """
        if stations_csv is None:
            stations_csv = os.path.join(_repo_root, 'stations_small_coupled.csv')
        if edges_csv is None:
            edges_csv = os.path.join(_panyu_small_root, 'edges.csv')

        stations_df = pd.read_csv(stations_csv)
        edges_df = pd.read_csv(edges_csv)

        # edge_id -> (node_id1, node_id2)
        edge_map = {
            str(row['edge_id']).strip(): (
                str(row['node_id1']).strip(),
                str(row['node_id2']).strip()
            )
            for _, row in edges_df.iterrows()
        }

        # igraph 节点名称 -> 整数索引
        # igraph.from_networkx 将 nx 节点标签存为 '_nx_name' 属性
        attr_key = '_nx_name' if '_nx_name' in ig.vs.attributes() else 'name'
        name_to_idx = {v[attr_key]: v.index for v in ig.vs}

        station_info = {}
        skipped = []
        for _, row in stations_df.iterrows():
            sid = str(row['station_id']).strip()
            edge_id = str(row['edge']).strip()
            bus_id = int(row['power_bus_id'])
            nums = int(row['nums'])

            if edge_id not in edge_map:
                skipped.append((sid, edge_id, 'edge not found'))
                continue

            node_id1, node_id2 = edge_map[edge_id]
            # 优先用 node_id2（边的终点）作为充电站所在节点
            target_node = node_id2 if node_id2 in name_to_idx else node_id1
            if target_node not in name_to_idx:
                skipped.append((sid, edge_id, 'node not in igraph'))
                continue

            station_info[sid] = {
                'igraph_node': name_to_idx[target_node],
                'bus_id': bus_id,
                'nums': nums,
                'edge_id': edge_id,
                'node_str': target_node,
            }

        if skipped:
            print(f'[PanyuSmallNet] 跳过 {len(skipped)} 个充电站（节点/边不在路网中）')
        print(f'[PanyuSmallNet] 成功加载 {len(station_info)} 个充电站')
        return station_info


class PanyuLargeNet(BPR2Net):
    """番禺大路网的最大强连通块。

    训练时仅保留最大强连通块，避免 OD 采样落在有向不可达的连通分量上。
    但个别充电站因此无法映射到路网中
    """

    R_SIM_TIME = 1500
    LEN_DIVISOR = 60
    CAP_DIVISOR = 200

    @classmethod
    def get_instance(cls, data_dir=None):
        """从本地 CSV 数据构建有向图，并裁出最大强连通块。"""
        if data_dir is None:
            data_dir = _panyu_large_root

        nxg = _build_scaled_csv_graph(
            data_dir=data_dir,
            len_divisor=cls.LEN_DIVISOR,
            cap_divisor=cls.CAP_DIVISOR,
            keep_largest_scc=True,
        )
        ig = cls.from_networkx(nxg)
        ig.network_name = 'PANYU_LARGE'
        return ig
    
    @classmethod
    def get_station_info(cls, ig, stations_csv=None, edges_csv=None):
        """从 stations_large_coupled.csv 构建充电站信息字典。

        返回格式：
            {station_id: {'igraph_node': int, 'bus_id': int, 'nums': int,
                          'edge_id': str, 'node_str': str}}

        映射逻辑：
            edge_id (如 "E3") → edges.csv 中的 node_id2 (如 "J115")
            → igraph vs['name'] 反查整数索引
        """
        if stations_csv is None:
            stations_csv = os.path.join(_repo_root, 'stations_large_coupled.csv')
        if edges_csv is None:
            edges_csv = os.path.join(_panyu_large_root, 'edges.csv')

        stations_df = pd.read_csv(stations_csv)
        edges_df = pd.read_csv(edges_csv)

        # edge_id -> (node_id1, node_id2)
        edge_map = {
            str(row['edge_id']).strip(): (
                str(row['node_id1']).strip(),
                str(row['node_id2']).strip()
            )
            for _, row in edges_df.iterrows()
        }

        # igraph 节点名称 -> 整数索引
        # igraph.from_networkx 将 nx 节点标签存为 '_nx_name' 属性
        attr_key = '_nx_name' if '_nx_name' in ig.vs.attributes() else 'name'
        name_to_idx = {v[attr_key]: v.index for v in ig.vs}

        station_info = {}
        skipped = []
        for _, row in stations_df.iterrows():
            sid = str(row['station_id']).strip()
            edge_id = str(row['edge']).strip()
            bus_id = int(row['power_bus_id'])
            nums = int(row['nums'])

            if edge_id not in edge_map:
                skipped.append((sid, edge_id, 'edge not found'))
                continue

            node_id1, node_id2 = edge_map[edge_id]
            # 优先用 node_id2（边的终点）作为充电站所在节点
            target_node = node_id2 if node_id2 in name_to_idx else node_id1
            if target_node not in name_to_idx:
                skipped.append((sid, edge_id, 'node not in igraph'))
                continue

            station_info[sid] = {
                'igraph_node': name_to_idx[target_node],
                'bus_id': bus_id,
                'nums': nums,
                'edge_id': edge_id,
                'node_str': target_node,
            }

        if skipped:
            print(f'[PanyulargeNet] 跳过 {len(skipped)} 个充电站（节点/边不在路网中）')
        print(f'[PanyulargeNet] 成功加载 {len(station_info)} 个充电站')
        return station_info

if __name__ == '__main__':
    # 这里主要用于本地快速检查数据能否正常读入并完成绘图。
    g = SFNet.get_instance()

    print(g.is_connected())
    for edge in g.es:
        print(edge)

    fig, ax = pl.subplots()
    layout = g.layout("kk")
    igraph.plot(g, target=ax)
    pl.show()
