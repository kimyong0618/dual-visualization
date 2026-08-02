"""
番禺路网可视化地图数据加载器

此模块提供了加载和解析所有CSV数据文件的功能。
"""

import csv
from typing import Dict
from pathlib import Path

from data_types import (
    Node, Edge, EdgeInformation, EdgeFlow, Station, AdjacencyList,
    NetworkData
)


class DataLoader:
    """CSV数据文件加载器"""
    
    def __init__(self, data_dir: str = "."):
        """
        初始化数据加载器
        
        Args:
            data_dir: 数据文件所在目录路径
        """
        self.data_dir = Path(data_dir)
    
    def load_nodes(self) -> Dict[str, Node]:
        """
        加载节点数据
        
        Returns:
            Dict[str, Node]: 以node_id为键的节点字典
        """
        nodes = {}
        file_path = self.data_dir / "nodes.csv"
        
        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                node = Node(
                    node_id=row['node_id'].strip(),
                    lat=float(row['lat']),
                    lon=float(row['lon'])
                )
                nodes[node.node_id] = node
        
        return nodes
    
    def load_edges(self) -> Dict[str, Edge]:
        """
        加载边数据
        
        Returns:
            Dict[str, Edge]: 以edge_id为键的边字典
        """
        edges = {}
        file_path = self.data_dir / "edges.csv"
        
        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                edge = Edge(
                    edge_id=row['edge_id'].strip(),
                    node_id1=row['node_id1'].strip(),
                    node_id2=row['node_id2'].strip()
                )
                edges[edge.edge_id] = edge
        
        return edges
    
    def load_edge_information(self) -> Dict[str, EdgeInformation]:
        """
        加载边的详细信息
        
        Returns:
            Dict[str, EdgeInformation]: 以edge_id为键的边信息字典
        """
        edge_info = {}
        file_path = self.data_dir / "edges_information.csv"
        
        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                info = EdgeInformation(
                    edge_id=row['edge_id'].strip(),
                    length=float(row['length']),
                    capacity=int(row['capacity'])
                )
                edge_info[info.edge_id] = info
        
        return edge_info
    
    def load_edge_flows(self) -> Dict[str, EdgeFlow]:
        """
        加载边的流量数据
        
        Returns:
            Dict[str, EdgeFlow]: 以edge_id为键的流量字典
        """
        flows = {}
        file_path = self.data_dir / "edges_flows.csv"
        
        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                flow = EdgeFlow(
                    edge_id=row['edge_id'].strip(),
                    flow=int(row['flow'])
                )
                flows[flow.edge_id] = flow
        
        return flows
    
    def load_stations(self) -> Dict[str, Station]:
        """
        加载站点数据
        
        Returns:
            Dict[str, Station]: 以station_id为键的站点字典
        """
        stations = {}
        file_path = self.data_dir / "stations.csv"
        
        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                station = Station(
                    station_id=row['station_id'].strip(),
                    lat=float(row['lat']),
                    lon=float(row['lon']),
                    nums=int(row['nums']),
                    edge=row['edge'].strip()
                )
                stations[station.station_id] = station
        
        return stations
    
    def load_adjacency_list(self) -> Dict[str, AdjacencyList]:
        """
        加载邻接表数据
        
        Returns:
            Dict[str, AdjacencyList]: 以node_id为键的邻接表字典
        """
        adjacency = {}
        file_path = self.data_dir / "adjacency_list.csv"
        
        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                neighbors_str = row['neighbors'].strip()
                neighbors = [n.strip() for n in neighbors_str.split(';')] if neighbors_str else []
                
                adj_list = AdjacencyList(
                    node_id=row['node_id'].strip(),
                    neighbors=neighbors
                )
                adjacency[adj_list.node_id] = adj_list
        
        return adjacency
    
    def load_all_data(self) -> NetworkData:
        """
        加载所有数据文件
        
        Returns:
            NetworkData: 包含所有数据的完整网络数据结构
        """
        nodes = self.load_nodes()
        edges = self.load_edges()
        edge_information = self.load_edge_information()
        edge_flows = self.load_edge_flows()
        stations = self.load_stations()
        adjacency_list = self.load_adjacency_list()
        
        return NetworkData(
            nodes=nodes,
            edges=edges,
            edge_information=edge_information,
            edge_flows=edge_flows,
            stations=stations,
            adjacency_list=adjacency_list
        )