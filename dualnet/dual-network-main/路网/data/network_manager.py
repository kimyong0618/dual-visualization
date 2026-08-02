"""
番禺路网可视化地图数据管理器

此模块提供了基本的数据加载功能。
"""

from typing import Dict, Optional
from pathlib import Path

from data_types import (
    Node, Edge, EdgeInformation, EdgeFlow, Station, AdjacencyList,
    NetworkData
)
from data_loader import DataLoader


class NetworkDataManager:
    """网络数据管理器"""
    
    def __init__(self, data_dir: str = "."):
        """
        初始化数据管理器
        
        Args:
            data_dir: 数据文件所在目录路径
        """
        self.data_dir = data_dir
        self.loader = DataLoader(data_dir)
        self.network_data: Optional[NetworkData] = None
        self._is_loaded = False
    
    def load_data(self, force_reload: bool = False) -> NetworkData:
        """
        加载网络数据
        
        Args:
            force_reload: 是否强制重新加载数据
            
        Returns:
            NetworkData: 网络数据
        """
        if not self._is_loaded or force_reload:
            self.network_data = self.loader.load_all_data()
            self._is_loaded = True
        
        return self.network_data
    
    def get_node_by_id(self, node_id: str) -> Optional[Node]:
        """
        根据ID获取节点
        
        Args:
            node_id: 节点ID
            
        Returns:
            Optional[Node]: 节点对象，如果不存在则返回None
        """
        if not self._is_loaded:
            self.load_data()
        
        return self.network_data.nodes.get(node_id)
    
    def get_edge_by_id(self, edge_id: str) -> Optional[Edge]:
        """
        根据ID获取边
        
        Args:
            edge_id: 边ID
            
        Returns:
            Optional[Edge]: 边对象，如果不存在则返回None
        """
        if not self._is_loaded:
            self.load_data()
        
        return self.network_data.edges.get(edge_id)
    
    def get_edge_information_by_id(self, edge_id: str) -> Optional[EdgeInformation]:
        """
        根据ID获取边信息
        
        Args:
            edge_id: 边ID
            
        Returns:
            Optional[EdgeInformation]: 边信息对象，如果不存在则返回None
        """
        if not self._is_loaded:
            self.load_data()
        
        return self.network_data.edge_information.get(edge_id)
    
    def get_edge_flow_by_id(self, edge_id: str) -> Optional[EdgeFlow]:
        """
        根据ID获取边流量
        
        Args:
            edge_id: 边ID
            
        Returns:
            Optional[EdgeFlow]: 边流量对象，如果不存在则返回None
        """
        if not self._is_loaded:
            self.load_data()
        
        return self.network_data.edge_flows.get(edge_id)
    
    def get_station_by_id(self, station_id: str) -> Optional[Station]:
        """
        根据ID获取站点
        
        Args:
            station_id: 站点ID
            
        Returns:
            Optional[Station]: 站点对象，如果不存在则返回None
        """
        if not self._is_loaded:
            self.load_data()
        
        return self.network_data.stations.get(station_id)
    
    def get_adjacency_by_id(self, node_id: str) -> Optional[AdjacencyList]:
        """
        根据ID获取节点邻接表
        
        Args:
            node_id: 节点ID
            
        Returns:
            Optional[AdjacencyList]: 邻接表对象，如果不存在则返回None
        """
        if not self._is_loaded:
            self.load_data()
        
        return self.network_data.adjacency_list.get(node_id)
