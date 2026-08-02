"""
番禺路网可视化地图数据类型定义

此模块定义了所有CSV数据文件的数据结构。
"""

from dataclasses import dataclass
from typing import List, Dict, Optional
from enum import Enum


@dataclass
class Node:
    """节点数据结构"""
    node_id: str
    lat: float
    lon: float


@dataclass
class Edge:
    """边数据结构"""
    edge_id: str
    node_id1: str
    node_id2: str


@dataclass
class EdgeInformation:
    """边信息数据结构"""
    edge_id: str
    length: float
    capacity: int


@dataclass
class EdgeFlow:
    """边流量数据结构"""
    edge_id: str
    flow: int


@dataclass
class Station:
    """充电站数据结构"""
    station_id: str
    lat: float
    lon: float
    nums: int
    edge: str


@dataclass
class AdjacencyList:
    """邻接表数据结构"""
    node_id: str
    neighbors: List[str]


@dataclass
class NetworkData:
    """完整的网络数据结构"""
    nodes: Dict[str, Node]
    edges: Dict[str, Edge]
    edge_information: Dict[str, EdgeInformation]
    edge_flows: Dict[str, EdgeFlow]
    stations: Dict[str, Station]
    adjacency_list: Dict[str, AdjacencyList]


class DataValidationError(Exception):
    """数据验证错误"""
    pass


class FileNotFoundError(Exception):
    """文件未找到错误"""
    pass