# 番禺路网数据加载接口

简单的数据文件读取接口，用于加载路网CSV数据。

## 文件结构

- `data_types.py` - 数据结构定义
- `data_loader.py` - CSV文件加载器
- `network_manager.py` - 数据管理器
- `__init__.py` - 包初始化

## 基本使用

```python
from network_manager import NetworkDataManager

# 创建数据管理器
manager = NetworkDataManager(".")

# 加载所有数据
network_data = manager.load_data()

# 查询数据
node = manager.get_node_by_id("J0")
edge = manager.get_edge_by_id("E0") 
station = manager.get_station_by_id("S0")
```

## 数据文件

- `nodes.csv` - 节点坐标
- `edges.csv` - 边连接关系
- `edges_information.csv` - 边详细信息
- `edges_flows.csv` - 边流量数据
- `stations.csv` - 充电站信息
- `adjacency_list.csv` - 邻接表