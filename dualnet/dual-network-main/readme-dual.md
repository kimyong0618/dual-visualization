# 第一部分：接口函数统计 (Interface Functions) 

本项目主要包含两个核心代码模块，分别负责路网数据管理以及电网仿真管理。

## 1. 路网管理模块 (`network_manager.py`)
**类：`NetworkDataManager`**
该类用于加载和查询番禺路网的基础数据（节点、边、流量、站点等）。

| 函数名 | 参数 | 返回值 | 功能描述 |
|-------|------|--------|----------|
| `__init__` | `data_dir (str)` | - | 初始化管理器，指定数据目录。 |
| `load_data` | `force_reload (bool)` | `NetworkData` | 加载所有 CSV 数据到内存中。 |
| `get_node_by_id` | `node_id (str)` | `Node / None` | 根据 ID 获取路网节点对象（含经纬度）。 |
| `get_edge_by_id` | `edge_id (str)` | `Edge / None` | 根据 ID 获取路网边拓扑对象（起止点）。 |
| `get_edge_information_by_id` | `edge_id (str)` | `EdgeInformation` | 获取边的物理属性（长度、容量）。 |
| `get_edge_flow_by_id` | `edge_id (str)` | `EdgeFlow` | 获取边的实时/历史流量数据。 |
| `get_station_by_id` | `station_id (str)` | `Station` | 获取充电站/站点信息（含充电桩数）。 |
| `get_adjacency_by_id` | `node_id (str)` | `AdjacencyList` | 获取某节点的邻接节点列表。 |

## 2. 电网仿真模块 (`power_manager.py`)
**类：`PowerGridSystem`**
该类基于 `pandapower` 封装，负责构建电网模型并执行计算、分析及健康检查。（注意，此处`get_net`得到的网络对象继承`pandapower`网络对象实例的所有内置函数）

| 函数名 | 参数 | 返回值 | 功能描述 |
|-------|------|--------|----------|
| `__init__` | `data_dir, net_name` | - | 初始化系统，设置数据路径和网络名称。 |
| `build_network` | - | - | 读取 CSV 文件，构建 Bus、Line、Load、Gen 等元件的拓扑网络。 |
| `run_power_flow` | - | - | 执行牛顿-拉夫逊法潮流计算（AC Power Flow），并保存结果。 |
| `run_optimal_power_flow` | - | - | 执行最优潮流计算（OPF）。 |
| `get_net` | - | `pandapowerNet` | 获取底层的 pandapower 网络对象实例。 |
| `find_nearest_bus` | `location (list/tuple)` | `int (bus_id)` | 根据经纬度坐标（[lon, lat]）查找最近的电网母线节点 ID。 |
| `test_grid_health` | `test_name` | `dict` | 对当前潮流计算结果进行健康度检查（如电压越限、过载等）。 |
| `test_opf_health` | `test_name` | `dict` |  对最优潮流（OPF）结果进行健康度检查。 |
| `compare_opf_with_pf` | `test_name` | `dict` |  对比 OPF 优化结果与普通 PF 结果的差异（如成本节约、损耗变化）。 |
| `run_comprehensive_analysis`| - | `dict` |  一键执行全流程分析：构建->PF->健康检查->OPF->OPF检查->对比分析。 |

# 第二部分：数据文件说明 (Data Dictionary)

项目数据主要分为两类：基础路网数据、电力网络数据。

## 1. 路网数据 (通常在 `路网/data/` 目录)
用于定义交通网络的物理结构。
- `nodes.csv`：定义节点坐标（`node_id`, `lat`, `lon`）。
- `edges.csv`：定义拓扑连接关系（`edge_id`, `node_id1`, `node_id2`）。
- `edges_information.csv`：定义道路物理属性（`edge_id`, `length`, `capacity`）。
- `edges_flows.csv`：定义道路流量数据（`edge_id`, `flow`）。
- `stations.csv`：定义充电站 / 交通站点信息（`station_id`, `lat`, `lon`, `nums`, `edge`）。
- `adjacency_list.csv`：预计算的邻接表，用于加速图搜索。

## 2. 电网数据 (通常在 `panyu_data/` 目录)
用于 `Pandapower` 建模的标准输入。
- `buses.csv`：母线 / 节点定义信息。
- `generated_loads_district_level_new.csv`：每个 bus 节点的功率时序变化信息。
- `line.csv`：输电线路参数（电阻、电抗、限流）。
- `loads.csv`：节点负荷数据（有功 `P`、无功 `Q`）。
- `gens.csv`：发电机 / 电源点数据。
- `shunts.csv`：并联补偿装置（如电容器等）。
- `Stations_information.csv`：每个站点的信息。

# 第三部分：番禺双网仿真实例 (Panyu Dual-Network Simulation Case)

本项目实现了一个基于 `Python` 的 `交通路网` 与 `电力电网` 的仿真平台。系统整合了番禺地区的地理路网数据、110kV 等效电网数据，旨在分析交通流（特别是电动汽车）与电力系统之间的耦合关系。

## 📂 项目结构
```text
Project/
├── 路网/
│   └── data/                 # 路网 CSV 数据 (nodes, edges, flows...)
│       ├── network_manager.py # [Core] 路网数据管理接口
│       ├── data_loader.py     # 数据加载器
│       └── data_types.py      # 数据类定义
├── 双网融合/
│   └── 电网/
│       └── panyu_power-master/
│           ├── panyu_data/    # 电网 CSV 数据 (buses, lines, loads...)
│           ├── utils/         # 电网构建及分析工具函数 (含健康检查、绘图等)
│           ├── power_manager.py # [Core] 电网仿真管理接口
│           └── 番禺路网有关文件/ # 公交/高德地图处理脚本
│               └── DXC_bus.py  # 公交数据与地图API处理
└── main.py (用户自定义入口)
```
## 🚀 核心功能模块
1. 路网管理 (`NetworkDataManager`)负责加载番禺地区的基础路网拓扑。
- 支持节点 (Node)、边 (Edge) 的快速查询。
- 包含道路容量、长度及实时流量数据。
- 管理充电站 (Station) 的位置与桩数信息。
2. 电网仿真 (`PowerGridSystem`)基于`pandapower`框架构建。
- 自动化建模：从 CSV 文件自动构建 Bus, Line, Load, Gen 等元件。
- 潮流计算：支持 AC 潮流计算 (Power Flow) 和最优潮流 (OPF)。
- 扩展性：支持动态修改负荷（如接入电动汽车充电负荷）。
## 🛠️ 快速开始
**环境依赖**
请确保安装了以下 Python 库：
```
pip install pandas pandapower numpy requests geopy python-levenshtein
```
**示例代码**
1. 加载路网数据
```
import sys
# 确保路径包含路网模块
sys.path.append("./路网/data")
from network_manager import NetworkDataManager

# 初始化管理器
road_manager = NetworkDataManager("./路网/data")
road_manager.load_data()

# 获取节点和边
node = road_manager.get_node_by_id("J0")
edge = road_manager.get_edge_by_id("E0")
print(f"Node J0: ({node.lat}, {node.lon})")
```
2. 运行电网潮流计算
```
import sys
# 确保路径包含电网模块
sys.path.append("./电网")
from power_manager import PowerGridSystem

# 初始化并构建电网
power_sys = PowerGridSystem(data_dir="./电网/panyu_data")
power_sys.build_network()

# 运行潮流计算
power_sys.run_power_flow()

# 获取网络对象进行分析
net = power_sys.get_net()
print(f"总负荷: {net.res_load.p_mw.sum()} MW")
```
## ⚠️ 注意事项
1. 电网数据中的负荷若需进行时序仿真，请配合`generated_loads_district_level_new.csv`使用。
2. 确保`Python`的`sys.path`包含相应的子模块路径，否则会报错 ModuleNotFoundError。
3. 双网的耦合需要自己将所需的充电站信息映射到电网的节点上（通常是最近的）。
4. OD对（用户）的生成规则和数据请见另外文件。
