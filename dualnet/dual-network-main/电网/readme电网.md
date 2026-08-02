
# Panyu Power Grid Modeling & Analysis System

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)
[![PandaPower](https://img.shields.io/badge/PandaPower-2.13+-green.svg)](https://www.pandapower.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

一个基于PandaPower的番禺区110kV电网建模与分析系统，集成了时序负荷仿真、潮流计算、最优潮流优化和智能健康评估。采用面向对象设计，支持从数据加载到结果可视化的完整工作流。

## 🚀 核心特性

### ⚡ 主要功能
- **智能电网建模**: 基于IEEE 123节点系统构建110kV区域等效电网模型
- **时序负荷仿真**: 基于真实负荷数据的动态时序仿真（15分钟间隔）
- **多维度潮流分析**: 支持普通潮流(OPF)和最优潮流(OPF)计算
- **自动化健康评估**: 内置完整的电网健康检查和结果验证机制
- **交互式可视化**: 基于Folium的电网拓扑和计算结果可视化展示
- **地理位置映射**: 🗺️ 根据经纬度坐标智能匹配最近的电网节点

### 🎯 技术亮点
- **PowerGridSystem类**: 封装完整的电网生命周期管理
- **模块化工具库**: 独立的utils模块，便于维护和扩展
- **参数智能调优**: 基于IEEE 118基准数据的参数优化
- **自动化测试框架**: 全面的健康检查和优化效果评估

## 📦 快速开始

### 环境要求
- **Python**: 3.7 或更高版本
- **Conda环境**: 推荐使用 `pandapower_env` 环境
- **操作系统**: Windows/Linux/macOS

### 环境配置
```bash
# 1. 创建conda环境
conda create -n pandapower_env python=3.8 -y
conda activate pandapower_env

# 2. 安装核心依赖
pip install pandapower matplotlib numpy pandas openpyxl folium

# 3. (可选) 安装额外的可视化依赖
pip install plotly seaborn
```

### 🚀 一键运行完整分析
```bash
# 推荐方式：运行完整的电网综合分析
python power_manager.py
```

### 其他运行方式
```bash
# 静态电网建模和可视化
python panyu_grid_main.py

# 时序负荷动态仿真
python panyu_grid_flow_main.py

# 基础建模（原始版本），可以手动调整参数
python panyu_grid.py
```

---

## 🎯 快速开始总结

### 🚀 零配置启动
```bash
# 1. 激活环境
conda activate pandapower_env

# 2. 运行完整分析
python power_manager.py

# 3. 查看结果
# - 终端输出：分析报告
# - res/目录：HTML可视化文件
```

### 📋 工作流程
1. **数据加载** → 2. **网络构建** → 3. **参数计算** → 4. **结果验证** → 5. **可视化展示**

### 🎨 核心特色
- 🤖 **全自动**: 从建模到可视化一键完成
- 🛡️ **高可靠**: 内置健康检查和错误处理
- 📈 **易扩展**: 模块化设计，支持自定义扩展
- 🎯 **生产就绪**: 适合学术研究和工程应用

## 📁 项目结构

```
panyu_power-master/
├── power_manager.py              # 🚀 核心：PowerGridSystem类 - 完整电网管理
├── panyu_grid_main.py           # 📊 静态电网建模主程序
├── panyu_grid_flow_main.py      # ⏰ 时序负荷动态仿真主程序
├── panyu_grid.py                # 🔧 原始电网建模代码（已集成到主程序）
├── panyu_grid_flow.py           # 🔧 原始时序仿真代码（已集成到主程序）
│
├── utils/                       # 🛠️ 工具函数库
│   ├── bus_utils.py            # 母线节点管理工具
│   ├── gen_utils.py            # 发电机管理工具
│   ├── line_utis.py            # 线路管理工具（注意：文件名有typo）
│   ├── load_utils.py           # 负荷管理工具
│   ├── net_utils.py            # 电网计算工具
│   ├── shunt_utils.py          # 无功补偿管理工具
│   ├── test_grid_health.py     # 电网健康状态测试
│   ├── test_opf_health.py      # OPF结果验证测试
│   └── ieee118_final_summary.py # IEEE 118基准分析
│
├── panyu_data/                  # 📊 电网模型数据
│   ├── buses.csv               # 母线节点信息
│   ├── gens.csv                # 发电机参数
│   ├── line.csv                # 线路参数
│   ├── loads.csv               # 负荷数据
│   ├── shunts.csv              # 无功补偿设备
│   ├── Stations_Information.csv # 变电站信息
│   └── generated_loads_district_level_new.csv # 时序负荷数据
│
├── res/                        # 📈 计算结果和可视化输出
│   ├── panyu_grid_visualization.html      # 电网拓扑可视化
│   ├── panyu_grid_pf_visualization.html   # 潮流计算结果可视化
│   ├── panyu_grid_opf_visualization.html  # OPF结果可视化
│   └── panyu_grid_gen_visualization.html  # 发电机结果可视化
│
├── IEEE123base/                # 📚 IEEE 123节点基准系统数据
│   ├── bus_data.csv
│   ├── line_data.csv
│   ├── loads.csv
│   └── capacitors.csv
│
├── 商业居民用电参考数据/        # 📋 负荷数据样本（Excel格式）
│   ├── 工业区典型有功.xlsx
│   ├── 商业区典型有功.xlsx
│   └── 居民区典型有功.xlsx
│
├── 番禺充电桩数据_开源/         # 🔌 充电桩地理数据
│   ├── 番禺充电桩.csv
│   └── charging_stations_map.html
│
└── 番禺路网有关文件/           # 🗺️ 地理和交通网络数据
    ├── PanYu.py
    ├── PanYu_Net.json
    └── Daxuecheng/             # 大学城公交数据
```

## 🔬 核心功能详解

### 1️⃣ 时序负荷仿真
基于真实的负荷数据生成动态时序负荷曲线：

**数据处理流程**:
- 📊 **数据清洗**: 处理工业、商业、居民区15分钟间隔负荷数据
- 📈 **特征提取**: 分析日周期、周周期、季节性负荷变化规律
- 🎯 **曲线建模**: 为不同负荷类型创建典型工作日/周末负荷曲线
- 🔄 **智能合成**: 通过缩放系数和随机扰动生成多样化负荷序列

**负荷统计特征**:
- 📊 平均负荷: ~3,551 MW
- ⬆️ 峰值负荷: ~4,592 MW
- ⬇️ 谷值负荷: ~2,722 MW
- 📅 时间范围: 半年时序数据

### 2️⃣ 智能电网建模
基于IEEE 123节点系统加真实大学城节点构建110kV区域等效电网：

**网络拓扑设计**:
- 🏗️ **主网架**: 220/110kV变电所，3000 MVA主变压器
- 🔗 **联络线**: 大容量环网结构，提高可靠性
- ⚡ **发电支撑**: 分布式发电机配置，支持OPF优化
- 🔋 **无功补偿**: 电容器组提供电压支撑


### 智能参数调优
基于IEEE 118基准数据，对比分析后优化：
- **线路容量**: 提高额定电流35-40kA，避免过载
- **发电机配置**: 优化容量5-6倍负荷，确保供电充足
- **健康验证**: 自动化测试确保系统稳定运行

### 3️⃣ PowerGridSystem 架构
面向对象的电网管理系统：

```python
class PowerGridSystem:
    def __init__(self):           # 初始化系统
    def build_network(self):      # 构建电网模型
    def run_power_flow(self):     # 执行潮流计算
    def run_optimal_power_flow(): # 执行最优潮流
    def run_comprehensive_analysis(): # 完整分析流程
    def find_nearest_bus(location):   # 🗺️ 地理位置映射
```

### 4️⃣ 地理位置智能映射
基于电网节点的地理坐标信息，提供位置到电网节点的智能映射功能：

**核心算法**:
- 📍 **坐标解析**: 从JSON格式的地理信息中提取经纬度坐标
- 📏 **距离计算**: 使用欧几里得距离计算目标点与各节点的距离
- 🎯 **最优匹配**: 自动识别最近的电网母线节点

**应用场景**:
- 🔍 **负荷接入分析**: 新增负荷点的电网接入方案评估
- 🏭 **分布式电源规划**: 光伏/风电场的最佳并网点选择
- 🚗 **充电设施规划**: 电动汽车充电桩的电网影响分析

## 💡 使用示例

### 🚀 推荐使用方式：PowerGridSystem

```python
from power_manager import PowerGridSystem

# 1. 创建电网系统实例
grid_system = PowerGridSystem()

# 2. 运行完整分析（推荐）
results = grid_system.run_comprehensive_analysis()

# 3. 查看分析结果
if results:
    print("✅ 普通潮流测试:", "通过" if results['health_results']['passed'] else "失败")
    print("✅ OPF测试:", "通过" if results['opf_results']['passed'] else "失败")
    print("✅ 优化效果:", "良好" if results['compare_results']['opf_better'] else "一般")

    # 访问详细结果
    pf_results = grid_system.pf_test_results      # 潮流健康测试结果
    opf_results = grid_system.opf_test_results    # OPF健康测试结果
    compare_results = grid_system.opf_compare_results  # 对比分析结果

    # 地理位置映射示例
    nearest_bus = grid_system.find_nearest_bus([113.29, 23.1])
    print(f"坐标 [113.29, 23.1] 最近的母线节点: {nearest_bus}")
```

### 🧪 独立测试模块

```python
# 电网健康检查
from utils.test_grid_health import test_grid_health
import pandapower as pp

# 加载或创建电网
net = pp.from_json("your_grid.json")
health_report = test_grid_health(net, "自定义测试名称")

# OPF结果验证
from utils.test_opf_health import test_opf_health, compare_opf_with_pf
opf_report = test_opf_health(net, pf_net, "OPF验证测试")
comparison = compare_opf_with_pf(net, pf_net, "效果对比")
```

## 📊 数据文件说明

### 电网模型数据 (`panyu_data/`)

| 文件名 | 描述 | 主要字段 |
|--------|------|----------|
| `buses.csv` | 母线节点信息 | `vn_kv`, `zone`, `name`, `x`, `y` |
| `gens.csv` | 发电机参数 | `bus`, `p_mw`, `max_p_mw`, `min_p_mw`, `costs` |
| `line.csv` | 线路电气参数 | `from_bus`, `to_bus`, `r_ohm_per_km`, `x_ohm_per_km`, `max_i_ka` |
| `loads.csv` | 负荷节点数据 | `bus`, `p_mw`, `q_mvar`, `zone` |
| `shunts.csv` | 无功补偿设备 | `bus`, `q_mvar`, `max_q_mvar` |
| `Stations_Information.csv` | 变电站信息 | `name`, `voltage_level`, `capacity_mva` |
| `generated_loads_district_level_new.csv` | 时序负荷数据 | `timestamp`, `bus_id`, `p_mw`, `q_mvar` |

### 基准数据

- **IEEE 123节点系统** (`IEEE123base/`): 配电网基准测试系统
- **负荷样本数据** (`商业居民用电参考数据/`): Excel格式的典型负荷曲线

### 输出结果 (`res/`)

运行程序后自动生成的HTML可视化文件：
- `panyu_grid_visualization.html` - 电网拓扑结构
- `panyu_grid_pf_visualization.html` - 潮流计算结果
- `panyu_grid_opf_visualization.html` - 最优潮流结果
- `panyu_grid_gen_visualization.html` - 发电机状态

## 🧪 开发与测试

### 运行独立测试
```bash
# 1. 电网健康状态测试
python -c "from utils.test_grid_health import test_grid_health; import pandapower as pp; net = pp.create_empty_network(); test_grid_health(net, '测试')"

# 2. OPF结果验证测试
python -c "from utils.test_opf_health import test_opf_health; test_opf_health(net, pf_net, 'OPF测试')"

# 3. IEEE 118基准分析
python -c "from utils.ieee118_final_summary import analyze_ieee118; analyze_ieee118()"
```

### 结果可视化
运行程序后，在 `res/` 目录查看可视化结果：
- 🗺️ **电网拓扑**: `panyu_grid_visualization.html`
- ⚡ **潮流分布**: `panyu_grid_pf_visualization.html`
- 🎯 **OPF结果**: `panyu_grid_opf_visualization.html`
- 🔌 **发电机状态**: `panyu_grid_gen_visualization.html`

