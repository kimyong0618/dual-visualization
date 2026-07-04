# 番禺双网数据与预测接口说明

本文档保留自旧版 `DualNet_System` 中对番禺双网建模、数据源和预测接口有用的信息。旧版页面中的 LSTM 预测和新能源充电负荷转换均为占位实现，当前系统后续应以 Tri_Mamba 作为电网负荷预测主算法。

## 数据底座

`dual-network` 是项目的数据和建模基础，包含交通路网、电网模型、时序负荷和站点映射。

完整路网：

- `dual-network/路网/data/nodes.csv`：1360 个路网节点
- `dual-network/路网/data/edges.csv`：3898 条道路边
- `dual-network/路网/data/stations.csv`：1000 个充电站，字段为 `station_id, lat, lon, nums, edge`

小路网：

- `dual-network/小路网/data/nodes.csv`：165 个路网节点
- `dual-network/小路网/data/edges.csv`：538 条道路边
- `dual-network/小路网/data/stations.csv`：100 个充电站

电网：

- `dual-network/电网/panyu_data/buses.csv`：148 个 bus，含 `geo` 坐标、节点类型和 `original_bus_no`
- `dual-network/电网/panyu_data/line.csv`：152 条线路，可构造电网邻接矩阵
- `dual-network/电网/panyu_data/loads.csv`：147 个负荷节点
- `dual-network/电网/panyu_data/Stations_Information.csv`：147 条 station 到 bus 的映射
- `dual-network/电网/panyu_data/generated_loads_district_level_new.csv`：147 个 Bus 负荷列，15 分钟粒度，2023-06-01 至 2023-12-31，共 20544 个时间步

## 双网耦合关系

旧版系统和 `dual-network/readme.md` 中的核心约定是：

1. 路网 `stations.csv` 将充电站绑定到道路边 `edge`。
2. 电网 `Stations_Information.csv` 将站点/负荷绑定到电网 `bus_id`。
3. 电网 `buses.csv` 中的 `geo` 坐标可用于最近母线映射。
4. Tri_Mamba 的预测目标应是电网 Bus 级负荷，不是交通流。
5. 交通流、站点容量和充电需求可作为外生特征或调度解释因子。

推荐的数据流：

```text
路网状态 / 站点容量 / 场景扰动
    -> 影响充电需求
    -> 映射到电网 bus
    -> Tri_Mamba 预测 Bus 级负荷
    -> 聚合成区域趋势、短时预警、站点规划和实时调度建议
```

## Tri_Mamba 接入格式

Tri_Mamba 核心模型输入输出格式：

```python
X.shape = [samples, lookback_window, num_nodes, feature_dim]
y.shape = [samples, horizon, num_nodes]
adj.shape = [num_nodes, num_nodes]
```

番禺电网数据对应：

- `num_nodes = 147`
- `y` 来自 `generated_loads_district_level_new.csv` 的 `Bus_*` 负荷列
- `adj` 来自 `line.csv` 的 `from_bus / to_bus`
- `lookback_window = 12` 时，对应过去 3 小时，因为原始负荷粒度是 15 分钟

页面展示不应直接运行训练流程。更稳妥的做法是：

1. 离线训练或批量推理 Tri_Mamba。
2. 导出轻量预测结果和模型元数据。
3. Streamlit 页面读取结果文件，渲染长期趋势和短时预警。
4. 若后续接在线推理，使用单独 adapter 封装 `torch` 模型加载和 tensor 构造。

## 旧版占位逻辑

旧版 `DualNet_System` 的 page1 包含两个占位边界：

- `simulate_charging_queue_load`：用站点桩数、早晚高峰曲线和场景因子生成新能源充电负荷。
- `build_lstm_forecast_dataset`：手写 LSTM 样式的占位预测，主趋势仍依赖日前同刻基线。

这些逻辑只能作为页面接口参考，不能作为正式算法结论。后续正式实现应替换为：

- Tri_Mamba 电网负荷预测结果
- 真实或仿真的充电负荷转换模型
- pandapower 潮流/过载分析结果

## 可保留的旧版接口契约

页面和图表曾依赖以下结构，后续 Tri_Mamba adapter 可以沿用相近字段，减少 UI 改动。

充电负荷转换结果：

```text
hourly:
  时间
  到达车辆数
  完成充电车辆数
  排队车辆数
  新能源充电负荷 (MW)

station_summary:
  station_id
  nums
  edge
  nearest_bus_col
  nearest_bus_name
  nearest_bus_type
  峰值充电负荷 (MW)
  累计充电电量 (MWh)

bus_summary:
  nearest_bus_col
  nearest_bus_name
  nearest_bus_type
  映射站点数
  总充电桩数
  峰值充电负荷_MW
  累计充电电量_MWh
```

预测结果：

```text
时间
基础电网负荷 (MW)
新能源充电负荷 (MW)
实际负荷 (MW)
阶段
预测负荷 (MW)
日前同刻基线 (MW)
预测下界 (MW)
预测上界 (MW)
预测误差 (MW)
```

## 注意事项

- `dual-network/电网/panyu_data/generated_loads_district_level_new.csv` 是当前最适合训练 Tri_Mamba 的电网负荷数据。
- `dual-network/路网/data/edges_flows.csv` 在旧版说明中为全零，不能作为真实交通流训练目标。
- `dual-network/电网/番禺路网有关文件/key.json` 含高德 API key，不应迁移到展示系统或提交。
- `dual-network/电网/power_manager.py`、`panyu_grid_main.py` 等脚本有相对路径依赖，单独运行时需注意工作目录。
- `line_utis.py`、`creat_buses_from_csv`、`creat_shunts_from_csv` 等旧命名拼写虽然不规范，但在电网代码中是实际接口名。
