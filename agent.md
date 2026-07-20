# dual-visualization Agent Notes

## 项目定位

这是一个基于 Python + Streamlit 的“双网平衡低碳交通智能调度平台”可视化大屏原型。应用以 `app.py` 为入口，使用顶部标题和四个标签页展示综合态势、能耗预测、站点规划、动态电价四类业务页面。

当前项目的首页支持番禺路网和小路网切换，读取离线生成的 24 小时交通仿真数据，并用 PyDeck 地图展示道路负载、充电站占用和实时指标。能耗预测页已接入 Tri_Mamba 在线推理服务，支持内置数据时间选择、上传 147 节点负荷数据、30/60/120 分钟短时预测和 30/60/90 天趋势推演，并展示预测前后对比、电网拓扑、高负荷节点变化、城市负荷特征和业务联动建议。站点规划和动态电价页面仍以展示框架为主。

## 运行方式

```bash
pip install -r requirements.txt
streamlit run app.py
```

Page1 在线推理需要另行在 `conda base` 启动：

```bash
conda run -n base python tri_mamba/panyu/inference_service.py
```

主要依赖见 `requirements.txt`：`dual` 环境使用 `streamlit`、`plotly`、`pandas`、`numpy`、`networkx` 等网页依赖，`base` 环境使用 `torch`、`fastapi`、`uvicorn`、`einops` 和 `pydantic` 运行 Tri_Mamba 推理服务。

注意：`app.py` 的首页默认调用 `data/generated_traffic/{network}_10000_24h_seed42` 下的离线仿真结果。如果这些 CSV 缺失，首页会因为 `load_network_simulation()` 找不到数据而失败。

## 目录结构

- `app.py`：Streamlit 入口。设置页面配置，加载全局 CSS，渲染 header、tabs、footer。
- `pages/`：四个业务页面。
  - `overview.py`：综合态势首页，包含路网选择、24 小时播放控制、PyDeck 地图、左右指标面板。
  - `energy_forecast.py`：电网负荷与时空趋势预测页，通过按钮调用 Tri_Mamba 服务并展示本次运行结果。
  - `station_planning.py`：充电站选址与容量优化页，当前使用占位指标和占位图。
  - `dynamic_pricing.py`：动态电价页，当前使用占位指标和占位图。
- `components/`：通用 UI 组件。
  - `header.py`：全局 CSS 加载和顶部标题。
  - `navigation.py`：四个 Streamlit tabs。
  - `map_component.py`：路网地图渲染，包含 PyDeck 实时地图和 Plotly 路网地图两套实现。
  - `traffic_panel.py`：首页道路实时信息、车流分布、Top 道路图表。
  - `metric_card.py`、`panel.py`、`status_badge.py`、`footer.py`：指标卡、区块标题、状态列表等基础组件。
- `charts/`：任务页图表入口。目前大多封装 `components/chart_component.py` 中的占位线图、柱图、仪表盘。
- `data/`：页面数据、路网数据和交通仿真数据。
- `utils/`：路径计算、session 默认值、主题常量和小工具。
- `assets/`：全局 CSS、地图边界、OSM 道路、logo、交通帧图片和 GIF。
- `tools_*.py`：离线数据和资源生成脚本。

## 页面与数据流

`app.py` 通过 `PAGE_RENDERERS` 依次注册四个页面，然后 `render_navigation_tabs()` 返回 tabs，每个 tab 内调用对应页面的 `render()`。

首页数据流：

1. `overview.render()` 通过 `get_network_options()` 读取可用路网。
2. 用户选择 `road` 或 `small_road`。
3. `load_road_network(network_key)` 从 `data/road_networks/{network}/nodes.csv`、`edges.csv`、`stations.csv` 读取拓扑。
4. `build_network_simulation(network_key)` 读取 `data/generated_traffic/{network}_10000_24h_seed42` 下的 `edge_metrics.csv`、`station_metrics.csv`、`summary.csv`。
5. `get_hour_snapshot(simulation, selected_hour)` 抽取当前小时道路、站点、摘要和道路车流直方图。
6. `render_pydeck_traffic_map()` 使用道路负载和站点占用渲染中间地图；左右面板使用同一快照渲染指标。

播放逻辑在 `pages/overview.py` 中实现。播放开启时只有中间地图通过 `@st.fragment(run_every=1.0)` 每秒刷新，左侧和右侧面板保持播放开始时的小时数据，并显示冻结提示。

## 数据规模与口径

路网配置位于 `data/road_network_loader.py`：

- `road`：标签为“番禺路网”，CSV 行数约为 1360 个节点、3898 条边、1000 个站点。
- `small_road`：标签为“小路网”，CSV 行数约为 165 个节点、538 条边、100 个站点。

离线仿真配置：

- 数据目录：`data/generated_traffic/road_10000_24h_seed42` 和 `data/generated_traffic/small_road_10000_24h_seed42`。
- `metadata.json`：`vehicle_count=10000`、`hours=24`、`seed=42`、`charging_probability=0.2`。
- `edge_metrics.csv`：每小时每条边一行，包含 `vehicle_count`、`charging_vehicle_count`、`length_km`、`load_level`。
- `station_metrics.csv`：每小时每个站点一行，包含站点车辆、充电车辆和占用率。
- `summary.csv`：24 行小时摘要，包含活跃车辆、充电车辆、最繁忙道路和最繁忙站点。

## 离线脚本

- `tools_generate_traffic_simulation.py`：对 `road` 和 `small_road` 生成 24 小时交通仿真 CSV。底层逻辑在 `data/traffic_simulation.py`。
- `tools_generate_traffic_frames.py`：基于路网和仿真结果生成 `assets/traffic_frames` 下的 24 张 PNG 和一个 24 小时 GIF。
- `tools_download_osm_panyu.py`：根据 `assets/panyu_boundary.json` 计算 bbox，通过 Overpass API 下载番禺道路并写入 `assets/panyu_osm_roads.geojson`。该脚本需要联网。

## 样式与 UI 约定

全局样式在 `assets/style.css`，由 `components/header.py` 的 `load_global_style()` 注入。当前视觉是深蓝科技大屏风格，包含：

- 自定义 Streamlit tabs、radio、button、slider、progress 样式。
- 指标卡的 live 动画和 shimmer。
- Plotly 图、Streamlit border container 的统一边框、背景和发光效果。
- 播放时左右面板冻结提示 `.freeze-overlay`。

组件大量使用 `st.markdown(..., unsafe_allow_html=True)` 输出 HTML，因此修改文案或 DOM 结构时要同步检查 CSS 选择器。

## 关键实现细节

- `components/map_component.py` 既有 `render_pydeck_traffic_map()`，也有 `render_road_network_map()`。当前首页使用 PyDeck 版本；Plotly 版本仍保留，可用于无底图或自定义坐标图场景。
- PyDeck 底图使用 Carto `dark-matter-nolabels` 样式 URL。离线或网络受限环境下，道路和站点 layer 仍由本地数据构建，但底图瓦片可能加载不完整。
- 交通仿真通过 NetworkX 最短路径分配 OD 车辆，按早晚高峰权重分布到 24 小时。
- `utils/pathfinding.py` 中 `_edge_aliases()` 会同时处理正负 edge id，站点和道路匹配依赖这个别名逻辑。
- `data/traffic_simulation.py` 的 `build_network_simulation()` 当前只加载离线数据，不自动生成。若要现场生成，需要显式调用 `generate_network_simulation()` 和 `write_network_simulation()`。
- `utils/session_state.py` 里保留了 `active_page` 默认值，但当前导航已改为 `st.tabs`，这个状态暂时没有实际驱动页面切换。

## 已知状态与后续扩展点

- README 描述的是系统雏形，和代码一致：首页较完整，任务 1/2/3 页面还未接入真实业务算法。
- `charts/overview_charts.py` 目前没有被页面引用，可能是早期首页图表残留。
- `components/chart_component.py` 的仪表盘默认 `value=0`，各任务指标中大量 `value="--"`，后续应接入真实数据源或 mock 数据生成器。
- 仓库里存在 `__pycache__` 文件和 `.claude/settings.local.json`，`.gitignore` 目前只写了 `需求文档.md`，如需整理仓库可考虑补充 Python/Streamlit 常见忽略项。
- `streamlit-option-menu`、`streamlit-echarts`、`pyecharts`、`shapely` 等依赖目前未在现有代码中明显使用，可能来自早期方案或为后续预留。

## 修改建议

后续 agent 修改本项目时建议遵循这些边界：

1. 新增页面优先放在 `pages/`，并在 `app.py` 的 `PAGE_RENDERERS` 和 `components/navigation.py` 的标签配置中同步注册。
2. 新增可复用 UI 优先放在 `components/`，图表入口放在 `charts/`，数据读取或 mock 逻辑放在 `data/`。
3. 首页仿真数据格式变更时，必须同时检查 `data/traffic_simulation.py`、`components/map_component.py`、`components/traffic_panel.py`。
4. 修改播放逻辑时，注意 `st.fragment` 和 `st.session_state` 的小时递增行为，避免导致整页每秒刷新。
5. 修改 CSS 时在桌面宽屏和窄屏都检查标题、tabs、指标卡、地图区域是否溢出。
