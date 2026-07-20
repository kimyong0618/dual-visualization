# dual-visualization Agent Notes

## 项目定位

这是一个 Python + Streamlit 双网可视化系统。`app.py` 注册综合态势、能耗预测、站点规划和动态电价四个页面。当前发布分支只保留网页展示与 Tri_Mamba 推理运行代码，不包含模型训练、baseline、实验调度或数据生成工具。

综合态势页读取仓库内的番禺/小路网和 24 小时离线交通仿真。能耗预测页通过本机 FastAPI 服务现场运行 Tri_Mamba，支持内置负荷数据或上传 147 节点 CSV，并展示 30/60/120 分钟短时预测、30/60/90 天趋势、节点风险、城市负荷特征、电网拓扑和长期规划判定。

## 环境与启动

- 网页运行在 `conda dual`。
- 推理服务运行在 `conda base`。
- 完整运行依赖统一记录在 `requirements.txt`。

```bash
conda run -n base python tri_mamba/panyu/inference_service.py \
  --host 127.0.0.1 --port 8765

conda run -n dual streamlit run app.py \
  --server.address 0.0.0.0 --server.port 8503
```

推理服务默认选择空闲显存最多且至少有 10 GB 可用显存的 GPU。可通过 `TRI_MAMBA_DEVICE` 指定设备，通过 `FORECAST_SERVICE_URL` 修改网页调用地址。

## 运行时目录

- `app.py`：Streamlit 入口、页面注册和全局布局。
- `pages/`：四个业务页面，Page1 实现在 `energy_forecast.py`。
- `components/`：导航、指标卡、状态列表和 PyDeck 路网地图。
- `charts/`：预测、站点和动态电价图表。
- `data/road_networks/`：首页番禺路网和小路网。
- `data/generated_traffic/`：首页 24 小时离线交通仿真。
- `data/panyu_grid/`：Page1 使用的负荷 CSV、147 节点和 151 条线路。
- `models/tri_mamba_panyu/`：H=2/4/8/96 checkpoint 与模型 manifest。
- `tri_mamba/forecasting/models/tri_mamba.py`：唯一保留的预测模型实现。
- `tri_mamba/panyu/`：运行时数据准备、模型构建、推理和 FastAPI 服务。
- `services/forecast_client.py`：Streamlit 调用推理服务的 HTTP 客户端。
- `runtime/page1_runs/`：每次预测的运行产物，不提交 Git。

## Page1 数据流

1. 页面读取 `/health` 和 `/metadata` 确认模型服务状态。
2. 内置模式选择预测起点；上传模式校验最新 96 行、15 分钟间隔和 147 个 Bus 字段。
3. 点击按钮向 `POST /jobs` 提交任务，并轮询 `GET /jobs/{run_id}`。
4. H=2/4/8 checkpoint 生成短时预测；H=96 checkpoint 按天递归生成长期趋势。
5. 每个模型窗口在递归前执行 `0 MW` 非负物理边界。
6. 页面展示预测前后曲线、城市特征、节点榜、电网拓扑和区域规划判定矩阵。
7. 结果与输入文件、预测起点和长短期窗口绑定，配置变化时旧结果失效。

## 关键口径

- 原始负荷时间粒度：15 分钟。
- 输入窗口：过去 96 个时点，即 24 小时。
- 短时高负荷参考：训练时段节点负荷 95% 分位。
- 持续高负荷：长期推演中至少 5% 时点超过高负荷参考。
- 重点校核片区：长期增长率达到 8%，或持续高负荷节点占比达到 25%。
- Page1 预测目标仅为电网节点有功负荷，不预测交通流。

## 修改边界

- 不重新引入训练框架或其他预测算法；发布运行时只允许构建 Tri_Mamba。
- 不提交 `runtime/`、`runs/`、日志、缓存、编辑器配置或本地密钥。
- 修改 Page1 返回字段时同步检查 `inference.py`、`energy_forecast.py`、`forecast_charts.py` 和在线推理文档。
- 修改固定格式图表或页面布局后，使用桌面和移动端浏览器截图检查溢出与遮挡。
- 不删除 `data/panyu_grid/`、`models/tri_mamba_panyu/`、路网 CSV 或离线交通仿真，它们都是网页运行依赖。
