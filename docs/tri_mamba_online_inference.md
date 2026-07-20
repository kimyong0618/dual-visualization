# Tri_Mamba Page1 在线推理

Page1 使用两个独立环境：

- Streamlit 页面运行在 `conda dual`。
- Tri_Mamba 推理服务运行在 `conda base`。

页面通过本机 HTTP 调用推理服务。算法不可用时，Page1 显示离线状态，不回退到模拟预测结果。
两个环境使用的网页和推理依赖统一记录在 `requirements.txt`，文件内按运行环境分段标注。

## 启动

启动推理服务：

```bash
conda run -n base python tri_mamba/panyu/inference_service.py \
  --host 127.0.0.1 \
  --port 8765
```

启动页面：

```bash
conda run -n dual streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port 8503
```

默认服务地址为 `http://127.0.0.1:8765`。可通过 `FORECAST_SERVICE_URL` 修改页面调用地址。

推理服务启动时自动选择空闲显存最多且至少有 10 GB 可用显存的 GPU。也可以显式指定：

```bash
TRI_MAMBA_DEVICE=cuda:7 conda run -n base \
  python tri_mamba/panyu/inference_service.py
```

服务必须保持单 worker，避免多个进程重复占用 GPU 显存。

## 页面运行模式

内置数据：

- 运行数据位于 `data/panyu_grid/`，包含负荷、节点和线路文件。
- 选择番禺负荷数据中的预测起点。
- 模型只读取预测起点之前的 96 个时间点。
- 预测起点之后的数据不参与计算和页面展示。

上传数据：

- CSV 必须包含 `Time` 和部署模型要求的 147 个 `Bus_*` 字段。
- 最新 96 行必须连续且间隔为 15 分钟。

两种模式都会现场运行 Tri_Mamba，并展示：

- 过去 24 小时负荷与未来预测结果的前后对比。
- 147 个节点及线路组成的电网拓扑负荷图。
- 高负荷节点风险榜与节点负荷变化榜。
- 城市峰值、峰谷差、最大爬坡率和预测能耗等负荷特征。
- 长期站点规划建议与短时实时调度预警。

短时高负荷以节点预测值达到训练集 95% 分位参考线判定；长期规划中的持续高负荷节点还需在推演区间内至少 5% 的时点达到该参考线。
模型输出在进入下一轮长期递归前执行 `0 MW` 非负边界约束。重点校核片区由“长期增长率达到 8%”或“持续高负荷节点占比达到 25%”任一条件触发。

页面结果与本次输入数据、预测起点和长短期窗口绑定。修改任一配置或新任务执行失败后，不继续展示上一次运行结果。

## 模型窗口

- 30 分钟使用 H=2 checkpoint。
- 60 分钟使用 H=4 checkpoint。
- 120 分钟使用 H=8 checkpoint。
- 30/60/90 天趋势使用 H=96 checkpoint 按天递归。

部署模型及训练指标位于 `models/tri_mamba_panyu/model_manifest.json`。推理服务启动时校验 checkpoint SHA256。

## 运行产物

每次点击运行都会生成新的目录：

```text
runtime/page1_runs/{run_id}/
  input_window.csv
  short_prediction.csv
  short_bus_rank.csv
  short_bus_change_rank.csv
  long_prediction.npz
  long_region_trend.csv
  long_region_summary.csv
  planning_recommendations.csv
  long_bus_summary.csv
  request.json
  run_manifest.json
  result.json
```

`runtime/` 不提交到 Git。页面通过 `run_id` 显示本次运行结果和运行凭证。

## 健康检查

```bash
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/metadata
```

模型推理接口：

```text
POST /jobs
GET  /jobs/{run_id}
```
