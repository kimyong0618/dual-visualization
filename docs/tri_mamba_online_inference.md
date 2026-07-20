# Tri_Mamba Page1 在线推理

Page1 使用两个独立环境：

- Streamlit 页面运行在 `conda dual`。
- Tri_Mamba 推理服务运行在 `conda base`。

页面通过本机 HTTP 调用推理服务。算法不可用时，Page1 显示离线状态，不回退到模拟预测结果。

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

历史回放：

- 选择番禺负荷数据中的预测起点。
- 模型只读取预测起点之前的 96 个时间点。
- 若未来真实值存在，现场计算 MAE、RMSE、MAPE 和 WMAPE。

上传数据：

- CSV 必须包含 `Time` 和部署模型要求的 147 个 `Bus_*` 字段。
- 最新 96 行必须连续且间隔为 15 分钟。
- 上传模式没有未来真实值，因此不计算回放误差。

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
  long_prediction.npz
  long_region_trend.csv
  long_region_summary.csv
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
