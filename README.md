# 双网平衡低碳交通智能调度平台

面向番禺路网与电网的 Streamlit 可视化系统。综合态势页展示离线交通仿真，能耗预测页通过独立推理服务现场运行 Tri_Mamba，生成短时负荷预测、长期趋势、147 节点电网拓扑和业务联动建议。

## 运行环境

- `conda dual`：Streamlit 网页。
- `conda base`：PyTorch、FastAPI 和 Tri_Mamba GPU 推理。

全部运行依赖记录在 `requirements.txt`。在新环境中可执行：

```bash
conda run -n dual pip install -r requirements.txt
conda run -n base pip install -r requirements.txt
```

## 启动

先启动推理服务：

```bash
conda run -n base python tri_mamba/panyu/inference_service.py \
  --host 127.0.0.1 \
  --port 8765
```

再启动网页：

```bash
conda run -n dual streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port 8503
```

打开 `http://localhost:8503`。推理服务默认使用空闲显存最多且至少有 10 GB 可用显存的 GPU，可通过 `TRI_MAMBA_DEVICE=cuda:7` 显式指定。

## 发布目录

```text
app.py                         Streamlit 入口
pages/                         四个业务页面
components/                    页面组件
charts/                        页面图表
data/generated_traffic/        首页离线交通仿真
data/road_networks/            首页路网与站点
data/panyu_grid/               Page1 番禺负荷、节点与线路
models/tri_mamba_panyu/        四个部署 checkpoint 与 manifest
tri_mamba/forecasting/models/  Tri_Mamba 运行时模型
tri_mamba/panyu/               数据加载与在线推理服务
services/                      Streamlit 到推理服务的 HTTP 客户端
```

训练代码、baseline、训练日志和页面运行产物不包含在发布分支中。每次预测生成的文件位于 `runtime/page1_runs/`，该目录已加入 `.gitignore`。

更多接口与数据格式说明见 `docs/tri_mamba_online_inference.md`。
