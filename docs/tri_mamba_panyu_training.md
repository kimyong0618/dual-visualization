# Tri_Mamba 番禺电网负荷训练说明

本训练流程使用 `conda base`，网页系统开发和运行继续使用 `conda dual`。

## 训练入口

单任务训练：

```bash
/var/conda/bin/conda run -n base python tri_mamba/panyu/train.py \
  --model_type Tri_Mamba \
  --horizon 2 \
  --lookback_window 96 \
  --seed 42 \
  --epochs 100 \
  --batch_size 32
```

H=96 会自动把默认 `batch_size=32` 调整为 `16`，把默认 `patience=10` 调整为 `8`。Tri_Mamba 在 `lookback=96, N=147` 下显存占用较高，调度器会使用 `batch_size=2, grad_accum_steps=16` 并单卡独占。

## 多卡调度

冒烟测试：

```bash
/var/conda/bin/conda run -n base python tri_mamba/panyu/schedule_experiments.py --mode smoke
```

查看任务队列，不启动训练：

```bash
/var/conda/bin/conda run -n base python tri_mamba/panyu/schedule_experiments.py --mode all --dry_run
```

启动完整计划：

```bash
/var/conda/bin/conda run -n base python tri_mamba/panyu/schedule_experiments.py --mode all
```

仅训练 Tri_Mamba 主实验：

```bash
/var/conda/bin/conda run -n base python tri_mamba/panyu/schedule_experiments.py --mode tri
```

仅训练 baseline：

```bash
/var/conda/bin/conda run -n base python tri_mamba/panyu/schedule_experiments.py --mode baseline
```

## 模型列表

本轮包含：

```text
Tri_Mamba
LSTM
STGCN_LSTM
DCRNN
STAEformer
STG_Mamba
PST_Mamba
```

按要求不包含 `GG_Mamba`。

## 输出

每个 run 输出到：

```text
runs/panyu_forecast/{model}/h{H}/seed{seed}/lookback{lookback}/
  config.json
  config.yaml
  forecasting_model.pth
  metrics.csv
  final_metrics.json
  predictions_test.npz
  prediction_samples.csv
```

汇总文件：

```text
runs/panyu_forecast/summary/all_experiments_results.csv
runs/panyu_forecast/summary/task_manifest.csv
```

## 导出页面 artifact

训练完成后运行：

```bash
/var/conda/bin/conda run -n base python tri_mamba/panyu/export_artifacts.py
```

导出文件：

```text
data/tri_mamba_artifacts/model_metadata.json
data/tri_mamba_artifacts/short_term_forecast.csv
data/tri_mamba_artifacts/long_term_forecast.csv
data/tri_mamba_artifacts/region_summary.csv
data/tri_mamba_artifacts/city_points.csv
data/tri_mamba_artifacts/bus_risk_rank.csv
data/tri_mamba_artifacts/road_risk_rank.csv
```

页面会优先读取这些 artifact。若 artifact 不存在或不完整，页面自动回退到当前演示生成逻辑。
