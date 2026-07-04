
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import PanyuDataConfig, PanyuSequenceDataset, describe_prepared_data, prepare_panyu_data, unscale_targets
from models import PANYU_MODEL_CHOICES, build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs" / "panyu_forecast"
SUMMARY_DIR = DEFAULT_RUN_ROOT / "summary"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Panyu grid load forecasting")
    parser.add_argument("--model_type", choices=PANYU_MODEL_CHOICES, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--lookback_window", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run_root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_layer", type=int, default=3)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--rnn_units", type=int, default=64)
    parser.add_argument("--num_rnn_layers", type=int, default=2)
    parser.add_argument("--gcn_hidden_dim", type=int, default=64)
    parser.add_argument("--gcn_K", type=int, default=3)
    parser.add_argument("--feed_forward_dim", type=int, default=256)
    parser.add_argument("--adaptive_embedding_dim", type=int, default=8)
    parser.add_argument("--smoke_limit", type=int, default=0, help="Limit train/val/test sequence count for quick smoke runs.")
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="Gradient accumulation steps for memory-heavy models.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_device(value: str) -> torch.device:
    if value == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if value.startswith("cuda") and torch.cuda.is_available():
        return torch.device(value)
    return torch.device("cpu")


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def model_forward(model_type: str, model, batch_x, batch_y=None):
    if model_type == "DCRNN":
        return model(batch_x, batch_y)
    return model(batch_x)


def run_epoch(model_type: str, model, loader, optimizer, criterion, device: torch.device, train: bool, grad_accum_steps: int = 1) -> float:
    model.train(train)
    total_loss = 0.0
    total_batches = 0
    accum_steps = max(int(grad_accum_steps), 1)
    if train:
        optimizer.zero_grad(set_to_none=True)
    for batch_idx, (batch_x, batch_y) in enumerate(loader, start=1):
        batch_x = batch_x.to(device, non_blocking=True).float()
        batch_y = batch_y.to(device, non_blocking=True).float()
        with torch.set_grad_enabled(train):
            pred = model_forward(model_type, model, batch_x, batch_y)
            loss = criterion(pred, batch_y)
            if train:
                (loss / accum_steps).backward()
                if batch_idx % accum_steps == 0 or batch_idx == len(loader):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu())
        total_batches += 1
    return total_loss / max(total_batches, 1)


def compute_metrics(pred_raw: np.ndarray, true_raw: np.ndarray) -> dict:
    error = pred_raw - true_raw
    abs_error = np.abs(error)
    sq_error = error ** 2
    safe_true = np.where(np.abs(true_raw) < 1e-3, np.nan, true_raw)
    metrics = {
        "Overall_MAE": float(np.nanmean(abs_error)),
        "Overall_RMSE": float(np.sqrt(np.nanmean(sq_error))),
        "Overall_MAPE": float(np.nanmean(np.abs(error / safe_true)) * 100),
        "Overall_WMAPE": float(np.nansum(abs_error) / max(np.nansum(np.abs(true_raw)), 1e-6) * 100),
    }
    pred_city = pred_raw.sum(axis=2)
    true_city = true_raw.sum(axis=2)
    metrics["Peak_Error"] = float(abs(np.nanmax(pred_city) - np.nanmax(true_city)))
    for step in range(pred_raw.shape[1]):
        step_pred = pred_raw[:, step, :]
        step_true = true_raw[:, step, :]
        step_error = step_pred - step_true
        step_safe = np.where(np.abs(step_true) < 1e-3, np.nan, step_true)
        metrics[f"MAE_t+{step + 1}"] = float(np.nanmean(np.abs(step_error)))
        metrics[f"RMSE_t+{step + 1}"] = float(np.sqrt(np.nanmean(step_error ** 2)))
        metrics[f"MAPE_t+{step + 1}"] = float(np.nanmean(np.abs(step_error / step_safe)) * 100)
    return metrics


def evaluate(model_type: str, model, loader, data, device: torch.device):
    model.eval()
    preds_scaled = []
    targets_scaled = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True).float()
            batch_y = batch_y.to(device, non_blocking=True).float()
            pred = model_forward(model_type, model, batch_x, batch_y)
            preds_scaled.append(pred.detach().cpu().numpy())
            targets_scaled.append(batch_y.detach().cpu().numpy())
    pred_scaled = np.concatenate(preds_scaled, axis=0)
    true_scaled = np.concatenate(targets_scaled, axis=0)
    pred_raw = unscale_targets(pred_scaled, data)
    true_raw = unscale_targets(true_scaled, data)
    return pred_raw.astype(np.float32), true_raw.astype(np.float32), compute_metrics(pred_raw, true_raw)


def write_csv_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def write_prediction_samples(path: Path, pred_raw: np.ndarray, true_raw: np.ndarray, data, max_rows: int = 200) -> None:
    rows = []
    city_pred = pred_raw.sum(axis=2)
    city_true = true_raw.sum(axis=2)
    for sample_idx in range(min(max_rows, pred_raw.shape[0])):
        start = int(data.test_indices[sample_idx])
        for step in range(pred_raw.shape[1]):
            ts = data.times.iloc[start + data_description["lookback_window"] + step]
            rows.append({
                "sample": sample_idx,
                "step": step + 1,
                "time": ts,
                "city_pred_mw": float(city_pred[sample_idx, step]),
                "city_true_mw": float(city_true[sample_idx, step]),
                "city_abs_error_mw": float(abs(city_pred[sample_idx, step] - city_true[sample_idx, step])),
            })
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    if args.horizon == 96 and args.batch_size == 32:
        args.batch_size = 16
    if args.horizon == 96 and args.patience == 10:
        args.patience = 8

    run_dir = args.run_root / args.model_type / f"h{args.horizon}" / f"seed{args.seed}" / f"lookback{args.lookback_window}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = PanyuDataConfig(lookback_window=args.lookback_window, horizon=args.horizon)
    data = prepare_panyu_data(config)

    train_indices = data.train_indices[:args.smoke_limit] if args.smoke_limit else data.train_indices
    val_indices = data.val_indices[:max(args.smoke_limit // 4, 1)] if args.smoke_limit else data.val_indices
    test_indices = data.test_indices[:max(args.smoke_limit // 4, 1)] if args.smoke_limit else data.test_indices

    global data_description
    data_description = describe_prepared_data(data, args.lookback_window, args.horizon)
    data_description.update({
        "model_type": args.model_type,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "device": str(device),
        "smoke_limit": args.smoke_limit,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_train_sequences": int(len(train_indices)),
        "effective_val_sequences": int(len(val_indices)),
        "effective_test_sequences": int(len(test_indices)),
    })
    (run_dir / "config.json").write_text(json.dumps(data_description, ensure_ascii=False, indent=2), encoding="utf-8")
    yaml_lines = []
    for key, value in data_description.items():
        if isinstance(value, list):
            yaml_lines.append(f"{key}:")
            yaml_lines.extend([f"  - {item}" for item in value])
        else:
            yaml_lines.append(f"{key}: {value}")
    (run_dir / "config.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    train_ds = PanyuSequenceDataset(data, train_indices, args.lookback_window, args.horizon)
    val_ds = PanyuSequenceDataset(data, val_indices, args.lookback_window, args.horizon)
    test_ds = PanyuSequenceDataset(data, test_indices, args.lookback_window, args.horizon)
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers)
    test_loader = make_loader(test_ds, args.batch_size, False, args.num_workers)

    adj = torch.from_numpy(data.adj_matrix).float()
    model = build_model(
        args.model_type,
        num_nodes=len(data.bus_cols),
        input_dim=data.features.shape[-1],
        horizon=args.horizon,
        lookback_window=args.lookback_window,
        adj_matrix=adj,
        device=device,
        d_model=args.d_model,
        n_layer=args.n_layer,
        d_state=args.d_state,
        num_heads=args.num_heads,
        rnn_units=args.rnn_units,
        num_rnn_layers=args.num_rnn_layers,
        gcn_hidden_dim=args.gcn_hidden_dim,
        gcn_K=args.gcn_K,
        feed_forward_dim=args.feed_forward_dim,
        adaptive_embedding_dim=args.adaptive_embedding_dim,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    train_start = time.time()
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(args.model_type, model, train_loader, optimizer, criterion, device, train=True, grad_accum_steps=args.grad_accum_steps)
        val_loss = run_epoch(args.model_type, model, val_loader, optimizer, criterion, device, train=False)
        history_rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"{args.model_type} h={args.horizon} seed={args.seed} epoch={epoch} train={train_loss:.6f} val={val_loss:.6f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), run_dir / "forecasting_model.pth")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                break

    if (run_dir / "forecasting_model.pth").exists():
        model.load_state_dict(torch.load(run_dir / "forecasting_model.pth", map_location=device))

    pred_raw, true_raw, metrics = evaluate(args.model_type, model, test_loader, data, device)
    train_time = time.time() - train_start
    metrics.update({
        "model": args.model_type,
        "horizon": args.horizon,
        "lookback_window": args.lookback_window,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "train_time_sec": train_time,
        "checkpoint_path": str(run_dir / "forecasting_model.pth"),
        "run_dir": str(run_dir),
    })

    import pandas as pd
    pd.DataFrame(history_rows).to_csv(run_dir / "metrics.csv", index=False)
    np.savez_compressed(
        run_dir / "predictions_test.npz",
        pred=pred_raw,
        true=true_raw,
        bus_cols=np.array(data.bus_cols),
        test_indices=test_indices,
        target_mean=data.target_mean,
        target_std=data.target_std,
    )
    write_prediction_samples(run_dir / "prediction_samples.csv", pred_raw, true_raw, data)
    (run_dir / "final_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_path = args.run_root / "summary" / "all_experiments_results.csv"
    write_csv_row(summary_path, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
