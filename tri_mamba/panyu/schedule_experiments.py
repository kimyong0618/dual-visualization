
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train.py"
MODEL_LIST = ["Tri_Mamba", "LSTM", "STGCN_LSTM", "DCRNN", "STAEformer", "STG_Mamba", "PST_Mamba"]
HORIZONS = [2, 4, 8, 96]
SEEDS = [42, 2026, 7]


@dataclass
class Task:
    model: str
    horizon: int
    seed: int
    lookback: int = 96
    epochs: int = 100
    patience: int = 10
    batch_size: int = 32
    smoke_limit: int = 0
    grad_accum_steps: int = 1
    phase: str = "main"

    @property
    def name(self) -> str:
        return f"{self.phase}_{self.model}_h{self.horizon}_s{self.seed}_l{self.lookback}"

    @property
    def is_heavy(self) -> bool:
        return self.model == "Tri_Mamba" or self.horizon >= 96


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Schedule Panyu forecasting experiments across GPUs")
    parser.add_argument("--run_root", type=Path, default=PROJECT_ROOT / "runs" / "panyu_forecast")
    parser.add_argument("--conda_env", default="base")
    parser.add_argument("--conda_bin", default="/var/conda/bin/conda")
    parser.add_argument("--gpu_ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--min_free_mb", type=int, default=40000)
    parser.add_argument("--poll_seconds", type=int, default=20)
    parser.add_argument("--mode", choices=["smoke", "main", "tri", "baseline", "ablation", "all"], default="all")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--max_tasks", type=int, default=0)
    parser.add_argument("--tri_min_free_mb", type=int, default=70000)
    parser.add_argument("--long_min_free_mb", type=int, default=55000)
    return parser.parse_args()


def query_gpus(gpu_ids: list[int]) -> dict[int, dict]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return {gpu: {"free_mb": 10**9, "util": 0} for gpu in gpu_ids}

    state = {}
    for line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        idx = int(parts[0])
        if idx in gpu_ids:
            state[idx] = {"free_mb": int(parts[1]), "util": int(parts[2])}
    return state


def make_tasks(mode: str) -> list[Task]:
    smoke = [Task(model=m, horizon=2, seed=42, epochs=2, patience=2, batch_size=(2 if m == "Tri_Mamba" else 8), smoke_limit=64, grad_accum_steps=(16 if m == "Tri_Mamba" else 1), phase="smoke") for m in MODEL_LIST]
    tri = [Task(model="Tri_Mamba", horizon=h, seed=s, batch_size=2, patience=(8 if h == 96 else 10), grad_accum_steps=16, phase="tri") for h in HORIZONS for s in SEEDS]
    baseline = [Task(model=m, horizon=h, seed=s, batch_size=(16 if h == 96 else 32), patience=(8 if h == 96 else 10), phase="baseline") for m in MODEL_LIST if m != "Tri_Mamba" for h in HORIZONS for s in SEEDS]
    ablation = [Task(model="Tri_Mamba", horizon=h, seed=42, lookback=12, batch_size=4, patience=(8 if h == 96 else 10), grad_accum_steps=8, phase="ablation") for h in HORIZONS]
    if mode == "smoke":
        return smoke
    if mode == "tri":
        return tri
    if mode == "baseline":
        return baseline
    if mode == "ablation":
        return ablation
    if mode == "main":
        return tri + baseline
    return smoke + tri + baseline + ablation


def build_command(args: argparse.Namespace, task: Task) -> list[str]:
    return [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--model_type",
        task.model,
        "--horizon",
        str(task.horizon),
        "--lookback_window",
        str(task.lookback),
        "--seed",
        str(task.seed),
        "--epochs",
        str(task.epochs),
        "--patience",
        str(task.patience),
        "--batch_size",
        str(task.batch_size),
        "--run_root",
        str(args.run_root),
        "--smoke_limit",
        str(task.smoke_limit),
        "--grad_accum_steps",
        str(task.grad_accum_steps),
    ]


def required_free_mb(args: argparse.Namespace, task: Task) -> int:
    if task.model == "Tri_Mamba":
        return args.tri_min_free_mb
    if task.horizon >= 96:
        return args.long_min_free_mb
    return args.min_free_mb


def can_launch(gpu: int, task: Task, active: dict[int, list[subprocess.Popen]], gpu_state: dict[int, dict], args: argparse.Namespace) -> bool:
    running = active.get(gpu, [])
    heavy_running = any(getattr(proc, "is_heavy", False) for proc in running)
    if gpu_state.get(gpu, {}).get("free_mb", 0) < required_free_mb(args, task):
        return False
    if task.is_heavy:
        return len(running) == 0
    if heavy_running:
        return False
    return len(running) < 2


def write_task_manifest(run_root: Path, tasks: list[Task]) -> None:
    path = run_root / "summary" / "task_manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["phase", "model", "horizon", "seed", "lookback", "epochs", "batch_size", "patience", "smoke_limit", "grad_accum_steps"])
        writer.writeheader()
        for task in tasks:
            writer.writerow(task.__dict__)


def main() -> None:
    args = parse_args()
    gpu_ids = [int(item) for item in args.gpu_ids.split(",") if item.strip()]
    tasks = make_tasks(args.mode)
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]
    write_task_manifest(args.run_root, tasks)

    if args.dry_run:
        for task in tasks:
            print(task)
        print(f"total_tasks={len(tasks)}")
        return

    log_dir = args.run_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = list(tasks)
    active: dict[int, list[subprocess.Popen]] = {gpu: [] for gpu in gpu_ids}
    failures = []

    while pending or any(active.values()):
        for gpu, procs in list(active.items()):
            alive = []
            for proc in procs:
                rc = proc.poll()
                if rc is None:
                    alive.append(proc)
                elif rc != 0:
                    failures.append((getattr(proc, "task_name", "unknown"), rc))
            active[gpu] = alive

        gpu_state = query_gpus(gpu_ids)
        launched = False
        for task in list(pending):
            candidate_gpus = sorted(gpu_ids, key=lambda gpu: gpu_state.get(gpu, {}).get("free_mb", 0), reverse=True)
            selected = None
            for gpu in candidate_gpus:
                if can_launch(gpu, task, active, gpu_state, args):
                    selected = gpu
                    break
            if selected is None:
                continue

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(selected)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            cmd = build_command(args, task)
            log_path = log_dir / f"{task.name}_gpu{selected}.log"
            log_file = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT, text=True)
            proc.task_name = task.name
            proc.is_heavy = task.is_heavy
            proc.log_file = log_file
            active[selected].append(proc)
            pending.remove(task)
            launched = True
            print(f"launched {task.name} on gpu{selected}; pending={len(pending)} log={log_path}", flush=True)

        if not launched:
            time.sleep(args.poll_seconds)

    if failures:
        print("failed tasks:", failures, file=sys.stderr)
        raise SystemExit(1)
    print("all scheduled tasks completed")


if __name__ == "__main__":
    main()
