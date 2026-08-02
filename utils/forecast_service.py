from __future__ import annotations

"""Auto-start the Tri-Mamba inference service as a background subprocess.

Usage (called once at app startup):
    from utils.forecast_service import ensure_forecast_service
    ensure_forecast_service()

The subprocess handle is kept at module level so it persists across Streamlit
reruns without being restarted. atexit cleans it up when the main process exits.
"""

import atexit
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

# ── 配置 ────────────────────────────────────────────────────────────────────
SERVICE_HOST = "127.0.0.1"
SERVICE_PORT = 8765
SERVICE_URL = f"http://{SERVICE_HOST}:{SERVICE_PORT}"
ROOT_DIR = Path(__file__).resolve().parents[1]

# ── 模块级进程句柄（持久化，跨 Streamlit rerun）───────────────────────────
_proc: subprocess.Popen | None = None  # type: ignore[type-arg]


# ── 内部工具 ─────────────────────────────────────────────────────────────────

def _is_running() -> bool:
    """检查服务是否已在监听（包括外部独立启动的情况）."""
    try:
        r = requests.get(f"{SERVICE_URL}/health", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def _cleanup() -> None:
    """atexit 回调：主进程退出时终止子进程."""
    global _proc
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _proc.kill()
    _proc = None


# ── 公开 API ──────────────────────────────────────────────────────────────────

def ensure_forecast_service(*, wait_secs: float = 15.0) -> bool:
    """确保推理服务正在运行。

    - 若已运行（外部手动启动或上次调用已启动），立即返回 True。
    - 否则以子进程方式启动 tri_mamba.panyu.inference_service，
      等待最多 wait_secs 秒直到 /health 可达。

    Returns
    -------
    bool
        True  — 服务就绪；
        False — 超时未就绪（模型加载慢或依赖缺失）。
    """
    global _proc

    # 已在运行（本次或之前启动）
    if _is_running():
        return True

    # 子进程已存在但意外退出，清除句柄
    if _proc is not None and _proc.poll() is not None:
        _proc = None

    # 启动子进程
    if _proc is None:
        env = os.environ.copy()
        # 无 GPU 时回退到 CPU（inference.py choose_device 已支持此标志）
        env.setdefault("TRI_MAMBA_ALLOW_CPU", "1")
        _proc = subprocess.Popen(
            [
                sys.executable,
                "-m", "tri_mamba.panyu.inference_service",
                "--host", SERVICE_HOST,
                "--port", str(SERVICE_PORT),
            ],
            cwd=str(ROOT_DIR),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(_cleanup)

    # 等待就绪
    deadline = time.monotonic() + wait_secs
    while time.monotonic() < deadline:
        if _is_running():
            return True
        time.sleep(0.4)

    return False


def service_status() -> dict:
    """返回服务状态字典，供 UI 展示。
    无论服务是否就绪都不抛出异常。
    """
    try:
        r = requests.get(f"{SERVICE_URL}/health", timeout=2.0)
        return r.json()
    except Exception as exc:
        return {"status": "offline", "error": str(exc)}
