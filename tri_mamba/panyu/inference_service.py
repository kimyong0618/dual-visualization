from __future__ import annotations

import argparse
import threading
import uuid
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from .inference import TriMambaPredictor
except ImportError:
    from inference import TriMambaPredictor


class ForecastJobRequest(BaseModel):
    mode: Literal["historical", "upload"] = "historical"
    origin: str | None = None
    short_horizon_minutes: int = Field(default=60)
    long_horizon_days: int = Field(default=30)
    input_times: list[str] | None = None
    input_loads: list[list[float]] | None = None


executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tri-mamba")
jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.Lock()
predictor: TriMambaPredictor | None = None
startup_error: str | None = None


def initialize_predictor() -> None:
    global predictor, startup_error
    if predictor is not None:
        return
    try:
        predictor = TriMambaPredictor()
        startup_error = None
    except Exception as exc:
        startup_error = str(exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_predictor()
    yield


app = FastAPI(
    title="Panyu Tri_Mamba Forecast Service",
    version="1.0",
    lifespan=lifespan,
)


def update_job(run_id: str, **updates: Any) -> None:
    with jobs_lock:
        jobs[run_id].update(updates)


def execute_job(run_id: str, payload: dict[str, Any]) -> None:
    if predictor is None:
        update_job(run_id, status="failed", message=startup_error or "Predictor is unavailable")
        return

    def progress(value: int, message: str) -> None:
        update_job(run_id, progress=int(value), message=message)

    try:
        update_job(run_id, status="running", progress=1, message="任务已开始")
        result = predictor.run(run_id, payload, progress)
        update_job(
            run_id,
            status="completed",
            progress=100,
            message="预测完成",
            result=result,
        )
    except Exception as exc:
        update_job(run_id, status="failed", message=str(exc))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy" if predictor is not None else "unavailable",
        "model": predictor.manifest["model"] if predictor is not None else None,
        "version": predictor.manifest["version"] if predictor is not None else None,
        "device": str(predictor.device) if predictor is not None else None,
        "error": startup_error,
    }


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    if predictor is None:
        raise HTTPException(status_code=503, detail=startup_error or "Predictor is unavailable")
    return predictor.metadata()


@app.post("/jobs")
def create_job(request: ForecastJobRequest) -> dict[str, str]:
    if predictor is None:
        raise HTTPException(status_code=503, detail=startup_error or "Predictor is unavailable")
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    if payload["mode"] == "historical" and not payload.get("origin"):
        raise HTTPException(status_code=422, detail="origin is required for historical mode")
    if payload["mode"] == "upload" and not payload.get("input_loads"):
        raise HTTPException(status_code=422, detail="input data is required for upload mode")

    run_id = f"forecast-{uuid.uuid4().hex[:12]}"
    with jobs_lock:
        jobs[run_id] = {
            "run_id": run_id,
            "status": "queued",
            "progress": 0,
            "message": "等待推理资源",
            "result": None,
        }
    executor.submit(execute_job, run_id, payload)
    return {"run_id": run_id}


@app.get("/jobs/{run_id}")
def get_job(run_id: str) -> dict[str, Any]:
    with jobs_lock:
        job = jobs.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown run_id")
        return dict(job)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Panyu Tri_Mamba inference service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    uvicorn.run(app, host=args.host, port=args.port, workers=1)
