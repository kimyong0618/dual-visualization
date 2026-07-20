from __future__ import annotations

import os
from typing import Any

import requests


DEFAULT_FORECAST_SERVICE_URL = "http://127.0.0.1:8765"


class ForecastServiceError(RuntimeError):
    pass


def _base_url() -> str:
    return os.getenv("FORECAST_SERVICE_URL", DEFAULT_FORECAST_SERVICE_URL).rstrip("/")


def _request(method: str, path: str, *, timeout: float = 10.0, **kwargs) -> dict[str, Any]:
    try:
        response = requests.request(method, f"{_base_url()}{path}", timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise ForecastServiceError(str(exc)) from exc


def get_service_health() -> dict[str, Any]:
    return _request("GET", "/health", timeout=3.0)


def get_service_metadata() -> dict[str, Any]:
    return _request("GET", "/metadata", timeout=5.0)


def submit_forecast_job(payload: dict[str, Any]) -> str:
    response = _request("POST", "/jobs", timeout=15.0, json=payload)
    return str(response["run_id"])


def get_forecast_job(run_id: str) -> dict[str, Any]:
    return _request("GET", f"/jobs/{run_id}", timeout=5.0)
