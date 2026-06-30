from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def build_time_series(periods: int = 24) -> pd.DataFrame:
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    hours = [now + timedelta(hours=index) for index in range(periods)]
    baseline = np.linspace(180, 260, periods) + 18 * np.sin(np.linspace(0, 3.14, periods))
    return pd.DataFrame({"time": hours, "value": baseline.round(2)})


def build_station_rows() -> list[dict]:
    return [
        {"name": "中心枢纽站", "status": "在线", "load": "运行监测"},
        {"name": "北部园区站", "status": "在线", "load": "运行监测"},
        {"name": "东部物流站", "status": "预警", "load": "运行监测"},
        {"name": "南部换电站", "status": "离线", "load": "运行监测"},
    ]
