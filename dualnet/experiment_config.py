"""统一实验配置。

该模块提供统一的场景配置入口，支持从工作区根目录的 JSON 配置文件读取，
并为路网生成、OD 采样、规则模型选择提供统一的决策逻辑。
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any, Dict, Iterable, Optional


_ROOT = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CONFIG_PATH = os.path.join(_ROOT, "experiment_config.json")

DEFAULT_CONFIG: Dict[str, Any] = {
    "default_network": "PANYU_SMALL",
    "default_scenario": "flat",
    "runs": [
        {"network": "PANYU_SMALL", "scenario": "flat"},
    ],
    "networks": {
        "PANYU_SMALL": {
            "default_scenario": "flat",
            "scenarios": {
                "flat": {
                    "delay_mode": "flat",
                    "benchmark_rand_top": False,
                    "multidim_model_suffix": "v4.1",
                },
                "1peak": {
                    "delay_mode": "1peak",
                    "benchmark_rand_top": False,
                    "multidim_model_suffix": "v1",
                },
                "2peak": {
                    "delay_mode": "2peak",
                    "benchmark_rand_top": True,
                    "multidim_model_suffix": "v3-2.1",
                },
            },
        },
        "PANYU_LARGE": {
            "default_scenario": "flat",
            "scenarios": {
                "flat": {
                    "delay_mode": "flat",
                    "benchmark_rand_top": False,
                    "multidim_model_suffix": "v4.1",
                },
                "1peak": {
                    "delay_mode": "1peak",
                    "benchmark_rand_top": False,
                    "multidim_model_suffix": "v1",
                },
                "2peak": {
                    "delay_mode": "2peak",
                    "benchmark_rand_top": False,
                    "multidim_model_suffix": "v3-2.1",
                },
            },
        },
    },
}


def _normalize_scenario(scenario: Optional[str]) -> str:
    if not scenario:
        return "flat"
    scenario = str(scenario).strip().lower()
    if scenario in {"flat", "f"}:
        return "flat"
    if scenario in {"1peak", "1_peak", "peak1", "onepeak"}:
        return "1peak"
    if scenario in {"2peak", "2_peak", "peak2", "twopeak"}:
        return "2peak"
    raise ValueError(f"Unsupported scenario: {scenario}")


def _load_json_config(path: Optional[str] = None) -> Dict[str, Any]:
    config_path = path or os.environ.get("DUALNET_CONFIG", _DEFAULT_CONFIG_PATH)
    if not config_path or not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("Experiment config file must contain a JSON object")
    return data


def load_experiment_config(path: Optional[str] = None) -> Dict[str, Any]:
    """读取配置文件并与默认配置合并。"""
    config = deepcopy(DEFAULT_CONFIG)
    file_config = _load_json_config(path)
    if file_config:
        config.update(file_config)
        if "networks" in file_config and isinstance(file_config["networks"], dict):
            config["networks"] = deepcopy(DEFAULT_CONFIG["networks"])
            config["networks"].update(file_config["networks"])
    return config


def get_experiment_config(
    net_name: Optional[str] = None,
    scenario: Optional[str] = None,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """根据网络名和场景返回统一配置。"""
    config = load_experiment_config(path)
    net_name = str(net_name or config.get("default_network") or "PANYU_SMALL")
    scenario = _normalize_scenario(scenario or config.get("default_scenario") or "flat")

    network_cfg = config.get("networks", {}).get(net_name, {})
    scenario_cfg = network_cfg.get("scenarios", {}).get(scenario, {})
    merged = {
        "network": net_name,
        "scenario": scenario,
        "delay_mode": scenario_cfg.get("delay_mode", scenario),
        "benchmark_rand_top": scenario_cfg.get("benchmark_rand_top", False),
        "multidim_model_suffix": scenario_cfg.get("multidim_model_suffix", "v4.1"),
    }
    return merged


def _normalize_run_item(run_item: Any, path: Optional[str] = None) -> Dict[str, Any]:
    config = load_experiment_config(path)
    if isinstance(run_item, str):
        net_name, _, scenario = run_item.partition(":")
        return get_experiment_config(net_name=net_name or None, scenario=scenario or None, path=path)
    if isinstance(run_item, dict):
        net_name = run_item.get("network") or run_item.get("net") or config.get("default_network")
        scenario = run_item.get("scenario") or run_item.get("scen") or config.get("default_scenario")
        return get_experiment_config(net_name=net_name, scenario=scenario, path=path)
    raise TypeError(f"Unsupported run config item: {run_item}")


def get_run_configs(
    networks: Optional[Iterable[str]] = None,
    scenarios: Optional[Iterable[str]] = None,
    path: Optional[str] = None,
) -> list[Dict[str, Any]]:
    """返回脚本应该执行的网络/场景组合。"""
    config = load_experiment_config(path)
    runs = config.get("runs")
    if runs:
        return [_normalize_run_item(item, path=path) for item in runs]

    if networks is None:
        networks = [config.get("default_network", "PANYU_SMALL")]
    if scenarios is None:
        scenarios = [config.get("default_scenario", "flat")]

    result = []
    for net_name in networks:
        for scenario in scenarios:
            result.append(get_experiment_config(net_name=net_name, scenario=scenario, path=path))
    return result


def iter_experiment_configs(
    networks: Optional[Iterable[str]] = None,
    scenarios: Optional[Iterable[str]] = None,
    path: Optional[str] = None,
) -> Iterable[Dict[str, Any]]:
    """生成所有需要训练/测试的组合。"""
    for item in get_run_configs(networks=networks, scenarios=scenarios, path=path):
        yield item


def build_output_path(base_path: Optional[str], net_name: Optional[str], scenario: Optional[str]) -> Optional[str]:
    """根据网络名和场景自动构造输出文件名。"""
    if not base_path:
        return None
    if not net_name or not scenario:
        return base_path

    directory = os.path.dirname(base_path) or ""
    filename = os.path.basename(base_path)
    stem, ext = os.path.splitext(filename)
    if not ext:
        ext = ".csv"
    new_name = f"{stem}_{net_name}_{scenario}{ext}"
    if directory:
        return os.path.join(directory, new_name)
    return new_name
