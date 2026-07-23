import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from experiment_config import get_experiment_config, iter_experiment_configs, get_run_configs


def test_flat_small_config():
    cfg = get_experiment_config("PANYU_SMALL", "flat")
    assert cfg["delay_mode"] == "flat"
    assert cfg["benchmark_rand_top"] is False
    assert cfg["multidim_model_suffix"] == "v4.1"


def test_peak_configs():
    small_2peak = get_experiment_config("PANYU_SMALL", "2peak")
    large_2peak = get_experiment_config("PANYU_LARGE", "2peak")
    assert small_2peak["benchmark_rand_top"] is True
    assert large_2peak["benchmark_rand_top"] is False
    assert small_2peak["multidim_model_suffix"] == "v3-2.1"
    assert large_2peak["multidim_model_suffix"] == "v3-2.1"


def test_iter_experiment_configs():
    configs = list(iter_experiment_configs(networks=["PANYU_SMALL"], scenarios=["flat", "1peak", "2peak"]))
    assert len(configs) == 3
    assert {cfg["scenario"] for cfg in configs} == {"flat", "1peak", "2peak"}


def test_runs_from_config_file():
    configs = get_run_configs(path=os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiment_config.json"))
    assert len(configs) == 6
    assert {cfg["network"] for cfg in configs} == {"PANYU_SMALL", "PANYU_LARGE"}
    assert {cfg["scenario"] for cfg in configs} == {"flat", "1peak", "2peak"}
