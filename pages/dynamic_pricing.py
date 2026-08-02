from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import streamlit as st

from charts.pricing_charts import (
    build_dispatch_summary,
    render_base_network_map,
    render_dispatch_map,
    render_flow_histogram,
    render_peak_load_curve,
    render_price_curve,
    render_top_flow_edges,
)
from components.metric_card import metric_grid
from components.panel import render_section_header
from data.pricing_data import (
    NETWORK_LABELS,
    RULE_LABELS,
    SCENARIO_LABELS,
    build_metric_items,
    get_block_options,
    get_network_options,
    get_rule_options,
)


DATA_SELECTIONS = [
    {"label": "14:00-15:00", "scenario": "flat", "blocks": list(range(1, 7)), "start_hour": 14},
    {"label": "15:00-16:00", "scenario": "flat", "blocks": list(range(7, 13)), "start_hour": 15},
    {"label": "16:00-17:00", "scenario": "flat", "blocks": list(range(13, 19)), "start_hour": 16},
    {"label": "17:00-18:00", "scenario": "incident", "blocks": list(range(1, 7)), "start_hour": 17},
    {"label": "18:00-19:00", "scenario": "incident", "blocks": list(range(7, 13)), "start_hour": 18},
    {"label": "19:00-20:00", "scenario": "incident", "blocks": list(range(13, 19)), "start_hour": 19},
]

STATION_POLICY_LABELS = {
    "nearest": "nearest",
    "soc_adaptive": "soc_adaptive",
}

ROOT_DIR = Path(__file__).resolve().parents[1]
DUALNET_DIR = ROOT_DIR / "dualnet"
PROCESSED_DIR = ROOT_DIR / "data" / "pricing_data" / "processed"
DATA_NETS = ["PANYU_SMALL", "PANYU_LARGE"]
DATA_SCENARIOS = ["flat", "2peak"]
REQUIRED_DATA_PREFIXES = [
    "eval_results",
    "eval_region_peak_results",
    "electricity_price_blocks",
    "road_flow_timeseries",
    "road_flow_summary",
]
DATA_GENERATION_SCRIPTS = [
    "evaluate_rules.py",
    "eval_region_peak_debug.py",
    "eval_select_price_and_policy_peak_debug.py",
    "eval_all_road_flow_map.py",
]


def _state_key(network: str, scenario: str, rule: str, name: str) -> str:
    return f"pricing_{network}_{scenario}_{rule}_{name}"


def _completion_key(network: str, scenario: str, rule: str) -> str:
    return _state_key(network, scenario, rule, "completed")


def _required_data_files() -> list[Path]:
    files = [
        PROCESSED_DIR / f"{prefix}_{net}_{scenario}.csv"
        for prefix in REQUIRED_DATA_PREFIXES
        for net in DATA_NETS
        for scenario in DATA_SCENARIOS
    ]
    for net in DATA_NETS:
        for scenario in DATA_SCENARIOS:
            peak_40 = PROCESSED_DIR / f"eval_region_worst_timeseries_40blocks_{net}_{scenario}.csv"
            peak_25 = PROCESSED_DIR / f"eval_region_worst_timeseries_25blocks_{net}_{scenario}.csv"
            files.append(peak_40 if peak_40.exists() else peak_25)
    return files


def _missing_data_files() -> list[Path]:
    return [path for path in _required_data_files() if not path.exists()]


def _run_data_generation_scripts() -> tuple[bool, str]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    logs = []
    common_args = ["--streamlit-output-dir", str(PROCESSED_DIR)]

    for script in DATA_GENERATION_SCRIPTS:
        command = [sys.executable, script]
        if script == "eval_region_peak_debug.py":
            command.extend(["--output", str(PROCESSED_DIR / "eval_region_peak_results.csv")])
        else:
            command.extend(common_args)

        result = subprocess.run(
            command,
            cwd=str(DUALNET_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        logs.append(f"$ {' '.join(command)}")
        if result.stdout:
            logs.append(result.stdout[-4000:])
        if result.stderr:
            logs.append(result.stderr[-4000:])
        if result.returncode != 0:
            return False, "\n".join(logs)

    return True, "\n".join(logs)


def _render_data_load_button() -> None:
    if not st.button("数据加载", key="pricing_data_loader"):
        return

    missing = _missing_data_files()
    if not missing:
        st.success("展示数据已齐全，无需重新生成。")
        return

    with st.spinner("正在生成展示数据，请稍候..."):
        ok, log_text = _run_data_generation_scripts()
    if ok:
        st.cache_data.clear()
        remaining = _missing_data_files()
        if remaining:
            st.warning(f"脚本运行完成，但仍缺少 {len(remaining)} 个展示数据文件。")
            with st.expander("缺失文件"):
                st.code("\n".join(str(path) for path in remaining))
        else:
            st.success("展示数据已生成完成。")
        with st.expander("数据生成日志"):
            st.code(log_text[-8000:] if log_text else "无输出")
    else:
        st.error("数据生成失败，请查看日志。")
        with st.expander("数据生成日志", expanded=True):
            st.code(log_text[-8000:] if log_text else "无输出")


def _block_index(blocks: list[int], block_id: int) -> int:
    try:
        return blocks.index(int(block_id))
    except ValueError:
        return 0


def _time_label_for_block(blocks: list[int], block_id: int, start_hour: int) -> str:
    minutes_from_start = (_block_index(blocks, block_id) + 1) * 10
    hour = start_hour + minutes_from_start // 60
    minute = minutes_from_start % 60
    return f"{hour:02d}:{minute:02d}"


def _resolve_run_state(network: str, scenario: str, rule: str, blocks: list[int], start_hour: int) -> tuple[int, bool, bool]:
    block_key = _state_key(network, scenario, rule, "block")
    play_key = _state_key(network, scenario, rule, "play")
    run_key = _state_key(network, scenario, rule, "has_run")
    if block_key not in st.session_state or int(st.session_state[block_key]) not in blocks:
        st.session_state[block_key] = blocks[0]
    if play_key not in st.session_state:
        st.session_state[play_key] = False
    if run_key not in st.session_state:
        st.session_state[run_key] = False

    button_label = "暂停运行" if st.session_state[play_key] else "开始运行"
    load_col, run_col = st.columns(2, gap="small")
    with load_col:
        _render_data_load_button()
    with run_col:
        if st.button(button_label, key=_state_key(network, scenario, rule, "toggle")):
            if st.session_state[play_key]:
                st.session_state[play_key] = False
            else:
                st.session_state[run_key] = True
                st.session_state[play_key] = True
                st.session_state[block_key] = blocks[0]
            st.rerun()

    if not st.session_state[run_key]:
        st.caption("选择路网、数据时间段和路由规则后，点击开始运行展示调度结果。")
        return blocks[0], False, False

    if st.session_state[play_key]:
        current_block = blocks[_block_index(blocks, int(st.session_state[block_key])) % len(blocks)]
        st.caption("正在运行")
        return current_block, True, True

    selected_block = st.select_slider(
        "运行时间",
        options=blocks,
        value=blocks[_block_index(blocks, int(st.session_state[block_key]))],
        format_func=lambda block: _time_label_for_block(blocks, block, start_hour),
        key=_state_key(network, scenario, rule, "slider"),
    )
    st.session_state[block_key] = int(selected_block)
    return int(selected_block), False, True


def _info_tile(label: str, value: str = "--", hint: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-trend">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_idle_side_panel() -> None:
    with st.container(border=True):
        render_section_header("路网信息", "NETWORK")
        _info_tile("总车流", "--", "待运行")
        _info_tile("平均拥堵指数", "--", "待运行")
    with st.container(border=True):
        render_section_header("实时电价", "PRICE")
        cols = st.columns(2)
        with cols[0]:
            _info_tile("充电站选择策略nearest", "--", "元/kWh")
        with cols[1]:
            _info_tile("充电站选择策略soc_adaptive", "--", "元/kWh")
    with st.container(border=True):
        render_section_header("实时峰值片区负荷", "PEAK LOAD")
        cols = st.columns(2)
        with cols[0]:
            _info_tile("充电站选择策略nearest", "--", "峰值片区负荷")
        with cols[1]:
            _info_tile("充电站选择策略soc_adaptive", "--", "峰值片区负荷")


def _render_dynamic_area(
    network: str,
    scenario: str,
    rule: str,
    blocks: list[int],
    selected_block: int,
    start_hour: int,
    station_policy: str,
    is_playing: bool,
    has_run: bool,
) -> None:
    run_every = 1.0 if is_playing else None

    @st.fragment(run_every=run_every)
    def dynamic_area() -> None:
        block_key = _state_key(network, scenario, rule, "block")
        current_block = blocks[_block_index(blocks, int(st.session_state.get(block_key, selected_block))) % len(blocks)]
        current_time_label = _time_label_for_block(blocks, current_block, start_hour)

        center, right = st.columns([2.15, 1.15], gap="large")

        with center:
            if has_run:
                st.progress(
                    (_block_index(blocks, current_block) + 1) / len(blocks),
                    text=f"{'播放进度' if is_playing else '当前进度'} {current_time_label}",
                )
            with st.container(border=True):
                render_section_header("路网调度", "MAP")
                if has_run:
                    render_dispatch_map(network, scenario, rule, current_block, height=430, key=f"pricing_map_{network}_{scenario}_{rule}")
                    st.caption(build_dispatch_summary(network, scenario, rule, current_block, steps=blocks, start_hour=start_hour))
                else:
                    render_base_network_map(network, scenario, rule, height=430, key=f"pricing_base_map_{network}_{scenario}_{rule}")
                    st.caption("待运行：当前仅显示基础路网，路段尚未按调度结果着色。")

            with st.container(border=True):
                render_section_header("电价曲线", "PRICE")
                if has_run:
                    render_price_curve(network, scenario, rule, current_block, height=180, steps=blocks, start_hour=start_hour)
                else:
                    st.info("点击开始运行后显示动态电价曲线。")

            with st.container(border=True):
                render_section_header("峰值片区负荷曲线", "PEAK LOAD")
                if has_run:
                    render_peak_load_curve(network, scenario, rule, current_block, height=190, steps=blocks, start_hour=start_hour)
                else:
                    st.info("点击开始运行后显示峰值片区负荷曲线。")

        with right:
            if not has_run:
                _render_idle_side_panel()
            else:
                metric_payload = build_metric_items(network, scenario, rule, current_block, station_policy=station_policy)
                side = metric_payload["side"]
                with st.container(border=True):
                    render_section_header("路网信息", "NETWORK")
                    info_left, info_right = st.columns(2)
                    with info_left:
                        _info_tile("总车流", f"{side['total_flow']:,.0f}", f"当前时间{current_time_label}")
                        _info_tile("中高拥堵路段", str(side["high_edges"]), "拥堵指数 >= 0.45")
                    with info_right:
                        _info_tile("平均拥堵指数", f"{side['avg_congestion']:.3f}", f"当前时间{current_time_label}")
                        _info_tile("全局平均拥堵指数", f"{side['global_avg_congestion']:.3f}", "整体平均")
                    render_flow_histogram(network, scenario, rule, current_block, height=175)
                    render_top_flow_edges(network, scenario, rule, current_block, height=195)

                with st.container(border=True):
                    render_section_header("实时电价", "PRICE")
                    price_before, price_after = st.columns(2)
                    with price_before:
                        _info_tile("充电站选择策略nearest", f"{side['before_price']:.3f}", "元/kWh")
                    with price_after:
                        _info_tile("充电站选择策略soc_adaptive", f"{side['current_price']:.3f}", "元/kWh")

                with st.container(border=True):
                    render_section_header("实时峰值片区负荷", "PEAK LOAD")
                    load_before, load_after = st.columns(2)
                    with load_before:
                        _info_tile("充电站选择策略nearest", f"{side['before_load']:.2f}", "峰值片区负荷")
                    with load_after:
                        _info_tile("充电站选择策略soc_adaptive", f"{side['current_load']:.2f}", "峰值片区负荷")

        if is_playing and has_run:
            current_index = _block_index(blocks, current_block)
            play_key = _state_key(network, scenario, rule, "play")
            if current_index >= len(blocks) - 1:
                st.session_state[_completion_key(network, scenario, rule)] = True
                st.session_state[play_key] = False
                st.session_state[block_key] = blocks[0]
                st.rerun()
            else:
                st.session_state[block_key] = blocks[current_index + 1]

    dynamic_area()


def _render_metric_formula_notes() -> None:
    with st.container(border=True):
        render_section_header("计算方式", "FORMULA")
        st.markdown("`拥堵时间减少` 取两种充电策略下，`GEP` 相对 `CCRP` 的拥堵时间降幅均值：")
        st.latex(
            r"\mathrm{CongestionReduction}"
            r"=\frac{1}{2}\left("
            r"\frac{C_{\mathrm{CCRP,nearest}}-C_{\mathrm{GEP,nearest}}}{C_{\mathrm{CCRP,nearest}}}"
            r"+"
            r"\frac{C_{\mathrm{CCRP,soc}}-C_{\mathrm{GEP,soc}}}{C_{\mathrm{CCRP,soc}}}"
            r"\right)"
        )
        st.markdown("`峰值负荷降低` 取两种路由规则下，`soc_adaptive` 相对 `nearest` 的峰值片区负荷降幅均值：")
        st.latex(
            r"\mathrm{PeakLoadReduction}"
            r"=\frac{1}{2}\left("
            r"\frac{P_{\mathrm{CCRP,nearest}}-P_{\mathrm{CCRP,soc}}}{P_{\mathrm{CCRP,nearest}}}"
            r"+"
            r"\frac{P_{\mathrm{GEP,nearest}}-P_{\mathrm{GEP,soc}}}{P_{\mathrm{GEP,nearest}}}"
            r"\right)"
        )


def render() -> None:
    network_options = get_network_options()
    if not network_options:
        st.warning("未找到可用的路网数据。")
        return

    current_network = st.session_state.get("pricing_network_selector", network_options[0])
    if current_network not in network_options:
        current_network = network_options[0]

    left, main = st.columns([0.85, 4.2], gap="large")

    with left:
        with st.container(border=True):
            render_section_header("运行选项", "OPTIONS")
            st.markdown('<div class="control-group-title">路网选择</div>', unsafe_allow_html=True)
            selected_network = st.radio(
                "路网选择",
                options=network_options,
                index=network_options.index(current_network),
                format_func=lambda key: NETWORK_LABELS.get(key, key),
                horizontal=True,
                label_visibility="collapsed",
                key="pricing_network_selector",
            )

            current_data = st.session_state.get("pricing_data_selector", DATA_SELECTIONS[0])
            if current_data not in DATA_SELECTIONS:
                current_data = DATA_SELECTIONS[0]
            rules = get_rule_options(selected_network, current_data["scenario"])
            st.markdown('<div class="control-group-title">路由规则</div>', unsafe_allow_html=True)
            selected_rule = st.radio(
                "路由规则",
                options=rules,
                format_func=lambda key: RULE_LABELS.get(key, key.upper()),
                horizontal=True,
                label_visibility="collapsed",
                key=f"pricing_rule_selector_{selected_network}_{current_data['scenario']}",
            )

            st.markdown('<div class="control-group-title">数据选择</div>', unsafe_allow_html=True)
            selected_data = st.selectbox(
                "数据选择",
                options=DATA_SELECTIONS,
                format_func=lambda item: item["label"],
                label_visibility="collapsed",
                key="pricing_data_selector",
            )
            selected_scenario = selected_data["scenario"]
            current_rules = get_rule_options(selected_network, selected_scenario)
            if selected_rule not in current_rules:
                selected_rule = current_rules[0]

            available_blocks = get_block_options(selected_network, selected_scenario)
            blocks = [block for block in selected_data["blocks"] if block in available_blocks]
            if not blocks:
                st.warning("当前数据选择没有可展示的时间块。")
                return
            selected_block, is_playing, has_run = _resolve_run_state(
                selected_network,
                selected_scenario,
                selected_rule,
                blocks,
                int(selected_data["start_hour"]),
            )

        with st.container(border=True):
            render_section_header("指标", "METRICS")
            st.markdown('<div class="control-group-title">充电站选择策略</div>', unsafe_allow_html=True)
            selected_station_policy = st.radio(
                "充电站选择策略",
                options=list(STATION_POLICY_LABELS.keys()),
                format_func=lambda key: STATION_POLICY_LABELS.get(key, key),
                horizontal=True,
                label_visibility="collapsed",
                key=f"pricing_station_policy_selector_{selected_network}_{selected_scenario}_{selected_rule}",
            )
            if has_run:
                metric_payload = build_metric_items(
                    selected_network,
                    selected_scenario,
                    selected_rule,
                    selected_block,
                    station_policy=selected_station_policy,
                    show_effects=True,
                )
                metric_grid(
                    metric_payload["cards"],
                    live=is_playing,
                    render_key=f"{selected_network}_{selected_scenario}_{selected_rule}_{selected_station_policy}_{selected_block}",
                )
            else:
                metric_grid(
                    [
                        {"label": "平均拥堵时间", "value": "--", "unit": "", "trend": "待运行"},
                        {"label": "峰值片区负荷", "value": "--", "unit": "", "trend": "待运行"},
                        {"label": "拥堵时间减少", "value": "--", "unit": "", "trend": "待运行"},
                        {"label": "峰值负荷降低", "value": "--", "unit": "", "trend": "待运行"},
                    ],
                    live=False,
                    render_key=f"idle_{selected_network}_{selected_scenario}_{selected_rule}_{selected_station_policy}",
                )

    with main:
        _render_dynamic_area(
            selected_network,
            selected_scenario,
            selected_rule,
            blocks,
            selected_block,
            int(selected_data["start_hour"]),
            selected_station_policy,
            is_playing,
            has_run,
        )

    _render_metric_formula_notes()
