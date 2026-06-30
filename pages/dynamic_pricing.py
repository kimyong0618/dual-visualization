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


def _state_key(network: str, scenario: str, rule: str, name: str) -> str:
    return f"pricing_{network}_{scenario}_{rule}_{name}"


def _completion_key(network: str, scenario: str, rule: str) -> str:
    return _state_key(network, scenario, rule, "completed")


def _both_rules_completed(network: str, scenario: str, rules: list[str]) -> bool:
    required_rules = [rule for rule in ("ccrp", "gep") if rule in rules]
    if len(required_rules) < 2:
        return False
    return all(bool(st.session_state.get(_completion_key(network, scenario, rule), False)) for rule in required_rules)


def _scenario_option_label(key: str) -> str:
    return {
        "flat": "平峰",
        "incident": "异常",
    }.get(key, SCENARIO_LABELS.get(key, key))


def _block_index(blocks: list[int], block_id: int) -> int:
    try:
        return blocks.index(int(block_id))
    except ValueError:
        return 0


def _resolve_run_state(network: str, scenario: str, rule: str, blocks: list[int]) -> tuple[int, bool, bool]:
    block_key = _state_key(network, scenario, rule, "block")
    play_key = _state_key(network, scenario, rule, "play")
    run_key = _state_key(network, scenario, rule, "has_run")
    if block_key not in st.session_state:
        st.session_state[block_key] = blocks[0]
    if play_key not in st.session_state:
        st.session_state[play_key] = False
    if run_key not in st.session_state:
        st.session_state[run_key] = False

    button_label = "暂停运行" if st.session_state[play_key] else "开始运行"
    if st.button(button_label, key=_state_key(network, scenario, rule, "toggle")):
        if st.session_state[play_key]:
            st.session_state[play_key] = False
        else:
            st.session_state[run_key] = True
            st.session_state[play_key] = True
            st.session_state[block_key] = blocks[0]
        st.rerun()

    if not st.session_state[run_key]:
        st.caption("选择路网、场景和路由规则后，点击开始运行展示调度结果。")
        return blocks[0], False, False

    if st.session_state[play_key]:
        current_block = blocks[_block_index(blocks, int(st.session_state[block_key])) % len(blocks)]
        st.caption("正在运行")
        return current_block, True, True

    selected_block = st.slider(
        "时间块",
        min_value=min(blocks),
        max_value=max(blocks),
        value=blocks[_block_index(blocks, int(st.session_state[block_key]))],
        step=1,
        format="Block %d",
        key=_state_key(network, scenario, rule, "slider"),
    )
    st.session_state[block_key] = int(selected_block)
    return int(selected_block), False, True


def _info_tile(label: str, value: str, hint: str = "") -> None:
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
            _info_tile("动态调整前", "--", "元/kWh")
        with cols[1]:
            _info_tile("动态调整后", "--", "元/kWh")
    with st.container(border=True):
        render_section_header("实时峰值片区负荷", "PEAK LOAD")
        cols = st.columns(2)
        with cols[0]:
            _info_tile("优化前", "--", "峰值片区负荷")
        with cols[1]:
            _info_tile("优化后", "--", "峰值片区负荷")


def _render_dynamic_area(network: str, scenario: str, rule: str, blocks: list[int], selected_block: int, is_playing: bool, has_run: bool) -> None:
    run_every = 1.0 if is_playing else None

    @st.fragment(run_every=run_every)
    def dynamic_area() -> None:
        block_key = _state_key(network, scenario, rule, "block")
        current_block = blocks[_block_index(blocks, int(st.session_state.get(block_key, selected_block))) % len(blocks)]

        center, right = st.columns([2.15, 1.15], gap="large")

        with center:
            if has_run:
                st.progress(
                    (_block_index(blocks, current_block) + 1) / len(blocks),
                    text=f"{'播放进度' if is_playing else '当前进度'} Block {current_block:02d} / {max(blocks):02d}",
                )
            with st.container(border=True):
                render_section_header("路网调度", "MAP")
                if has_run:
                    render_dispatch_map(network, scenario, rule, current_block, height=430, key=f"pricing_map_{network}_{scenario}_{rule}")
                    st.caption(build_dispatch_summary(network, scenario, rule, current_block))
                else:
                    render_base_network_map(network, scenario, rule, height=430, key=f"pricing_base_map_{network}_{scenario}_{rule}")
                    st.caption("待运行：当前仅显示基础路网，道路线尚未按调度结果着色。")

            with st.container(border=True):
                render_section_header("电价曲线", "PRICE")
                if has_run:
                    render_price_curve(network, scenario, rule, current_block, height=180)
                else:
                    st.info("点击开始运行后显示动态电价曲线。")

            with st.container(border=True):
                render_section_header("峰值片区负荷曲线", "PEAK LOAD")
                if has_run:
                    render_peak_load_curve(network, scenario, rule, current_block, height=190)
                else:
                    st.info("点击开始运行后显示峰值片区负荷曲线。")

        with right:
            if not has_run:
                _render_idle_side_panel()
            else:
                metric_payload = build_metric_items(network, scenario, rule, current_block)
                side = metric_payload["side"]
                with st.container(border=True):
                    render_section_header("路网信息", "NETWORK")
                    info_left, info_right = st.columns(2)
                    with info_left:
                        _info_tile("总车流", f"{side['total_flow']:,.0f}", f"Block {current_block:02d}")
                        _info_tile("中高拥堵路段", str(side["high_edges"]), "拥堵指数 >= 0.45")
                    with info_right:
                        _info_tile("平均拥堵指数", f"{side['avg_congestion']:.3f}", "当前时间块")
                        _info_tile("全局平均拥堵指数", f"{side['global_avg_congestion']:.3f}", "整体平均")
                    render_flow_histogram(network, scenario, rule, current_block, height=175)
                    render_top_flow_edges(network, scenario, rule, current_block, height=195)

                with st.container(border=True):
                    render_section_header("实时电价", "PRICE")
                    price_before, price_after = st.columns(2)
                    with price_before:
                        _info_tile("动态调整前", f"{side['before_price']:.3f}", "元/kWh")
                    with price_after:
                        _info_tile("动态调整后", f"{side['current_price']:.3f}", "元/kWh")

                with st.container(border=True):
                    render_section_header("实时峰值片区负荷", "PEAK LOAD")
                    load_before, load_after = st.columns(2)
                    with load_before:
                        _info_tile("优化前", f"{side['before_load']:.2f}", "峰值片区负荷")
                    with load_after:
                        _info_tile("优化后", f"{side['current_load']:.2f}", "峰值片区负荷")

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

            st.markdown('<div class="control-group-title">场景</div>', unsafe_allow_html=True)
            selected_scenario = st.radio(
                "场景",
                options=list(SCENARIO_LABELS.keys()),
                format_func=_scenario_option_label,
                horizontal=True,
                label_visibility="collapsed",
                key="pricing_scene_selector",
            )

            rules = get_rule_options(selected_network, selected_scenario)
            st.markdown('<div class="control-group-title">路由规则</div>', unsafe_allow_html=True)
            selected_rule = st.radio(
                "路由规则",
                options=rules,
                format_func=lambda key: RULE_LABELS.get(key, key.upper()),
                horizontal=True,
                label_visibility="collapsed",
                key=f"pricing_rule_selector_{selected_network}_{selected_scenario}",
            )

            blocks = get_block_options(selected_network, selected_scenario)
            selected_block, is_playing, has_run = _resolve_run_state(selected_network, selected_scenario, selected_rule, blocks)

        with st.container(border=True):
            render_section_header("指标", "METRICS")
            if has_run:
                show_effects = _both_rules_completed(selected_network, selected_scenario, rules)
                metric_payload = build_metric_items(
                    selected_network,
                    selected_scenario,
                    selected_rule,
                    selected_block,
                    show_effects=show_effects,
                )
                metric_grid(metric_payload["cards"], live=is_playing, render_key=f"{selected_network}_{selected_scenario}_{selected_rule}_{selected_block}")
            else:
                metric_grid(
                    [
                        {"label": "平均拥堵时间", "value": "--", "unit": "", "trend": "待运行"},
                        {"label": "峰值片区负荷", "value": "--", "unit": "", "trend": "待运行"},
                        {"label": "拥堵时间减少", "value": "--", "unit": "", "trend": "等待 CCRP/GEP 完整运行"},
                        {"label": "峰值负荷降低", "value": "--", "unit": "", "trend": "等待 CCRP/GEP 完整运行"},
                    ],
                    live=False,
                    render_key=f"idle_{selected_network}_{selected_scenario}_{selected_rule}",
                )

    with main:
        _render_dynamic_area(selected_network, selected_scenario, selected_rule, blocks, selected_block, is_playing, has_run)
