from __future__ import annotations

import streamlit as st

from components.map_component import render_pydeck_traffic_map
from components.metric_card import metric_grid
from components.panel import render_section_header, render_section_note
from components.status_badge import render_alert_list, render_status_list
from components.traffic_panel import render_realtime_traffic_panel
from data.road_network_loader import get_network_options, load_road_network
from data.traffic_simulation import build_network_simulation, get_hour_snapshot


def _resolve_selected_hour(network_key: str, hours: int, hour_marker) -> tuple[int, bool]:
    play_key = f"overview_traffic_play_{network_key}"
    hour_key = f"overview_current_hour_{network_key}"
    if hour_key not in st.session_state:
        st.session_state[hour_key] = 8
    if play_key not in st.session_state:
        st.session_state[play_key] = False

    if st.button("停止播放" if st.session_state[play_key] else "播放 24 小时仿真", key=f"overview_traffic_toggle_{network_key}"):
        st.session_state[play_key] = not st.session_state[play_key]
        st.rerun()

    if st.session_state[play_key]:
        selected_hour = int(st.session_state[hour_key]) % hours
        hour_marker.caption("正在播放 24 小时仿真，中间地图区域按秒刷新，左侧和右侧面板将会冻结。")
        return selected_hour, True

    selected_hour = st.slider(
        "仿真时间",
        min_value=0,
        max_value=hours - 1,
        value=int(st.session_state[hour_key]) % hours,
        format="%d:00",
        key=f"overview_traffic_hour_{network_key}",
    )
    st.session_state[hour_key] = int(selected_hour)
    hour_marker.caption(f"当前展示：{int(selected_hour):02d}:00")
    return int(selected_hour), False


def _render_center_map(
    network_key: str,
    network_data: dict,
    simulation: dict,
    selected_hour: int,
    is_playing: bool,
) -> None:
    run_every = 1.0 if is_playing else None

    @st.fragment(run_every=run_every)
    def dynamic_map() -> None:
        hour_key = f"overview_current_hour_{network_key}"
        hour = int(st.session_state.get(hour_key, selected_hour)) % int(simulation["hours"])
        snapshot = get_hour_snapshot(simulation, hour)
        st.progress((hour + 1) / int(simulation["hours"]), text=f"播放进度 {hour:02d}:00 / 23:00" if is_playing else f"当前进度 {hour:02d}:00 / 23:00")
        if is_playing:
            st.caption("播放中：24 小时交通态势实时预览，左侧和右侧面板已冻结。")
        render_pydeck_traffic_map(
            network_data,
            height=680,
            edge_metrics=snapshot["edge_metrics"],
            station_metrics=snapshot["station_metrics"],
            selected_hour=hour,
            key=f"pydeck_traffic_map_{network_key}",
        )
        if is_playing:
            st.session_state[hour_key] = (hour + 1) % int(simulation["hours"])

    dynamic_map()


def render() -> None:
    network_options = get_network_options()
    left, center, right = st.columns([1.15, 2.6, 1.15], gap="large")

    with left:
        with st.container(border=True):
            render_section_header("路网选择", "NETWORK")
            hour_marker = st.empty()
            selected_network = st.radio(
                "路网选择",
                options=list(network_options.keys()),
                format_func=lambda key: network_options[key],
                index=0,
                key="overview_network_selector",
                horizontal=False,
                label_visibility="collapsed",
            )

    network_data = load_road_network(selected_network)
    simulation = build_network_simulation(selected_network)

    with left:
        with st.container(border=True):
            render_section_header("时间控制", "24H SIM")
            selected_hour, is_playing = _resolve_selected_hour(selected_network, int(simulation["hours"]), hour_marker)
            st.caption("播放时仅中间地图按秒刷新，左侧和右侧面板保持当前小时数据。")
            if is_playing:
                st.markdown(
                    "<div class='freeze-overlay freeze-overlay-left'>左侧面板已冻结</div>",
                    unsafe_allow_html=True,
                )

    snapshot = get_hour_snapshot(simulation, selected_hour)
    summary = snapshot["summary"]

    with left:
        render_realtime_traffic_panel(snapshot)
        if is_playing:
            st.markdown(
                "<div class='freeze-overlay freeze-overlay-left'>左侧实时面板已冻结</div>",
                unsafe_allow_html=True,
            )

    with center:
        _render_center_map(selected_network, network_data, simulation, selected_hour, is_playing)

    with right:
        with st.container(border=True):
            render_section_header("核心指标", "OVERVIEW")
            metrics = [
                {"label": "当前小时", "value": f"{selected_hour:02d}:00", "unit": "", "trend": "自动播放同步" if is_playing else "手动滑动查看"},
                {"label": "路网节点", "value": str(network_data["node_count"]), "unit": "个", "trend": network_data["label"]},
                {"label": "道路连接", "value": str(network_data["edge_count"]), "unit": "条", "trend": "网络拓扑"},
                {"label": "充电站点", "value": str(network_data["station_count"]), "unit": "座", "trend": "站点分布"},
                {"label": "当前车辆", "value": f"{int(summary['active_vehicles']):,}", "unit": "辆", "trend": f"{selected_hour:02d}:00 实时"},
                {"label": "充电车辆", "value": f"{int(summary['charging_vehicles']):,}", "unit": "辆", "trend": "站点联动"},
            ]
            metric_grid(metrics, live=True, render_key=f"overview_metrics_{selected_network}_{'play' if is_playing else selected_hour}")
        with st.container(border=True):
            render_section_header("任务进度", "TASKS")
            render_status_list([
                ("任务1 预测", "完成", "green"),
                ("任务2 规划", "完成", "green"),
                ("任务3 调价", "完成", "green"),
            ])
        with st.container(border=True):
            render_section_header("播放状态" if is_playing else "运行状态", "STATUS")
            render_status_list([
                ("道路网络", "预览" if is_playing else "在线", "cyan"),
                ("交通仿真", "播放" if is_playing else "就绪", "green"),
                ("鼠标查看", "禁用" if is_playing else "可用", "amber" if is_playing else "green"),
                ("交互恢复", "停止后启用" if is_playing else "正常", "green"),
            ])
        with st.container(border=True):
            render_section_header("告警与日志", "ALERT")
            render_alert_list([
                ("INFO", f"当前展示：{network_data['label']} · {selected_hour:02d}:00"),
                ("INFO", f"当前小时活跃车辆 {int(summary['active_vehicles']):,} 辆"),
                ("INFO", f"最繁忙道路 {summary['busiest_edge']}：{int(summary['busiest_edge_count'])} 辆"),
            ])
        render_section_note("首页用于展示双网协同运行态势、道路实时流量、站点充电车辆与任务联动状态。")
        if is_playing:
            st.markdown(
                "<div class='freeze-overlay freeze-overlay-right'>右侧指标面板已冻结</div>",
                unsafe_allow_html=True,
            )
