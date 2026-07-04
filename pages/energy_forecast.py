import streamlit as st

from charts.forecast_charts import (
    render_city_demand_map,
    render_long_term_forecast,
    render_model_confidence,
    render_region_growth,
    render_short_term_forecast,
    render_station_risk,
)
from components.metric_card import metric_grid
from components.panel import render_section_header, render_section_note
from components.status_badge import render_alert_list, render_status_list
from data.forecast_data import (
    LONG_HORIZONS,
    SCENARIO_OPTIONS,
    SHORT_HORIZONS,
    build_forecast_metrics,
    build_long_term_forecast,
    build_short_term_forecast,
    get_forecast_dataset_options,
)


def _jump_button(label: str, page_key: str, key: str) -> None:
    if st.button(label, key=key, use_container_width=True):
        st.session_state["active_page"] = page_key
        st.rerun()


def _render_action_card(title: str, text: str, target: str, button_label: str, key: str) -> None:
    st.markdown(
        f"""
        <div class="forecast-action-card">
            <div class="forecast-action-title">{title}</div>
            <div class="forecast-action-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _jump_button(button_label, target, key)


def _format_region_table(region_summary):
    table = region_summary[["region_label", "station_count", "horizon_load_mw", "growth_pct", "priority"]].copy()
    table = table.rename(columns={
        "region_label": "区域",
        "station_count": "站点数",
        "horizon_load_mw": "预测需求(MW)",
        "growth_pct": "增长率(%)",
        "priority": "选址建议",
    })
    table["预测需求(MW)"] = table["预测需求(MW)"].round(1)
    return table


def render() -> None:
    dataset_options = get_forecast_dataset_options()
    dataset_keys = list(dataset_options.keys())
    if not dataset_keys:
        st.error("未找到可用路网数据集，请检查 data/road_networks。")
        return

    left, center, right = st.columns([1.15, 2.6, 1.15], gap="large")

    with left:
        with st.container(border=True):
            render_section_header("预测配置", "FORECAST")
            dataset_key = st.radio(
                "数据集",
                options=dataset_keys,
                format_func=lambda key: dataset_options[key],
                index=0,
                key="forecast_dataset",
                label_visibility="collapsed",
            )
            scenario = st.selectbox("场景", SCENARIO_OPTIONS, index=0, key="forecast_scenario")
            long_horizon = st.select_slider("长期预测窗口", options=LONG_HORIZONS, value=60, format_func=lambda x: f"{x} 天")
            short_horizon = st.select_slider("短时预测窗口", options=SHORT_HORIZONS, value=60, format_func=lambda x: f"{x} 分钟")
            st.progress(0.72, text="双网特征融合 72% · 预测结果已接入规划与调度模块")

    long_result = build_long_term_forecast(dataset_key, scenario, int(long_horizon))
    short_result = build_short_term_forecast(dataset_key, scenario, int(short_horizon))
    metrics = build_forecast_metrics(long_result, short_result)

    with left:
        with st.container(border=True):
            render_section_header("核心指标", "FORECAST")
            metric_grid(metrics, live=True, render_key=f"forecast_{dataset_key}_{scenario}_{long_horizon}_{short_horizon}")
        render_model_confidence()

    long_metrics = long_result["metrics"]
    short_metrics = short_result["metrics"]

    with center:
        with st.container(border=True):
            render_section_header("双网能耗模型与时空预测", "LONG / SHORT")
            st.markdown(
                "<div class='forecast-bridge-strip'>长期预测支撑站点规划，短时预测支撑车辆调度与动态电价。</div>",
                unsafe_allow_html=True,
            )
            tab_long, tab_short = st.tabs(["长期预测 · 选址输入", "短时预测 · 调度输入"])

            with tab_long:
                top_chart, side_chart = st.columns([1.35, 1], gap="large")
                with top_chart:
                    render_long_term_forecast(long_result["trend"], height=360)
                with side_chart:
                    render_region_growth(long_result["region_summary"], height=360)
                render_city_demand_map(long_result["city_points"], height=420)
                st.dataframe(_format_region_table(long_result["region_summary"]), use_container_width=True, hide_index=True)
                _render_action_card(
                    "长期预测结论",
                    long_metrics["conclusion"],
                    "station_planning",
                    "进入选址规划",
                    "forecast_to_station_planning",
                )

            with tab_short:
                top_chart, side_chart = st.columns([1.35, 1], gap="large")
                with top_chart:
                    render_short_term_forecast(short_result["timeline"], height=360)
                with side_chart:
                    render_station_risk(short_result["station_rank"], height=360)
                road_table = short_result["road_rank"].copy()
                road_table = road_table.rename(columns={
                    "road_id": "道路",
                    "source_edge_id": "原始边ID",
                    "congestion_risk": "拥堵风险",
                    "action": "调度建议",
                })
                road_table["拥堵风险"] = (road_table["拥堵风险"] * 100).round(1).astype(str) + "%"
                st.dataframe(road_table, use_container_width=True, hide_index=True)
                _render_action_card(
                    "短时预测结论",
                    short_metrics["conclusion"],
                    "dynamic_pricing",
                    "进入实时调度",
                    "forecast_to_dynamic_pricing",
                )

            render_section_note("预测中心输出两类结果：长期需求热点进入站点规划，短时风险预警进入实时调度。")

    with right:
        with st.container(border=True):
            render_section_header("业务联动", "FLOW")
            render_status_list([
                ("长期预测", "进入规划", "green"),
                ("短时预测", "进入调度", "cyan"),
                ("数据集", str(long_metrics["dataset_label"]), "green"),
                ("场景", scenario, "amber" if scenario != "常规增长" else "green"),
            ])
        with st.container(border=True):
            render_section_header("模型链路", "MODEL")
            render_status_list([
                ("路网特征", "在线", "green"),
                ("站点负荷", "预测", "cyan"),
                ("长期趋势", f"{long_horizon}天", "green"),
                ("短时风险", f"{short_horizon}分钟", "amber"),
            ])
        with st.container(border=True):
            render_section_header("预警日志", "ALERT")
            render_alert_list([
                ("LONG", f"候选区域数量：{long_metrics['candidate_regions']}"),
                ("SHORT", f"站点 {short_metrics['station_id']} {short_metrics.get('warning_minute')} 分钟{short_metrics.get('warning_status', '预警')}"),
                ("ROAD", f"道路 {short_metrics['road_id']} 风险指数 {short_metrics['peak_road_risk']:.0%}"),
            ])
        st.markdown(
            """
            <div class="forecast-link-map">
                <span>预测中心</span><b>→</b><span>站点规划</span><br/>
                <em>长期需求热点 / 候选区域</em><br/>
                <span>预测中心</span><b>→</b><span>实时调度</span><br/>
                <em>短时负荷预警 / 道路风险</em>
            </div>
            """,
            unsafe_allow_html=True,
        )
