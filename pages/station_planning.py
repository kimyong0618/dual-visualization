import streamlit as st

from charts.station_charts import render_candidate_distribution, render_capacity_panel, render_coverage_trend
from components.metric_card import metric_grid
from components.panel import render_placeholder_panel, render_section_header, render_section_note
from components.status_badge import render_status_list
from data.station_data import STATION_METRICS


def render() -> None:
    left, center, right = st.columns([1.15, 2.6, 1.15], gap="large")

    with left:
        with st.container(border=True):
            render_section_header("规划约束", "TASK 02")
            metric_grid(STATION_METRICS)
        render_capacity_panel()

    with center:
        with st.container(border=True):
            render_section_header("充电站选址与容量优化", "PLANNING")
            render_candidate_distribution()
            render_section_note("本页展示站点规划布局、容量约束和覆盖效率分析。")
        render_coverage_trend()

    with right:
        with st.container(border=True):
            render_section_header("建设优先级", "RANK")
            render_status_list([
                ("中心城区", "重点", "green"),
                ("北部园区", "重点", "cyan"),
                ("东部物流", "规划", "amber"),
                ("南部负荷区", "规划", "amber"),
            ])
        render_placeholder_panel("考核指标", "支持 1000+ 充放电站和 500MW 负载", 220)
