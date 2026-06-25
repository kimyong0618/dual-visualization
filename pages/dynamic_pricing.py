import streamlit as st

from charts.pricing_charts import render_peak_reduction, render_price_curve, render_response_panel
from components.metric_card import metric_grid
from components.panel import render_placeholder_panel, render_section_header, render_section_note
from components.status_badge import render_alert_list
from data.pricing_data import PRICING_METRICS


def render() -> None:
    left, center, right = st.columns([1.15, 2.6, 1.15], gap="large")

    with left:
        with st.container(border=True):
            render_section_header("电价策略", "TASK 03")
            metric_grid(PRICING_METRICS)
        render_peak_reduction()

    with center:
        with st.container(border=True):
            render_section_header("双网感知与超启发式动态电价调整", "PRICING")
            render_price_curve()
            render_section_note("本页展示分时电价策略、峰谷联动和负荷响应效果。")
        render_response_panel()

    with right:
        with st.container(border=True):
            render_section_header("策略日志", "LOG")
            render_alert_list([
                ("INFO", "分时电价策略已加载"),
                ("INFO", "峰谷价差联动分析已启用"),
                ("GOAL", "电网峰值负荷降低 8% 以上"),
            ])
        render_placeholder_panel("调价状态", "策略执行、风险边界和用户响应分析", 220)
