import streamlit as st

from charts.forecast_charts import render_error_panel, render_forecast_curve, render_scale_panel
from components.metric_card import metric_grid
from components.panel import render_placeholder_panel, render_section_header, render_section_note
from components.status_badge import render_status_list
from data.forecast_data import FORECAST_METRICS


def render() -> None:
    left, center, right = st.columns([1.15, 2.6, 1.15], gap="large")

    with left:
        with st.container(border=True):
            render_section_header("预测指标", "TASK 01")
            metric_grid(FORECAST_METRICS)
        render_error_panel()

    with center:
        with st.container(border=True):
            render_section_header("双网能耗与多尺度时空预测", "FORECAST")
            render_forecast_curve()
            render_section_note("本页展示双网能耗预测、误差控制和多尺度时空特征分析。")
        render_scale_panel()

    with right:
        with st.container(border=True):
            render_section_header("模型状态", "MODEL")
            render_status_list([
                ("数据清洗", "运行", "green"),
                ("特征工程", "运行", "cyan"),
                ("预测模型", "在线", "green"),
                ("误差评估", "目标 ≥ 5%", "green"),
            ])
        render_placeholder_panel("预测说明", "预测误差降低 5% 以上指标嵌入本页", 220)
