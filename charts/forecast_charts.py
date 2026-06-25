from components.chart_component import render_bar_placeholder, render_gauge_placeholder, render_line_placeholder


def render_forecast_curve() -> None:
    render_line_placeholder("未来 24 小时能耗预测", height=430)


def render_error_panel() -> None:
    render_gauge_placeholder("预测误差降低目标")


def render_scale_panel() -> None:
    render_bar_placeholder("多尺度特征分析")
