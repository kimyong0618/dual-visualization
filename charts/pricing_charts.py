from components.chart_component import render_bar_placeholder, render_gauge_placeholder, render_line_placeholder


def render_price_curve() -> None:
    render_line_placeholder("分时动态电价曲线", height=430)


def render_peak_reduction() -> None:
    render_gauge_placeholder("峰值负荷削减目标")


def render_response_panel() -> None:
    render_bar_placeholder("负荷响应分析")
