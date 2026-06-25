from components.chart_component import render_bar_placeholder, render_gauge_placeholder, render_line_placeholder


def render_candidate_distribution() -> None:
    render_bar_placeholder("候选站点区域分布", height=430)


def render_capacity_panel() -> None:
    render_gauge_placeholder("容量约束分析")


def render_coverage_trend() -> None:
    render_line_placeholder("覆盖效果趋势")
