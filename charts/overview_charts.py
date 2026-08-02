from __future__ import annotations

from components.chart_component import render_bar_placeholder, render_gauge_placeholder, render_line_placeholder


def render_overview_trend() -> None:
    render_line_placeholder("双网协同运行趋势")


def render_overview_balance() -> None:
    render_gauge_placeholder("双网平衡指数")


def render_overview_distribution() -> None:
    render_bar_placeholder("区域负荷分布")
