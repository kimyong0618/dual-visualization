import streamlit as st

st.set_page_config(
    page_title="双网平衡低碳交通智能调度平台",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from components.footer import render_footer
from components.header import load_global_style, render_header
from components.navigation import render_navigation_tabs
from pages import dynamic_pricing, energy_forecast, overview, station_planning
from utils.forecast_service import ensure_forecast_service
from utils.session_state import ensure_session_defaults

# 在 Streamlit 进程启动时自动拉起推理服务（模块级，只执行一次）
ensure_forecast_service()


PAGE_RENDERERS = [
    overview.render,
    energy_forecast.render,
    station_planning.render,
    dynamic_pricing.render,
]


def main() -> None:
    ensure_session_defaults()
    load_global_style()
    render_header()
    tabs = render_navigation_tabs()
    for tab, render_page in zip(tabs, PAGE_RENDERERS):
        with tab:
            render_page()
    render_footer()


if __name__ == "__main__":
    main()
