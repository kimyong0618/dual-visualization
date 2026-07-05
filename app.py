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
from utils.session_state import ensure_session_defaults


PAGE_RENDERERS = {
    "overview": overview.render,
    "energy_forecast": energy_forecast.render,
    "station_planning": station_planning.render,
    "dynamic_pricing": dynamic_pricing.render,
}


def main() -> None:
    ensure_session_defaults()
    load_global_style()
    render_header()
    active_page = render_navigation_tabs()
    PAGE_RENDERERS.get(active_page, overview.render)()
    render_footer()


if __name__ == "__main__":
    main()
