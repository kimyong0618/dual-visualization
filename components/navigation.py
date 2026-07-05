import streamlit as st


PAGE_KEYS = [
    "overview",
    "energy_forecast",
    "station_planning",
    "dynamic_pricing",
]

PAGE_LABELS = [
    "综合态势",
    "能耗预测",
    "站点规划",
    "动态电价",
]

PAGE_ICONS = ["◈", "⌁", "◎", "⚡"]


def render_navigation_tabs() -> str:
    active_page = st.session_state.get("active_page", PAGE_KEYS[0])
    if active_page not in PAGE_KEYS:
        active_page = PAGE_KEYS[0]
        st.session_state["active_page"] = active_page

    st.markdown("<div class='nav-button-shell'>", unsafe_allow_html=True)
    cols = st.columns(len(PAGE_KEYS), gap="small")
    for key, icon, label, col in zip(PAGE_KEYS, PAGE_ICONS, PAGE_LABELS, cols):
        button_label = f"{icon} {label}" if key != active_page else f"{icon} {label} · 当前"
        with col:
            if st.button(button_label, key=f"nav_{key}", use_container_width=True):
                st.session_state["active_page"] = key
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)
    return active_page
