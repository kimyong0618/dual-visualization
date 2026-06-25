import streamlit as st


def render_footer() -> None:
    st.markdown("<div class='dashboard-footer compact-footer'></div>", unsafe_allow_html=True)
