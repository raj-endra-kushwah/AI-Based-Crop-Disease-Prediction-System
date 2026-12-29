import streamlit as st
from utils import init_session_state, inject_custom_css, render_kpi_row

st.set_page_config(
    page_title="FloraScan",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

init_session_state()
inject_custom_css()

upload_page = st.Page("pages/1_upload_image.py", title="Scanner", icon="📤", default=True)
camera_page = st.Page("pages/2_camera_scan.py", title="Camera Scan", icon="📷")
insights_page = st.Page("pages/3_model_insights.py", title="Model Insights", icon="📊")
summary_page = st.Page("pages/4_session_summary.py", title="Reports", icon="📋")

pg = st.navigation([upload_page, camera_page, insights_page, summary_page], position="hidden")

st.markdown(
    '<div class="nb-topbar">'
    '<div class="nb-brand">FloraScan</div>'
    '<div class="nb-status-pill"><span class="nb-dot"></span> AI ENGINE ONLINE</div>'
    '</div>',
    unsafe_allow_html=True,
)

nav1, nav2, nav3, nav4, nav_settings = st.columns([1, 1, 1, 1, 1], gap="small")
with nav1:
    st.page_link(upload_page, label="Scanner", icon="📤", use_container_width=True)
with nav2:
    st.page_link(camera_page, label="Camera Scan", icon="📷", use_container_width=True)
with nav3:
    st.page_link(insights_page, label="Model Insights", icon="📊", use_container_width=True)
with nav4:
    st.page_link(summary_page, label="Reports", icon="📋", use_container_width=True)
def toggle_dark_mode():
    st.session_state.dark_mode = st.session_state.dark_mode_toggle

with nav_settings:
    with st.popover("⚙️ Settings", use_container_width=True):
        st.toggle(
            "Dark Mode (Night Field Tool)",
            value=st.session_state.dark_mode,
            key="dark_mode_toggle",
            on_change=toggle_dark_mode,
        )
        st.session_state.top_k = st.slider(
            "Predictions to show",
            min_value=3,
            max_value=10,
            value=st.session_state.top_k,
        )
        st.session_state.conf_threshold = st.slider(
            "Confidence warning (%)",
            min_value=30,
            max_value=95,
            value=st.session_state.conf_threshold,
        )

render_kpi_row()
pg.run()