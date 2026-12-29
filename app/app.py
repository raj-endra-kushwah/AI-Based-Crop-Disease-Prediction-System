import streamlit as st
from utils import init_session_state, inject_custom_css

st.set_page_config(
    page_title="LeafGuard AI — Crop Disease Pathology Vision",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_custom_css()
init_session_state()

upload_page = st.Page("pages/1_upload_image.py", title="Scanner / Upload", icon="📤", default=True)
camera_page = st.Page("pages/2_camera_scan.py", title="Live Camera Scan", icon="📷")
insights_page = st.Page("pages/3_model_insights.py", title="Model Insights", icon="📊")
summary_page = st.Page("pages/4_session_summary.py", title="Session Summary", icon="📋")

pg = st.navigation([upload_page, camera_page, insights_page, summary_page], position="hidden")

total = len(st.session_state.history)
healthy = sum(1 for item in st.session_state.history if item["Status"] == "Healthy")
diseased = total - healthy

st.markdown(
    f"""
    <div class="top-brand-bar">
        <div class="brand-left">
            <div class="brand-logo">🌿</div>
            <div>
                <div class="brand-title">LeafGuard AI</div>
                <div class="brand-sub">Crop Disease Pathology Vision • CNN</div>
            </div>
        </div>
        <div class="engine-pill">
            <span class="live-dot"></span>
            AI Engine Online  |  Scans: {total}  ({healthy} Healthy • {diseased} Threat)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav1, nav2, nav3, nav4, nav_settings = st.columns([1, 1, 1, 1, 1], gap="small")
with nav1:
    st.page_link(upload_page, label="Scanner / Upload", icon="📤", use_container_width=True)
with nav2:
    st.page_link(camera_page, label="Live Camera Scan", icon="📷", use_container_width=True)
with nav3:
    st.page_link(insights_page, label="Model Insights", icon="📊", use_container_width=True)
with nav4:
    st.page_link(summary_page, label="Session Summary", icon="📋", use_container_width=True)
with nav_settings:
    with st.popover("⚙️ Scan Settings", use_container_width=True):
        st.session_state.top_k = st.slider(
            "Predictions to show in chart",
            min_value=3,
            max_value=10,
            value=st.session_state.top_k,
        )
        st.session_state.conf_threshold = st.slider(
            "Confidence warning threshold (%)",
            min_value=30,
            max_value=95,
            value=st.session_state.conf_threshold,
        )

pg.run()