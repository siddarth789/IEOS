
import streamlit as st
import urllib.request
import urllib.error
import os

from style import load_theme


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="IEOS | Mission Control",
    page_icon=":material/satellite_alt:",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_theme()

from auth import require_login
require_login()
# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

API_BASE = os.environ.get(
    "ROMEO_API_BASE",
    "http://127.0.0.1:8000"
).rstrip("/")

TOKEN = os.environ.get("ROMEO_API_TOKEN")


@st.cache_data(ttl=10)
def check_api():
    headers = {}

    if TOKEN:
        headers["X-ROMEO-Token"] = TOKEN

    request = urllib.request.Request(
        API_BASE + "/health",
        headers=headers
    )

    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            return True, response.status

    except Exception:
        return False, None


# --------------------------------------------------
# SIDEBAR BRANDING
# --------------------------------------------------

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <div class="sidebar-logo">IEOS</div>
        <div class="sidebar-subtitle">
            INTELLIGENT EARTH<br>
            OBSERVATION SYSTEM
        </div>
        <div class="sidebar-description">
            Satellite Intelligence Platform
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# SYSTEM STATUS
# --------------------------------------------------

st.sidebar.markdown("### SYSTEM STATUS")

connected, status_code = check_api()

if connected:
    st.sidebar.markdown(
        """
        <div class="status-indicator">
            <span class="status-dot"></span>
            GROUND STATION ONLINE
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    st.sidebar.markdown(
        """
        <div class="status-indicator offline">
            <span class="status-dot offline-dot"></span>
            GROUND STATION OFFLINE
        </div>
        """,
        unsafe_allow_html=True
    )

if st.sidebar.button("Ã¢â€ Â» Refresh System", use_container_width=True):
    check_api.clear()
    st.rerun()

st.sidebar.markdown("---")


# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

overview = st.Page(
    "pages/1_Overview.py",
    title="Mission Overview",
    icon=":material/dashboard:",

    default=True
)

satellite_ai = st.Page(
    "pages/2_ROMEO.py",
    title="Satellite AI Analysis",
    icon=":material/satellite_alt:",
)

ground_station = st.Page(
    "pages/3_Ground_Station.py",
    title="Ground Station",
    icon=":material/radar:",
)

gallery = st.Page(
    "pages/4_Gallery.py",
    title="Satellite Image Gallery",
    icon=":material/photo_library:",
)

navigation = st.navigation(
    {
        "IEOS CONTROL CENTER": [
            overview,
            satellite_ai,
            ground_station,
            gallery
        ]
    }
)


# --------------------------------------------------
# SIDEBAR FOOTER
# --------------------------------------------------

st.sidebar.markdown(
    """
    <div class="sidebar-footer">
        <div class="footer-heading">IEOS MISSION SYSTEM</div>
        <div class="footer-text">
            Intelligent Earth Observation System
        </div>
        <div class="footer-version">VERSION 1.0</div>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# RUN SELECTED PAGE
# --------------------------------------------------

navigation.run()
