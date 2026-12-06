
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone
from textwrap import dedent
from typing import Any

import streamlit as st
from style import load_theme


# ============================================================
# IEOS | MISSION OVERVIEW
# ============================================================

st.set_page_config(
    page_title="IEOS | Mission Overview",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_theme()

API_BASE = os.environ.get(
    "ROMEO_API_BASE",
    "http://127.0.0.1:8000"
).rstrip("/")

API_TOKEN = os.environ.get("ROMEO_API_TOKEN")
REQUEST_TIMEOUT = 8

HEADERS = {}
if API_TOKEN:
    HEADERS["X-ROMEO-Token"] = API_TOKEN


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def api_get(path: str) -> Any:
    request = urllib.request.Request(
        API_BASE + path,
        headers=HEADERS
    )

    with urllib.request.urlopen(
        request,
        timeout=REQUEST_TIMEOUT
    ) as response:
        return json.loads(
            response.read().decode("utf-8")
        )


def get_transfers() -> list[dict]:
    data = api_get("/api/demo")

    if isinstance(data, list):
        return [
            item for item in data
            if isinstance(item, dict)
        ]

    if isinstance(data, dict):
        for key in (
            "demos",
            "transfers",
            "items",
            "records"
        ):
            records = data.get(key)

            if isinstance(records, list):
                return [
                    item for item in records
                    if isinstance(item, dict)
                ]

    return []


def get_image(download_url: str | None) -> bytes | None:
    if (
        not download_url
        or not download_url.startswith("/api/demo/")
    ):
        return None

    request = urllib.request.Request(
        API_BASE + download_url,
        headers=HEADERS
    )

    with urllib.request.urlopen(
        request,
        timeout=REQUEST_TIMEOUT
    ) as response:
        return response.read()


def safe_metadata(item: dict) -> dict:
    metadata = item.get("metadata") or {}

    return (
        metadata
        if isinstance(metadata, dict)
        else {}
    )


def safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_time(value: Any) -> str:
    if not value:
        return "Not available"

    try:
        parsed = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if parsed.tzinfo is None:
            parsed = parsed.replace(
                tzinfo=timezone.utc
            )

        return parsed.astimezone().strftime(
            "%d %b %Y · %I:%M %p"
        )

    except (ValueError, TypeError):
        return str(value)


def format_bytes(value: Any) -> str:
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "—"

    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MB"

    if size >= 1024:
        return f"{size / 1024:.1f} KB"

    return f"{size:.0f} B"


def section_heading(
    kicker: str,
    title: str,
    subtitle: str | None = None
) -> None:

    st.markdown(
        f'<div class="ieos-section-kicker">{kicker}</div>'
        f'<div class="ieos-section-title">{title}</div>',
        unsafe_allow_html=True,
    )

    if subtitle:
        st.caption(subtitle)


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    dedent("""
    <style>

    .ieos-topline {
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:12px;
        flex-wrap:wrap;
        margin-bottom:18px;
    }

    .ieos-section-kicker {
        color:#42d9f5;
        font-size:10px;
        font-weight:800;
        letter-spacing:2.2px;
        text-transform:uppercase;
        margin-bottom:5px;
    }

    .ieos-section-title {
        color:#edf5ff;
        font-size:22px;
        font-weight:780;
        letter-spacing:-.45px;
        margin-bottom:4px;
    }

    .ieos-hero-v2 {
        position:relative;
        overflow:hidden;
        padding:30px 32px;
        border:1px solid #2b506b;
        border-radius:18px;
        background:
            radial-gradient(
                circle at 88% 15%,
                rgba(66,217,245,.18),
                transparent 28%
            ),
            linear-gradient(
                115deg,
                #122941 0%,
                #102238 55%,
                #12384a 100%
            );
        box-shadow:0 16px 38px rgba(0,0,0,.20);
    }

    .ieos-hero-v2:after {
        content:'◎';
        position:absolute;
        right:5%;
        top:3%;
        color:rgba(117,220,245,.10);
        font-size:170px;
        line-height:1;
        pointer-events:none;
    }

    .ieos-hero-eyebrow {
        color:#68e4f7;
        font-size:10px;
        font-weight:800;
        letter-spacing:3px;
    }

    .ieos-hero-v2 h1 {
        font-size:clamp(29px,4vw,43px);
        margin:12px 0 8px;
        color:#f4f8ff;
    }

    .ieos-hero-v2 p {
        max-width:760px;
        color:#b8cce0;
        font-size:14px;
        line-height:1.75;
        margin:0;
    }

    .ieos-chip-row {
        display:flex;
        flex-wrap:wrap;
        gap:8px;
        margin-top:20px;
    }

    .ieos-chip {
        padding:6px 11px;
        border-radius:30px;
        border:1px solid rgba(119,211,237,.24);
        background:rgba(5,20,35,.35);
        color:#c9f4ff;
        font-size:9px;
        font-weight:800;
        letter-spacing:1px;
    }

    .ieos-status-pill {
        display:inline-flex;
        align-items:center;
        gap:8px;
        padding:7px 11px;
        border-radius:30px;
        font-size:10px;
        font-weight:800;
        letter-spacing:.8px;
    }

    .ieos-online {
        color:#8af0c4;
        background:rgba(57,217,155,.10);
        border:1px solid rgba(57,217,155,.28);
    }

    .ieos-offline {
        color:#ffaaaa;
        background:rgba(255,98,98,.10);
        border:1px solid rgba(255,98,98,.28);
    }

    .ieos-status-dot {
        width:7px;
        height:7px;
        border-radius:50%;
        background:#39d99b;
        box-shadow:0 0 9px #39d99b;
    }

    .ieos-offline .ieos-status-dot {
        background:#ff6262;
        box-shadow:0 0 9px #ff6262;
    }

    .ieos-mini-label {
        color:#91a6bf;
        font-size:10px;
        font-weight:700;
        letter-spacing:1px;
        text-transform:uppercase;
    }

    .ieos-record-title {
        font-size:15px;
        font-weight:750;
        color:#edf5ff;
        overflow-wrap:anywhere;
    }

    .ieos-muted {
        color:#91a6bf;
        font-size:12px;
        line-height:1.6;
    }

    .ieos-stage-number {
        font-size:10px;
        color:#42d9f5;
        font-weight:800;
        letter-spacing:2px;
    }

    .ieos-stage-icon {
        font-size:27px;
        margin:9px 0;
    }

    .ieos-stage-title {
        font-size:12px;
        font-weight:800;
        color:#edf5ff;
        letter-spacing:.5px;
    }

    .ieos-stage-copy {
        font-size:11px;
        color:#91a6bf;
        line-height:1.55;
        margin-top:7px;
    }

    .ieos-footer-v2 {
        text-align:center;
        color:#8298b2;
        font-size:10px;
        letter-spacing:1px;
        padding:18px 0 4px;
    }

    @media(max-width:700px) {
        .ieos-hero-v2 {
            padding:22px;
        }

        .ieos-hero-v2:after {
            font-size:100px;
        }

        .ieos-section-title {
            font-size:19px;
        }
    }

    </style>
    """),
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

left, right = st.columns([5, 1])

with left:
    st.markdown(
        '<div class="ieos-section-kicker">'
        'IEOS / MISSION CONTROL / OVERVIEW'
        '</div>',
        unsafe_allow_html=True
    )

with right:
    if st.button(
        "↻ Refresh data",
        use_container_width=True,
        key="overview_refresh"
    ):
        st.rerun()


# ============================================================
# HERO SECTION
# ============================================================

st.html("""
<div class="ieos-hero-v2">

    <div class="ieos-hero-eyebrow">
        INTELLIGENT EARTH OBSERVATION SYSTEM
    </div>

    <h1>Mission Control</h1>

    <p>
        A unified satellite intelligence workspace for Earth observation,
        onboard AI analysis, adaptive data handling and ground-station reception.
        Monitor the system, inspect recent image transfers and review mission activity.
    </p>

    <div class="ieos-chip-row">
        <span class="ieos-chip">EDGE AI</span>
        <span class="ieos-chip">EARTH OBSERVATION</span>
        <span class="ieos-chip">ADAPTIVE TRANSMISSION</span>
        <span class="ieos-chip">GROUND RECEPTION</span>
    </div>

</div>
""")

st.write("")


# ============================================================
# LOAD BACKEND DATA
# ============================================================

api_online = False
health: dict | None = None
transfers: list[dict] = []
api_error: str | None = None
transfer_error: str | None = None

try:
    health_data = api_get("/health")

    health = (
        health_data
        if isinstance(health_data, dict)
        else {"response": health_data}
    )

    api_online = True

    try:
        transfers = get_transfers()
    except Exception as exc:
        transfer_error = str(exc)

except Exception as exc:
    api_error = str(exc)


received_transfers = [
    item for item in transfers
    if str(item.get("status", "")).upper() == "RECEIVED"
]

total_transfers = len(transfers)

other_transfers = (
    len(transfers) - len(received_transfers)
)

total_bytes = sum(
    int(item.get("size_bytes") or 0)
    for item in transfers
    if str(item.get("size_bytes") or "").isdigit()
)


# ============================================================
# LIVE TELEMETRY
# ============================================================

section_heading(
    "LIVE TELEMETRY",
    "System status",
    "Connection state and demonstration-transfer activity from the IEOS backend."
)

status_class = (
    "ieos-online"
    if api_online
    else "ieos-offline"
)

status_label = (
    "GROUND STATION CONNECTED"
    if api_online
    else "GROUND STATION OFFLINE"
)

st.markdown(
    dedent(f"""
    <div class="ieos-status-pill {status_class}">
        <span class="ieos-status-dot"></span>
        {status_label}
    </div>
    """),
    unsafe_allow_html=True,
)

if api_online and transfer_error:
    st.warning(
        "The Ground Station health endpoint is responding, "
        "but transfer records could not be loaded."
    )

elif not api_online:
    st.error(
        "The Ground Station API is unavailable. "
        "Start the FastAPI backend to restore live monitoring."
    )

    with st.expander("Connection details"):
        st.code(api_error or "No additional error details.")


st.write("")

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric(
        "AI ENGINE",
        "IEOS AI",
        "Onboard analysis pipeline"
    )

with m2:
    st.metric(
        "GROUND STATION",
        "ONLINE" if api_online else "OFFLINE",
        "API reachable" if api_online else "API unavailable"
    )

with m3:
    st.metric(
        "DEMO TRANSFERS",
        total_transfers if api_online and transfer_error is None else "—",
        "Image-transfer records"
    )

with m4:
    st.metric(
        "IMAGES RECEIVED",
        len(received_transfers) if api_online and transfer_error is None else "—",
        "Status: RECEIVED"
    )


# ============================================================
# MISSION PIPELINE
# ============================================================

st.write("")
st.divider()

section_heading(
    "MISSION PIPELINE",
    "From imagery to ground reception",
    "Four connected stages make up the current IEOS demonstration workflow."
)

workflow = [
    (
        "01",
        "🛰️",
        "IMAGE ACQUISITION",
        "Provide satellite imagery as input for the onboard analysis pipeline."
    ),
    (
        "02",
        "🧠",
        "ONBOARD AI",
        "Run image classification, segmentation and tile-level analysis."
    ),
    (
        "03",
        "📶",
        "ADAPTIVE DATA",
        "Evaluate configured policies for image handling and transfer."
    ),
    (
        "04",
        "📡",
        "GROUND RECEPTION",
        "Receive, store and inspect demonstration image transfers."
    ),
]

cols = st.columns(4)

for col, (number, icon, title, description) in zip(cols, workflow):

    with col:
        st.html(f"""
        <div class="ieos-card">

            <div class="ieos-stage-number">
                MISSION STAGE {number}
            </div>

            <div class="ieos-stage-icon">
                {icon}
            </div>

            <div class="ieos-stage-title">
                {title}
            </div>

            <div class="ieos-stage-copy">
                {description}
            </div>

        </div>
        """)


# ============================================================
# TRANSFER ANALYTICS
# ============================================================

st.write("")
st.divider()

section_heading(
    "TRANSFER ANALYTICS",
    "Reception overview",
    "Statistics below describe demo image transfers only; they are not emergency-alert counts."
)

analytics_left, analytics_right = st.columns([1.1, 1])

with analytics_left:

    st.markdown("#### Transfer status")

    if api_online and transfer_error is None and transfers:

        status_counts: dict[str, int] = {}

        for item in transfers:
            label = str(
                item.get("status", "UNKNOWN")
            ).upper()

            status_counts[label] = (
                status_counts.get(label, 0) + 1
            )

        st.bar_chart(
            status_counts,
            height=230,
            use_container_width=True
        )

    elif api_online and transfer_error is None:
        st.info(
            "No transfer records are available to chart yet."
        )

    else:
        st.info(
            "Transfer analytics will appear when the backend is connected."
        )


with analytics_right:

    st.markdown("#### Predicted scene classes")

    class_counts: dict[str, int] = {}

    if api_online and transfer_error is None:

        for item in transfers:
            predicted = str(
                safe_metadata(item).get("predicted_class")
                or "Unknown"
            ).upper()

            class_counts[predicted] = (
                class_counts.get(predicted, 0) + 1
            )

    if class_counts:
        st.bar_chart(
            class_counts,
            height=230,
            use_container_width=True
        )

    else:
        st.info(
            "Class distribution will appear after images have been analyzed and transferred."
        )


stats_a, stats_b, stats_c = st.columns(3)

with stats_a:
    st.metric(
        "RECEIVED RECORDS",
        len(received_transfers)
        if api_online and transfer_error is None
        else "—"
    )

with stats_b:
    st.metric(
        "OTHER STATUSES",
        other_transfers
        if api_online and transfer_error is None
        else "—"
    )

with stats_c:
    st.metric(
        "TRANSFERRED DATA",
        format_bytes(total_bytes)
        if api_online and transfer_error is None
        else "—"
    )


# ============================================================
# RECENTLY RECEIVED IMAGES
# ============================================================

st.write("")
st.divider()

section_heading(
    "LATEST ACTIVITY",
    "Recently received imagery",
    "Select a record to inspect its preview and associated AI metadata."
)

if not api_online:

    st.info(
        "Connect the Ground Station API to view received image transfers."
    )

elif transfer_error:

    st.warning(
        "The backend is online, but its transfer records could not be retrieved."
    )

elif not received_transfers:

    st.info(
        "No received demonstration images are available yet. "
        "Analyze and transfer an image from Satellite AI Analysis."
    )

else:

    latest = received_transfers[:4]

    for index, transfer in enumerate(latest):

        metadata = safe_metadata(transfer)

        filename = (
            transfer.get("original_filename")
            or transfer.get("filename")
            or f"Satellite image {index + 1}"
        )

        predicted_class = str(
            metadata.get("predicted_class")
            or "Unavailable"
        ).upper()

        confidence = safe_float(
            metadata.get("confidence")
        )

        demo_id = str(
            transfer.get("demo_id")
            or f"transfer-{index + 1}"
        )

        with st.container(border=True):

            title_col, status_col = st.columns([4, 1])

            with title_col:

                st.markdown(
                    f'<div class="ieos-record-title">'
                    f'🛰️ {filename}</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    f"Received {format_time(transfer.get('received_at'))}"
                )

            with status_col:

                st.markdown(
                    '<div class="ieos-mini-label">'
                    'TRANSFER STATUS</div>',
                    unsafe_allow_html=True
                )

                st.success(
                    str(transfer.get("status", "UNKNOWN")).upper()
                )

            image_col, detail_col = st.columns([1.25, 1])

            with image_col:

                try:
                    image_data = get_image(
                        transfer.get("download_url")
                    )

                    if image_data:
                        st.image(
                            image_data,
                            caption="Received demonstration satellite image",
                            use_container_width=True
                        )
                    else:
                        st.info(
                            "Image preview is unavailable for this record."
                        )

                except Exception:
                    st.warning(
                        "The image record is available, "
                        "but its preview could not be loaded."
                    )

            with detail_col:

                st.markdown("#### AI classification")

                st.metric(
                    "Predicted class",
                    predicted_class
                )

                if confidence is not None:

                    confidence = min(
                        max(confidence, 0.0),
                        1.0
                    )

                    st.metric(
                        "Model confidence",
                        f"{confidence * 100:.2f}%"
                    )

                    st.progress(confidence)

                else:
                    st.caption(
                        "Model confidence was not included in this transfer record."
                    )

                st.markdown("#### Reception details")

                st.write(
                    f"**Receiver:** "
                    f"{transfer.get('receiver') or 'IEOS Ground Station'}"
                )

                st.write(
                    f"**File size:** "
                    f"{format_bytes(transfer.get('size_bytes'))}"
                )

                st.write(
                    f"**Transfer ID:** `{demo_id}`"
                )

            with st.expander(
                "Inspect AI and transmission metadata"
            ):

                if metadata:
                    st.json(metadata)
                else:
                    st.info(
                        "No additional metadata was supplied with this transfer."
                    )

                st.caption(
                    "This is a demonstration image transfer, not an emergency alert."
                )


# ============================================================
# SYSTEM INFORMATION CENTER
# ============================================================

st.write("")
st.divider()

section_heading(
    "SYSTEM REFERENCE",
    "IEOS information center",
    "Explore the main system components and their responsibilities."
)

tab_arch, tab_ai, tab_tx, tab_station = st.tabs([
    "Architecture",
    "AI intelligence",
    "Adaptive transmission",
    "Ground Station",
])


with tab_arch:

    st.markdown("#### System architecture")

    st.write(
        "IEOS connects image acquisition, onboard processing, "
        "adaptive data handling and ground reception through "
        "a unified application workflow."
    )

    st.markdown(
        dedent("""
        - **Image acquisition:** Supplies satellite imagery for analysis.
        - **Onboard processing:** Runs classification and segmentation.
        - **Decision engine:** Applies configured transmission policies.
        - **Ground Station:** Receives and stores demonstration transfers.
        - **Mission Control:** Presents operational status and activity.
        """)
    )


with tab_ai:

    st.markdown("#### Onboard AI capabilities")

    st.write(
        "The onboard pipeline evaluates satellite imagery "
        "and generates model predictions for supported scene categories."
    )

    st.markdown(
        dedent("""
        - Image preprocessing and normalization.
        - Multi-class image classification.
        - Flood segmentation analysis.
        - Tile-level predictions.
        - Confidence and policy-based analysis.
        """)
    )

    st.warning(
        "AI predictions are model outputs, "
        "not independently verified real-world disaster events."
    )


with tab_tx:

    st.markdown("#### Adaptive data transmission")

    st.write(
        "The system evaluates onboard analysis and configured "
        "policies to determine how eligible image data should be handled."
    )

    st.markdown(
        dedent("""
        - Priority-based image handling.
        - Compression and data reduction where configured.
        - Transmission-policy evaluation.
        - Demonstration transfer to the Ground Station.
        """)
    )

    st.info(
        "A demo image transfer is not a satellite radio downlink "
        "and must not be represented as one."
    )


with tab_station:

    st.markdown("#### Ground Station connectivity")

    if api_online:

        st.success(
            "Ground Station API is reachable."
        )

        st.write(
            f"**Demo transfer records:** {total_transfers}"
        )

        st.write(
            f"**Received records:** {len(received_transfers)}"
        )

        st.write(
            f"**Other transfer statuses:** {other_transfers}"
        )

        if health:

            with st.expander("API health response"):
                st.json(health)

    else:

        st.error(
            "Ground Station API is currently unavailable."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    dedent("""
    <div class="ieos-footer-v2">

        IEOS · INTELLIGENT EARTH OBSERVATION SYSTEM

        <br>

        SATELLITE INTELLIGENCE
        &nbsp; · &nbsp;
        ADAPTIVE DATA HANDLING
        &nbsp; · &nbsp;
        GROUND RECEPTION

        <br><br>

        MISSION CONTROL CENTER · VERSION 1.1

    </div>
    """),
    unsafe_allow_html=True,
)
