
from __future__ import annotations

import os
from datetime import datetime
from io import BytesIO

import requests
import streamlit as st

from style import load_theme


# ============================================================
# CONFIGURATION
# ============================================================

load_theme()

API_BASE = os.environ.get(
    "ROMEO_API_BASE",
    "http://127.0.0.1:8000"
).rstrip("/")

API_TOKEN = os.environ.get("ROMEO_API_TOKEN")

HEADERS = {}

if API_TOKEN:
    HEADERS["X-ROMEO-Token"] = API_TOKEN

TIMEOUT = 20


# ============================================================
# API FUNCTIONS
# ============================================================

def api_get(path):

    response = requests.get(
        API_BASE + path,
        headers=HEADERS,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    return response


def get_json(path):

    return api_get(path).json()


def get_alerts():

    data = get_json("/api/alerts")

    if isinstance(data, list):
        return data

    return data.get("alerts", [])


def get_demo_transfers():

    data = get_json("/api/demo")

    if isinstance(data, list):
        return data

    return data.get("demos", [])


def get_image(download_url):

    if not download_url:
        return None

    if not download_url.startswith("/api/demo/"):
        return None

    response = api_get(download_url)

    return response.content


def format_time(value):

    if not value:
        return "Not available"

    try:
        dt = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

        return dt.astimezone().strftime(
            "%d %b %Y, %I:%M:%S %p"
        )

    except (ValueError, TypeError):
        return str(value)


def show_value(value, suffix=""):

    if value is None:
        return "Not available"

    return f"{value}{suffix}"


# ============================================================
# HEADER
# ============================================================

st.title("📡 IEOS Ground Station")

st.caption(
    "Intelligent Earth Observation System | "
    "Emergency Alert Reception | Satellite Data Reception"
)

col1, col2 = st.columns([4, 1])

with col2:

    if st.button(
        "🔄 Refresh Dashboard",
        use_container_width=True
    ):
        st.rerun()


st.divider()


# ============================================================
# SERVER STATUS
# ============================================================

st.subheader("Ground Station Connectivity")

try:

    health = get_json("/health")

    st.success("Ground Station API is ONLINE")

    status_col1, status_col2 = st.columns(2)

    status_col1.metric(
        "Server Status",
        health.get("status", "ONLINE")
    )

    status_col2.metric(
        "Service",
        "Connected"
    )

    st.caption(
        f"Service: {health.get('service', 'IEOS Ground Station')}"
    )

    st.caption(
        f"Server timestamp: {format_time(health.get('timestamp'))}"
    )

except requests.exceptions.ConnectionError:

    st.error(
        "Ground Station API is unavailable."
    )

    st.code(
        "uvicorn eo.ground_station:app --host 127.0.0.1 --port 8000",
        language="powershell"
    )

    st.stop()

except requests.exceptions.RequestException as exc:

    st.error(f"Health check failed: {exc}")
    st.stop()


# ============================================================
# LOAD DATA
# ============================================================

try:

    alerts = get_alerts()

except Exception as exc:

    st.error(
        f"Unable to retrieve emergency alerts: {exc}"
    )

    alerts = []


try:

    demos = get_demo_transfers()

except Exception as exc:

    st.error(
        f"Unable to retrieve demonstration transfers: {exc}"
    )

    demos = []


# ============================================================
# EMERGENCY ALERT METRICS
# ============================================================

st.divider()

st.subheader("Emergency Alert Statistics")

fire_count = sum(
    1 for alert in alerts
    if str(alert.get("disaster", "")).upper() == "FIRE"
)

flood_count = sum(
    1 for alert in alerts
    if str(alert.get("disaster", "")).upper() == "FLOOD"
)

alert_columns = st.columns(4)

alert_columns[0].metric(
    "Total Alerts",
    len(alerts)
)

alert_columns[1].metric(
    "Fire Alerts",
    fire_count
)

alert_columns[2].metric(
    "Flood Alerts",
    flood_count
)

alert_columns[3].metric(
    "Images in Demo Transfers",
    len(demos)
)


# ============================================================
# EMERGENCY ALERTS
# ============================================================

st.divider()

st.subheader("🚨 Received Emergency Alerts")

st.caption(
    "These records are received through the emergency alert API. "
    "Demonstration image transfers are displayed separately below."
)

if not alerts:

    st.info(
        "No emergency alerts have been received yet."
    )

else:

    for index, alert in enumerate(
        reversed(alerts),
        start=1
    ):

        alert_id = alert.get(
            "alert_id",
            "Unknown"
        )

        disaster = str(
            alert.get("disaster", "UNKNOWN")
        ).upper()

        severity = str(
            alert.get("severity", "UNKNOWN")
        ).upper()

        confidence = alert.get("confidence")

        priority = alert.get("response_priority")

        if disaster == "FIRE":
            icon = "🔥"
        elif disaster == "FLOOD":
            icon = "🌊"
        else:
            icon = "⚠️"

        with st.expander(
            f"{icon} {disaster} | {severity} | Alert {index}"
        ):

            left, right = st.columns(2)

            with left:

                st.markdown("**Alert Information**")

                st.write(
                    "Alert ID:",
                    alert_id
                )

                st.write(
                    "System:",
                    alert.get("system", "Not available")
                )

                st.write(
                    "Created:",
                    format_time(alert.get("created_at"))
                )

                st.write(
                    "Received:",
                    format_time(alert.get("received_at"))
                )

                st.write(
                    "Delivery Status:",
                    alert.get("delivery_status", "RECEIVED")
                )

            with right:

                st.markdown("**Disaster Information**")

                st.write(
                    "Disaster:",
                    disaster
                )

                st.write(
                    "Severity:",
                    severity
                )

                st.write(
                    "Response Priority:",
                    show_value(priority)
                )

                if confidence is not None:

                    st.metric(
                        "Model Confidence",
                        f"{float(confidence) * 100:.2f}%"
                    )

                st.write(
                    "Disaster Probability:",
                    show_value(
                        alert.get("disaster_probability")
                    )
                )

            st.markdown("**Geographic Information**")

            geo1, geo2, geo3 = st.columns(3)

            geo1.write(
                f"Latitude: {show_value(alert.get('latitude'))}"
            )

            geo2.write(
                f"Longitude: {show_value(alert.get('longitude'))}"
            )

            geo3.write(
                f"Affected Area: {show_value(alert.get('affected_area_km2'), ' km²')}"
            )

            st.markdown("**Additional Information**")

            st.write(
                "Affected Pixels:",
                show_value(alert.get("affected_pixels"))
            )

            st.write(
                "Scene Coverage:",
                show_value(
                    alert.get("scene_coverage_percent"),
                    "%"
                )
            )

            st.write(
                "Source Image:",
                alert.get("source_image", "Not available")
            )

            limitations = alert.get("limitations", [])

            if limitations:

                st.warning("Recorded Limitations")

                for limitation in limitations:
                    st.write(f"- {limitation}")

            with st.expander("View Complete Alert JSON"):

                st.json(alert)


# ============================================================
# DEMONSTRATION IMAGE TRANSFERS
# ============================================================

st.divider()

st.subheader("🛰️ Received Demonstration Image Transfers")

st.warning(
    "These are demonstration transfers over HTTP. "
    "They are not emergency alerts or actual satellite radio downlinks."
)

if not demos:

    st.info(
        "No demonstration image transfers have been received."
    )

else:

    demo_columns = st.columns(3)

    demo_columns[0].metric(
        "Total Transfers",
        len(demos)
    )

    received_count = sum(
        1 for demo in demos
        if str(demo.get("status", "")).upper() == "RECEIVED"
    )

    demo_columns[1].metric(
        "Successfully Received",
        received_count
    )

    total_bytes = sum(
        int(demo.get("size_bytes") or 0)
        for demo in demos
    )

    demo_columns[2].metric(
        "Total Data Received",
        f"{total_bytes / 1024:.1f} KB"
    )

    for index, demo in enumerate(
        reversed(demos),
        start=1
    ):

        metadata = demo.get("metadata") or {}

        demo_id = demo.get(
            "demo_id",
            "Unknown"
        )

        predicted_class = metadata.get(
            "predicted_class",
            "Unknown"
        )

        confidence = metadata.get("confidence")

        with st.expander(
            f"📦 Transfer {index} | {predicted_class.upper()} | {demo.get('status', 'UNKNOWN')}"
        ):

            image_col, details_col = st.columns(
                [1.3, 1]
            )

            with image_col:

                st.markdown("**Received Satellite Image**")

                try:

                    image_bytes = get_image(
                        demo.get("download_url")
                    )

                    if image_bytes:

                        st.image(
                            BytesIO(image_bytes),
                            use_container_width=True
                        )

                        st.download_button(
                            "⬇️ Download Image",
                            data=image_bytes,
                            file_name=demo.get(
                                "original_filename",
                                "satellite_image.jpg"
                            ),
                            mime=demo.get(
                                "content_type",
                                "image/jpeg"
                            ),
                            key=f"ieos_download_{demo_id}"
                        )

                    else:

                        st.warning(
                            "Image download URL is unavailable or invalid."
                        )

                except requests.exceptions.RequestException as exc:

                    st.error(
                        f"Unable to retrieve image: {exc}"
                    )

            with details_col:

                st.markdown("**Transfer Information**")

                st.write(
                    "Transfer ID:",
                    demo_id
                )

                st.write(
                    "Status:",
                    demo.get("status", "Unknown")
                )

                st.write(
                    "Receiver:",
                    demo.get("receiver", "Not available")
                )

                st.write(
                    "Received:",
                    format_time(demo.get("received_at"))
                )

                st.write(
                    "Original Filename:",
                    demo.get("original_filename", "Unknown")
                )

                st.write(
                    "File Size:",
                    f"{int(demo.get('size_bytes') or 0) / 1024:.2f} KB"
                )

                st.write(
                    "Predicted Class:",
                    str(predicted_class).upper()
                )

                if confidence is not None:

                    st.metric(
                        "Model Confidence",
                        f"{float(confidence) * 100:.2f}%"
                    )

            st.divider()

            st.markdown("**AI Analysis Metadata**")

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Tile Count",
                metadata.get("tile_count", 0)
            )

            m2.metric(
                "Flood Fraction",
                f"{float(metadata.get('flood_fraction') or 0) * 100:.2f}%"
            )

            m3.metric(
                "Bandwidth Used",
                f"{float(metadata.get('bandwidth_used') or 0) * 100:.2f}%"
            )

            probabilities = metadata.get(
                "class_probabilities",
                {}
            )

            if probabilities:

                st.markdown("**Class Probabilities**")

                for class_name, probability in probabilities.items():

                    st.write(
                        f"{class_name.title()}: "
                        f"{float(probability) * 100:.3f}%"
                    )

                    st.progress(
                        min(
                            max(float(probability), 0.0),
                            1.0
                        )
                    )

            action_summary = metadata.get(
                "action_summary",
                {}
            )

            if action_summary:

                st.markdown("**Adaptive Transmission Decisions**")

                st.json(action_summary)

            tile_predictions = metadata.get(
                "tile_predictions",
                []
            )

            if tile_predictions:

                st.markdown("**Tile-Level Transfer Details**")

                st.dataframe(
                    tile_predictions,
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                demo.get(
                    "note",
                    "Demonstration transfer only. Not an emergency alert."
                )
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "IEOS | Ground Station Control Center | "
    "Emergency Alerts and Demonstration Transfers"
)
