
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

def get_transfers():

    response = requests.get(
        f"{API_BASE}/api/demo",
        headers=HEADERS,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    if isinstance(data, list):
        return data

    return data.get("demos", [])


def get_image(download_url):

    if not download_url:
        return None

    # Only permit image downloads from the demo image endpoint.
    if not download_url.startswith("/api/demo/"):
        return None

    response = requests.get(
        API_BASE + download_url,
        headers=HEADERS,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    return response.content


def format_time(value):

    if not value:
        return "Not available"

    try:

        dt = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

        return dt.astimezone().strftime(
            "%d %b %Y, %I:%M %p"
        )

    except (ValueError, TypeError):

        return str(value)


def safe_float(value, default=0.0):

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ============================================================
# HEADER
# ============================================================

st.title("🖼️ IEOS Satellite Image Gallery")

st.caption(
    "Explore received satellite imagery, AI classifications, "
    "confidence scores and adaptive transmission decisions."
)

header1, header2 = st.columns([4, 1])

with header2:

    if st.button(
        "🔄 Refresh Gallery",
        use_container_width=True
    ):
        st.rerun()


st.divider()


# ============================================================
# FETCH TRANSFERS
# ============================================================

try:

    with st.spinner("Loading received satellite images..."):

        transfers = get_transfers()

except requests.exceptions.ConnectionError:

    st.error(
        "Cannot connect to IEOS Ground Station. "
        "Start the FastAPI backend and refresh this page."
    )

    st.code(
        "uvicorn eo.ground_station:app --host 127.0.0.1 --port 8000",
        language="powershell"
    )

    st.stop()

except requests.exceptions.RequestException as exc:

    st.error(
        f"Unable to retrieve satellite images: {exc}"
    )

    st.stop()


# ============================================================
# FILTER DATA
# ============================================================

transfers = list(reversed(transfers))

all_classes = sorted({
    str(
        (item.get("metadata") or {}).get(
            "predicted_class",
            "Unknown"
        )
    ).lower()
    for item in transfers
})

all_statuses = sorted({
    str(item.get("status", "Unknown")).upper()
    for item in transfers
})


# ============================================================
# GALLERY STATISTICS
# ============================================================

st.subheader("Gallery Statistics")

total_images = len(transfers)

total_bytes = sum(
    int(item.get("size_bytes") or 0)
    for item in transfers
)

received_images = sum(
    1 for item in transfers
    if str(item.get("status", "")).upper() == "RECEIVED"
)

stats = st.columns(4)

stats[0].metric(
    "Total Images",
    total_images
)

stats[1].metric(
    "Successfully Received",
    received_images
)

stats[2].metric(
    "Total Data",
    f"{total_bytes / 1024:.1f} KB"
)

stats[3].metric(
    "Detected Classes",
    len(all_classes)
)


# ============================================================
# SEARCH AND FILTERS
# ============================================================

st.divider()

st.subheader("Search and Filter Satellite Images")

filter1, filter2, filter3 = st.columns(3)

with filter1:

    selected_class = st.selectbox(
        "Predicted Class",
        ["All"] + all_classes
    )

with filter2:

    selected_status = st.selectbox(
        "Transfer Status",
        ["All"] + all_statuses
    )

with filter3:

    search_text = st.text_input(
        "Search Filename",
        placeholder="Enter image filename..."
    )


filtered = []

for item in transfers:

    metadata = item.get("metadata") or {}

    predicted_class = str(
        metadata.get("predicted_class", "unknown")
    ).lower()

    status = str(
        item.get("status", "unknown")
    ).upper()

    filename = str(
        item.get("original_filename", "")
    )

    if (
        selected_class != "All"
        and predicted_class != selected_class
    ):
        continue

    if (
        selected_status != "All"
        and status != selected_status
    ):
        continue

    if (
        search_text
        and search_text.lower() not in filename.lower()
    ):
        continue

    filtered.append(item)


st.caption(
    f"Showing {len(filtered)} of {total_images} images"
)


# ============================================================
# EMPTY STATE
# ============================================================

if not transfers:

    st.info(
        "No satellite images have been received yet. "
        "Upload and transfer an image from Satellite AI Analysis."
    )

elif not filtered:

    st.warning(
        "No images match the selected filters."
    )


# ============================================================
# IMAGE GALLERY
# ============================================================

else:

    st.divider()

    st.subheader("Received Satellite Images")

    # Two-column responsive gallery.
    for start in range(0, len(filtered), 2):

        columns = st.columns(2)

        for offset, col in enumerate(columns):

            index = start + offset

            if index >= len(filtered):
                break

            item = filtered[index]

            metadata = item.get("metadata") or {}

            demo_id = item.get(
                "demo_id",
                f"image_{index}"
            )

            filename = item.get(
                "original_filename",
                "Unknown image"
            )

            predicted_class = str(
                metadata.get(
                    "predicted_class",
                    "Unknown"
                )
            ).upper()

            confidence = safe_float(
                metadata.get("confidence")
            )

            status = str(
                item.get("status", "Unknown")
            ).upper()

            with col:

                with st.container(border=True):

                    st.markdown(
                        f"### 🛰️ {filename}"
                    )

                    st.caption(
                        f"Transfer ID: {demo_id}"
                    )

                    # ------------------------------------------------
                    # IMAGE PREVIEW
                    # ------------------------------------------------

                    image_bytes = None

                    try:

                        image_bytes = get_image(
                            item.get("download_url")
                        )

                        if image_bytes:

                            st.image(
                                BytesIO(image_bytes),
                                use_container_width=True
                            )

                        else:

                            st.warning(
                                "Image preview unavailable."
                            )

                    except requests.exceptions.RequestException as exc:

                        st.error(
                            f"Image loading failed: {exc}"
                        )

                    # ------------------------------------------------
                    # PREDICTION
                    # ------------------------------------------------

                    st.markdown(
                        f"**Predicted Class:** {predicted_class}"
                    )

                    st.metric(
                        "Model Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                    st.progress(
                        min(max(confidence, 0.0), 1.0)
                    )

                    # ------------------------------------------------
                    # TRANSFER DETAILS
                    # ------------------------------------------------

                    left, right = st.columns(2)

                    left.metric(
                        "Transfer Status",
                        status
                    )

                    right.metric(
                        "Tile Count",
                        metadata.get("tile_count", 0)
                    )

                    st.caption(
                        "Received: "
                        + format_time(item.get("received_at"))
                    )

                    st.caption(
                        "Receiver: "
                        + str(
                            item.get(
                                "receiver",
                                "Not available"
                            )
                        )
                    )

                    # ------------------------------------------------
                    # IMAGE DOWNLOAD
                    # ------------------------------------------------

                    if image_bytes:

                        st.download_button(
                            "⬇️ Download Satellite Image",
                            data=image_bytes,
                            file_name=filename,
                            mime=item.get(
                                "content_type",
                                "image/jpeg"
                            ),
                            key=f"gallery_download_{demo_id}",
                            use_container_width=True
                        )

                    # ------------------------------------------------
                    # EXPANDABLE DETAILS
                    # ------------------------------------------------

                    with st.expander(
                        "View AI and Transmission Details"
                    ):

                        st.markdown("**Class Probabilities**")

                        probabilities = metadata.get(
                            "class_probabilities",
                            {}
                        )

                        if probabilities:

                            for name, probability in probabilities.items():

                                value = safe_float(probability)

                                st.write(
                                    f"{name.title()}: "
                                    f"{value * 100:.2f}%"
                                )

                                st.progress(
                                    min(max(value, 0.0), 1.0)
                                )

                        st.divider()

                        st.markdown("**Scene Information**")

                        st.write(
                            "Original Dimensions:",
                            f"{metadata.get('original_width', 'N/A')} × "
                            f"{metadata.get('original_height', 'N/A')}"
                        )

                        st.write(
                            "Processed Dimensions:",
                            f"{metadata.get('processed_width', 'N/A')} × "
                            f"{metadata.get('processed_height', 'N/A')}"
                        )

                        st.write(
                            "Flood Fraction:",
                            f"{safe_float(metadata.get('flood_fraction')) * 100:.2f}%"
                        )

                        st.write(
                            "Bandwidth Used:",
                            f"{safe_float(metadata.get('bandwidth_used')) * 100:.2f}%"
                        )

                        st.divider()

                        st.markdown(
                            "**Adaptive Transmission Decisions**"
                        )

                        action_summary = metadata.get(
                            "action_summary",
                            {}
                        )

                        if action_summary:
                            st.json(action_summary)
                        else:
                            st.info(
                                "No action summary available."
                            )

                        st.divider()

                        st.markdown(
                            "**Tile-Level Predictions**"
                        )

                        tile_predictions = metadata.get(
                            "tile_predictions",
                            []
                        )

                        if tile_predictions:

                            st.dataframe(
                                tile_predictions,
                                use_container_width=True,
                                hide_index=True
                            )

                        else:

                            st.info(
                                "No tile-level information available."
                            )

                        st.divider()

                        st.markdown("**Complete Transfer Metadata**")

                        st.json(metadata)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "IEOS | Satellite Image Gallery | "
    "Received Demonstration Image Archive"
)

st.caption(
    "AI predictions are model outputs, not verified real-world "
    "disaster reports. Demo transfers are not emergency alerts."
)
