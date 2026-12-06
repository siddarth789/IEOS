
"""
ROMEO-EO Onboard Mission Control
Satellite image classification, segmentation,
adaptive downlink and Ground Station demo transfer.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import os
import json
from datetime import datetime, timezone

import cv2
import numpy as np
import requests
import streamlit as st

from eo import config as C
from eo.decision import Policy
from eo.models import load_cls, load_unet
from eo.pipeline import (
    OnboardPipeline,
    render_overlay,
    tile_image,
    jpeg_bytes,
)


# ============================================================
# CONFIGURATION
# ============================================================

GROUND_STATION_URL = os.environ.get(
    "ROMEO_GROUND_STATION_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

API_TOKEN = os.environ.get("ROMEO_API_TOKEN")

MAX_UPLOAD_SIZE = 25 * 1024 * 1024


# ============================================================
# IMAGE RESIZING
# ============================================================

def resize_to_tile_grid(rgb, tile_size):
    """Resize and pad image to a complete tile grid."""

    h, w = rgb.shape[:2]

    target_w = max(
        tile_size,
        round(w / tile_size) * tile_size
    )

    target_h = max(
        tile_size,
        round(h / tile_size) * tile_size
    )

    scale = min(
        target_w / w,
        target_h / h
    )

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_CUBIC
    )

    resized = cv2.resize(
        rgb,
        (new_w, new_h),
        interpolation=interpolation
    )

    pad_w = target_w - new_w
    pad_h = target_h - new_h

    top = pad_h // 2
    bottom = pad_h - top

    left = pad_w // 2
    right = pad_w - left

    if pad_w or pad_h:

        resized = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_REFLECT_101
        )

    return resized


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ROMEO Onboard EO",
    page_icon="🛰️",
    layout="wide"
)

st.title("🛰️ ROMEO - Onboard Earth Observation")

st.caption(
    "Adaptive energy-aware satellite image classification, "
    "flood segmentation and intelligent data transmission."
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_models():

    cls_path = os.path.join(
        C.OUT_DIR,
        "satellite_cls.keras"
    )

    if not os.path.exists(cls_path):
        return None

    meta_path = os.path.join(
        C.OUT_DIR,
        "cls_meta.json"
    )

    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            "Classifier metadata not found: " + meta_path
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    seg_path = os.path.join(
        C.OUT_DIR,
        "water_unet.keras"
    )

    cls_model = load_cls(cls_path)

    seg_model = (
        load_unet(seg_path)
        if os.path.exists(seg_path)
        else None
    )

    return cls_model, seg_model, meta


try:
    loaded = load_models()

except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


if loaded is None:

    st.error(
        "No trained classifier found. "
        "Run train_cls.py first."
    )

    st.stop()


cls, seg, meta = loaded

classes = meta["classes"]

required_classes = [
    "fire",
    "flood",
    "water",
    "cloud",
    "land"
]

missing_classes = [
    name for name in required_classes
    if name not in classes
]

if missing_classes:

    st.error(
        f"Missing classifier classes: {missing_classes}"
    )

    st.stop()


# ============================================================
# TABS
# ============================================================

tab1, tab2 = st.tabs(
    [
        "Live Scene",
        "Model Quality"
    ]
)


# ============================================================
# TAB 1 - LIVE SCENE
# ============================================================

with tab1:

    # --------------------------------------------------------
    # SIDEBAR POLICY SETTINGS
    # --------------------------------------------------------

    with st.sidebar:

        st.header("Downlink Policy")

        dp = st.slider(
            "Disaster threshold P(fire)+P(flood)",
            0.05,
            0.90,
            0.30,
            0.05
        )

        ub = st.slider(
            "Uncertain below (compress)",
            0.30,
            0.90,
            0.60,
            0.05
        )

        ic = st.slider(
            "Ignore cloud above",
            0.50,
            1.00,
            0.85,
            0.05
        )

        il = st.slider(
            "Ignore land above",
            0.50,
            1.00,
            0.90,
            0.05
        )

        st.header("Pass Budget")

        pct = st.slider(
            "Downlink budget (% of raw scene size)",
            5,
            100,
            40,
            5
        )

    # --------------------------------------------------------
    # IMAGE UPLOADER
    # --------------------------------------------------------

    up = st.file_uploader(
        "Upload Satellite Scene",
        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp"
        ],
        key="satellite_uploader"
    )

    if up is None:

        st.info(
            "Upload a satellite image to begin classification, "
            "segmentation and intelligent downlink analysis."
        )

    else:

        # Read uploaded bytes once.
        original_image_bytes = up.getvalue()

        if len(original_image_bytes) > MAX_UPLOAD_SIZE:

            st.error(
                "Image exceeds the 25 MB upload limit."
            )

            st.stop()

        if not original_image_bytes:

            st.error("Uploaded image is empty.")
            st.stop()

        # ----------------------------------------------------
        # DECODE IMAGE
        # ----------------------------------------------------

        file_array = np.frombuffer(
            original_image_bytes,
            dtype=np.uint8
        )

        bgr = cv2.imdecode(
            file_array,
            cv2.IMREAD_COLOR
        )

        if bgr is None:

            st.error(
                "Unable to decode this image. "
                "Upload a valid JPG, PNG or BMP."
            )

            st.stop()

        original_h, original_w = bgr.shape[:2]

        rgb = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2RGB
        )

        st.subheader("Uploaded Satellite Scene")

        st.image(
            rgb,
            use_container_width=True
        )

        # ----------------------------------------------------
        # RESIZE IMAGE TO TILE GRID
        # ----------------------------------------------------

        rgb = resize_to_tile_grid(
            rgb,
            meta["img_size"]
        )

        new_h, new_w = rgb.shape[:2]

        st.info(
            f"Original image: {original_w} x {original_h} | "
            f"Processed image: {new_w} x {new_h}"
        )

        # ----------------------------------------------------
        # INITIALIZE PIPELINE
        # ----------------------------------------------------

        pipe = OnboardPipeline(
            cls,
            seg,
            meta["temperature"],
            Policy(dp, ub, ic, il),
            classes,
            meta["img_size"]
        )

        tiles, _, _ = tile_image(
            rgb,
            pipe.tile
        )

        raw = sum(
            jpeg_bytes(t, C.JPEG_FULL_Q)
            for t in tiles
        )

        # ----------------------------------------------------
        # RUN ONBOARD PIPELINE
        # ----------------------------------------------------

        with st.spinner(
            "Running satellite image analysis..."
        ):

            rep = pipe.process(
                rgb,
                raw * pct / 100
            )

        s = rep.summary

        # ----------------------------------------------------
        # MISSION SUMMARY
        # ----------------------------------------------------

        st.subheader("Mission Summary")

        c = st.columns(5)

        c[0].metric(
            "Total Tiles",
            s["n_tiles"]
        )

        c[1].metric(
            "Bandwidth Used",
            f"{s['bandwidth_used'] * 100:.1f}%"
        )

        c[2].metric(
            "Priority Tiles",
            s["priority_tiles"]
        )

        c[3].metric(
            "Priority Dropped",
            s["priority_dropped"]
        )

        c[4].metric(
            "Predicted Flood Area",
            f"{s['flood_fraction'] * 100:.1f}%"
        )

        # ----------------------------------------------------
        # OVERLAY
        # ----------------------------------------------------

        st.subheader("Satellite Scene Analysis")

        overlay = render_overlay(
            rep,
            pipe.tile
        )

        st.image(
            overlay,
            use_container_width=True,
            caption=(
                "Red = Priority | Green = Send | "
                "Amber = Compress | Grey = Ignore | "
                "Cyan = Predicted Water Mask"
            )
        )

        st.caption(
            f"Classification latency: {s['classify_ms']:.0f} ms | "
            f"Segmentation latency: {s['segment_ms']:.0f} ms"
        )

        # ----------------------------------------------------
        # TILE PREDICTIONS
        # ----------------------------------------------------

        st.subheader("Detailed Tile Predictions")

        prediction_rows = []

        for t in rep.tiles:

            row = {
                "Tile": f"({t.row},{t.col})",
                "Predicted": t.pred,
                "Confidence": round(float(t.conf), 4),

                "Fire": round(
                    float(t.probs[classes.index("fire")]), 4
                ),

                "Flood": round(
                    float(t.probs[classes.index("flood")]), 4
                ),

                "Water": round(
                    float(t.probs[classes.index("water")]), 4
                ),

                "Cloud": round(
                    float(t.probs[classes.index("cloud")]), 4
                ),

                "Land": round(
                    float(t.probs[classes.index("land")]), 4
                ),

                "Action": t.action,
                "Delivered": t.delivered,
                "Bytes Sent": t.sent_bytes,
                "Water Pixels": t.water_px,
                "Reason": t.reason
            }

            prediction_rows.append(row)

        st.dataframe(
            prediction_rows,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # ACTION SUMMARY
        # ----------------------------------------------------

        st.subheader("Downlink Decision Summary")

        action_cols = st.columns(4)

        action_names = [
            "SEND_PRIORITY",
            "SEND",
            "COMPRESS",
            "IGNORE"
        ]

        action_labels = [
            "Priority",
            "Send",
            "Compress",
            "Ignore"
        ]

        for col, name, label in zip(
            action_cols,
            action_names,
            action_labels
        ):

            col.metric(
                label,
                s["actions"][name]
            )

        # ====================================================
        # DEMO IMAGE TRANSFER
        # ====================================================

        st.divider()

        st.subheader("Ground Station Image Transfer")

        st.warning(
            "This is a local HTTP demonstration transfer. "
            "It is not a satellite radio downlink or emergency alert."
        )

        st.write(
            "Send the analyzed satellite image and its metadata "
            "to the IEOS Ground Station."
        )

        # ----------------------------------------------------
        # BUILD METADATA
        # ----------------------------------------------------

        class_probabilities = {}

        for class_name in classes:

            index = classes.index(class_name)

            values = [
                float(t.probs[index])
                for t in rep.tiles
            ]

            class_probabilities[class_name] = float(
                np.mean(values)
            )

        total_probability = sum(
            class_probabilities.values()
        )

        if total_probability > 0:

            class_probabilities = {
                key: value / total_probability
                for key, value in class_probabilities.items()
            }

        predicted_class = max(
            class_probabilities,
            key=class_probabilities.get
        )

        confidence = float(
            class_probabilities[predicted_class]
        )

        action_summary = {}

        for t in rep.tiles:

            action = str(t.action)

            action_summary[action] = (
                action_summary.get(action, 0) + 1
            )

        tile_metadata = []

        for t in rep.tiles:

            tile_metadata.append({
                "row": int(t.row),
                "col": int(t.col),
                "predicted_class": str(t.pred),
                "confidence": float(t.conf),
                "action": str(t.action),
                "delivered": bool(t.delivered),
                "sent_bytes": int(t.sent_bytes),
                "water_pixels": int(t.water_px),
                "reason": str(t.reason),
            })

        metadata = {
            "transfer_type": "DEMO_IMAGE_TRANSFER",
            "system": "ROMEO-EO",

            "original_filename": up.name,

            "original_width": int(original_w),
            "original_height": int(original_h),

            "processed_width": int(new_w),
            "processed_height": int(new_h),

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "predicted_class": predicted_class,
            "confidence": confidence,

            "class_probabilities": class_probabilities,

            "tile_count": len(rep.tiles),

            "flood_fraction": float(
                s["flood_fraction"]
            ),

            "bandwidth_used": float(
                s["bandwidth_used"]
            ),

            "action_summary": action_summary,

            "tile_predictions": tile_metadata,

            "note": (
                "Demonstration image transfer only. "
                "Not an emergency alert."
            )
        }

        # ----------------------------------------------------
        # TRANSFER BUTTON
        # ----------------------------------------------------

        if st.button(
            "📡 DEMO IMAGE TRANSFER",
            type="primary",
            use_container_width=True,
            key="demo_transfer_button"
        ):

            # IMPORTANT:
            # Re-encode the decoded image as an actual JPEG.
            # This ensures extension, MIME type and file
            # signature all agree at the Ground Station.

            success, encoded_image = cv2.imencode(
                ".jpg",
                bgr,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    95
                ]
            )

            if not success:

                st.error(
                    "Could not encode satellite image as JPEG."
                )

            else:

                demo_image_bytes = encoded_image.tobytes()

                headers = {}

                if API_TOKEN:

                    headers["X-ROMEO-Token"] = API_TOKEN

                files = {
                    "file": (
                        "satellite_scene.jpg",
                        demo_image_bytes,
                        "image/jpeg"
                    )
                }

                form_data = {
                    "metadata": json.dumps(
                        metadata,
                        allow_nan=False
                    )
                }

                try:

                    with st.spinner(
                        "Transferring image to Ground Station..."
                    ):

                        response = requests.post(
                            f"{GROUND_STATION_URL}/api/demo",
                            files=files,
                            data=form_data,
                            headers=headers,
                            timeout=90
                        )

                    # ----------------------------------------
                    # CHECK RESPONSE
                    # ----------------------------------------

                    if response.status_code in (200, 201):

                        result = response.json()

                        if result.get("acknowledged") is True:

                            st.success(
                                "Ground Station successfully "
                                "acknowledged the demo transfer."
                            )

                            st.json(result)

                            st.session_state[
                                "last_demo_transfer"
                            ] = result

                        else:

                            st.error(
                                "Ground Station did not confirm "
                                "the image transfer."
                            )

                            st.json(result)

                    else:

                        st.error(
                            "Ground Station rejected the transfer. "
                            f"HTTP {response.status_code}"
                        )

                        try:
                            st.json(response.json())

                        except ValueError:
                            st.code(response.text)

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Could not connect to Ground Station. "
                        "Check that the API server is running "
                        "at " + GROUND_STATION_URL
                    )

                except requests.exceptions.Timeout:

                    st.error(
                        "Ground Station transfer timed out. "
                        "Check the API server before retrying."
                    )

                except requests.exceptions.RequestException as exc:

                    st.error(
                        f"Transfer request failed: {exc}"
                    )

                except ValueError as exc:

                    st.error(
                        f"Invalid response from Ground Station: {exc}"
                    )

        # ----------------------------------------------------
        # LAST TRANSFER RESULT
        # ----------------------------------------------------

        last_result = st.session_state.get(
            "last_demo_transfer"
        )

        if last_result:

            st.caption("Last successful demo transfer")

            st.write(
                "Demo ID:",
                last_result.get("demo_id", "Not available")
            )

            st.write(
                "Status:",
                last_result.get("status", "Unknown")
            )


# ============================================================
# TAB 2 - MODEL QUALITY
# ============================================================

with tab2:

    st.subheader("Classifier Evaluation")

    # --------------------------------------------------------
    # CLASSIFIER METRICS
    # --------------------------------------------------------

    c = st.columns(4)

    c[0].metric(
        "Test Accuracy",
        f"{meta['test_accuracy'] * 100:.1f}%"
    )

    c[1].metric(
        "Macro F1",
        f"{meta['macro_f1']:.3f}"
    )

    c[2].metric(
        "Flood Recall",
        f"{meta['per_class']['flood']['recall']:.3f}"
    )

    c[3].metric(
        "ECE Calibrated",
        f"{meta['ece_after']:.3f}"
    )

    # --------------------------------------------------------
    # EVALUATION VISUALIZATIONS
    # --------------------------------------------------------

    st.subheader("Evaluation Visualizations")

    visualizations = [
        ("confusion_matrix.png", "Confusion Matrix"),
        ("training_curves.png", "Training Curves"),
        ("reliability.png", "Reliability Diagram")
    ]

    for filename, caption in visualizations:

        path = os.path.join(
            C.OUT_DIR,
            filename
        )

        if os.path.exists(path):

            st.image(
                path,
                caption=caption,
                width=520
            )

    # --------------------------------------------------------
    # FULL EVALUATION REPORT
    # --------------------------------------------------------

    report_path = os.path.join(
        "results",
        "REPORT.md"
    )

    if os.path.exists(report_path):

        with st.expander("Full Evaluation Report"):

            with open(
                report_path,
                "r",
                encoding="utf-8"
            ) as f:

                st.markdown(f.read())

        for filename in (
            "robustness.png",
            "policy_sweep.png",
            "selective_prediction.png"
        ):

            path = os.path.join(
                "results",
                filename
            )

            if os.path.exists(path):

                st.image(
                    path,
                    width=620,
                    caption=filename.replace(
                        ".png", ""
                    ).replace(
                        "_", " "
                    ).title()
                )

    else:

        st.info(
            "Full evaluation report not found at "
            "results/REPORT.md."
        )
