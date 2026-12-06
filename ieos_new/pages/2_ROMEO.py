
from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from datetime import datetime, timezone

import cv2
import numpy as np
import requests
import streamlit as st

# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IEOS_DIR = Path(__file__).resolve().parents[1]

for path in (str(PROJECT_ROOT), str(IEOS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from style import load_theme

from eo import config as C
from eo.decision import Policy
from eo.models import load_cls, load_unet
from eo.pipeline import (
    OnboardPipeline,
    render_overlay,
    tile_image,
    jpeg_bytes,
)

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

load_theme()

st.title("🛰️ IEOS | Satellite AI Analysis")
st.caption(
    "Intelligent Earth Observation System — satellite image "
    "classification, segmentation and adaptive data transmission."
)

GROUND_STATION_URL = os.environ.get(
    "ROMEO_GROUND_STATION_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

API_TOKEN = os.environ.get("ROMEO_API_TOKEN")

MAX_UPLOAD_SIZE = 25 * 1024 * 1024

# ------------------------------------------------------------
# IMAGE RESIZING
# ------------------------------------------------------------

def resize_to_tile_grid(rgb, tile_size):
    """Resize and pad an image to a complete tile grid."""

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
        cv2.INTER_AREA if scale < 1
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


# ------------------------------------------------------------
# MODEL LOADING
# ------------------------------------------------------------

@st.cache_resource
def load_models():

    cls_path = os.path.join(
        C.OUT_DIR,
        "satellite_cls.keras"
    )

    meta_path = os.path.join(
        C.OUT_DIR,
        "cls_meta.json"
    )

    seg_path = os.path.join(
        C.OUT_DIR,
        "water_unet.keras"
    )

    if not os.path.exists(cls_path):
        raise FileNotFoundError(
            f"Classifier model not found: {cls_path}"
        )

    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Classifier metadata not found: {meta_path}"
        )

    with open(meta_path, "r", encoding="utf-8") as file:
        meta = json.load(file)

    cls_model = load_cls(cls_path)

    seg_model = (
        load_unet(seg_path)
        if os.path.exists(seg_path)
        else None
    )

    return cls_model, seg_model, meta


try:
    cls, seg, meta = load_models()

except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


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
        f"Required classifier classes are missing: {missing_classes}"
    )
    st.stop()


# ------------------------------------------------------------
# MAIN TABS
# ------------------------------------------------------------

tab_live, tab_quality = st.tabs([
    "🛰️ Live Scene Analysis",
    "📊 Model Quality"
])


# ============================================================
# TAB 1 — LIVE SCENE ANALYSIS
# ============================================================

with tab_live:

    st.subheader("Satellite Image Processing")

    st.markdown(
        "Upload a satellite scene to run the trained classifier, "
        "segmentation model and adaptive downlink pipeline."
    )

    # --------------------------------------------------------
    # POLICY SETTINGS
    # --------------------------------------------------------

    with st.sidebar:

        st.subheader("⚙️ AI Downlink Policy")

        dp = st.slider(
            "Disaster threshold P(fire) + P(flood)",
            0.05,
            0.90,
            0.30,
            0.05,
            key="ieos_disaster_threshold"
        )

        ub = st.slider(
            "Uncertain below (compress)",
            0.30,
            0.90,
            0.60,
            0.05,
            key="ieos_uncertain_threshold"
        )

        ic = st.slider(
            "Ignore cloud above",
            0.50,
            1.00,
            0.85,
            0.05,
            key="ieos_cloud_threshold"
        )

        il = st.slider(
            "Ignore land above",
            0.50,
            1.00,
            0.90,
            0.05,
            key="ieos_land_threshold"
        )

        st.divider()

        st.subheader("📡 Transmission Budget")

        pct = st.slider(
            "Downlink budget (% of raw scene size)",
            5,
            100,
            40,
            5,
            key="ieos_downlink_budget"
        )

    # --------------------------------------------------------
    # IMAGE UPLOAD
    # --------------------------------------------------------

    uploaded_file = st.file_uploader(
        "Upload Satellite Image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="ieos_satellite_uploader"
    )

    if uploaded_file is None:

        st.info(
            "Upload a satellite image to begin AI analysis."
        )

        st.markdown("### Processing pipeline")

        col1, col2, col3, col4 = st.columns(4)

        col1.markdown("**01 — Upload**")
        col1.caption("Receive satellite imagery.")

        col2.markdown("**02 — AI Analysis**")
        col2.caption("Classification and segmentation.")

        col3.markdown("**03 — Decision**")
        col3.caption("Prioritize and compress tiles.")

        col4.markdown("**04 — Transmission**")
        col4.caption("Prepare data for Ground Station.")

    else:

        original_image_bytes = uploaded_file.getvalue()

        if len(original_image_bytes) > MAX_UPLOAD_SIZE:
            st.error("Image exceeds the 25 MB upload limit.")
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

        rgb_original = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2RGB
        )

        st.subheader("Uploaded Satellite Scene")

        st.image(
            rgb_original,
            use_container_width=True
        )

        # ----------------------------------------------------
        # PREPROCESSING
        # ----------------------------------------------------

        rgb = resize_to_tile_grid(
            rgb_original,
            meta["img_size"]
        )

        new_h, new_w = rgb.shape[:2]

        st.caption(
            f"Original: {original_w} × {original_h} pixels | "
            f"Processed: {new_w} × {new_h} pixels"
        )

        # ----------------------------------------------------
        # PIPELINE INITIALIZATION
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
            jpeg_bytes(tile, C.JPEG_FULL_Q)
            for tile in tiles
        )

        # ----------------------------------------------------
        # RUN INFERENCE
        # ----------------------------------------------------

        with st.spinner(
            "IEOS is analyzing the satellite scene..."
        ):

            rep = pipe.process(
                rgb,
                raw * pct / 100
            )

        summary = rep.summary

        st.success("Satellite scene analysis completed.")

        # ----------------------------------------------------
        # MISSION METRICS
        # ----------------------------------------------------

        st.subheader("Mission Summary")

        metrics = st.columns(5)

        metrics[0].metric(
            "Total Tiles",
            summary["n_tiles"]
        )

        metrics[1].metric(
            "Bandwidth Used",
            f"{summary['bandwidth_used'] * 100:.1f}%"
        )

        metrics[2].metric(
            "Priority Tiles",
            summary["priority_tiles"]
        )

        metrics[3].metric(
            "Priority Dropped",
            summary["priority_dropped"]
        )

        metrics[4].metric(
            "Predicted Flood Area",
            f"{summary['flood_fraction'] * 100:.1f}%"
        )

        # ----------------------------------------------------
        # VISUALIZATION
        # ----------------------------------------------------

        st.divider()

        st.subheader("AI Scene Visualization")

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

        latency1, latency2 = st.columns(2)

        latency1.metric(
            "Classification Latency",
            f"{summary['classify_ms']:.0f} ms"
        )

        latency2.metric(
            "Segmentation Latency",
            f"{summary['segment_ms']:.0f} ms"
        )

        # ----------------------------------------------------
        # TILE PREDICTIONS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Tile-Level Predictions")

        prediction_rows = []

        for tile in rep.tiles:

            row = {
                "Tile": f"({tile.row},{tile.col})",
                "Predicted Class": tile.pred,
                "Confidence": round(float(tile.conf), 4),

                "Fire": round(
                    float(tile.probs[classes.index("fire")]), 4
                ),

                "Flood": round(
                    float(tile.probs[classes.index("flood")]), 4
                ),

                "Water": round(
                    float(tile.probs[classes.index("water")]), 4
                ),

                "Cloud": round(
                    float(tile.probs[classes.index("cloud")]), 4
                ),

                "Land": round(
                    float(tile.probs[classes.index("land")]), 4
                ),

                "Action": tile.action,
                "Delivered": tile.delivered,
                "Bytes Sent": tile.sent_bytes,
                "Water Pixels": tile.water_px,
                "Reason": tile.reason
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

        st.subheader("Adaptive Downlink Decisions")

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
                summary["actions"][name]
            )

        # ----------------------------------------------------
        # GROUND STATION DEMO TRANSFER
        # ----------------------------------------------------

        st.divider()

        st.subheader("📡 Ground Station Image Transfer")

        st.warning(
            "Demonstration transfer only. This is a local HTTP "
            "transfer, not a satellite radio downlink or emergency alert."
        )

        st.write(
            "Send the analyzed image and its metadata to the "
            "IEOS Ground Station."
        )

        # ----------------------------------------------------
        # BUILD TRANSFER METADATA
        # ----------------------------------------------------

        class_probabilities = {}

        for class_name in classes:

            index = classes.index(class_name)

            values = [
                float(tile.probs[index])
                for tile in rep.tiles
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

        for tile in rep.tiles:

            action = str(tile.action)

            action_summary[action] = (
                action_summary.get(action, 0) + 1
            )

        tile_metadata = []

        for tile in rep.tiles:

            tile_metadata.append({
                "row": int(tile.row),
                "col": int(tile.col),
                "predicted_class": str(tile.pred),
                "confidence": float(tile.conf),
                "action": str(tile.action),
                "delivered": bool(tile.delivered),
                "sent_bytes": int(tile.sent_bytes),
                "water_pixels": int(tile.water_px),
                "reason": str(tile.reason)
            })

        metadata = {
            "transfer_type": "DEMO_IMAGE_TRANSFER",
            "system": "IEOS",

            "original_filename": uploaded_file.name,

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
                summary["flood_fraction"]
            ),

            "bandwidth_used": float(
                summary["bandwidth_used"]
            ),

            "action_summary": action_summary,

            "tile_predictions": tile_metadata,

            "note": (
                "Demonstration image transfer only. "
                "Not an emergency alert."
            )
        }

        # ----------------------------------------------------
        # SEND DEMO IMAGE
        # ----------------------------------------------------

        if st.button(
            "📡 Send Image to Ground Station",
            type="primary",
            use_container_width=True,
            key="ieos_demo_transfer"
        ):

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

                    if response.status_code in (200, 201):

                        result = response.json()

                        if result.get("acknowledged") is True:

                            st.success(
                                "Ground Station acknowledged the demo transfer."
                            )

                            st.json(result)

                            st.session_state[
                                "ieos_last_demo_transfer"
                            ] = result

                        else:

                            st.error(
                                "Ground Station did not confirm the transfer."
                            )

                            st.json(result)

                    else:

                        st.error(
                            f"Transfer rejected. HTTP {response.status_code}"
                        )

                        try:
                            st.json(response.json())
                        except ValueError:
                            st.code(response.text)

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Cannot connect to Ground Station. "
                        f"Check that the API is running at {GROUND_STATION_URL}"
                    )

                except requests.exceptions.Timeout:

                    st.error(
                        "Ground Station transfer timed out."
                    )

                except requests.exceptions.RequestException as exc:

                    st.error(
                        f"Transfer request failed: {exc}"
                    )

                except ValueError as exc:

                    st.error(
                        f"Invalid Ground Station response: {exc}"
                    )

        # ----------------------------------------------------
        # LAST TRANSFER
        # ----------------------------------------------------

        last_result = st.session_state.get(
            "ieos_last_demo_transfer"
        )

        if last_result:

            st.caption("Last demo transfer result")

            st.write(
                "Demo ID:",
                last_result.get("demo_id", "Unavailable")
            )

            st.write(
                "Status:",
                last_result.get("status", "Unknown")
            )


# ============================================================
# TAB 2 — MODEL QUALITY
# ============================================================

with tab_quality:

    st.subheader("Classifier Evaluation")

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    try:

        metric_cols = st.columns(4)

        metric_cols[0].metric(
            "Test Accuracy",
            f"{meta['test_accuracy'] * 100:.1f}%"
        )

        metric_cols[1].metric(
            "Macro F1",
            f"{meta['macro_f1']:.3f}"
        )

        metric_cols[2].metric(
            "Flood Recall",
            f"{meta['per_class']['flood']['recall']:.3f}"
        )

        metric_cols[3].metric(
            "Calibrated ECE",
            f"{meta['ece_after']:.3f}"
        )

    except (KeyError, TypeError, ValueError):

        st.warning(
            "Some evaluation metrics are not available in cls_meta.json."
        )

    # --------------------------------------------------------
    # CLASSIFIER VISUALIZATIONS
    # --------------------------------------------------------

    st.divider()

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

        else:

            st.caption(
                f"{caption}: visualization file not found."
            )

    # --------------------------------------------------------
    # EVALUATION REPORT
    # --------------------------------------------------------

    st.divider()

    st.subheader("Full Evaluation Report")

    report_path = PROJECT_ROOT / "results" / "REPORT.md"

    if report_path.exists():

        with st.expander("Open Evaluation Report"):

            with open(
                report_path,
                "r",
                encoding="utf-8"
            ) as file:

                st.markdown(file.read())

    else:

        st.info(
            "Evaluation report not found at results/REPORT.md."
        )

    # --------------------------------------------------------
    # ROBUSTNESS AND POLICY VISUALIZATIONS
    # --------------------------------------------------------

    st.subheader("Robustness and Policy Evaluation")

    result_images = [
        "robustness.png",
        "policy_sweep.png",
        "selective_prediction.png"
    ]

    for filename in result_images:

        path = PROJECT_ROOT / "results" / filename

        if path.exists():

            st.image(
                str(path),
                caption=filename.replace(
                    ".png", ""
                ).replace(
                    "_", " "
                ).title(),
                width=620
            )

        else:

            st.caption(
                f"{filename} not found."
            )


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.divider()

st.caption(
    "IEOS — Intelligent Earth Observation System | "
    "Satellite AI Analysis Module"
)
