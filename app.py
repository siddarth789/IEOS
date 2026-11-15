"""
app.py - ROMEO mission-control dashboard.

Tab 1: Upload a satellite scene, configure downlink policy,
       and view classification, segmentation and transmission decisions.

Tab 2: View model quality metrics and evaluation results.

Run:
    streamlit run app.py
"""

import os
import json

import cv2
import numpy as np
import streamlit as st

from eo import config as C
from eo.decision import Policy
from eo.models import load_cls, load_unet
from eo.pipeline import (
    OnboardPipeline,
    render_overlay,
    tile_image,
    jpeg_bytes
)


def resize_to_tile_grid(rgb, tile_size):
    """Resize image proportionally to fit a complete tile grid."""

    h, w = rgb.shape[:2]

    target_w = max(tile_size, round(w / tile_size) * tile_size)
    target_h = max(tile_size, round(h / tile_size) * tile_size)

    scale = min(target_w / w, target_h / h)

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


# ---------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------

st.set_page_config(
    page_title="ROMEO onboard EO",
    layout="wide"
)


# ---------------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------------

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

    with open(meta_path, "r") as f:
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


# ---------------------------------------------------------------
# DASHBOARD HEADER
# ---------------------------------------------------------------

st.title("ROMEO - onboard Earth-observation triage")

st.caption(
    "Adaptive energy-aware satellite image classification, "
    "flood segmentation and intelligent data transmission."
)


# ---------------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------------

try:
    loaded = load_models()

except Exception as e:
    st.error(f"Model loading failed: {e}")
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
        f"Missing classifier classes in metadata: {missing_classes}"
    )

    st.stop()


# ---------------------------------------------------------------
# TABS
# ---------------------------------------------------------------

tab1, tab2 = st.tabs(
    ["Live scene", "Model quality"]
)


# ===============================================================
# TAB 1: LIVE SCENE
# ===============================================================

with tab1:

    # -----------------------------------------------------------
    # SIDEBAR: DOWNLINK POLICY
    # -----------------------------------------------------------

    with st.sidebar:

        st.header("Downlink policy")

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

        st.header("Pass budget")

        pct = st.slider(
            "Downlink budget (% of raw scene size)",
            5,
            100,
            40,
            5
        )

    # -----------------------------------------------------------
    # IMAGE UPLOAD
    # -----------------------------------------------------------

    up = st.file_uploader(
        "Upload satellite scene",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if up is not None:

        file_bytes = np.frombuffer(
            up.read(),
            dtype=np.uint8
        )

        bgr = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if bgr is None:

            st.error(
                "Unable to read this image. "
                "Upload a valid JPG, JPEG, PNG or BMP image."
            )

            st.stop()

        rgb = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2RGB
        )

        # -------------------------------------------------------
        # RESIZE IMAGE TO TILE GRID
        # -------------------------------------------------------

        original_h, original_w = rgb.shape[:2]

        rgb = resize_to_tile_grid(
            rgb,
            meta["img_size"]
        )

        new_h, new_w = rgb.shape[:2]

        st.info(
            f"Original image: {original_w} x {original_h} | "
            f"Processed image: {new_w} x {new_h}"
        )

        st.subheader("Uploaded satellite scene")

        st.image(
            rgb,
            use_container_width=True
        )

        # -------------------------------------------------------
        # INITIALIZE PIPELINE
        # -------------------------------------------------------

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

        # -------------------------------------------------------
        # RUN PIPELINE
        # -------------------------------------------------------

        with st.spinner(
            "Running onboard classification and segmentation..."
        ):

            rep = pipe.process(
                rgb,
                raw * pct / 100
            )

        s = rep.summary

        # -------------------------------------------------------
        # PERFORMANCE METRICS
        # -------------------------------------------------------

        st.subheader("Mission summary")

        c = st.columns(5)

        c[0].metric(
            "Tiles",
            s["n_tiles"]
        )

        c[1].metric(
            "Bandwidth used",
            f"{s['bandwidth_used'] * 100:.1f}%"
        )

        c[2].metric(
            "Priority tiles",
            s["priority_tiles"]
        )

        c[3].metric(
            "Priority lost to budget",
            s["priority_dropped"]
        )

        c[4].metric(
            "Predicted flooded area",
            f"{s['flood_fraction'] * 100:.1f}%"
        )

        # -------------------------------------------------------
        # OVERLAY VISUALIZATION
        # -------------------------------------------------------

        st.subheader("Satellite scene analysis")

        overlay = render_overlay(
            rep,
            pipe.tile
        )

        st.image(
            overlay,
            use_container_width=True,
            caption=(
                "Red = priority | Green = send | "
                "Amber = compress | Grey = ignore | "
                "Cyan = predicted water mask"
            )
        )

        st.caption(
            f"Latency on this machine - "
            f"Classification: {s['classify_ms']:.0f} ms | "
            f"Segmentation: {s['segment_ms']:.0f} ms"
        )

        # -------------------------------------------------------
        # CLASSIFICATION PROBABILITIES
        # -------------------------------------------------------

        st.subheader("Detailed tile predictions")

        st.caption(
            "Each class probability is displayed separately. "
            "The winning class is the model's highest probability."
        )

        prediction_rows = []

        for t in rep.tiles:

            row = {
                "Tile": f"({t.row},{t.col})",
                "Predicted": t.pred,
                "Confidence": round(t.conf, 3),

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
                "Bytes sent": t.sent_bytes,
                "Water pixels": t.water_px,
                "Reason": t.reason
            }

            prediction_rows.append(row)

        st.dataframe(
            prediction_rows,
            use_container_width=True,
            hide_index=True
        )

        # -------------------------------------------------------
        # ACTION SUMMARY
        # -------------------------------------------------------

        st.subheader("Downlink decision summary")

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

    else:

        st.info(
            "Upload a satellite scene larger than one tile "
            "(for example, 900 x 900 pixels) to see tiling, "
            "classification, segmentation and downlink decisions."
        )


# ===============================================================
# TAB 2: MODEL QUALITY
# ===============================================================

with tab2:

    st.subheader("Classifier evaluation")

    # -----------------------------------------------------------
    # CLASSIFIER METRICS
    # -----------------------------------------------------------

    c = st.columns(4)

    c[0].metric(
        "Test accuracy",
        f"{meta['test_accuracy'] * 100:.1f}%"
    )

    c[1].metric(
        "Macro F1",
        f"{meta['macro_f1']:.3f}"
    )

    c[2].metric(
        "Flood recall",
        f"{meta['per_class']['flood']['recall']:.3f}"
    )

    c[3].metric(
        "ECE (calibrated)",
        f"{meta['ece_after']:.3f}"
    )

    # -----------------------------------------------------------
    # EVALUATION VISUALIZATIONS
    # -----------------------------------------------------------

    st.subheader("Evaluation visualizations")

    visualizations = [
        ("confusion_matrix.png", "Confusion matrix"),
        ("training_curves.png", "Training curves"),
        ("reliability.png", "Reliability diagram")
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

    # -----------------------------------------------------------
    # FULL EVALUATION REPORT
    # -----------------------------------------------------------

    report_path = os.path.join(
        "results",
        "REPORT.md"
    )

    if os.path.exists(report_path):

        with st.expander(
            "Full evaluation report"
        ):

            with open(report_path, "r", encoding="utf-8") as f:

                st.markdown(
                    f.read()
                )

        # Additional evaluation charts.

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
                    caption=filename.replace(".png", "").replace("_", " ").title()
                )

    else:

        st.info(
            "Full evaluation report not found at results/REPORT.md."
        )