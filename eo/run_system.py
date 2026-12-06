from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
import rasterio
import tensorflow as tf

from eo.mission_simulator import MissionSimulator
from eo.config import CLASSES, OUT_DIR
from eo.pipeline import OnboardPipeline
from eo.intelligence import analyze_disaster
from eo.geospatial import load_georeference
from eo.communication import create_alert, save_alert
from eo.alert_sender import send_alert, send_image
from eo.models import load_cls, load_unet


CLASSIFIER_PATH = Path(OUT_DIR) / "satellite_cls.keras"
SEGMENTATION_PATH = Path(OUT_DIR) / "water_unet.keras"
META_PATH = Path(OUT_DIR) / "cls_meta.json"

MIN_ALERT_CONFIDENCE = 0.70

# Flood model has failed empty-mask false-positive evaluation.
# Keep unvalidated flood transmission disabled.
ALLOW_UNVALIDATED_FLOOD_TRANSMISSION = False


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def load_pipeline():

    # Verify required files
    for path in (
        CLASSIFIER_PATH,
        SEGMENTATION_PATH,
        META_PATH
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required model file not found: {path}"
            )

    # Load classifier metadata
    with META_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Verify class ordering
    metadata_classes = metadata.get("classes")

    if metadata_classes != list(CLASSES):
        raise ValueError(
            f"Class ordering mismatch!\n"
            f"Metadata: {metadata_classes}\n"
            f"Config: {list(CLASSES)}"
        )

    # Load calibrated temperature
    temperature = float(metadata["temperature"])

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            f"Invalid calibration temperature: {temperature}"
        )

    # Load models
    classifier = load_cls(str(CLASSIFIER_PATH))
    segmentation = load_unet(str(SEGMENTATION_PATH))

    # Initialize pipeline with calibration
    pipeline = OnboardPipeline(
        cls_model=classifier,
        seg_model=segmentation,
        temperature=temperature,
        classes=CLASSES
    )

    print("\nIEOS MODEL INITIALIZATION")
    print("------------------------")
    print("Classifier loaded successfully")
    print("Segmentation model loaded successfully")
    print("Temperature:", pipeline.T)
    print("Class order:", pipeline.classes)

    return pipeline


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(image_path: str):

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    # Sentinel TIFF loading
    if path.suffix.lower() in [".tif", ".tiff"]:

        with rasterio.open(path) as src:

            if src.count < 3:
                raise ValueError(
                    f"TIFF requires at least 3 bands. Found: {src.count}"
                )

            # Sentinel-2: bands 4, 3, 2 (1-based)
            # Sentinel-1: use bands 1, 2, 3 as RGB-like input
            if src.count >= 4:
                bands = src.read([4, 3, 2]).astype(np.float32)
            else:
                bands = src.read([1, 2, 3]).astype(np.float32)

            image_rgb = np.transpose(bands, (1, 2, 0))

            # Convert to 8-bit RGB for the existing pipeline
            image_rgb = np.nan_to_num(image_rgb)

            p2 = np.percentile(image_rgb, 2)
            p98 = np.percentile(image_rgb, 98)

            if p98 > p2:
                image_rgb = (image_rgb - p2) / (p98 - p2)
            else:
                image_rgb = np.zeros_like(image_rgb)

            image_rgb = np.clip(image_rgb * 255, 0, 255)
            return image_rgb.astype(np.uint8)

    # Existing JPEG / PNG loading
    image_bgr = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR
    )

    if image_bgr is None:
        raise ValueError(
            "Could not read image. Use a supported 3-channel image."
        )

    return cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )


# ============================================================
# GEOREFERENCING
# ============================================================

def get_georeference(image_path: str):

    try:
        metadata = load_georeference(image_path)

        if metadata is None:
            return None, None

        if isinstance(metadata, dict):
            transform = metadata.get("transform")
            crs = metadata.get("crs")

        elif isinstance(metadata, (tuple, list)) and len(metadata) >= 2:
            transform, crs = metadata[0], metadata[1]

        else:
            raise ValueError(
                "Unexpected georeference metadata format."
            )

        if transform is None or crs is None:
            return None, None

        return transform, crs

    except Exception as exc:
        print("Georeferencing unavailable:", str(exc))
        return None, None


# ============================================================
# GROUND STATION URL
# ============================================================

def ground_station_base(endpoint: str) -> str:
    """Convert the alert endpoint into its ground-station base URL."""

    parsed = urlsplit(endpoint)

    if not parsed.scheme or not parsed.netloc:
        raise ValueError(
            "Invalid ground station endpoint."
        )

    return urlunsplit((
        parsed.scheme,
        parsed.netloc,
        "",
        "",
        "",
    )).rstrip("/")


# ============================================================
# TRANSMISSION VALIDATION
# ============================================================

def transmission_allowed(
    report: dict,
    allow_unvalidated_flood=False
):
    """Apply conservative transmission checks."""

    if not report.get("disaster_detected"):
        return False, "No disaster detected."

    disaster = str(
        report.get("disaster_type", "")
    ).upper()

    confidence = float(
        report.get("model_confidence", 0.0)
    )

    if confidence < MIN_ALERT_CONFIDENCE:
        return False, (
            f"Confidence {confidence:.2%} is below the "
            f"{MIN_ALERT_CONFIDENCE:.0%} transmission threshold."
        )

    if disaster == "FLOOD":

        if not allow_unvalidated_flood:
            return False, (
                "Flood transmission blocked: the current flood "
                "segmentation model has not passed validation."
            )

        if report.get("affected_pixels") is None:
            return False, "Flood extent is unavailable."

        if report.get("affected_pixels", 0) <= 0:
            return False, "No flood pixels were identified."

    return True, "Transmission checks passed."


# ============================================================
# MAIN IEOS SYSTEM
# ============================================================

def run_system(
    image_path: str,
    send: bool = False,
    endpoint: str = "http://127.0.0.1:8000/api/alerts",
    allow_unvalidated_flood: bool = False,
):

    print("\n" + "=" * 65)
    print("IEOS - ADAPTIVE ENERGY-AWARE EARTH OBSERVATION SYSTEM")
    print("=" * 65)

    # --------------------------------------------------------
    # STEP 1: LOAD IMAGE
    # --------------------------------------------------------

    print("\n[1] Loading satellite image...")

    image = load_image(image_path)

    print("Image loaded successfully")
    print("Image shape:", image.shape)
    print("Image file:", Path(image_path).name)

    # --------------------------------------------------------
    # STEP 2: LOAD MODELS
    # --------------------------------------------------------

    print("\n[2] Initializing AI models...")

    pipeline = load_pipeline()

    # --------------------------------------------------------
    # STEP 3: GEOREFERENCING
    # --------------------------------------------------------

    print("\n[3] Reading geospatial information...")

    transform, crs = get_georeference(image_path)

    if transform is None:
        print("Georeferencing unavailable.")
    else:
        print("Georeferencing loaded.")
        print("CRS:", crs)

    # --------------------------------------------------------
    # STEP 4: INITIALIZE MISSION SIMULATOR
    # --------------------------------------------------------

    print("\n[4] Initializing mission simulator...")

    mission = MissionSimulator()

    # --------------------------------------------------------
   
    # --------------------------------------------------------
    # STEP 5: ONBOARD IMAGE ANALYSIS
    # --------------------------------------------------------

    print("\n[5] Running onboard image analysis...")

    # Actual OnboardPipeline API
    scene = pipeline.process(image)

    print("Scene processing completed.")

    # --------------------------------------------------------
    # STEP 6: SCENE CLASSIFICATION
    # --------------------------------------------------------

    print("\n[6] Calculating scene-level classification...")

    # Aggregate calibrated tile probabilities into one
    # scene-level probability distribution.
    if not scene.tiles:
        raise RuntimeError("No tiles were produced from the input image.")

    probability_matrix = np.asarray(
        [tile.probs for tile in scene.tiles],
        dtype=np.float32
    )

    probabilities = probability_matrix.mean(axis=0)

    probability_sum = float(probabilities.sum())

    if not np.isfinite(probabilities).all() or probability_sum <= 0:
        raise RuntimeError("Invalid scene-level classification probabilities.")

    probabilities = probabilities / probability_sum

    scene_class_probabilities = {
        name: float(value)
        for name, value in zip(
            pipeline.classes,
            probabilities
        )
    }

    scene_predicted_class = max(
        scene_class_probabilities,
        key=scene_class_probabilities.get
    )

    scene_confidence = float(
        scene_class_probabilities[scene_predicted_class]
    )

    print("Predicted class:", scene_predicted_class)
    print("Confidence:", f"{scene_confidence:.2%}")

    for class_name, probability in scene_class_probabilities.items():
        print(f"{class_name}: {probability:.2%}")

    # --------------------------------------------------------
    # STEP 7: DISASTER ANALYSIS
    # --------------------------------------------------------

    print("\n[7] Running disaster intelligence analysis...")

    disaster_report = analyze_disaster(
        probabilities=probabilities,
        segmentation_mask=scene.flood_mask,
        transform=transform,
        crs=crs,
        classes=pipeline.classes,
    )

    disaster_report["scene_class_probabilities"] = (
        scene_class_probabilities
    )

    disaster_report["scene_predicted_class"] = (
        scene_predicted_class
    )

    disaster_report["scene_confidence"] = (
        scene_confidence
    )

    # --------------------------------------------------------
    # STEP 8: TILE-LEVEL RESULTS
    # --------------------------------------------------------

    print("\n[8] Collecting tile-level results...")

    tile_records = []

    for tile in scene.tiles:

        tile_records.append({
            "row": int(tile.row),
            "col": int(tile.col),
            "prediction": tile.pred,
            "confidence": float(tile.conf),
            "probabilities": {
                name: float(value)
                for name, value in zip(
                    pipeline.classes,
                    tile.probs
                )
            },
            "action": tile.action,
            "reason": str(tile.reason),
            "delivery": str(tile.delivered),
            "sent_bytes": int(tile.sent_bytes),
            "flood_pixels": int(tile.water_px),
        })

    print("Total tiles:", len(tile_records))

    # --------------------------------------------------------
    # STEP 9: MISSION SIMULATION
    # --------------------------------------------------------

    print("\n[9] Running mission simulation...")

    mission_result = mission.process_scene(
    scene.tiles
)

    mission_report = mission.report()

    print("\nMISSION SIMULATION RESULT")
    print("------------------------")
    print(
        json.dumps(
            mission_result,
            indent=2,
            default=str
        )
    )

    print("\nMISSION REPORT")
    print("--------------")
    print(
        json.dumps(
            mission_report,
            indent=2,
            default=str
        )
    )

    # --------------------------------------------------------
    # STEP 10: BUILD SCENE RESULT
    # --------------------------------------------------------

    scene_result = {
        "system": "IEOS",
        "source_image": Path(image_path).name,
        "scene_report": disaster_report,
        "pipeline_summary": scene.summary,
        "tile_results": tile_records,
        "mission_simulation": {
            "step_result": mission_result,
            "mission_report": mission_report
        },
        "transmission": {
            "requested": bool(send),
            "alert_status": "NOT_CREATED",
            "image_status": "NOT_SENT",
        },
    }

    # --------------------------------------------------------
    # STEP 11: CHECK TRANSMISSION POLICY
    # --------------------------------------------------------

    print("\n[10] Checking transmission policy...")

    allowed, reason = transmission_allowed(
        disaster_report,
        allow_unvalidated_flood=allow_unvalidated_flood
    )

    print("Transmission allowed:", allowed)
    print("Reason:", reason)

    scene_result["transmission"]["policy_allowed"] = allowed
    scene_result["transmission"]["policy_reason"] = reason

    # --------------------------------------------------------
    # STEP 12: ALERT AND IMAGE TRANSMISSION
    # --------------------------------------------------------

    if not send:

        print("\nTransmission was not requested.")
        scene_result["transmission"]["alert_status"] = (
            "NOT_REQUESTED"
        )

    elif not allowed:

        print("\nTransmission blocked by safety policy.")

        scene_result["transmission"]["alert_status"] = (
            "BLOCKED_BY_POLICY"
        )

    else:

        print("\n[11] Creating disaster alert...")

        alert = create_alert(
            disaster_report,
            source_image=Path(image_path).name
        )

        save_alert(alert)

        scene_result["transmission"]["alert_status"] = (
            "CREATED_LOCALLY"
        )

        scene_result["transmission"]["alert_id"] = (
            alert["alert_id"]
        )

        base_url = ground_station_base(endpoint)

        # ----------------------------------------------------
        # SEND ALERT
        # ----------------------------------------------------

        try:

            print("\nSending alert to ground station...")

            alert_ack = send_alert(
                alert,
                endpoint=endpoint
            )

            scene_result["transmission"]["alert_status"] = (
                alert_ack.get("status", "UNKNOWN")
            )

            scene_result["transmission"]["alert_acknowledgement"] = (
                alert_ack
            )

            print("Alert acknowledgement:")
            print(json.dumps(alert_ack, indent=2))

        except Exception as exc:

            scene_result["transmission"]["alert_status"] = (
                "ALERT_FAILED"
            )

            scene_result["transmission"]["alert_error"] = str(exc)

            print("Alert transmission failed:", exc)

        # ----------------------------------------------------
        # UPLOAD ORIGINAL IMAGE WITH METADATA
        # ----------------------------------------------------

        if scene_result["transmission"]["alert_status"] in (
            "ALERT_RECEIVED",
            "RECEIVED",
            "SUCCESS"
        ):

            # Upload the original source image
            try:

                print("\nUploading original satellite image...")

                # Build metadata from actual onboard analysis.
                scene_predicted_class = max(
                    scene_class_probabilities,
                    key=scene_class_probabilities.get
                )

                scene_confidence = float(
                    scene_class_probabilities[scene_predicted_class]
                )

                action_summary = {}

                for tile_record in tile_records:

                    action = str(tile_record["action"])

                    action_summary[action] = (
                        action_summary.get(action, 0) + 1
                    )

                image_metadata = {
                    "source_image": Path(image_path).name,
                    "predicted_class": scene_predicted_class,
                    "confidence": scene_confidence,
                    "class_probabilities": scene_class_probabilities,
                    "disaster_detected": bool(
                        disaster_report.get("disaster_detected", False)
                    ),
                    "disaster_type": disaster_report.get("disaster_type"),
                    "severity": disaster_report.get("severity"),
                    "action_summary": action_summary,
                    "tile_results": tile_records,
                    "metadata_source": "onboard_scene_analysis",
                }

                image_ack = send_image(
                    alert["alert_id"],
                    image_path,
                    base_url=base_url,
                    metadata=image_metadata,
                )

                scene_result["image_acknowledgement"] = image_ack

                scene_result["transmission"]["image_status"] = (
                    image_ack.get("status", "UNKNOWN")
                )

                print("Image acknowledgement:")
                print(json.dumps(image_ack, indent=2))

            except Exception as exc:

                scene_result["transmission"]["image_status"] = (
                    "UPLOAD_FAILED"
                )

                scene_result["transmission"]["image_error"] = str(exc)

                print(
                    "WARNING: Alert delivered, image upload failed:",
                    exc,
                )

        else:

            scene_result["transmission"]["image_status"] = (
                "NOT_SENT_ALERT_NOT_CONFIRMED"
            )

            print(
                "\nOriginal image not uploaded because "
                "alert receipt was not confirmed."
            )

    # --------------------------------------------------------
    # STEP 13: SAVE COMPLETE RESULT
    # --------------------------------------------------------

    print("\n[12] Saving scene result...")

    output_dir = Path(OUT_DIR) / "runs"
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_path = (
        output_dir /
        f"{Path(image_path).stem}_result.json"
    )

    with result_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            scene_result,
            file,
            indent=2,
            default=str
        )

    print("Result saved:", result_path)

    # --------------------------------------------------------
    # STEP 14: FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("IEOS FINAL SUMMARY")
    print("=" * 65)

    print("Source image:", Path(image_path).name)
    print("Predicted class:", scene_predicted_class)
    print("Confidence:", f"{scene_confidence:.2%}")

    print(
        "Disaster detected:",
        disaster_report.get("disaster_detected", False)
    )

    print(
        "Disaster type:",
        disaster_report.get("disaster_type")
    )

    print(
        "Mission battery:",
        mission_report.get("battery_percent")
    )

    print(
        "Mission storage:",
        mission_report.get("storage_used_mb")
    )

    print(
        "Mission transmitted MB:",
        mission_report.get("transmitted_mb")
    )

    print(
        "Alert status:",
        scene_result["transmission"]["alert_status"]
    )

    print(
        "Original image upload status:",
        scene_result["transmission"]["image_status"]
    )

    print("Result file:", result_path)

    print("\nIEOS PROCESSING COMPLETED.")

    return scene_result


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "IEOS - Adaptive Energy-Aware "
            "Satellite Image Processing System"
        )
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to satellite image"
    )

    parser.add_argument(
        "--send",
        action="store_true",
        help="Request alert and original image transmission"
    )

    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://127.0.0.1:8000/api/alerts",
        help="Ground station alert API endpoint"
    )

    parser.add_argument(
        "--allow-unvalidated-flood",
        action="store_true",
        help=(
            "Override flood transmission safety block. "
            "For controlled testing only."
        )
    )

    args = parser.parse_args()

    run_system(
        image_path=args.image,
        send=args.send,
        endpoint=args.endpoint,
        allow_unvalidated_flood=(
            args.allow_unvalidated_flood
            and ALLOW_UNVALIDATED_FLOOD_TRANSMISSION
        )
    )


if __name__ == "__main__":
    main()