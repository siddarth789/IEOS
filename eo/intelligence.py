from __future__ import annotations

from typing import Optional
import numpy as np

from .config import CLASSES, DISASTER_CLASSES
from .geospatial import analyze_mask, nearest_stations


# These are prototype thresholds, not official disaster classifications.
AREA_THRESHOLDS_KM2 = {
    "LOW": 0.1,
    "MEDIUM": 1.0,
    "HIGH": 5.0,
}

SCENE_COVERAGE_THRESHOLDS = {
    "LOW": 0.01,
    "MEDIUM": 0.05,
    "HIGH": 0.20,
}


def _severity_from_area(area_km2: float) -> str:
    if area_km2 < AREA_THRESHOLDS_KM2["LOW"]:
        return "LOW"
    if area_km2 < AREA_THRESHOLDS_KM2["MEDIUM"]:
        return "MEDIUM"
    if area_km2 < AREA_THRESHOLDS_KM2["HIGH"]:
        return "HIGH"
    return "CRITICAL"


def _severity_from_scene_coverage(coverage: float) -> str:
    if coverage < SCENE_COVERAGE_THRESHOLDS["LOW"]:
        return "LOW"
    if coverage < SCENE_COVERAGE_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    if coverage < SCENE_COVERAGE_THRESHOLDS["HIGH"]:
        return "HIGH"
    return "CRITICAL"


def _priority(disaster: str, confidence: float, severity: str) -> int:
    """Prototype routing priority: 1 is highest."""
    if disaster not in DISASTER_CLASSES:
        return 4
    if severity in ("HIGH", "CRITICAL") or confidence >= 0.90:
        return 1
    if severity == "MEDIUM" or confidence >= 0.70:
        return 2
    return 3


def analyze_disaster(
    probabilities,
    segmentation_mask=None,
    transform=None,
    crs=None,
    classes=CLASSES,
    stations=None,
    mask_threshold=0.5,
):
    """
    Convert model predictions and an optional segmentation mask
    into a structured disaster-intelligence report.

    Geographic area and coordinates are calculated only when a
    valid raster transform and CRS are supplied.

    Without georeferencing, flood extent is reported as image-scene
    coverage. It is not converted into square kilometres.
    """
    probs = np.asarray(probabilities, dtype=float).reshape(-1)

    if len(probs) != len(classes):
        raise ValueError(
            f"Expected {len(classes)} probabilities, received {len(probs)}"
        )

    if not np.all(np.isfinite(probs)):
        raise ValueError("Probabilities contain invalid numeric values")

    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Probabilities must be between 0 and 1")

    if not np.isclose(float(probs.sum()), 1.0, atol=0.02):
        raise ValueError("Class probabilities must sum approximately to 1")

    top_index = int(np.argmax(probs))
    disaster = str(classes[top_index])
    confidence = float(probs[top_index])

    disaster_probability = float(
        sum(probs[classes.index(name)] for name in DISASTER_CLASSES)
    )

    report = {
        "system": "ROMEO-EO",
        "disaster_detected": disaster in DISASTER_CLASSES,
        "disaster_type": disaster.upper(),
        "model_confidence": round(confidence, 4),
        "combined_disaster_probability": round(disaster_probability, 4),
        "severity": "NOT_APPLICABLE",
        "severity_basis": "No disaster detected",
        "affected_pixels": None,
        "scene_coverage_percent": None,
        "affected_area_km2": None,
        "centroid": None,
        "bounding_box": None,
        "nearest_stations": [],
        "response_priority": 4,
        "limitations": [],
    }

    if disaster not in DISASTER_CLASSES:
        report["limitations"].append(
            "The classifier did not identify fire or flood as the top class."
        )
        return report

    if confidence < 0.50:
        report["limitations"].append(
            "Low top-class confidence: treat this detection as uncertain."
        )

    # Flood extent can be estimated from a segmentation mask.
    if disaster == "flood" and segmentation_mask is not None:
        mask = np.asarray(segmentation_mask)

        if mask.ndim == 3:
            mask = np.squeeze(mask)

        if mask.ndim != 2:
            raise ValueError("Segmentation mask must be a 2D array")

        if mask.size == 0:
            raise ValueError("Segmentation mask is empty")

        binary_mask = mask >= mask_threshold
        total_pixels = int(binary_mask.size)
        affected_pixels = int(np.count_nonzero(binary_mask))
        coverage = affected_pixels / total_pixels

        report["affected_pixels"] = affected_pixels
        report["scene_coverage_percent"] = round(coverage * 100, 3)

        if transform is not None and crs is not None and affected_pixels > 0:
            geo = analyze_mask(binary_mask, transform, crs)

            report["affected_area_km2"] = round(
                float(geo["area_km2"]), 6
            )
            report["centroid"] = geo.get("centroid")
            report["bounding_box"] = geo.get("bounding_box")
            report["severity"] = _severity_from_area(
                report["affected_area_km2"]
            )
            report["severity_basis"] = (
                "Georeferenced segmentation area; prototype thresholds"
            )

            if stations and report["centroid"]:
                latitude = report["centroid"].get("latitude")
                longitude = report["centroid"].get("longitude")

                if latitude is not None and longitude is not None:
                    report["nearest_stations"] = nearest_stations(
                        latitude, longitude, stations
                    )
        elif affected_pixels > 0:
            report["severity"] = _severity_from_scene_coverage(coverage)
            report["severity_basis"] = (
                "Percentage of image pixels classified as flood; "
                "not a real-world area measurement"
            )
            report["limitations"].append(
                "No valid georeferencing supplied. Geographic coordinates "
                "and affected area in square kilometres are unavailable."
            )
        else:
            report["severity"] = "LOW"
            report["severity_basis"] = "No flood pixels above mask threshold"

    elif disaster == "flood":
        report["severity"] = "UNASSESSED"
        report["severity_basis"] = "Flood segmentation mask not supplied"
        report["limitations"].append(
            "A flood mask is required to estimate affected extent."
        )

    else:
        report["severity"] = "UNASSESSED"
        report["severity_basis"] = (
            "Fire extent is not measured by the current flood segmentation model"
        )
        report["limitations"].append(
            "A fire-specific segmentation model or georeferenced fire "
            "extent is required to estimate affected area."
        )

    report["response_priority"] = _priority(
        disaster,
        confidence,
        report["severity"],
    )

    return report


def main():
    print("ROMEO-EO DISASTER INTELLIGENCE CHECK")

    # Synthetic test data only; not a real satellite observation.
    probabilities = np.array([0.05, 0.85, 0.03, 0.02, 0.05])
    flood_mask = np.zeros((100, 100), dtype=np.float32)
    flood_mask[20:50, 20:50] = 1.0

    report = analyze_disaster(
        probabilities=probabilities,
        segmentation_mask=flood_mask,
    )

    assert report["disaster_detected"] is True
    assert report["disaster_type"] == "FLOOD"
    assert report["affected_pixels"] == 900
    assert report["scene_coverage_percent"] == 9.0
    assert report["severity"] == "HIGH"
    assert report["affected_area_km2"] is None
    assert report["response_priority"] == 1

    print("Disaster classification: PASSED")
    print("Flood extent calculation: PASSED")
    print("Scene coverage calculation: PASSED")
    print("Severity estimation: PASSED")
    print("Priority assignment: PASSED")
    print("No fabricated geographic area: PASSED")
    print("DISASTER INTELLIGENCE CHECK: PASSED")


if __name__ == "__main__":
    main()
