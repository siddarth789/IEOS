from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import uuid

from .disaster_registry import is_enabled_disaster


SYSTEM_NAME = "IEOS"


def create_alert(report: dict, source_image: str | None = None) -> dict:
    """Create an IEOS emergency alert from a disaster report."""

    if not report.get("disaster_detected"):
        raise ValueError("Cannot create an alert: no disaster detected")

    disaster = str(report.get("disaster_type", "")).upper()

    if not is_enabled_disaster(disaster):
        raise ValueError(f"Disaster module is not enabled: {disaster}")

    centroid = report.get("centroid") or {}

    alert = {
        "alert_id": str(uuid.uuid4()),
        "system": SYSTEM_NAME,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "disaster": disaster,
        "severity": str(report.get("severity", "UNASSESSED")).upper(),
        "confidence": float(report.get("model_confidence", 0.0)),
        "disaster_probability": float(
            report.get("combined_disaster_probability", 0.0)
        ),
        "response_priority": int(report.get("response_priority", 4)),
        "latitude": centroid.get("latitude"),
        "longitude": centroid.get("longitude"),
        "affected_area_km2": report.get("affected_area_km2"),
        "affected_pixels": report.get("affected_pixels"),
        "scene_coverage_percent": report.get("scene_coverage_percent"),
        "bounding_box": report.get("bounding_box"),
        "source_image": Path(source_image).name if source_image else None,
        "limitations": report.get("limitations", []),
    }

    return alert


def save_alert(alert: dict, output_dir: str = "outputs/generated_alerts") -> str:
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f"{alert['alert_id']}.json"
    temp_path = path.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps(alert, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temp_path.replace(path)

    return str(path)


def main():
    sample_report = {
        "disaster_detected": True,
        "disaster_type": "FLOOD",
        "severity": "HIGH",
        "model_confidence": 0.85,
        "combined_disaster_probability": 0.87,
        "response_priority": 1,
        "affected_pixels": 900,
        "scene_coverage_percent": 9.0,
        "affected_area_km2": None,
        "centroid": None,
        "bounding_box": None,
        "limitations": [
            "Synthetic test report; no real geographic coordinates supplied."
        ],
    }

    alert = create_alert(sample_report, "synthetic_test_image.tif")
    path = save_alert(alert)

    assert alert["system"] == "IEOS"
    assert alert["disaster"] == "FLOOD"
    assert alert["latitude"] is None
    assert alert["longitude"] is None

    print("IEOS alert generation: PASSED")
    print("Alert ID:", alert["alert_id"])
    print("Outgoing JSON:", path)


if __name__ == "__main__":
    main()
