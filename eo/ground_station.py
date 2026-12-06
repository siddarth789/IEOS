
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

import json
import os
import re

from fastapi import (
    FastAPI,
    Header,
    HTTPException,
    UploadFile,
    File,
    Form,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict

from .disaster_registry import is_enabled_disaster


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="IEOS Ground Station",
    description="Receiver for emergency alerts, image evidence and demo transfers",
    version="3.0.0",
)


# ============================================================
# STORAGE CONFIGURATION
# ============================================================

STORAGE_DIR = Path(
    os.environ.get(
        "ROMEO_STORAGE_DIR",
        "outputs/ground_station/alerts"
    )
)

IMAGE_DIR = Path(
    os.environ.get(
        "ROMEO_IMAGE_DIR",
        "outputs/ground_station/images"
    )
)

DEMO_DIR = Path(
    os.environ.get(
        "ROMEO_DEMO_DIR",
        "outputs/ground_station/demos"
    )
)

DEMO_IMAGE_DIR = DEMO_DIR / "images"

MAX_IMAGE_SIZE = 25 * 1024 * 1024

ALLOWED_IMAGES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


# ============================================================
# EMERGENCY ALERT MODEL
# ============================================================

class AlertPayload(BaseModel):

    model_config = ConfigDict(extra="forbid")

    alert_id: str = Field(min_length=1, max_length=80)
    system: str = Field(min_length=1, max_length=40)

    created_at: str
    disaster: str
    severity: str

    confidence: float = Field(ge=0.0, le=1.0)
    disaster_probability: float = Field(ge=0.0, le=1.0)

    response_priority: int = Field(ge=1, le=4)

    latitude: Optional[float] = Field(
        default=None,
        ge=-90,
        le=90
    )

    longitude: Optional[float] = Field(
        default=None,
        ge=-180,
        le=180
    )

    affected_area_km2: Optional[float] = Field(
        default=None,
        ge=0
    )

    affected_pixels: Optional[int] = Field(
        default=None,
        ge=0
    )

    scene_coverage_percent: Optional[float] = Field(
        default=None,
        ge=0,
        le=100
    )

    bounding_box: Optional[dict] = None
    source_image: Optional[str] = None

    limitations: list[str] = Field(default_factory=list)
    image_evidence: list[dict] = Field(default_factory=list)


# ============================================================
# COMMON HELPERS
# ============================================================

def _check_token(token: Optional[str]):

    expected = os.environ.get("ROMEO_API_TOKEN")

    if expected and token != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API token"
        )


def _valid_id(value: str):

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise HTTPException(
            status_code=400,
            detail="Invalid ID"
        )


def _save_json_atomic(path: Path, record: dict):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = path.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps(
            record,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temp_path.replace(path)


def _image_signature_ok(data: bytes, extension: str) -> bool:

    if extension in (".jpg", ".jpeg"):
        return data.startswith(b"\xff\xd8\xff")

    if extension == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")

    if extension in (".tif", ".tiff"):
        return data.startswith(
            (b"II*\x00", b"MM\x00*")
        )

    if extension == ".webp":
        return (
            len(data) >= 12
            and data[:4] == b"RIFF"
            and data[8:12] == b"WEBP"
        )

    if extension == ".bmp":
        return data.startswith(b"BM")

    return False


# ============================================================
# EMERGENCY ALERT HELPERS
# ============================================================

def _alert_path(alert_id: str) -> Path:

    _valid_id(alert_id)

    return STORAGE_DIR / f"{alert_id}.json"


def _read_alert(alert_id: str) -> dict:

    path = _alert_path(alert_id)

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Alert not found"
        )

    try:
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError):
        raise HTTPException(
            status_code=500,
            detail="Could not read alert record"
        )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ONLINE",
        "service": "IEOS Ground Station",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ============================================================
# EMERGENCY ALERT RECEIVER
# ============================================================

@app.post("/api/alerts")
def receive_alert(
    payload: AlertPayload,
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    # Keep the existing emergency disaster restriction.
    if not is_enabled_disaster(payload.disaster):
        raise HTTPException(
            status_code=422,
            detail="Unsupported disaster type"
        )

    if (payload.latitude is None) != (payload.longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Latitude and longitude must both be supplied or both be null"
        )

    STORAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = _alert_path(payload.alert_id)

    if path.exists():

        return {
            "alert_id": payload.alert_id,
            "status": "ALREADY_RECEIVED",
            "receiver": "IEOS Ground Station",
            "acknowledged": True,
        }

    record = payload.model_dump()

    record["received_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    record["receiver"] = "ROMEO-EO Ground Station"
    record["delivery_status"] = "RECEIVED"

    _save_json_atomic(path, record)

    return {
        "alert_id": payload.alert_id,
        "status": "RECEIVED",
        "receiver": "IEOS Ground Station",
        "acknowledged": True,
        "image_count": 0,
    }


# ============================================================
# LIST EMERGENCY ALERTS
# ============================================================

@app.get("/api/alerts")
def list_alerts(
    x_romeo_token: Optional[str] = Header(default=None)
):

    _check_token(x_romeo_token)

    STORAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    alerts = []

    for path in STORAGE_DIR.glob("*.json"):

        try:
            alerts.append(
                json.loads(
                    path.read_text(encoding="utf-8")
                )
            )

        except (OSError, json.JSONDecodeError):
            continue

    alerts.sort(
        key=lambda item: item.get("received_at", ""),
        reverse=True
    )

    return {
        "count": len(alerts),
        "alerts": alerts
    }


# ============================================================
# GET ONE EMERGENCY ALERT
# ============================================================

@app.get("/api/alerts/{alert_id}")
def get_alert(
    alert_id: str,
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    return _read_alert(alert_id)


# ============================================================
# EMERGENCY IMAGE EVIDENCE UPLOAD
# ============================================================

@app.post("/api/images/{alert_id}")
async def receive_image(
    alert_id: str,
    file: UploadFile = File(...),
    metadata: str = Form("{}"),
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    # Emergency images must belong to an existing alert.
    record = _read_alert(alert_id)

    try:
        image_metadata = json.loads(metadata)

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="Invalid image metadata JSON"
        )

    if not isinstance(image_metadata, dict):
        raise HTTPException(
            status_code=400,
            detail="Image metadata must be a JSON object"
        )

    original_name = Path(
        file.filename or "image"
    ).name

    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_IMAGES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image extension"
        )

    expected_type = ALLOWED_IMAGES[extension]

    if file.content_type != expected_type:
        raise HTTPException(
            status_code=415,
            detail=f"Expected content type {expected_type}"
        )

    data = await file.read(MAX_IMAGE_SIZE + 1)
    await file.close()

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Empty image file"
        )

    if len(data) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 25 MB upload limit"
        )

    if not _image_signature_ok(data, extension):
        raise HTTPException(
            status_code=415,
            detail="File content does not match the declared image format"
        )

    image_id = str(uuid4())
    saved_name = f"{image_id}{extension}"

    folder = IMAGE_DIR / alert_id

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    image_path = folder / saved_name
    temp_path = folder / f"{saved_name}.tmp"

    try:
        temp_path.write_bytes(data)
        temp_path.replace(image_path)

    except OSError:
        temp_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Could not save image"
        )

    evidence = {
        "image_id": image_id,
        "filename": saved_name,
        "original_filename": original_name,
        "content_type": expected_type,
        "size_bytes": len(data),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "download_url": f"/api/images/{alert_id}/{saved_name}",
        "metadata": image_metadata,
    }

    record.setdefault(
        "image_evidence",
        []
    ).append(evidence)

    try:
        _save_json_atomic(
            _alert_path(alert_id),
            record
        )

    except OSError:
        image_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Could not link image to alert"
        )

    return {
        "alert_id": alert_id,
        "status": "IMAGE_RECEIVED",
        "acknowledged": True,
        "image": evidence,
    }


# ============================================================
# LIST EMERGENCY IMAGES
# ============================================================

@app.get("/api/images/{alert_id}")
def list_alert_images(
    alert_id: str,
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    record = _read_alert(alert_id)

    return {
        "alert_id": alert_id,
        "count": len(record.get("image_evidence", [])),
        "images": record.get("image_evidence", []),
    }


# ============================================================
# DOWNLOAD EMERGENCY IMAGE
# ============================================================

@app.get("/api/images/{alert_id}/{filename}")
def download_alert_image(
    alert_id: str,
    filename: str,
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    _read_alert(alert_id)

    if not re.fullmatch(
        r"[0-9a-fA-F-]{36}\.(jpg|jpeg|png|tif|tiff|webp|bmp)",
        filename,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid image filename"
        )

    path = IMAGE_DIR / alert_id / filename

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image not found"
        )

    return FileResponse(
        path,
        filename=filename
    )


# ============================================================
# DEMO IMAGE TRANSFER
# Separate from emergency alert transmission.
# ============================================================

@app.post("/api/demo")
async def receive_demo_image(
    file: UploadFile = File(...),
    metadata: str = Form("{}"),
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    # Validate metadata.
    try:
        demo_metadata = json.loads(metadata)

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="Invalid demo metadata JSON"
        )

    if not isinstance(demo_metadata, dict):
        raise HTTPException(
            status_code=400,
            detail="Demo metadata must be a JSON object"
        )

    if demo_metadata.get("transfer_type") != "DEMO_IMAGE_TRANSFER":
        raise HTTPException(
            status_code=422,
            detail="Invalid transfer type"
        )

    # Validate image name and format.
    original_name = Path(
        file.filename or "demo_image"
    ).name

    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_IMAGES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported demo image format"
        )

    expected_type = ALLOWED_IMAGES[extension]

    if file.content_type != expected_type:
        raise HTTPException(
            status_code=415,
            detail=f"Expected content type {expected_type}"
        )

    # Read with size limit.
    data = await file.read(MAX_IMAGE_SIZE + 1)
    await file.close()

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Empty demo image"
        )

    if len(data) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Demo image exceeds the 25 MB upload limit"
        )

    if not _image_signature_ok(data, extension):
        raise HTTPException(
            status_code=415,
            detail="Image content does not match declared format"
        )

    # Create unique demo ID and image name.
    demo_id = str(uuid4())
    image_id = str(uuid4())

    saved_name = f"{image_id}{extension}"

    folder = DEMO_IMAGE_DIR / demo_id

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    image_path = folder / saved_name

    record_path = DEMO_DIR / f"{demo_id}.json"

    temp_path = folder / f"{saved_name}.tmp"

    # Save original image.
    try:
        temp_path.write_bytes(data)
        temp_path.replace(image_path)

    except OSError:
        temp_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Could not save demo image"
        )

    # Save metadata separately.
    record = {
        "demo_id": demo_id,
        "transfer_type": "DEMO_IMAGE_TRANSFER",
        "status": "RECEIVED",
        "receiver": "IEOS Ground Station",
        "received_at": datetime.now(timezone.utc).isoformat(),
        "original_filename": original_name,
        "filename": saved_name,
        "content_type": expected_type,
        "size_bytes": len(data),
        "download_url": f"/api/demo/{demo_id}/{saved_name}",
        "metadata": demo_metadata,
        "note": "Demo transfer only. Not an emergency alert."
    }

    try:
        _save_json_atomic(
            record_path,
            record
        )

    except (OSError, ValueError):
        image_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Could not save demo metadata"
        )

    return {
        "demo_id": demo_id,
        "status": "RECEIVED",
        "receiver": "IEOS Ground Station",
        "acknowledged": True,
        "download_url": record["download_url"],
        "size_bytes": len(data),
    }


# ============================================================
# LIST DEMO TRANSFERS
# ============================================================

@app.get("/api/demo")
def list_demo_transfers(
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    DEMO_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    demos = []

    for path in DEMO_DIR.glob("*.json"):

        try:
            demos.append(
                json.loads(
                    path.read_text(encoding="utf-8")
                )
            )

        except (OSError, json.JSONDecodeError):
            continue

    demos.sort(
        key=lambda item: item.get("received_at", ""),
        reverse=True
    )

    return {
        "count": len(demos),
        "demos": demos
    }


# ============================================================
# GET ONE DEMO TRANSFER
# ============================================================

@app.get("/api/demo/{demo_id}")
def get_demo_transfer(
    demo_id: str,
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    if not re.fullmatch(
        r"[0-9a-fA-F-]{36}",
        demo_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid demo ID"
        )

    path = DEMO_DIR / f"{demo_id}.json"

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Demo transfer not found"
        )

    try:
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError):
        raise HTTPException(
            status_code=500,
            detail="Could not read demo record"
        )


# ============================================================
# DOWNLOAD DEMO IMAGE
# ============================================================

@app.get("/api/demo/{demo_id}/{filename}")
def download_demo_image(
    demo_id: str,
    filename: str,
    x_romeo_token: Optional[str] = Header(default=None),
):

    _check_token(x_romeo_token)

    if not re.fullmatch(
        r"[0-9a-fA-F-]{36}",
        demo_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid demo ID"
        )

    if not re.fullmatch(
        r"[0-9a-fA-F-]{36}\.(jpg|jpeg|png|tif|tiff|webp|bmp)",
        filename,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid demo image filename"
        )

    record_path = DEMO_DIR / f"{demo_id}.json"

    if not record_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Demo transfer not found"
        )

    path = DEMO_IMAGE_DIR / demo_id / filename

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Demo image not found"
        )

    return FileResponse(
        path,
        filename=filename
    )
