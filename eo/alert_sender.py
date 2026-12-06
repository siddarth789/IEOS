
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_BASE = "http://127.0.0.1:8000"


def _headers():
    headers = {}
    token = os.environ.get("ROMEO_API_TOKEN")

    if token:
        headers["X-ROMEO-Token"] = token

    return headers


def send_alert(
    alert: dict,
    endpoint: str = f"{DEFAULT_BASE}/api/alerts",
    timeout: int = 30,
) -> dict:
    body = json.dumps(alert, allow_nan=False).encode("utf-8")

    headers = _headers()
    headers["Content-Type"] = "application/json"

    request = Request(
        endpoint,
        data=body,
        headers=headers,
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))

            if response.status not in (200, 201):
                raise RuntimeError(f"Unexpected HTTP status: {response.status}")

            return result

    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ground station rejected alert: {exc.code}: {detail}"
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            f"Could not reach ground station: {exc.reason}"
        ) from exc



def send_image(
    alert_id: str,
    image_path: str | Path,
    base_url: str = DEFAULT_BASE,
    timeout: int = 60,
    metadata: dict | None = None,
) -> dict:
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    mime_type, _ = mimetypes.guess_type(path.name)

    allowed = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".webp": "image/webp",
    }

    expected = allowed.get(path.suffix.lower())

    if expected is None or mime_type != expected:
        raise ValueError(f"Unsupported image type: {path.suffix}")

    # Validate metadata before transmission.
    metadata = metadata or {}
    metadata_json = json.dumps(metadata, allow_nan=False)

    boundary = "----ROMEOEO" + uuid.uuid4().hex
    image_data = path.read_bytes()

    # Original satellite image.
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8")

    body += image_data

    # Classification metadata associated with this image.
    body += (
        f"\r\n--{boundary}\r\n"
        'Content-Disposition: form-data; name="metadata"\r\n'
        "Content-Type: application/json\r\n\r\n"
        f"{metadata_json}".encode("utf-8")
    )

    body += f"\r\n--{boundary}--\r\n".encode("utf-8")

    headers = _headers()
    headers["Content-Type"] = (
        f"multipart/form-data; boundary={boundary}"
    )

    endpoint = (
        f"{base_url.rstrip('/')}/api/images/{alert_id}"
    )

    request = Request(
        endpoint,
        data=body,
        headers=headers,
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(
                response.read().decode("utf-8")
            )

            if response.status not in (200, 201):
                raise RuntimeError(
                    f"Unexpected HTTP status: {response.status}"
                )

            if result.get("status") != "IMAGE_RECEIVED":
                raise RuntimeError(
                    "Ground station did not confirm image receipt"
                )

            return result

    except HTTPError as exc:
        detail = exc.read().decode(
            "utf-8", errors="replace"
        )
        raise RuntimeError(
            f"Ground station rejected image: "
            f"{exc.code}: {detail}"
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            f"Could not upload image: {exc.reason}"
        ) from exc

def transmit_alert_with_images(
    alert: dict,
    image_paths: list[str],
    base_url: str = DEFAULT_BASE,
):
    print("\nSTEP 1: TRANSMITTING EMERGENCY ALERT")

    acknowledgement = send_alert(
        alert,
        f"{base_url.rstrip('/')}/api/alerts",
    )

    print("Alert status:", acknowledgement["status"])
    print("Alert ID:", alert["alert_id"])

    print("\nSTEP 2: TRANSMITTING IMAGE EVIDENCE")

    image_results = []

    for image_path in image_paths:
        print("Uploading:", image_path)

        result = send_image(
            alert["alert_id"],
            image_path,
            base_url,
        )

        image_results.append(result)

        print("Image status:", result["status"])
        print("Saved filename:", result["image"]["filename"])

    print("\nTRANSMISSION SUMMARY")
    print("Alert acknowledged:", acknowledgement["acknowledged"])
    print("Images uploaded:", len(image_results))

    return {
        "alert": acknowledgement,
        "images": image_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Transmit ROMEO-EO alert and satellite image evidence"
    )

    parser.add_argument("alert_json", help="Generated alert JSON")
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Image file to upload; may be supplied multiple times",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_BASE,
        help="Ground station base URL",
    )

    args = parser.parse_args()

    alert = json.loads(
        Path(args.alert_json).read_text(encoding="utf-8")
    )

    result = transmit_alert_with_images(
        alert,
        args.image,
        args.endpoint,
    )

    print("\nFINAL RESULT")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
