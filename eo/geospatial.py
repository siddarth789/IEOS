import math
from pathlib import Path

import numpy as np


def load_georeference(image_path):
    """
    Read real geospatial metadata from a GeoTIFF.
    Returns transform, CRS and image dimensions.
    """
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "Install rasterio first: python -m pip install rasterio"
        ) from exc

    with rasterio.open(image_path) as src:
        if src.crs is None:
            raise ValueError(
                f"No coordinate reference system found: {image_path}"
            )

        if src.transform is None:
            raise ValueError("Image has no valid geospatial transform")

        return {
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height,
            "bounds": tuple(src.bounds),
            "crs_name": str(src.crs)
        }


def pixel_to_latlon(row, col, transform, crs):
    """Convert pixel coordinates into latitude and longitude."""
    try:
        from rasterio.warp import transform as reproject
    except ImportError as exc:
        raise ImportError("Install rasterio to transform coordinates") from exc

    x, y = transform * (col + 0.5, row + 0.5)

    lon, lat = reproject(
        crs,
        "EPSG:4326",
        [x],
        [y]
    )

    return {
        "latitude": float(lat[0]),
        "longitude": float(lon[0])
    }


def _projected_pixel_area(transform, crs):
    """Calculate pixel area in square metres for projected CRS."""
    try:
        from pyproj import CRS
    except ImportError as exc:
        raise ImportError("Install pyproj: python -m pip install pyproj") from exc

    parsed = CRS.from_user_input(crs)

    if not parsed.is_projected:
        return None

    axes = parsed.axis_info

    if len(axes) < 2:
        raise ValueError("Unable to determine projected CRS units")

    factor_x = axes[0].unit_conversion_factor
    factor_y = axes[1].unit_conversion_factor

    if not factor_x or not factor_y:
        raise ValueError("Unsupported projected CRS units")

    pixel_area = abs(
        transform.a * transform.e - transform.b * transform.d
    )

    return float(pixel_area * factor_x * factor_y)


def _geographic_mask_area(mask, transform, crs):
    """
    Estimate area row by row using geodesic pixel quadrilaterals.
    Suitable for normal north-up geographic rasters.
    """
    from pyproj import CRS, Geod
    from rasterio.warp import transform as reproject

    parsed = CRS.from_user_input(crs)
    ellipsoid = parsed.ellipsoid

    geod = Geod(
        a=ellipsoid.semi_major_metre,
        rf=ellipsoid.inverse_flattening
    )

    total_area = 0.0

    for row in range(mask.shape[0]):
        count = int(np.count_nonzero(mask[row]))

        if count == 0:
            continue

        col = mask.shape[1] // 2

        corners = [
            transform * (col, row),
            transform * (col + 1, row),
            transform * (col + 1, row + 1),
            transform * (col, row + 1)
        ]

        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]

        lons, lats = reproject(
            crs,
            "EPSG:4326",
            xs,
            ys
        )

        area, _ = geod.polygon_area_perimeter(lons, lats)

        total_area += abs(area) * count

    return float(total_area)


def analyze_mask(mask, transform, crs):
    """
    Calculate affected pixels, geographic centroid,
    bounding box and estimated affected area.
    Mask: 2D array where positive pixels indicate affected area.
    """
    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Expected a two-dimensional segmentation mask")

    active = mask > 0

    rows, cols = np.where(active)

    if len(rows) == 0:
        return {
            "affected_pixels": 0,
            "area_m2": 0.0,
            "area_km2": 0.0,
            "centroid": None,
            "bounding_box": None
        }

    centroid_row = float(rows.mean())
    centroid_col = float(cols.mean())

    centroid = pixel_to_latlon(
        centroid_row,
        centroid_col,
        transform,
        crs
    )

    corners = [
        transform * (int(cols.min()), int(rows.min())),
        transform * (int(cols.max()) + 1, int(rows.min())),
        transform * (int(cols.max()) + 1, int(rows.max()) + 1),
        transform * (int(cols.min()), int(rows.max()) + 1)
    ]

    from rasterio.warp import transform as reproject

    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]

    lons, lats = reproject(crs, "EPSG:4326", xs, ys)

    pixel_area = _projected_pixel_area(transform, crs)

    if pixel_area is not None:
        area_m2 = float(len(rows) * pixel_area)
    else:
        area_m2 = _geographic_mask_area(active, transform, crs)

    return {
        "affected_pixels": int(len(rows)),
        "area_m2": area_m2,
        "area_km2": area_m2 / 1_000_000,
        "centroid": centroid,
        "bounding_box": {
            "min_latitude": float(min(lats)),
            "max_latitude": float(max(lats)),
            "min_longitude": float(min(lons)),
            "max_longitude": float(max(lons))
        }
    }


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate straight-line distance between two coordinates."""
    radius = 6371.0088

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )

    return 2 * radius * math.asin(math.sqrt(a))


def nearest_stations(latitude, longitude, stations, limit=5):
    """
    Rank supplied stations by straight-line distance.
    Station entries require: name, latitude, longitude.
    """
    results = []

    for station in stations:
        distance = haversine_km(
            latitude,
            longitude,
            float(station["latitude"]),
            float(station["longitude"])
        )

        results.append({
            **station,
            "distance_km": round(distance, 3)
        })

    return sorted(
        results,
        key=lambda item: item["distance_km"]
    )[:limit]


def main():
    print("ROMEO-EO GEOSPATIAL ENGINE")
    print("Checking dependencies...")

    import rasterio
    import pyproj

    print("Rasterio:", rasterio.__version__)
    print("PyProj:", pyproj.__version__)

    # Verify coordinate transformation and distance calculation.
    from rasterio.transform import from_origin

    transform = from_origin(76.9, 15.2, 0.001, 0.001)

    point = pixel_to_latlon(
        10, 10, transform, "EPSG:4326"
    )

    distance = haversine_km(
        15.2, 76.9,
        15.3, 77.0
    )

    assert -90 <= point["latitude"] <= 90
    assert -180 <= point["longitude"] <= 180
    assert distance > 0

    print("Coordinate transformation: PASSED")
    print("Distance calculation: PASSED")
    print("GEOSPATIAL ENGINE CHECK: PASSED")


if __name__ == "__main__":
    main()
