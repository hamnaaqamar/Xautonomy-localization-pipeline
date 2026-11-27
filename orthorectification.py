import os
import csv
import shutil
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from glob import glob
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

import json


# ============================================================
# CONFIGURATION
# ============================================================
VIDEO_PATH = "/home/hamburger/Documents/localization-pipeline-xautonomy/data/GH023157.MP4"
TELEMETRY_EXCEL_PATH = (
    "/home/hamburger/Documents/localization-pipeline-xautonomy/data/video2_gps.xlsx"
)
TELEMETRY_SHEET = None


# Excel headers shown in the telemetry export.
VIDEO_TIME_COLUMN = "video2_time_sec"
LATITUDE_COLUMN = "latitude"
LONGITUDE_COLUMN = "longitude"
ALTITUDE_COLUMN = "altitude_baro_m"
ROLL_COLUMN = "roll_deg"
PITCH_COLUMN = "pitch_deg"
HEADING_COLUMN = "heading_deg"

# Numeric video times are interpreted as seconds. Use "days" for Excel
# fractional-day time values.
NUMERIC_TIME_UNIT = "seconds"
ALTITUDE_OFFSET_TO_AGL_M = 0.0
MAX_FRAMES = None

# Video/telemetry synchronisation. The camera pose for video time t is taken
# from telemetry at (t + TELEMETRY_TIME_OFFSET_S), linearly interpolated
# between the 1 Hz rows (heading is unwrapped first). A positive value means
# the telemetry log lags the video. Estimate it with estimate_time_offset.py;
# the value below came from the second run's satellite matches: 226/295
# frames agree within 15 m at +2.35 s versus 3/291 at 0 s (the first run gave
# +2.5 s; both peak in the 2.3-2.6 s range).
TELEMETRY_TIME_OFFSET_S = 2.35

# Video frames are sampled every FRAME_STEP_S seconds of video time, so the
# frame rate is no longer tied to the telemetry rate. 0.5 doubles overlap.
FRAME_STEP_S = 1.0
SAVE_PREVIEW_FIGURES = False
MIN_ALTITUDE_AGL_M = 10.0
MAX_ALTITUDE_AGL_M = 300.0
MAX_FOOTPRINT_DIMENSION_M = 300.0
# Quadrant filenames must be:
# "min_lat, min_lon, max_lat, max_lon.tif"
GEOTIFF_GLOB = "/home/hamburger/Documents/localization-pipeline-xautonomy/data/*,*.tif"
OUTPUT_DIR = "/home/hamburger/Documents/localization-pipeline-xautonomy/ortho_output"

# Constant heading bias (compass/mount misalignment). The former +10 deg
# value mostly compensated a ~2 s sync lag during a clockwise orbit (~2.5-3
# deg/s turn rate); the lag is now handled by TELEMETRY_TIME_OFFSET_S.
# Only set this from estimate_time_offset.py output. Value below: median of
# 24 DISK-LightGlue rotations from the second run (IQR 0.3..3.2 deg).
HEADING_CORRECTION_DEG = 2.4

# Constant GPS/camera position bias in metres. The former +30 m north value
# was a time lag measured on one leg of the orbit; a lag moves the footprint
# along-track, so no fixed north/east value can model it. Only set these from
# estimate_time_offset.py output (it reports the residual constant bias).
# Values below: residual bias at the +2.35 s offset from the second run.
CAMERA_OFFSET_EAST_M = -1.3
CAMERA_OFFSET_NORTH_M = 1.3

# Camera calibration at 1920 x 1440.
CALIB_W, CALIB_H = 1920, 1440
FX_CALIB, FY_CALIB = 952.38689947, 962.92472879
CX_CALIB, CY_CALIB = 957.56773149, 713.59963035
# Insert the OpenCV calibration coefficients [k1, k2, p1, p2, k3] when
# available. Leaving this as None skips lens correction.
DIST_COEFFS = None

# Body axes: x forward, y right, z down.
# OpenCV camera axes: x right, y down, z forward.
# This mount has the image top pointing toward the aircraft nose.
R_CAM_FROM_BODY = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

# Output framing. A value above 1 adds map context around the drone footprint.
# Positive offsets move the geographic crop north/east without changing pose.
CONTEXT_SCALE = 1.20
CROP_OFFSET_EAST_M = 0.0
CROP_OFFSET_NORTH_M = 0.0
FOOTPRINT_MARGIN_M = 2.0
MATCH_MASK_EROSION_PX = 16
SATELLITE_GSD_M = 0.37

# Satellite search window = projected footprint box + this margin on every
# side. It bounds how far the matcher may move a frame from its telemetry
# prior. The old fixed 300 m window allowed ~+-90 m shifts, and many wrong
# matches sat at its edges on repetitive crop rows. Raise it only if the
# telemetry prior is genuinely worse than this.
SEARCH_MARGIN_M = 50.0

# Ground cells seen more than this angle from vertical are discarded. Oblique
# far-field pixels are stretched, sensitive to height and attitude errors, and
# in steep banks include the horizon. 55 deg keeps a full nadir frame (half
# diagonal FOV ~51 deg for this lens).
MAX_VIEW_ANGLE_DEG = 55.0


@dataclass(frozen=True)
class FrameTelemetry:
    timestamp_s: float
    latitude: float
    longitude: float
    altitude_agl_m: float
    roll_deg: float
    pitch_deg: float
    heading_deg: float
    excel_row: int


def normalized_header(value):
    return str(value).strip().lower().replace(" ", "_")


def timestamp_seconds(value):
    """Convert common Excel time representations to video seconds."""
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, datetime):
        value = value.time()
    if isinstance(value, time):
        return (
            value.hour * 3600.0
            + value.minute * 60.0
            + value.second
            + value.microsecond / 1e6
        )
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
        if NUMERIC_TIME_UNIT == "days":
            seconds *= 86400.0
        elif NUMERIC_TIME_UNIT != "seconds":
            raise ValueError("NUMERIC_TIME_UNIT must be 'seconds' or 'days'")
        return seconds

    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    fields = text.split(":")
    if len(fields) == 3:
        hours, minutes, seconds = fields
        return float(hours) * 3600.0 + float(minutes) * 60.0 + float(seconds)
    raise ValueError(f"Unsupported video timestamp: {value!r}")


def load_video_telemetry(excel_path, sheet_name=None):
    """Load timestamped camera pose rows from the telemetry workbook."""
    from openpyxl import load_workbook

    workbook = load_workbook(excel_path, read_only=True, data_only=True)
    sheet = workbook[sheet_name] if sheet_name else workbook.active
    row_iterator = sheet.iter_rows(values_only=True)
    try:
        raw_headers = next(row_iterator)
    except StopIteration as error:
        workbook.close()
        raise ValueError(f"Telemetry workbook is empty: {excel_path}") from error

    headers = {
        normalized_header(value): index
        for index, value in enumerate(raw_headers)
        if value is not None
    }

    def index_for(configured_name, aliases=()):
        candidates = [
            normalized_header(configured_name),
            *(normalized_header(alias) for alias in aliases),
        ]
        for name in candidates:
            if name in headers:
                return headers[name]
        workbook.close()
        raise ValueError(
            f"Missing telemetry column '{configured_name}'. Available: "
            f"{', '.join(headers)}"
        )

    indices = {
        "timestamp": index_for(
            VIDEO_TIME_COLUMN, ("video2_time", "video_time_sec")
        ),
        "latitude": index_for(LATITUDE_COLUMN),
        "longitude": index_for(LONGITUDE_COLUMN),
        "altitude": index_for(
            ALTITUDE_COLUMN, ("altitude_baro", "altitude_agl_m")
        ),
        "roll": index_for(ROLL_COLUMN),
        "pitch": index_for(PITCH_COLUMN),
        "heading": index_for(HEADING_COLUMN),
    }

    records = []
    for excel_row, row in enumerate(row_iterator, start=2):
        if all(row[index] is None for index in indices.values()):
            continue
        try:
            record = FrameTelemetry(
                timestamp_s=timestamp_seconds(row[indices["timestamp"]]),
                latitude=float(row[indices["latitude"]]),
                longitude=float(row[indices["longitude"]]),
                altitude_agl_m=(
                    float(row[indices["altitude"]])
                    + ALTITUDE_OFFSET_TO_AGL_M
                ),
                roll_deg=float(row[indices["roll"]]),
                pitch_deg=float(row[indices["pitch"]]),
                heading_deg=float(row[indices["heading"]]),
                excel_row=excel_row,
            )
        except (TypeError, ValueError, IndexError) as error:
            workbook.close()
            raise ValueError(
                f"Invalid telemetry values in Excel row {excel_row}"
            ) from error
        if not (-90 <= record.latitude <= 90):
            raise ValueError(f"Invalid latitude in Excel row {excel_row}")
        if not (-180 <= record.longitude <= 180):
            raise ValueError(f"Invalid longitude in Excel row {excel_row}")
        if record.timestamp_s < 0 or not (
            MIN_ALTITUDE_AGL_M
            <= record.altitude_agl_m
            <= MAX_ALTITUDE_AGL_M
        ):
            raise ValueError(
                f"Timestamp must be positive and AGL altitude must be "
                f"{MIN_ALTITUDE_AGL_M}..{MAX_ALTITUDE_AGL_M} m in row "
                f"{excel_row}"
            )
        records.append(record)

    workbook.close()
    if not records:
        raise ValueError(f"No telemetry rows found in {excel_path}")
    return sorted(records, key=lambda record: record.timestamp_s)


class TelemetryInterpolator:
    """Linearly interpolate pose between telemetry rows at any time.

    Heading is unwrapped before interpolation so 359 -> 1 deg passes through
    0 deg rather than 180 deg. Times outside the log return None.
    """

    def __init__(self, records):
        if len(records) < 2:
            raise ValueError("At least two telemetry rows are needed")
        self.records = records
        self.times = np.array([r.timestamp_s for r in records], dtype=np.float64)
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("Telemetry timestamps must be strictly increasing")
        self.latitude = np.array([r.latitude for r in records])
        self.longitude = np.array([r.longitude for r in records])
        self.altitude = np.array([r.altitude_agl_m for r in records])
        self.roll = np.array([r.roll_deg for r in records])
        self.pitch = np.array([r.pitch_deg for r in records])
        self.heading = np.degrees(
            np.unwrap(np.radians([r.heading_deg for r in records]))
        )

    @property
    def start(self):
        return float(self.times[0])

    @property
    def end(self):
        return float(self.times[-1])

    def __call__(self, time_s):
        if not (self.times[0] <= time_s <= self.times[-1]):
            return None
        nearest = int(np.argmin(np.abs(self.times - time_s)))

        def at(values):
            return float(np.interp(time_s, self.times, values))

        return FrameTelemetry(
            timestamp_s=float(time_s),
            latitude=at(self.latitude),
            longitude=at(self.longitude),
            altitude_agl_m=at(self.altitude),
            roll_deg=at(self.roll),
            pitch_deg=at(self.pitch),
            heading_deg=at(self.heading) % 360.0,
            excel_row=self.records[nearest].excel_row,
        )


def discover_map_tiles(path_pattern):
    paths = sorted(set(glob(path_pattern)))
    if not paths:
        raise FileNotFoundError(f"No map quadrants match '{path_pattern}'")
    return paths


def parse_quadrant_bounds(path):
    """Parse min_lat, min_lon, max_lat, max_lon from a quadrant filename."""
    parts = [part.strip() for part in Path(path).stem.split(",")]
    if len(parts) != 4:
        raise ValueError(
            f"Invalid quadrant filename '{Path(path).name}'. Expected "
            "'min_lat, min_lon, max_lat, max_lon.tif'"
        )
    try:
        min_lat, min_lon, max_lat, max_lon = map(float, parts)
    except ValueError as error:
        raise ValueError(
            f"Quadrant filename contains non-numeric bounds: "
            f"'{Path(path).name}'"
        ) from error
    if not (
        -90 <= min_lat < max_lat <= 90
        and -180 <= min_lon < max_lon <= 180
    ):
        raise ValueError(f"Invalid coordinate bounds in '{Path(path).name}'")
    return min_lat, min_lon, max_lat, max_lon


def select_map_quadrant(paths, latitude, longitude):
    """Select the coordinate-named quadrant containing the drone position."""
    candidates = []
    for path in paths:
        min_lat, min_lon, max_lat, max_lon = parse_quadrant_bounds(path)
        if not (
            min_lat <= latitude <= max_lat
            and min_lon <= longitude <= max_lon
        ):
            continue
        lat_span = max_lat - min_lat
        lon_span = max_lon - min_lon
        edge_distance = min(
            (latitude - min_lat) / lat_span,
            (max_lat - latitude) / lat_span,
            (longitude - min_lon) / lon_span,
            (max_lon - longitude) / lon_span,
        )
        candidates.append((edge_distance, path))

    if not candidates:
        names = ", ".join(Path(path).name for path in paths)
        raise ValueError(
            f"Coordinate ({latitude:.8f}, {longitude:.8f}) is outside "
            f"all map quadrants: {names}"
        )
    # If tiles overlap, prefer the one where the point lies furthest from an
    # edge. This also makes selection deterministic at quadrant boundaries.
    return max(candidates, key=lambda candidate: candidate[0])[1]


def crop_ui_chrome(img, black_thresh=10, min_content_frac=0.6):
    """Remove solid dark UI bars while leaving ordinary image content intact."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    rows = np.flatnonzero((gray > black_thresh).mean(axis=1) > min_content_frac)
    cols = np.flatnonzero((gray > black_thresh).mean(axis=0) > min_content_frac)
    if rows.size == 0 or cols.size == 0:
        return img
    return img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def rotation_ned_from_body(roll_deg, pitch_deg, heading_deg):
    """Aerospace ZYX rotation from body axes to north-east-down axes."""
    roll, pitch, yaw = np.radians([roll_deg, pitch_deg, heading_deg])
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def camera_rotations(roll_deg, pitch_deg, heading_deg):
    r_ned_from_body = rotation_ned_from_body(roll_deg, pitch_deg, heading_deg)
    r_ned_from_cam = r_ned_from_body @ R_CAM_FROM_BODY.T
    return r_ned_from_cam, r_ned_from_cam.T


def project_image_footprint(
    width,
    height,
    drone_northing,
    drone_easting,
    altitude_agl_m,
    roll_deg,
    pitch_deg,
    heading_deg,
    fx,
    fy,
    cx,
    cy,
):
    """Intersect the four corner rays and center ray with a flat ground plane."""
    pixels = np.array(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
            [cx, cy],
        ],
        dtype=np.float64,
    )
    rays_cam = np.column_stack(
        ((pixels[:, 0] - cx) / fx, (pixels[:, 1] - cy) / fy, np.ones(5))
    )
    r_ned_from_cam, _ = camera_rotations(roll_deg, pitch_deg, heading_deg)
    rays_ned = rays_cam @ r_ned_from_cam.T

    if np.any(rays_ned[:, 2] <= 1e-4):
        raise ValueError("A camera corner points at or above the horizon")

    camera_ned = np.array(
        [drone_northing, drone_easting, -altitude_agl_m], dtype=np.float64
    )
    distance = altitude_agl_m / rays_ned[:, 2]
    return camera_ned + rays_ned * distance[:, None]


class GroundGrid:
    """North-up, square-pixel grid in a projected metric CRS."""

    def __init__(self, west, south, east, north, gsd_m):
        self.gsd_m = float(gsd_m)
        self.width = max(1, int(np.ceil((east - west) / self.gsd_m)))
        self.height = max(1, int(np.ceil((north - south) / self.gsd_m)))

        # Preserve the requested center while expanding to whole pixels.
        center_e = (west + east) / 2.0
        center_n = (south + north) / 2.0
        self.west = center_e - self.width * self.gsd_m / 2.0
        self.north = center_n + self.height * self.gsd_m / 2.0
        self.transform = Affine(
            self.gsd_m, 0.0, self.west, 0.0, -self.gsd_m, self.north
        )

    def cell_centers_ned(self):
        easting = self.west + (np.arange(self.width) + 0.5) * self.gsd_m
        northing = self.north - (np.arange(self.height) + 0.5) * self.gsd_m
        ee, nn = np.meshgrid(easting, northing)
        return np.stack((nn, ee, np.zeros_like(ee)), axis=-1)


def orthorectify_grid_projection(
    image,
    drone_northing,
    drone_easting,
    altitude_agl_m,
    roll_deg,
    pitch_deg,
    heading_deg,
    fx,
    fy,
    cx,
    cy,
    grid,
    max_view_angle_deg=None,
):
    """Back-project each ground-grid cell into the source image."""
    image_h, image_w = image.shape[:2]
    _, r_cam_from_ned = camera_rotations(roll_deg, pitch_deg, heading_deg)
    camera_ned = np.array(
        [drone_northing, drone_easting, -altitude_agl_m], dtype=np.float64
    )

    points_ned = grid.cell_centers_ned().reshape(-1, 3)
    points_cam = (points_ned - camera_ned) @ r_cam_from_ned.T
    x, y, z = points_cam.T
    visible = z > 1e-6
    if max_view_angle_deg is not None:
        # Horizontal range from the nadir point versus height: discard cells
        # viewed too obliquely (stretched, error-prone, near the horizon).
        horizontal = np.hypot(
            points_ned[:, 0] - drone_northing, points_ned[:, 1] - drone_easting
        )
        visible &= horizontal <= altitude_agl_m * np.tan(
            np.radians(max_view_angle_deg)
        )
    safe_z = np.where(visible, z, 1.0)
    u = fx * x / safe_z + cx
    v = fy * y / safe_z + cy
    visible &= (u >= 0) & (u <= image_w - 1) & (v >= 0) & (v <= image_h - 1)

    shape = (grid.height, grid.width)
    map_x = np.where(visible, u, -1).astype(np.float32).reshape(shape)
    map_y = np.where(visible, v, -1).astype(np.float32).reshape(shape)
    ortho = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_mask = (visible.reshape(shape).astype(np.uint8) * 255)
    return ortho, valid_mask


def to_display_rgb(array):
    """Convert a band-first raster array to displayable uint8 RGB."""
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    array = array[:3]
    if array.dtype == np.uint8:
        return np.moveaxis(array, 0, -1)

    rgb = np.empty(array.shape, dtype=np.uint8)
    for band_index, band in enumerate(array):
        valid = band[np.isfinite(band)]
        if valid.size == 0:
            rgb[band_index] = 0
            continue
        low, high = np.percentile(valid, (2, 98))
        if high <= low:
            rgb[band_index] = 0
        else:
            rgb[band_index] = np.clip(
                (band.astype(np.float32) - low) * 255.0 / (high - low), 0, 255
            ).astype(np.uint8)
    return np.moveaxis(rgb, 0, -1)


def raster_gsd_metres(src, metric_crs):
    """Estimate source pixel size at the raster center in the metric CRS."""
    if src.crs is None:
        raise ValueError("The satellite GeoTIFF has no CRS")

    col = (src.width - 1) / 2.0
    row = (src.height - 1) / 2.0
    source_points = [
        src.transform * (col, row),
        src.transform * (col + 1.0, row),
        src.transform * (col, row + 1.0),
    ]
    transformer = Transformer.from_crs(src.crs, metric_crs, always_xy=True)
    metric_points = np.array(
        [transformer.transform(x, y) for x, y in source_points],
        dtype=np.float64,
    )
    gsd_x = np.linalg.norm(metric_points[1] - metric_points[0])
    gsd_y = np.linalg.norm(metric_points[2] - metric_points[0])
    if not np.isfinite(gsd_x + gsd_y) or min(gsd_x, gsd_y) <= 0:
        raise ValueError("Could not determine the satellite raster resolution")
    return max(gsd_x, gsd_y)


def reproject_satellite_to_grid(src, metric_crs, grid):
    """Sample the GeoTIFF directly onto the exact drone output grid."""
    if src.crs is None:
        raise ValueError("The satellite GeoTIFF has no CRS")

    band_count = min(src.count, 3)
    destination = np.zeros(
        (band_count, grid.height, grid.width), dtype=src.dtypes[0]
    )
    for band_index in range(band_count):
        reproject(
            source=rasterio.band(src, band_index + 1),
            destination=destination[band_index],
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=grid.transform,
            dst_crs=metric_crs,
            dst_nodata=0,
            resampling=Resampling.bilinear,
        )
    # The source shown here uses zero for its uncovered border. Keeping this
    # mask prevents that border from becoming a strong false feature.
    valid_mask = (np.any(destination != 0, axis=0).astype(np.uint8) * 255)
    return to_display_rgb(destination), valid_mask


def mosaic_satellite_to_grid(sources, metric_crs, grid):
    """Fill one output grid from the selected and adjacent map quadrants."""
    mosaic = np.zeros((grid.height, grid.width, 3), dtype=np.uint8)
    mosaic_mask = np.zeros((grid.height, grid.width), dtype=np.uint8)
    for source in sources:
        image, valid_mask = reproject_satellite_to_grid(
            source, metric_crs, grid
        )
        fill = (valid_mask > 0) & (mosaic_mask == 0)
        mosaic[fill] = image[fill]
        mosaic_mask[fill] = 255
    return mosaic, mosaic_mask


def contrast_normalized_gray(image, valid_mask):
    """Produce illumination-robust grayscale without learning no-data edges."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    valid = valid_mask > 0
    if not np.any(valid):
        raise ValueError("The matching image has no valid pixels")

    # Fill invalid pixels before CLAHE so black borders do not distort nearby
    # tiles. The mask is restored afterward for mask-aware feature detection.
    work = gray.copy()
    work[~valid] = int(np.median(work[valid]))
    normalized = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(work)
    normalized[~valid] = 0
    return normalized


def structural_gradient(gray, valid_mask):
    """Emphasize persistent boundaries while suppressing grass texture."""
    valid = valid_mask > 0
    # Extend nearby intensity through invalid regions before differentiating.
    # This prevents the footprint/no-data border from becoming the strongest
    # edge in the image.
    invalid_mask = ((~valid).astype(np.uint8) * 255)
    work = cv2.inpaint(gray, invalid_mask, 5.0, cv2.INPAINT_TELEA)
    work = cv2.GaussianBlur(work, (0, 0), sigmaX=1.8)
    grad_x = cv2.Scharr(work, cv2.CV_32F, 1, 0)
    grad_y = cv2.Scharr(work, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(grad_x, grad_y)
    low = np.percentile(magnitude[valid], 65)
    high = np.percentile(magnitude[valid], 98)
    if high <= low:
        result = np.zeros_like(gray)
    else:
        result = np.clip(
            (magnitude - low) * (255.0 / (high - low)), 0, 255
        ).astype(np.uint8)
    result[~valid] = 0
    return result


def prepare_matching_inputs(drone, satellite, drone_mask, satellite_mask):
    """Create same-size grayscale inputs and a conservative overlap mask."""
    common_mask = cv2.bitwise_and(drone_mask, satellite_mask)
    # Remove interpolation/no-data boundaries, which otherwise attract many
    # unstable keypoints.
    kernel_size = 2 * MATCH_MASK_EROSION_PX + 1
    common_mask = cv2.erode(
        common_mask,
        np.ones((kernel_size, kernel_size), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rows, cols = np.nonzero(common_mask)
    if rows.size == 0:
        raise ValueError("Drone and satellite images have no valid overlap")

    row_slice = slice(rows.min(), rows.max() + 1)
    col_slice = slice(cols.min(), cols.max() + 1)
    common_mask = common_mask[row_slice, col_slice]
    drone_crop = drone[row_slice, col_slice]
    satellite_crop = satellite[row_slice, col_slice]

    drone_gray = contrast_normalized_gray(drone_crop, common_mask)
    satellite_gray = contrast_normalized_gray(satellite_crop, common_mask)
    return (
        drone_gray,
        satellite_gray,
        common_mask,
        rows.min(),
        cols.min(),
    )


def prepare_single_matching_image(image, valid_mask, crop):
    """Normalize one image using its own validity mask."""
    kernel_size = 2 * MATCH_MASK_EROSION_PX + 1
    safe_mask = cv2.erode(
        valid_mask,
        np.ones((kernel_size, kernel_size), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rows, cols = np.nonzero(safe_mask)
    if rows.size == 0:
        raise ValueError("Matching image has no valid area after mask erosion")

    if crop:
        row_slice = slice(rows.min(), rows.max() + 1)
        col_slice = slice(cols.min(), cols.max() + 1)
        image = image[row_slice, col_slice]
        safe_mask = safe_mask[row_slice, col_slice]
        row_offset, col_offset = rows.min(), cols.min()
    else:
        row_offset = col_offset = 0

    gray = contrast_normalized_gray(image, safe_mask)
    return gray, safe_mask, row_offset, col_offset


def write_geotiff(path, image, crs, grid):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=3,
        dtype=np.uint8,
        crs=crs,
        transform=grid.transform,
        compress="deflate",
    ) as dst:
        dst.write(np.moveaxis(image[:, :, :3], -1, 0))


def write_gray_geotiff(path, image, crs, transform):
    """Write a single-band matching image with its exact cropped transform."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=image.shape[1],
        height=image.shape[0],
        count=1,
        dtype=np.uint8,
        crs=crs,
        transform=transform,
        compress="deflate",
    ) as dst:
        dst.write(image, 1)


def process_frame(
    frame_bgr,
    telemetry,
    sources_by_path,
    map_paths,
    output_dir,
    save_previews=False,
):
    """Run the existing orthorectification pipeline for one video frame."""
    os.makedirs(output_dir, exist_ok=True)
    latitude, longitude = telemetry.latitude, telemetry.longitude
    selected_path = select_map_quadrant(map_paths, latitude, longitude)
    # Put the selected quadrant first so it wins in any overlap; neighboring
    # quadrants remain available to complete a search window near an edge.
    ordered_paths = [selected_path] + [
        path for path in map_paths if path != selected_path
    ]
    sources = [sources_by_path[path] for path in ordered_paths]
    print(
        f"[{telemetry.timestamp_s:.3f}s] lat={latitude:.8f}, "
        f"lon={longitude:.8f}, quadrant={Path(selected_path).name}"
    )

    drone_image = crop_ui_chrome(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    frame_h, frame_w = drone_image.shape[:2]

    # Calibration is scaled to the extracted 4:3 camera frame.
    scale_x, scale_y = frame_w / CALIB_W, frame_h / CALIB_H
    fx, fy = FX_CALIB * scale_x, FY_CALIB * scale_y
    cx, cy = CX_CALIB * scale_x, CY_CALIB * scale_y
    corrected_heading_deg = telemetry.heading_deg + HEADING_CORRECTION_DEG
    if DIST_COEFFS is not None:
        camera_matrix = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        drone_image = cv2.undistort(
            drone_image,
            camera_matrix,
            np.asarray(DIST_COEFFS, dtype=np.float64),
            None,
            camera_matrix,
        )

    # Keep this block scoped consistently with the former single-image path.
    with ExitStack():
        # A local UTM grid gives all geometry true metric units, regardless of
        # whether the source GeoTIFF is geographic or projected.
        zone = int((longitude + 180.0) // 6.0) + 1
        metric_crs = CRS.from_epsg(
            (32600 if latitude >= 0 else 32700) + zone
        )
        to_metric = Transformer.from_crs(
            "EPSG:4326", metric_crs, always_xy=True
        )
        drone_easting, drone_northing = to_metric.transform(
            longitude, latitude
        )
        drone_easting += CAMERA_OFFSET_EAST_M
        drone_northing += CAMERA_OFFSET_NORTH_M

        footprint = project_image_footprint(
            frame_w,
            frame_h,
            drone_northing,
            drone_easting,
            telemetry.altitude_agl_m,
            telemetry.roll_deg,
            telemetry.pitch_deg,
            corrected_heading_deg,
            fx,
            fy,
            cx,
            cy,
        )
        corners = footprint[:4]
        center = footprint[4]

        # Equivalent native ground resolution from projected footprint area.
        east, north = corners[:, 1], corners[:, 0]
        footprint_width_m = float(east.max() - east.min())
        footprint_height_m = float(north.max() - north.min())
        if max(footprint_width_m, footprint_height_m) > (
            MAX_FOOTPRINT_DIMENSION_M
        ):
            raise ValueError(
                f"Projected footprint {footprint_width_m:.1f} x "
                f"{footprint_height_m:.1f} m exceeds "
                f"{MAX_FOOTPRINT_DIMENSION_M:.0f} m; check timestamp, "
                "AGL altitude, roll, and pitch"
            )
        footprint_area = 0.5 * abs(
            np.dot(east, np.roll(north, 1)) - np.dot(north, np.roll(east, 1))
        )
        camera_gsd_m = np.sqrt(footprint_area / (frame_w * frame_h))
        satellite_gsd_m = SATELLITE_GSD_M

        # Never enlarge the lower-resolution source. Both images are sampled
        # at the coarser native GSD, giving features a comparable pixel scale.
        gsd_m = max(camera_gsd_m, satellite_gsd_m)

        footprint_center_e = (east.min() + east.max()) / 2.0
        footprint_center_n = (north.min() + north.max()) / 2.0
        half_width = (east.max() - east.min()) * CONTEXT_SCALE / 2.0
        half_height = (north.max() - north.min()) * CONTEXT_SCALE / 2.0
        crop_center_e = footprint_center_e + CROP_OFFSET_EAST_M
        crop_center_n = footprint_center_n + CROP_OFFSET_NORTH_M

        grid = GroundGrid(
            crop_center_e - half_width - FOOTPRINT_MARGIN_M,
            crop_center_n - half_height - FOOTPRINT_MARGIN_M,
            crop_center_e + half_width + FOOTPRINT_MARGIN_M,
            crop_center_n + half_height + FOOTPRINT_MARGIN_M,
            gsd_m,
        )

        print(f"Drone frame: {frame_w} x {frame_h}")
        print(
            f"Corrected heading: {corrected_heading_deg:.2f} deg "
            f"(bias {HEADING_CORRECTION_DEG:+.2f} deg)"
        )
        print(
            f"Camera position correction: E={CAMERA_OFFSET_EAST_M:+.1f}, "
            f"N={CAMERA_OFFSET_NORTH_M:+.1f} m"
        )
        print(f"Ground center: E={center[1]:.2f}, N={center[0]:.2f}")
        print(
            f"Native GSD: drone={camera_gsd_m:.3f}, "
            f"satellite={satellite_gsd_m:.3f} m/pixel"
        )
        print(
            f"Output grid: {grid.width} x {grid.height}, "
            f"{grid.gsd_m:.3f} m/pixel"
        )

        # Anti-alias the sharper drone source before a large reduction.
        reduction = gsd_m / camera_gsd_m
        projection_source = drone_image
        if reduction > 1.2:
            projection_source = cv2.GaussianBlur(
                drone_image, (0, 0), sigmaX=0.5 * reduction
            )

        drone_ortho, drone_mask = orthorectify_grid_projection(
            projection_source,
            drone_northing,
            drone_easting,
            telemetry.altitude_agl_m,
            telemetry.roll_deg,
            telemetry.pitch_deg,
            corrected_heading_deg,
            fx,
            fy,
            cx,
            cy,
            grid,
            max_view_angle_deg=MAX_VIEW_ANGLE_DEG,
        )
        if not np.any(drone_mask):
            raise ValueError(
                "No ground pixels within MAX_VIEW_ANGLE_DEG of vertical"
            )
        satellite, satellite_mask = mosaic_satellite_to_grid(
            sources, metric_crs, grid
        )
        # Search window = footprint box plus a fixed margin, centred on the
        # same footprint box as the drone query. The matcher can therefore
        # move a frame at most ~SEARCH_MARGIN_M from its telemetry prior.
        search_grid = GroundGrid(
            east.min() - SEARCH_MARGIN_M,
            north.min() - SEARCH_MARGIN_M,
            east.max() + SEARCH_MARGIN_M,
            north.max() + SEARCH_MARGIN_M,
            gsd_m,
        )
        print(
            f"Satellite search: footprint + {SEARCH_MARGIN_M:.0f} m margin, "
            f"{search_grid.width} x {search_grid.height} pixels"
        )
        satellite_search, satellite_search_mask = (
            mosaic_satellite_to_grid(sources, metric_crs, search_grid)
        )

    (
        matching_drone,
        matching_satellite,
        matching_mask,
        matching_row_offset,
        matching_col_offset,
    ) = prepare_matching_inputs(
        drone_ortho, satellite, drone_mask, satellite_mask
    )
    matching_drone_structure = structural_gradient(
        matching_drone, matching_mask
    )
    matching_satellite_structure = structural_gradient(
        matching_satellite, matching_mask
    )
    (
        drone_query,
        drone_query_mask,
        drone_query_row_offset,
        drone_query_col_offset,
    ) = prepare_single_matching_image(drone_ortho, drone_mask, crop=True)
    (
        satellite_search_gray,
        satellite_search_safe_mask,
        _,
        _,
    ) = prepare_single_matching_image(
        satellite_search, satellite_search_mask, crop=False
    )
    drone_query_structure = structural_gradient(
        drone_query, drone_query_mask
    )
    satellite_search_structure = structural_gradient(
        satellite_search_gray, satellite_search_safe_mask
    )

    cv2.imwrite(
        os.path.join(output_dir, "drone_frame.png"),
        cv2.cvtColor(drone_image, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        os.path.join(output_dir, "drone_ortho.png"),
        cv2.cvtColor(drone_ortho, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        os.path.join(output_dir, "satellite_crop.png"),
        cv2.cvtColor(satellite, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(os.path.join(output_dir, "drone_valid_mask.png"), drone_mask)
    cv2.imwrite(
        os.path.join(output_dir, "satellite_valid_mask.png"), satellite_mask
    )
    cv2.imwrite(
        os.path.join(output_dir, "matching_drone_gray.png"), matching_drone
    )
    cv2.imwrite(
        os.path.join(output_dir, "matching_satellite_gray.png"),
        matching_satellite,
    )
    matching_transform = grid.transform * Affine.translation(
        matching_col_offset, matching_row_offset
    )
    write_gray_geotiff(
        os.path.join(output_dir, "matching_satellite_gray.tif"),
        matching_satellite,
        metric_crs,
        matching_transform,
    )
    cv2.imwrite(os.path.join(output_dir, "matching_mask.png"), matching_mask)
    cv2.imwrite(
        os.path.join(output_dir, "matching_drone_structure.png"),
        matching_drone_structure,
    )
    cv2.imwrite(
        os.path.join(output_dir, "matching_satellite_structure.png"),
        matching_satellite_structure,
    )
    cv2.imwrite(os.path.join(output_dir, "drone_query_gray.png"), drone_query)
    cv2.imwrite(
        os.path.join(output_dir, "drone_query_structure.png"),
        drone_query_structure,
    )
    cv2.imwrite(
        os.path.join(output_dir, "drone_query_mask.png"), drone_query_mask
    )
    cv2.imwrite(
        os.path.join(output_dir, "satellite_search_gray.png"),
        satellite_search_gray,
    )
    cv2.imwrite(
        os.path.join(output_dir, "satellite_search_structure.png"),
        satellite_search_structure,
    )
    cv2.imwrite(
        os.path.join(output_dir, "satellite_search_mask.png"),
        satellite_search_safe_mask,
    )
    write_gray_geotiff(
        os.path.join(output_dir, "satellite_search_gray.tif"),
        satellite_search_gray,
        metric_crs,
        search_grid.transform,
    )
    write_geotiff(
        os.path.join(output_dir, "drone_ortho.tif"),
        drone_ortho,
        metric_crs,
        grid,
    )
    metadata = {
        "crs": metric_crs.to_string(),
        "gsd_m": grid.gsd_m,
        "ortho_width": grid.width,
        "ortho_height": grid.height,
        "query_crop_row_offset": int(drone_query_row_offset),
        "query_crop_col_offset": int(drone_query_col_offset),
        "query_width": int(drone_query.shape[1]),
        "query_height": int(drone_query.shape[0]),
        "pose": {
            "telemetry_time_s": telemetry.timestamp_s,
            "latitude": telemetry.latitude,
            "longitude": telemetry.longitude,
            "altitude_agl_m": telemetry.altitude_agl_m,
            "roll_deg": telemetry.roll_deg,
            "pitch_deg": telemetry.pitch_deg,
            "heading_deg": telemetry.heading_deg,
            "heading_correction_deg": HEADING_CORRECTION_DEG,
            "camera_offset_east_m": CAMERA_OFFSET_EAST_M,
            "camera_offset_north_m": CAMERA_OFFSET_NORTH_M,
        },
        "search_margin_m": SEARCH_MARGIN_M,
        "max_view_angle_deg": MAX_VIEW_ANGLE_DEG,
    }

    with open(
        os.path.join(output_dir, "orthorectification_metadata.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=4)

    result = {
        "quadrant": Path(selected_path).name,
        "output_dir": output_dir,
        "gsd_m": grid.gsd_m,
        "grid_width": grid.width,
        "grid_height": grid.height,
    }
    if not save_previews:
        return result

    figure, axes = plt.subplots(1, 3, figsize=(16, 6))
    for axis, image, title in zip(
        axes,
        (drone_image, satellite, drone_ortho),
        (
            "Raw Cropped Drone Frame",
            "Satellite on Output Grid (North-Up)",
            "Orthorectified Drone (North-Up)",
        ),
    ):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(
        os.path.join(output_dir, "result.png"), dpi=150, bbox_inches="tight"
    )

    matching_figure, matching_axes = plt.subplots(2, 2, figsize=(12, 10))
    matching_axes[0, 0].imshow(matching_drone, cmap="gray")
    matching_axes[0, 0].set_title("Contrast-Normalized Drone")
    matching_axes[0, 1].imshow(matching_satellite, cmap="gray")
    matching_axes[0, 1].set_title("Contrast-Normalized Satellite")
    matching_axes[1, 0].imshow(matching_drone_structure, cmap="gray")
    matching_axes[1, 0].set_title("Drone Structural Gradient")
    matching_axes[1, 1].imshow(matching_satellite_structure, cmap="gray")
    matching_axes[1, 1].set_title("Satellite Structural Gradient")
    for axis in matching_axes.flat:
        axis.axis("off")
    matching_figure.tight_layout()
    matching_figure.savefig(
        os.path.join(output_dir, "matching_inputs.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)
    plt.close(matching_figure)
    return result


def select_video_frames(interpolator, fps, frame_count):
    """Sample video frames every FRAME_STEP_S and interpolate their pose.

    Returns (frame_index, video_time_s, telemetry) tuples. The telemetry is
    evaluated at the frame's exact video time plus TELEMETRY_TIME_OFFSET_S;
    frames whose pose time falls outside the log are skipped.
    """
    if FRAME_STEP_S <= 0:
        raise ValueError("FRAME_STEP_S must be positive")
    video_end = (frame_count - 1) / fps
    first = max(0.0, interpolator.start - TELEMETRY_TIME_OFFSET_S)
    last = min(video_end, interpolator.end - TELEMETRY_TIME_OFFSET_S)
    selected = []
    seen = set()
    # Align samples to whole multiples of FRAME_STEP_S for stable names.
    step_index = int(np.ceil(first / FRAME_STEP_S - 1e-9))
    while step_index * FRAME_STEP_S <= last + 1e-9:
        frame_index = int(round(step_index * FRAME_STEP_S * fps))
        step_index += 1
        if frame_index in seen or not 0 <= frame_index < frame_count:
            continue
        video_time = frame_index / fps
        telemetry = interpolator(video_time + TELEMETRY_TIME_OFFSET_S)
        if telemetry is None:
            continue
        seen.add(frame_index)
        selected.append((frame_index, video_time, telemetry))
    if MAX_FRAMES is not None:
        selected = selected[:MAX_FRAMES]
    return selected


def write_processing_manifest(rows):
    path = os.path.join(OUTPUT_DIR, "processing_manifest.csv")
    fieldnames = [
        "frame_index",
        "video_time_s",
        "telemetry_time_s",
        "excel_row",
        "latitude",
        "longitude",
        "altitude_agl_m",
        "roll_deg",
        "pitch_deg",
        "heading_deg",
        "quadrant",
        "gsd_m",
        "output_dir",
        "status",
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    telemetry_records = load_video_telemetry(
        TELEMETRY_EXCEL_PATH, TELEMETRY_SHEET
    )
    interpolator = TelemetryInterpolator(telemetry_records)
    map_paths = discover_map_tiles(GEOTIFF_GLOB)

    capture = cv2.VideoCapture(VIDEO_PATH)
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {VIDEO_PATH}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError(f"Video has invalid FPS: {fps}")

    frame_records = select_video_frames(interpolator, fps, frame_count)
    print(
        f"Video: {fps:.3f} FPS, {frame_count} frames; "
        f"processing {len(frame_records)} frames every {FRAME_STEP_S:g} s "
        f"(telemetry offset {TELEMETRY_TIME_OFFSET_S:+.2f} s)"
    )
    manifest = []

    with ExitStack() as stack:
        sources_by_path = {
            path: stack.enter_context(rasterio.open(path)) for path in map_paths
        }
        for sequence, (frame_index, video_time, telemetry) in enumerate(
            frame_records
        ):
            row = {
                "frame_index": frame_index,
                "video_time_s": video_time,
                "telemetry_time_s": telemetry.timestamp_s,
                "excel_row": telemetry.excel_row,
                "latitude": telemetry.latitude,
                "longitude": telemetry.longitude,
                "altitude_agl_m": telemetry.altitude_agl_m,
                "roll_deg": telemetry.roll_deg,
                "pitch_deg": telemetry.pitch_deg,
                "heading_deg": telemetry.heading_deg,
                "quadrant": "",
                "gsd_m": "",
                "output_dir": "",
                "status": "failed",
                "error": "",
            }
            if frame_index < 0 or frame_index >= frame_count:
                row["error"] = (
                    f"frame index {frame_index} outside video range "
                    f"0..{frame_count - 1}"
                )
                manifest.append(row)
                continue

            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame_bgr = capture.read()
            if not success:
                row["error"] = f"could not decode frame {frame_index}"
                manifest.append(row)
                continue

            # Folder names carry VIDEO time; later stages parse it to order
            # frames and check temporal consistency.
            timestamp_ms = int(round(video_time * 1000.0))
            frame_dir = os.path.join(
                OUTPUT_DIR,
                f"frame_{frame_index:06d}_t{timestamp_ms:010d}ms",
            )
            if os.path.isdir(frame_dir):
                shutil.rmtree(frame_dir)
            try:
                result = process_frame(
                    frame_bgr,
                    telemetry,
                    sources_by_path,
                    map_paths,
                    frame_dir,
                    save_previews=SAVE_PREVIEW_FIGURES,
                )
                row.update(
                    {
                        "quadrant": result["quadrant"],
                        "gsd_m": result["gsd_m"],
                        "output_dir": frame_dir,
                        "status": "ok",
                    }
                )
            except Exception as error:
                shutil.rmtree(frame_dir, ignore_errors=True)
                row["error"] = str(error)
                print(
                    f"[{telemetry.timestamp_s:.3f}s] frame "
                    f"{frame_index} failed: {error}"
                )
            manifest.append(row)
            print(
                f"Completed {sequence + 1}/{len(frame_records)}: "
                f"frame {frame_index} ({row['status']})"
            )

    capture.release()
    manifest_path = write_processing_manifest(manifest)
    successful = sum(row["status"] == "ok" for row in manifest)
    print(
        f"Processed {successful}/{len(manifest)} frames successfully. "
        f"Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()