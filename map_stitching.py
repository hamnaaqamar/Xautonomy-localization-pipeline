#!/usr/bin/env python3

"""
map_stitching.py

Creates a drone-only georeferenced mosaic using:
- Successful feature-matching results only
- Original drone orthophotos
- Per-frame orthorectification metadata
- Feature-matching affine transformations
- Drone validity masks

Each frame's satellite registration is compared with its telemetry-only
georeferencing (drone_ortho.tif) to get a "correction" vector in metres. The
true telemetry error changes slowly between frames a second apart, so a
correction that disagrees with its neighbours in time is a wrong match and is
rejected. Surviving corrections are median-smoothed over time before warping.

Failed, unmatched or temporally inconsistent frames are skipped.

Areas the drone never imaged can be filled from the satellite tiles
(--background satellite). By default only the area inside the convex hull of
the drone coverage is filled, e.g. the middle of an orbit and gaps in the
ring; satellite_fill_mask.tif marks those pixels.

Output:
    updated_mosaic.tif
    coverage_mask.tif        (255 = drone imagery)
    satellite_fill_mask.tif  (255 = satellite background; only if used)
    stitching_report.json
"""

import os
import re
import glob
import json
import math
import argparse

import cv2
import numpy as np
import rasterio

from affine import Affine
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import array_bounds


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DEFAULT_ROOT = (
    "/home/hamburger/Documents/"
    "localization-pipeline-xautonomy/ortho_output"
)

MANIFEST_NAME = "feature_matching_manifest_kornia.json"

ORTHO_NAME = "drone_ortho.tif"
MASK_NAME = "drone_valid_mask.png"
METADATA_NAME = "orthorectification_metadata.json"

RESULT_NAME = "feature-matching-result/estimated_position.json"
SATELLITE_NAME = "satellite_search_gray.tif"

# Quality gates applied on top of the feature-matching acceptance.
# hybrid_feature_matching.py allows +-30 deg / 0.6-1.4 scale, but the
# orthophotos are already north-up and at a common GSD, so a *correct*
# correction is almost a pure translation. Large rotation/scale means a
# wrong match and shows up as a rotated or ghosted tile in the mosaic.
# Note: dense matches are pure translations and always pass these two gates;
# the temporal gate below is what catches wrong dense matches.
DEFAULT_MAX_ROTATION_DEG = 5.0
DEFAULT_MAX_SCALE_DEVIATION = 0.10

# Temporal consistency gate. A frame's correction (satellite-registered
# position minus telemetry position, in metres) is compared with the median
# correction of other matched frames within +-window seconds.
DEFAULT_CONSISTENCY_WINDOW_S = 4.0
DEFAULT_MAX_CORRECTION_DEVIATION_M = 15.0
# A frame needs at least this many neighbours in the window to be verified.
DEFAULT_MIN_NEIGHBOURS = 2

# Absolute gate: once the time offset is right the telemetry prior is good
# to a few metres, so a match that moves a frame further than this from the
# flight-wide median correction is wrong, even if its neighbours agree.
DEFAULT_MAX_CORRECTION_M = 25.0

# Frames without a trusted satellite match (no_match, rejected, or failed)
# are still stitched from their telemetry georeferencing, shifted by the
# correction interpolated from accepted frames in time. Their blend weight is
# scaled by this factor so a matched frame wins wherever both cover a pixel.
DEFAULT_FILL_WEIGHT = 0.5
# Beyond this distance (s) from the nearest accepted frame, the flight-wide
# median correction is used instead of interpolation.
DEFAULT_FILL_MAX_GAP_S = 5.0

# Corrections of accepted frames are replaced by the median over +-this many
# seconds (0 disables). Removes per-frame registration jitter.
DEFAULT_SMOOTH_WINDOW_S = 2.0

# Pixels trimmed from each frame's valid mask before blending. Removes the
# dark interpolation fringe at orthophoto borders.
DEFAULT_EDGE_ERODE_PX = 6

# Blend weight = (distance to frame edge) ** power. Larger = sharper, less
# ghosting; 1 = plain linear feathering.
DEFAULT_BLEND_POWER = 4.0

# Satellite tiles used for the background (same files orthorectification.py
# reads). Any georeferenced GeoTIFFs work; they are reprojected on the fly.
DEFAULT_SATELLITE_GLOB = (
    "/home/hamburger/Documents/"
    "localization-pipeline-xautonomy/data/*,*.tif"
)

FRAME_TIME_PATTERN = re.compile(r"_t(\d+)ms")


# ---------------------------------------------------------
# LOAD JSON
# ---------------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def frame_time_seconds(frame_dir):
    """Video time encoded in the frame folder name (frame_XXXXXX_tNNNNms)."""
    match = FRAME_TIME_PATTERN.search(os.path.basename(frame_dir))
    if match is None:
        raise ValueError(f"No _t<ms>ms timestamp in folder name: {frame_dir}")
    return int(match.group(1)) / 1000.0


# ---------------------------------------------------------
# GET MATCHED FRAMES
# ---------------------------------------------------------

def get_matched_frames(
    root,
    max_rotation_deg=DEFAULT_MAX_ROTATION_DEG,
    max_scale_deviation=DEFAULT_MAX_SCALE_DEVIATION
):

    manifest_path = os.path.join(root, MANIFEST_NAME)

    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            f"Feature matching manifest not found: {manifest_path}"
        )

    manifest = load_json(manifest_path)

    matched_frames = []
    rejected = []

    for item in manifest:

        if item.get("status") != "matched":
            continue

        frame_dir = item.get("frame_dir")

        if not frame_dir:
            continue

        if not os.path.isabs(frame_dir):
            frame_dir = os.path.join(root, frame_dir)

        frame_name = os.path.basename(frame_dir)
        result_path = os.path.join(frame_dir, RESULT_NAME)

        if not os.path.isfile(result_path):
            continue

        try:
            result = load_json(result_path)

            best = result.get("best", {})

            if not best.get("accepted", False):
                continue

            affine = np.asarray(
                best.get("affine"),
                dtype=np.float64
            )

            if affine.shape != (2, 3):
                print(f"Skipping invalid affine: {frame_dir}")
                continue

            scale = float(np.hypot(affine[0, 0], affine[1, 0]))
            rotation = float(
                np.degrees(np.arctan2(affine[1, 0], affine[0, 0]))
            )

            if abs(rotation) > max_rotation_deg:
                print(f"Skipping {frame_name}: rotation {rotation:.1f} deg")
                rejected.append({
                    "frame": frame_name,
                    "status": "rejected",
                    "reason": f"rotation {rotation:.1f} deg"
                })
                continue

            if abs(scale - 1.0) > max_scale_deviation:
                print(f"Skipping {frame_name}: scale {scale:.3f}")
                rejected.append({
                    "frame": frame_name,
                    "status": "rejected",
                    "reason": f"scale {scale:.3f}"
                })
                continue

            matched_frames.append({
                "frame_dir": frame_dir,
                "time_s": frame_time_seconds(frame_dir),
                "result": result,
                "best": best,
                "affine": affine
            })

        except Exception as error:

            print(f"Skipping {frame_dir}: {error}")

    matched_frames.sort(key=lambda frame: frame["time_s"])
    return matched_frames, rejected


# ---------------------------------------------------------
# BUILD CORRECTED GEOREFERENCING
# ---------------------------------------------------------

def get_corrected_transform(frame):

    frame_dir = frame["frame_dir"]

    metadata_path = os.path.join(
        frame_dir,
        METADATA_NAME
    )

    satellite_path = os.path.join(
        frame_dir,
        SATELLITE_NAME
    )

    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(metadata_path)

    if not os.path.isfile(satellite_path):
        raise FileNotFoundError(satellite_path)

    metadata = load_json(metadata_path)

    row_offset = metadata["query_crop_row_offset"]
    col_offset = metadata["query_crop_col_offset"]

    affine_array = frame["affine"]

    # OpenCV affine:
    # x_sat = a*x_query + b*y_query + c
    # y_sat = d*x_query + e*y_query + f

    A = Affine(
        affine_array[0, 0],
        affine_array[0, 1],
        affine_array[0, 2],
        affine_array[1, 0],
        affine_array[1, 1],
        affine_array[1, 2]
    )

    # Convert full orthophoto pixel coordinates into
    # query pixel coordinates.
    #
    # The half-pixel terms account for the fact that
    # OpenCV uses pixel-center coordinates, while
    # rasterio transforms use pixel-corner coordinates.

    C = Affine.translation(
        -col_offset - 0.5,
        -row_offset - 0.5
    )

    CENTER_TO_CORNER = Affine.translation(0.5, 0.5)

    with rasterio.open(satellite_path) as satellite:

        satellite_transform = satellite.transform
        satellite_crs = satellite.crs

        if satellite_crs is None:
            raise ValueError("Satellite GeoTIFF has no CRS")

    corrected_transform = (
        satellite_transform
        * CENTER_TO_CORNER
        * A
        * C
    )

    return corrected_transform, satellite_crs, metadata


def attach_corrections(matched_frames):
    """Add corrected transform and correction vector (metres) to each frame.

    The correction is how far satellite registration moved the centre of the
    orthophoto relative to its telemetry-only georeferencing.
    """
    usable = []
    rejected = []

    for frame in matched_frames:
        frame_name = os.path.basename(frame["frame_dir"])
        try:
            corrected, satellite_crs, metadata = get_corrected_transform(frame)

            with rasterio.open(
                os.path.join(frame["frame_dir"], ORTHO_NAME)
            ) as ortho:
                prior = ortho.transform
                prior_crs = ortho.crs
                width, height = ortho.width, ortho.height

            if prior_crs != satellite_crs:
                raise ValueError("Ortho and satellite CRS differ")

            centre = (width / 2.0, height / 2.0)
            prior_xy = np.array(prior * centre)
            corrected_xy = np.array(corrected * centre)

            frame.update({
                "raw_transform": corrected,
                "transform": corrected,
                "crs": satellite_crs,
                "metadata": metadata,
                "correction": corrected_xy - prior_xy,
            })
            usable.append(frame)

        except Exception as error:
            print(f"Skipping {frame_name}: {error}")
            rejected.append({
                "frame": frame_name,
                "status": "failed",
                "reason": str(error)
            })

    return usable, rejected


# ---------------------------------------------------------
# TEMPORAL CONSISTENCY AND SMOOTHING
# ---------------------------------------------------------

def neighbour_median(times, corrections, index, window_s, pool):
    """Median correction of frames in `pool` within +-window_s of index."""
    selected = (
        pool
        & (np.abs(times - times[index]) <= window_s)
        & (np.arange(len(times)) != index)
    )
    if not np.any(selected):
        return None, 0
    return np.median(corrections[selected], axis=0), int(selected.sum())


def temporal_filter(
    frames,
    window_s=DEFAULT_CONSISTENCY_WINDOW_S,
    max_deviation_m=DEFAULT_MAX_CORRECTION_DEVIATION_M,
    min_neighbours=DEFAULT_MIN_NEIGHBOURS,
    keep_unverified=False,
):
    """Reject frames whose correction disagrees with nearby frames in time.

    Two passes: the second compares against neighbours that survived the
    first, so a cluster of wrong matches cannot vouch for itself as easily.
    """
    if not frames:
        return [], []

    times = np.array([f["time_s"] for f in frames])
    corrections = np.array([f["correction"] for f in frames])
    keep = np.ones(len(frames), dtype=bool)
    deviation = np.full(len(frames), np.nan)
    neighbours = np.zeros(len(frames), dtype=int)

    for _ in range(2):
        pool = keep.copy()
        new_keep = np.zeros_like(keep)
        for index in range(len(frames)):
            median, count = neighbour_median(
                times, corrections, index, window_s, pool
            )
            neighbours[index] = count
            if count < min_neighbours:
                deviation[index] = np.nan
                new_keep[index] = keep_unverified
                continue
            deviation[index] = float(
                np.linalg.norm(corrections[index] - median)
            )
            new_keep[index] = deviation[index] <= max_deviation_m
        keep = new_keep

    accepted = []
    rejected = []
    for index, frame in enumerate(frames):
        frame["correction_deviation_m"] = (
            None if np.isnan(deviation[index]) else float(deviation[index])
        )
        frame["neighbours"] = int(neighbours[index])
        if keep[index]:
            accepted.append(frame)
        else:
            reason = (
                f"only {neighbours[index]} neighbours within "
                f"+-{window_s:g} s (unverifiable)"
                if np.isnan(deviation[index])
                else f"correction deviates {deviation[index]:.1f} m "
                f"from neighbours"
            )
            rejected.append({
                "frame": os.path.basename(frame["frame_dir"]),
                "status": "rejected",
                "reason": reason,
                "correction_m": [float(v) for v in frame["correction"]],
            })

    return accepted, rejected


def correction_gate(frames, max_correction_m=DEFAULT_MAX_CORRECTION_M):
    """Reject frames whose correction is far from the flight-wide median."""
    if not frames or max_correction_m <= 0:
        return frames, []
    corrections = np.array([f["correction"] for f in frames])
    median = np.median(corrections, axis=0)
    accepted, rejected = [], []
    for frame, correction in zip(frames, corrections):
        distance = float(np.linalg.norm(correction - median))
        if distance <= max_correction_m:
            accepted.append(frame)
        else:
            rejected.append({
                "frame": os.path.basename(frame["frame_dir"]),
                "status": "rejected",
                "reason": f"correction {distance:.1f} m from flight median "
                          f"(max {max_correction_m:g} m)",
                "correction_m": [float(v) for v in correction],
            })
    return accepted, rejected


def all_frame_dirs(root):
    """Every frame folder listed in the matcher manifest, any status."""
    manifest = load_json(os.path.join(root, MANIFEST_NAME))
    dirs = []
    for item in manifest:
        frame_dir = item.get("frame_dir")
        if not frame_dir:
            continue
        if not os.path.isabs(frame_dir):
            frame_dir = os.path.join(root, frame_dir)
        dirs.append(frame_dir)
    return dirs


def fill_frames(root, accepted, max_gap_s=DEFAULT_FILL_MAX_GAP_S):
    """Telemetry-placed frames for every folder not already accepted.

    Each gets the accepted frames' (smoothed) correction interpolated at its
    time, or the flight-wide median when no accepted frame is near.
    """
    if not accepted:
        return [], []
    used = {os.path.normpath(f["frame_dir"]) for f in accepted}
    times = np.array([f["time_s"] for f in accepted])
    order = np.argsort(times)
    times = times[order]
    applied = np.array([f["applied_correction"] for f in accepted])[order]
    median = np.median(applied, axis=0)

    filled, failed = [], []
    for frame_dir in all_frame_dirs(root):
        if os.path.normpath(frame_dir) in used:
            continue
        frame_name = os.path.basename(frame_dir)
        try:
            time_s = frame_time_seconds(frame_dir)
            metadata = load_json(os.path.join(frame_dir, METADATA_NAME))
            with rasterio.open(os.path.join(frame_dir, ORTHO_NAME)) as ortho:
                prior = ortho.transform
                crs = ortho.crs
            if crs is None:
                raise ValueError("Drone orthophoto has no CRS")

            nearest = float(np.min(np.abs(times - time_s)))
            if nearest <= max_gap_s:
                correction = np.array([
                    np.interp(time_s, times, applied[:, 0]),
                    np.interp(time_s, times, applied[:, 1]),
                ])
                source = "interpolated"
            else:
                correction = median
                source = "flight median"

            transform = (
                Affine.translation(float(correction[0]), float(correction[1]))
                * prior
            )
            filled.append({
                "frame_dir": frame_dir,
                "time_s": time_s,
                "result": {"method": f"telemetry_fill ({source})"},
                "best": {"score": 0.0},
                "metadata": metadata,
                "crs": crs,
                "raw_transform": transform,
                "transform": transform,
                "correction": correction,
                "applied_correction": correction,
                "correction_deviation_m": None,
                "filled": True,
            })
        except Exception as error:
            failed.append({
                "frame": frame_name,
                "status": "failed",
                "reason": f"fill: {error}"
            })
    return filled, failed


def smooth_corrections(frames, window_s=DEFAULT_SMOOTH_WINDOW_S):
    """Replace each correction by the median over +-window_s seconds.

    Only the translation is changed; any rotation/scale from a sparse match is
    kept. Applied as a world-space shift of the corrected transform.
    """
    if window_s <= 0 or len(frames) < 2:
        for frame in frames:
            frame["applied_correction"] = frame["correction"]
        return

    times = np.array([f["time_s"] for f in frames])
    corrections = np.array([f["correction"] for f in frames])

    for index, frame in enumerate(frames):
        selected = np.abs(times - times[index]) <= window_s
        smoothed = np.median(corrections[selected], axis=0)
        shift = smoothed - corrections[index]
        frame["transform"] = (
            Affine.translation(float(shift[0]), float(shift[1]))
            * frame["raw_transform"]
        )
        frame["applied_correction"] = smoothed


# ---------------------------------------------------------
# LOAD DRONE IMAGE AND MASK
# ---------------------------------------------------------

def load_drone_frame(frame):

    frame_dir = frame["frame_dir"]

    image_path = os.path.join(frame_dir, ORTHO_NAME)
    mask_path = os.path.join(frame_dir, MASK_NAME)

    if not os.path.isfile(image_path):
        raise FileNotFoundError(image_path)

    if not os.path.isfile(mask_path):
        raise FileNotFoundError(mask_path)

    with rasterio.open(image_path) as source:

        image = source.read()

        if image.shape[0] < 3:
            raise ValueError("Drone orthophoto must have at least 3 bands")

        image = image[:3]

        width = source.width
        height = source.height

        source_crs = source.crs

        if source_crs is None:
            raise ValueError("Drone orthophoto has no CRS")

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        raise ValueError(f"Could not read mask: {mask_path}")

    if mask.shape != (height, width):
        raise ValueError(
            f"Mask dimensions {mask.shape} do not match "
            f"orthophoto dimensions {(height, width)}"
        )

    mask = (mask > 0).astype(np.uint8)

    return image, mask, source_crs


# ---------------------------------------------------------
# PREPARE FRAMES
# ---------------------------------------------------------

def prepare_frames(frames, target_crs, erode_px=DEFAULT_EDGE_ERODE_PX):

    prepared = []
    failed = []

    for index, frame in enumerate(frames, start=1):

        frame_dir = frame["frame_dir"]

        print(
            f"\n[{index}/{len(frames)}] "
            f"{os.path.basename(frame_dir)}"
        )

        try:

            image, mask, drone_crs = load_drone_frame(frame)

            metadata = frame["metadata"]
            transform = frame["transform"]
            frame_crs = frame["crs"]

            height, width = image.shape[1:]

            # Trim the unreliable border (bilinear fringe / stretched edge).
            if erode_px > 0:
                k = 2 * erode_px + 1
                mask = cv2.erode(
                    mask,
                    np.ones((k, k), np.uint8),
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0
                )

            if not np.any(mask):
                raise ValueError("Mask empty after edge erosion")

            # Distance (px) from each valid pixel to the nearest invalid
            # one. Used as the blending weight: pixels deep inside a frame
            # are trusted, pixels near its edge are not.
            edge_distance = cv2.distanceTransform(
                mask, cv2.DIST_L2, 5
            ).astype(np.float32)

            # Verify dimensions against metadata.
            if (
                width != metadata["ortho_width"]
                or height != metadata["ortho_height"]
            ):
                raise ValueError(
                    "Orthophoto dimensions do not match metadata"
                )

            if drone_crs != frame_crs:
                raise ValueError(
                    "Drone and satellite CRS differ within this frame"
                )

            # Calculate geographic bounds using the corrected transform.
            bounds = array_bounds(
                height,
                width,
                transform
            )

            if frame_crs != target_crs:

                bounds = transform_bounds(
                    frame_crs,
                    target_crs,
                    *bounds,
                    densify_pts=21
                )

            prepared.append({
                "image": image,
                "mask": mask,
                "edge_distance": edge_distance,
                "transform": transform,
                "crs": frame_crs,
                "width": width,
                "height": height,
                "bounds": bounds,
                "frame_dir": frame_dir,
                "time_s": frame["time_s"],
                "score": frame["best"].get("score", 0.0),
                "method": frame["result"].get("method", "unknown"),
                "correction_m": [float(v) for v in frame["correction"]],
                "applied_correction_m": [
                    float(v) for v in frame["applied_correction"]
                ],
                "correction_deviation_m": frame.get("correction_deviation_m"),
                "filled": bool(frame.get("filled", False)),
                "weight_factor": float(frame.get("weight_factor", 1.0)),
            })

            print(
                f"  Accepted: {width}x{height}, "
                f"score={frame['best'].get('score', 0):.3f}, "
                f"correction=({frame['correction'][0]:+.1f}, "
                f"{frame['correction'][1]:+.1f}) m"
            )

        except Exception as error:

            print(f"  Skipped: {error}")
            failed.append({
                "frame": os.path.basename(frame_dir),
                "status": "failed",
                "reason": str(error)
            })

    return prepared, failed


# ---------------------------------------------------------
# CREATE COMMON MOSAIC GRID
# ---------------------------------------------------------

def create_mosaic_grid(frames, resolution):

    left = min(f["bounds"][0] for f in frames)
    bottom = min(f["bounds"][1] for f in frames)
    right = max(f["bounds"][2] for f in frames)
    top = max(f["bounds"][3] for f in frames)

    # Align grid to the selected resolution.
    left = math.floor(left / resolution) * resolution
    right = math.ceil(right / resolution) * resolution

    bottom = math.floor(bottom / resolution) * resolution
    top = math.ceil(top / resolution) * resolution

    width = int(round((right - left) / resolution))
    height = int(round((top - bottom) / resolution))

    transform = Affine(
        resolution,
        0,
        left,
        0,
        -resolution,
        top
    )

    print("\nMosaic grid:")
    print(f"  Width: {width}")
    print(f"  Height: {height}")
    print(f"  Resolution: {resolution} m/pixel")

    return transform, width, height


def frame_window(bounds, mosaic_transform, width, height, pad=2):
    """Pixel window (row0, row1, col0, col1) of the mosaic covering bounds."""
    resolution = mosaic_transform.a
    left0 = mosaic_transform.c
    top0 = mosaic_transform.f
    col0 = int(math.floor((bounds[0] - left0) / resolution)) - pad
    col1 = int(math.ceil((bounds[2] - left0) / resolution)) + pad
    row0 = int(math.floor((top0 - bounds[3]) / resolution)) - pad
    row1 = int(math.ceil((top0 - bounds[1]) / resolution)) + pad
    col0, col1 = max(0, col0), min(width, col1)
    row0, row1 = max(0, row0), min(height, row1)
    return row0, row1, col0, col1


# ---------------------------------------------------------
# SATELLITE BACKGROUND
# ---------------------------------------------------------

def band_to_uint8(band, valid):
    """Stretch one band to uint8 (2-98 percentile) unless already uint8."""
    if band.dtype == np.uint8:
        return band
    values = band[valid]
    if values.size == 0:
        return np.zeros(band.shape, np.uint8)
    low, high = np.percentile(values, (2, 98))
    if high <= low:
        return np.zeros(band.shape, np.uint8)
    return np.clip(
        (band.astype(np.float32) - low) * 255.0 / (high - low), 0, 255
    ).astype(np.uint8)


def load_satellite_background(paths, transform, width, height, crs):
    """Reproject satellite tiles onto the mosaic grid; first tile wins."""
    image = np.zeros((3, height, width), dtype=np.uint8)
    have = np.zeros((height, width), dtype=bool)

    for path in paths:
        try:
            with rasterio.open(path) as source:
                if source.crs is None:
                    print(f"  Skipping {path}: no CRS")
                    continue
                bands = [1, 2, 3] if source.count >= 3 else [1, 1, 1]
                raw = np.zeros((3, height, width), dtype=source.dtypes[0])
                for index, band in enumerate(bands):
                    reproject(
                        source=rasterio.band(source, band),
                        destination=raw[index],
                        src_transform=source.transform,
                        src_crs=source.crs,
                        src_nodata=source.nodata,
                        dst_transform=transform,
                        dst_crs=crs,
                        dst_nodata=0,
                        resampling=Resampling.bilinear,
                    )
        except Exception as error:
            print(f"  Skipping {path}: {error}")
            continue

        # Zero in every band is the uncovered/no-data border.
        valid = np.any(raw != 0, axis=0) & ~have
        if not np.any(valid):
            continue
        for index in range(3):
            converted = band_to_uint8(raw[index], valid)
            image[index][valid] = converted[valid]
        have |= valid

    return image, have


def inside_region(covered):
    """Uncovered pixels inside the convex hull of the drone coverage.

    A flown ring is rarely closed (turns, rejected frames), so "holes enclosed
    by coverage" would leak to the outside. The convex hull covers the ring's
    centre and the gaps between its sections, plus thin slivers along the
    outer edge.
    """
    contours, _ = cv2.findContours(
        covered.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return np.zeros(covered.shape, dtype=bool)
    hull = cv2.convexHull(np.vstack(contours))
    region = np.zeros(covered.shape, dtype=np.uint8)
    cv2.fillPoly(region, [hull], 1)
    return (region > 0) & ~covered


def match_colours(satellite, drone, overlap):
    """Per-channel mean/std transfer so the satellite tones match the drone."""
    if np.count_nonzero(overlap) < 1000:
        return satellite
    adjusted = np.empty_like(satellite)
    for band in range(3):
        sat_values = satellite[band][overlap].astype(np.float32)
        drone_values = drone[band][overlap].astype(np.float32)
        scale = drone_values.std() / max(sat_values.std(), 1e-3)
        scale = float(np.clip(scale, 0.5, 2.0))
        shifted = (
            (satellite[band].astype(np.float32) - sat_values.mean()) * scale
            + drone_values.mean()
        )
        adjusted[band] = np.clip(shifted, 0, 255).astype(np.uint8)
    return adjusted


def add_satellite_background(
    mosaic,
    covered,
    transform,
    crs,
    satellite_glob,
    extent="inside",
    colour_match=True,
    feather_px=8,
    max_inpaint_px=5000,
):
    """Fill uncovered mosaic pixels from satellite tiles, in place.

    Returns the boolean mask of pixels filled from satellite.
    """
    paths = sorted(set(glob.glob(satellite_glob)))
    if not paths:
        print(f"  No satellite tiles match {satellite_glob}; skipping")
        return np.zeros(covered.shape, dtype=bool)

    height, width = covered.shape
    print(f"\nSatellite background from {len(paths)} tile(s)...")
    satellite, have = load_satellite_background(
        paths, transform, width, height, crs
    )
    if not np.any(have):
        print("  Satellite tiles do not overlap the mosaic; skipping")
        return np.zeros(covered.shape, dtype=bool)

    if colour_match:
        satellite = match_colours(satellite, mosaic, covered & have)

    target = inside_region(covered) if extent == "inside" else ~covered
    fill = target & have

    # Soft transition: blend satellite under the outer few pixels of drone
    # coverage that border the filled area, so the seam is not a hard edge.
    if feather_px > 0 and np.any(fill):
        distance = cv2.distanceTransform(
            (~fill).astype(np.uint8), cv2.DIST_L2, 5
        )
        ring = covered & have & (distance <= feather_px)
        alpha = (distance[ring] / float(feather_px)).astype(np.float32)
        for band in range(3):
            drone = mosaic[band][ring].astype(np.float32)
            sat = satellite[band][ring].astype(np.float32)
            mosaic[band][ring] = np.clip(
                alpha * drone + (1.0 - alpha) * sat, 0, 255
            ).astype(np.uint8)

    for band in range(3):
        mosaic[band][fill] = satellite[band][fill]

    # Hairline gaps where satellite tiles meet (bilinear resampling hits
    # no-data at each tile edge) and small slivers no tile covers: paint
    # them from the surrounding pixels. Large uncovered areas stay empty.
    missing = (target & ~have).astype(np.uint8)
    if np.any(missing):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            missing, connectivity=8
        )
        small = np.zeros(missing.shape, dtype=bool)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] <= max_inpaint_px:
                small |= labels == label
        if np.any(small):
            painted = cv2.inpaint(
                np.ascontiguousarray(np.moveaxis(mosaic, 0, -1)),
                small.astype(np.uint8),
                3,
                cv2.INPAINT_TELEA,
            )
            mosaic[:] = np.moveaxis(painted, -1, 0)
            fill = fill | small
            print(
                f"  Inpainted {np.count_nonzero(small)} seam/sliver pixels"
            )

    print(
        f"  Filled {np.count_nonzero(fill)} pixels "
        f"({np.count_nonzero(fill) * transform.a ** 2 / 1e4:.1f} ha) "
        f"from satellite ({extent})"
    )
    return fill


# ---------------------------------------------------------
# STITCH FRAMES
# ---------------------------------------------------------

def stitch_frames(
    frames,
    target_crs,
    resolution,
    output_dir,
    blend_power=DEFAULT_BLEND_POWER,
    mode="best",
    rejected=None,
    settings=None,
    background="satellite",
    satellite_glob=DEFAULT_SATELLITE_GLOB,
    background_extent="inside",
    colour_match=True,
):

    transform, width, height = create_mosaic_grid(
        frames,
        resolution
    )

    # Weighted accumulation (feather mode)
    if mode == "feather":
        accumulated = np.zeros((3, height, width), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)

    # Winner-takes-all (best mode)
    best_weight = np.zeros((height, width), dtype=np.float32)
    best_image = np.zeros((3, height, width), dtype=np.uint8)

    report = []

    for index, frame in enumerate(frames, start=1):

        frame_name = os.path.basename(frame["frame_dir"])

        print(f"\nStitching [{index}/{len(frames)}] {frame_name}")

        try:

            # Warp only into the part of the mosaic this frame can touch.
            row0, row1, col0, col1 = frame_window(
                frame["bounds"], transform, width, height
            )
            if row1 <= row0 or col1 <= col0:
                print("  Frame lies outside the mosaic grid; skipping")
                continue
            win_h, win_w = row1 - row0, col1 - col0
            win_transform = transform * Affine.translation(col0, row0)

            warped_image = np.zeros((3, win_h, win_w), dtype=np.uint8)
            warped_weight = np.zeros((win_h, win_w), dtype=np.float32)
            warped_mask = np.zeros((win_h, win_w), dtype=np.uint8)

            for band in range(3):
                reproject(
                    source=frame["image"][band],
                    destination=warped_image[band],
                    src_transform=frame["transform"],
                    src_crs=frame["crs"],
                    dst_transform=win_transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear
                )

            # Edge-distance weight, resampled smoothly.
            reproject(
                source=frame["edge_distance"],
                destination=warped_weight,
                src_transform=frame["transform"],
                src_crs=frame["crs"],
                dst_transform=win_transform,
                dst_crs=target_crs,
                resampling=Resampling.bilinear
            )

            reproject(
                source=frame["mask"],
                destination=warped_mask,
                src_transform=frame["transform"],
                src_crs=frame["crs"],
                dst_transform=win_transform,
                dst_crs=target_crs,
                resampling=Resampling.nearest
            )

            valid = (warped_mask > 0) & (warped_weight > 0)

            if not np.any(valid):
                print("  No valid pixels in mosaic area; skipping")
                continue

            weight = np.where(valid, warped_weight, 0.0) ** blend_power
            weight = (weight * frame["weight_factor"]).astype(np.float32)

            window = (slice(row0, row1), slice(col0, col1))

            if mode == "best":
                current = best_weight[window]
                better = weight > current
                image_window = best_image[:, row0:row1, col0:col1]
                image_window[:, better] = warped_image[:, better]
                current[better] = weight[better]
            else:
                for band in range(3):
                    accumulated[band][window] += warped_image[band] * weight
                weight_sum[window] += weight
                current = best_weight[window]
                np.maximum(current, weight, out=current)

            report.append({
                "frame": frame_name,
                "status": "stitched",
                "filled": frame["filled"],
                "time_s": frame["time_s"],
                "valid_pixels": int(np.count_nonzero(valid)),
                "method": frame["method"],
                "score": frame["score"],
                "correction_m": frame["correction_m"],
                "applied_correction_m": frame["applied_correction_m"],
                "correction_deviation_m": frame["correction_deviation_m"],
            })

            print(f"  Added {np.count_nonzero(valid)} valid pixels")

        except Exception as error:

            print(f"  Stitching failed: {error}")

            report.append({
                "frame": frame_name,
                "status": "failed",
                "error": str(error)
            })

    if mode == "best":
        valid_pixels = best_weight > 0
        mosaic = best_image
    else:
        valid_pixels = weight_sum > 0
        mosaic = np.zeros((3, height, width), dtype=np.uint8)
        for band in range(3):
            channel = np.zeros((height, width), dtype=np.float32)
            channel[valid_pixels] = (
                accumulated[band, valid_pixels] / weight_sum[valid_pixels]
            )
            mosaic[band] = np.clip(channel, 0, 255).astype(np.uint8)

    coverage_mask = valid_pixels.astype(np.uint8) * 255

    satellite_fill = None
    if background == "satellite":
        satellite_fill = add_satellite_background(
            mosaic,
            valid_pixels,
            transform,
            target_crs,
            satellite_glob,
            background_extent,
            colour_match,
        )

    # -----------------------------------------------------
    # SAVE OUTPUTS
    # -----------------------------------------------------

    os.makedirs(output_dir, exist_ok=True)

    mosaic_path = os.path.join(
        output_dir,
        "updated_mosaic.tif"
    )

    coverage_path = os.path.join(
        output_dir,
        "coverage_mask.tif"
    )

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 3,
        "dtype": "uint8",
        "crs": target_crs,
        "transform": transform,
        "compress": "lzw"
    }

    with rasterio.open(
        mosaic_path,
        "w",
        **profile
    ) as destination:

        destination.write(mosaic)

    mask_profile = profile.copy()
    mask_profile.update({
        "count": 1,
        "dtype": "uint8"
    })

    with rasterio.open(
        coverage_path,
        "w",
        **mask_profile
    ) as destination:

        destination.write(
            coverage_mask,
            1
        )

    satellite_fill_path = None
    if satellite_fill is not None and np.any(satellite_fill):
        satellite_fill_path = os.path.join(
            output_dir, "satellite_fill_mask.tif"
        )
        with rasterio.open(
            satellite_fill_path, "w", **mask_profile
        ) as destination:
            destination.write(satellite_fill.astype(np.uint8) * 255, 1)

    report_path = os.path.join(
        output_dir,
        "stitching_report.json"
    )

    stitched = [r for r in report if r["status"] == "stitched"]
    matched_stitched = [r for r in stitched if not r["filled"]]
    corrections = np.array(
        [r["correction_m"] for r in matched_stitched]
    ) if matched_stitched else np.zeros((0, 2))

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "target_crs": str(target_crs),
                "resolution_m": resolution,
                "mode": mode,
                "settings": settings or {},
                "frames_considered": len(frames) + len(rejected or []),
                "satellite_background_pixels": int(
                    np.count_nonzero(satellite_fill)
                ) if satellite_fill is not None else 0,
                "successfully_stitched": len(stitched),
                "stitched_from_matches": len(matched_stitched),
                "stitched_from_telemetry_fill": len(stitched)
                - len(matched_stitched),
                "rejected": len(rejected or []),
                "correction_summary_m": {
                    "median_east": float(np.median(corrections[:, 0]))
                    if len(corrections) else None,
                    "median_north": float(np.median(corrections[:, 1]))
                    if len(corrections) else None,
                    "median_magnitude": float(
                        np.median(np.linalg.norm(corrections, axis=1))
                    ) if len(corrections) else None,
                },
                "frames": report,
                "rejected_frames": rejected or []
            },
            f,
            indent=4
        )

    print("\n" + "=" * 60)
    print("STITCHING COMPLETE")
    print("=" * 60)

    print(
        f"Successful frames: {len(stitched)} "
        f"({len(matched_stitched)} matched, "
        f"{len(stitched) - len(matched_stitched)} telemetry-filled)"
    )
    print(f"Rejected frames: {len(rejected or [])}")
    if len(corrections):
        print(
            "Median telemetry correction: "
            f"{np.median(np.linalg.norm(corrections, axis=1)):.1f} m"
        )
    print(f"Mosaic: {mosaic_path}")
    print(f"Coverage mask: {coverage_path}")
    if satellite_fill_path:
        print(f"Satellite fill mask: {satellite_fill_path}")
    print(f"Report: {report_path}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Create a georeferenced UAV mosaic"
    )

    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT
    )

    parser.add_argument(
        "--output",
        default=None
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=None,
        help="Mosaic resolution in metres per pixel"
    )

    parser.add_argument("--max-rotation-deg", type=float,
                        default=DEFAULT_MAX_ROTATION_DEG,
                        help="Reject matches rotated more than this")
    parser.add_argument("--max-scale-deviation", type=float,
                        default=DEFAULT_MAX_SCALE_DEVIATION,
                        help="Reject matches with |scale-1| above this")
    parser.add_argument("--consistency-window-s", type=float,
                        default=DEFAULT_CONSISTENCY_WINDOW_S,
                        help="Neighbour window for the temporal gate")
    parser.add_argument("--max-correction-deviation-m", type=float,
                        default=DEFAULT_MAX_CORRECTION_DEVIATION_M,
                        help="Reject frames whose correction differs from "
                             "their neighbours' median by more than this")
    parser.add_argument("--max-correction-m", type=float,
                        default=DEFAULT_MAX_CORRECTION_M,
                        help="Reject matches whose correction is further "
                             "than this from the flight-wide median "
                             "(0 disables)")
    parser.add_argument("--no-fill", action="store_true",
                        help="Do not stitch unmatched/rejected frames from "
                             "telemetry")
    parser.add_argument("--fill-weight", type=float,
                        default=DEFAULT_FILL_WEIGHT,
                        help="Blend weight factor for telemetry-filled "
                             "frames (matched frames have 1.0)")
    parser.add_argument("--fill-max-gap-s", type=float,
                        default=DEFAULT_FILL_MAX_GAP_S,
                        help="Interpolate fill corrections only within this "
                             "many seconds of an accepted frame")
    parser.add_argument("--min-neighbours", type=int,
                        default=DEFAULT_MIN_NEIGHBOURS,
                        help="Neighbours needed to verify a frame")
    parser.add_argument("--keep-unverified", action="store_true",
                        help="Keep frames with too few neighbours to check")
    parser.add_argument("--no-temporal-filter", action="store_true",
                        help="Disable the temporal consistency gate")
    parser.add_argument("--smooth-window-s", type=float,
                        default=DEFAULT_SMOOTH_WINDOW_S,
                        help="Median-smooth corrections over +-this many "
                             "seconds (0 disables)")
    parser.add_argument("--edge-erode-px", type=int,
                        default=DEFAULT_EDGE_ERODE_PX)
    parser.add_argument("--blend-power", type=float,
                        default=DEFAULT_BLEND_POWER)
    parser.add_argument("--background", choices=["satellite", "none"],
                        default="satellite",
                        help="Fill areas the drone did not image")
    parser.add_argument("--satellite-glob", default=DEFAULT_SATELLITE_GLOB,
                        help="GeoTIFF tiles for the background")
    parser.add_argument("--background-extent", choices=["inside", "all"],
                        default="inside",
                        help="inside = uncovered area within the convex "
                             "hull of the drone coverage (ring centre and "
                             "gaps); all = the whole mosaic rectangle")
    parser.add_argument("--no-colour-match", action="store_true",
                        help="Keep the satellite's original colours")
    parser.add_argument("--mode", choices=["feather", "best"],
                        default="best",
                        help="best = sharpest single frame per pixel "
                             "(no ghosting), feather = weighted blend")

    args = parser.parse_args()

    root = args.root

    output_dir = args.output or os.path.join(
        root,
        "stitched_output"
    )

    print("=" * 60)
    print("UAV MAP STITCHING")
    print("=" * 60)

    print("\nReading feature-matching manifest...")

    matched_frames, rejected = get_matched_frames(
        root,
        args.max_rotation_deg,
        args.max_scale_deviation
    )

    print(
        f"Successfully matched frames found: "
        f"{len(matched_frames)}"
    )

    if not matched_frames:
        raise RuntimeError(
            "No successfully matched frames found."
        )

    frames, failed = attach_corrections(matched_frames)
    rejected += failed

    frames, far = correction_gate(frames, args.max_correction_m)
    rejected += far
    print(
        f"\nCorrection gate: rejected {len(far)} frames more than "
        f"{args.max_correction_m:g} m from the flight median"
    )

    if args.no_temporal_filter:
        print("\nTemporal consistency gate disabled")
    else:
        frames, inconsistent = temporal_filter(
            frames,
            args.consistency_window_s,
            args.max_correction_deviation_m,
            args.min_neighbours,
            args.keep_unverified,
        )
        rejected += inconsistent
        print(
            f"\nTemporal gate: kept {len(frames)}, "
            f"rejected {len(inconsistent)} "
            f"(window +-{args.consistency_window_s:g} s, "
            f"max deviation {args.max_correction_deviation_m:g} m)"
        )

    if not frames:
        raise RuntimeError(
            "No frames survived the consistency checks. Check the time "
            "offset in orthorectification.py or relax "
            "--max-correction-deviation-m."
        )

    smooth_corrections(frames, args.smooth_window_s)

    if not args.no_fill:
        for frame in frames:
            frame["weight_factor"] = 1.0
        filled, fill_failed = fill_frames(
            root, frames, args.fill_max_gap_s
        )
        for frame in filled:
            frame["weight_factor"] = args.fill_weight
        print(
            f"Telemetry fill: {len(filled)} frames added "
            f"({len(fill_failed)} could not be loaded)"
        )
        rejected = [
            r for r in rejected
            if r["frame"] not in {
                os.path.basename(f["frame_dir"]) for f in filled
            }
        ] + fill_failed
        frames = sorted(frames + filled, key=lambda f: f["time_s"])

    # Use the first accepted frame's satellite CRS as target CRS.
    target_crs = frames[0]["crs"]
    first_metadata = frames[0]["metadata"]

    resolution = args.resolution

    if resolution is None:
        resolution = float(first_metadata["gsd_m"])

    if resolution <= 0:
        raise ValueError("Resolution must be positive")

    print(f"Target CRS: {target_crs}")
    print(f"Output resolution: {resolution} m/pixel")

    print("\nPreparing frames...")

    prepared, failed = prepare_frames(
        frames,
        target_crs,
        args.edge_erode_px
    )
    rejected += failed

    if not prepared:
        raise RuntimeError(
            "No valid frames available for stitching."
        )

    stitch_frames(
        prepared,
        target_crs,
        resolution,
        output_dir,
        args.blend_power,
        args.mode,
        rejected,
        settings={
            key: value for key, value in vars(args).items()
            if key not in ("root", "output")
        },
        background=args.background,
        satellite_glob=args.satellite_glob,
        background_extent=args.background_extent,
        colour_match=not args.no_colour_match,
    )


if __name__ == "__main__":
    main()