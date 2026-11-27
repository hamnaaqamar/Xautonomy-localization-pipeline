#!/usr/bin/env python3
"""
change_detection.py

Compares the stitched drone mosaic with the reference satellite imagery and
marks where ground features have changed (new or removed buildings,
vehicles, cleared or grown vegetation, earthworks, ...).

Only pixels the drone actually imaged are compared (coverage_mask.tif); the
satellite background used to fill the mosaic is never compared with itself.

Pipeline
    1. Load the drone mosaic and reproject the satellite tiles onto its grid.
    2. Local co-registration: block-wise phase correlation on gradient images
       gives a smooth shift field that removes the remaining few-metre
       misalignment, so it is not reported as change.
    3. Illumination/season normalisation: every Lab channel is converted to a
       local z-score (large window), so global colour, exposure and season
       differences cancel while object-scale differences remain.
    4. Two change cues in fixed units, summed:
         colour    - normalised Lab difference
         structure - edges present in one image but absent from a small
                     neighbourhood of the other (tolerant to 1-2 px misfit);
                     edge strength is capped so an edge that exists in both
                     images cancels even if its contrast differs
    5. Hysteresis threshold, morphological clean-up, minimum area, and removal
       of long thin slivers (typical of mosaic seams).
    6. Each change region is classified and written out.

Outputs (in --output, default <root>/change_detection):
    change_map.tif        drone mosaic with change outlines (georeferenced)
    change_map_preview.png  downsampled marked map with numbers and legend
    change_classes.tif    per-pixel class id (0 = no change)
    change_score.tif      combined change score (float32)
    changes.geojson       one polygon per change, WGS84, with attributes
    chips/                satellite | drone crops of the strongest changes
    change_report.json    summary and per-change table

Typical use:
    python change_detection.py
    python change_detection.py --threshold 3.5 --min-area-m2 40
"""

import argparse
import glob
import json
import math
import os

import cv2
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

from map_stitching import DEFAULT_SATELLITE_GLOB, load_satellite_background


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DEFAULT_ROOT = (
    "/home/hamburger/Documents/"
    "localization-pipeline-xautonomy/ortho_output"
)

# Detection thresholds on the combined score. A region is seeded where the
# score exceeds THRESHOLD and grows into connected pixels above
# THRESHOLD_LOW. Score units: COLOUR_SCALE local standard deviations of
# colour difference, or STRUCTURE_SCALE of capped edge difference, each count
# as 1. Raise THRESHOLD if seasonal/lighting differences produce too many
# detections; lower it to catch subtler changes.
DEFAULT_THRESHOLD = 5.0
DEFAULT_THRESHOLD_LOW = 3.0
COLOUR_SCALE = 0.5
STRUCTURE_SCALE = 0.03

# Smallest change reported, square metres (a car is ~8 m2, a shed ~15 m2).
DEFAULT_MIN_AREA_M2 = 25.0

# Window (m) for the local illumination/season normalisation. Larger keeps
# more of a big change; smaller removes more lighting variation.
DEFAULT_NORM_WINDOW_M = 60.0

# Co-registration block size and maximum allowed local shift, metres.
DEFAULT_BLOCK_M = 60.0
DEFAULT_MAX_SHIFT_M = 15.0

# Edge tolerance: an edge counts as present in the other image if it occurs
# within this radius (m). Absorbs residual misalignment.
DEFAULT_EDGE_TOLERANCE_M = 1.0

# Ignore this many metres along the edge of drone coverage (stretched,
# partially-valid border pixels).
DEFAULT_BORDER_M = 4.0


CLASS_NAMES = {
    1: "new structure / object",
    2: "removed structure / object",
    3: "vegetation loss",
    4: "vegetation gain",
    5: "surface change",
}

# BGR colours for drawing (OpenCV order).
CLASS_COLOURS_BGR = {
    1: (0, 0, 255),       # red
    2: (255, 0, 255),     # magenta
    3: (0, 165, 255),     # orange
    4: (0, 200, 0),       # green
    5: (255, 255, 0),     # cyan
}


# ---------------------------------------------------------
# SMALL HELPERS
# ---------------------------------------------------------

def odd(n):
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def masked_box_mean(values, mask, ksize):
    """Box-filter mean over valid pixels only (normalised convolution)."""
    weight = cv2.boxFilter(
        mask.astype(np.float32), -1, (ksize, ksize), normalize=True,
        borderType=cv2.BORDER_REFLECT
    )
    total = cv2.boxFilter(
        values * mask, -1, (ksize, ksize), normalize=True,
        borderType=cv2.BORDER_REFLECT
    )
    return total / np.maximum(weight, 1e-6)


def gradient_magnitude(gray, sigma=1.0):
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Scharr(blurred, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(blurred, cv2.CV_32F, 0, 1)
    return cv2.magnitude(gx, gy)


def to_float_rgb(image_chw):
    return np.moveaxis(image_chw, 0, -1).astype(np.float32) / 255.0


# ---------------------------------------------------------
# 1. LOCAL CO-REGISTRATION
# ---------------------------------------------------------

def estimate_shift_field(drone_gray, sat_gray, valid, block_px, max_shift_px):
    """Smooth per-pixel (dx, dy) such that sat(x + d) aligns with drone(x).

    Phase correlation on gradient images in overlapping blocks; unreliable
    blocks are replaced by the median of the reliable ones, then the grid is
    median-filtered and interpolated to full resolution.
    """
    height, width = drone_gray.shape
    step = max(16, block_px // 2)
    drone_grad = gradient_magnitude(drone_gray)
    sat_grad = gradient_magnitude(sat_gray)
    window = cv2.createHanningWindow((block_px, block_px), cv2.CV_32F)

    rows = list(range(0, max(1, height - block_px + 1), step))
    cols = list(range(0, max(1, width - block_px + 1), step))
    shifts = np.full((len(rows), len(cols), 2), np.nan, dtype=np.float32)

    for i, y in enumerate(rows):
        for j, x in enumerate(cols):
            block_valid = valid[y:y + block_px, x:x + block_px]
            if block_valid.shape != (block_px, block_px):
                continue
            if block_valid.mean() < 0.5:
                continue
            a = drone_grad[y:y + block_px, x:x + block_px]
            b = sat_grad[y:y + block_px, x:x + block_px]
            if a.std() < 1e-3 or b.std() < 1e-3:
                continue
            (dx, dy), response = cv2.phaseCorrelate(
                a.astype(np.float32), b.astype(np.float32), window
            )
            if response < 0.05 or math.hypot(dx, dy) > max_shift_px:
                continue
            shifts[i, j] = (dx, dy)

    good = np.isfinite(shifts[..., 0])

    # Reject blocks that disagree with their reliable neighbours.
    tolerance = max(3.0, 0.1 * max_shift_px)
    checked = good.copy()
    for i, j in zip(*np.nonzero(good)):
        i0, i1 = max(0, i - 1), min(good.shape[0], i + 2)
        j0, j1 = max(0, j - 1), min(good.shape[1], j + 2)
        neighbours = shifts[i0:i1, j0:j1][good[i0:i1, j0:j1]]
        if len(neighbours) >= 3:
            if np.linalg.norm(
                shifts[i, j] - np.median(neighbours, axis=0)
            ) > tolerance:
                checked[i, j] = False
    good = checked
    shifts[~good] = np.nan

    if not np.any(good):
        print("  Co-registration: no reliable blocks; assuming zero shift")
        return np.zeros((height, width), np.float32), \
            np.zeros((height, width), np.float32), 0, 0

    # Fill unreliable blocks from nearby reliable ones (normalised
    # convolution with a growing kernel), not from a flight-wide value.
    filled = np.where(good[..., None], shifts, 0.0).astype(np.float32)
    weight = good.astype(np.float32)
    result = filled.copy()
    missing = ~good
    sigma = 1.0
    while np.any(missing) and sigma < 4 * max(good.shape):
        w_blur = cv2.GaussianBlur(weight, (0, 0), sigma)
        for channel in range(2):
            v_blur = cv2.GaussianBlur(
                np.ascontiguousarray(filled[..., channel]), (0, 0), sigma
            )
            estimate = v_blur / np.maximum(w_blur, 1e-6)
            update = missing & (w_blur > 1e-3)
            result[..., channel][update] = estimate[update]
        missing &= ~(w_blur > 1e-3)
        sigma *= 2
    if np.any(missing):
        result[missing] = np.nanmedian(shifts.reshape(-1, 2), axis=0)
    shifts = result

    # Grid sample positions are block centres; resize maps grid -> image.
    centre_x = np.array(cols) + block_px / 2.0
    centre_y = np.array(rows) + block_px / 2.0
    grid_x = np.interp(np.arange(width), centre_x, np.arange(len(cols)))
    grid_y = np.interp(np.arange(height), centre_y, np.arange(len(rows)))
    map_x = np.tile(grid_x.astype(np.float32), (height, 1))
    map_y = np.tile(grid_y.astype(np.float32)[:, None], (1, width))
    field_x = cv2.remap(shifts[..., 0], map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    field_y = cv2.remap(shifts[..., 1], map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    return field_x, field_y, int(good.sum()), int(good.size)


def apply_shift_field(image_hwc, field_x, field_y):
    height, width = field_x.shape
    xs, ys = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    return cv2.remap(
        image_hwc, xs + field_x, ys + field_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )


# ---------------------------------------------------------
# 2-4. CHANGE SCORES
# ---------------------------------------------------------

def local_zscore(channel, valid, ksize):
    mean = masked_box_mean(channel, valid, ksize)
    sq = masked_box_mean(channel * channel, valid, ksize)
    std = np.sqrt(np.maximum(sq - mean * mean, 1e-6))
    return (channel - mean) / (std + 0.02 * (np.abs(mean) + 1.0))


def excess_green(rgb):
    total = rgb.sum(axis=2) + 1e-6
    r, g, b = (rgb[..., k] / total for k in range(3))
    return 2.0 * g - r - b


def compute_change_score(drone_rgb, sat_rgb, valid, gsd, norm_window_m,
                         edge_tolerance_m):
    """Return combined score and the component maps used for classifying."""
    norm_k = odd(norm_window_m / gsd)
    smooth_sigma = max(1.0, 0.8 / gsd)
    if np.count_nonzero(valid) == 0:
        raise ValueError("No valid pixels to compare")

    drone_lab = cv2.cvtColor(drone_rgb, cv2.COLOR_RGB2Lab)
    sat_lab = cv2.cvtColor(sat_rgb, cv2.COLOR_RGB2Lab)

    # Colour: difference of locally normalised Lab channels.
    diffs = []
    for channel, weight in ((0, 1.0), (1, 0.7), (2, 0.7)):
        zd = local_zscore(drone_lab[..., channel], valid, norm_k)
        zs = local_zscore(sat_lab[..., channel], valid, norm_k)
        diffs.append(weight * (zd - zs))
    luminance_diff = diffs[0]
    colour = np.sqrt(sum(d * d for d in diffs))
    colour = cv2.GaussianBlur(colour, (0, 0), smooth_sigma)

    # Structure: edges in one image without an edge nearby in the other.
    # Edge strength is capped (tanh) so an edge present in both images
    # cancels even when its contrast differs between the sensors.
    grad_d = gradient_magnitude(drone_lab[..., 0] / 100.0)
    grad_s = gradient_magnitude(sat_lab[..., 0] / 100.0)
    grad_d = np.tanh(
        grad_d / (2.0 * max(float(np.percentile(grad_d[valid], 90)), 1e-6))
    )
    grad_s = np.tanh(
        grad_s / (2.0 * max(float(np.percentile(grad_s[valid], 90)), 1e-6))
    )
    radius = max(1, int(round(edge_tolerance_m / gsd)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    new_edges = np.maximum(grad_d - cv2.dilate(grad_s, kernel), 0)
    lost_edges = np.maximum(grad_s - cv2.dilate(grad_d, kernel), 0)
    new_edges = cv2.GaussianBlur(new_edges, (0, 0), 2 * smooth_sigma)
    lost_edges = cv2.GaussianBlur(lost_edges, (0, 0), 2 * smooth_sigma)
    structure = new_edges + lost_edges

    colour_z = colour / COLOUR_SCALE
    structure_z = structure / STRUCTURE_SCALE
    score = (colour_z + structure_z).astype(np.float32)
    score[~valid] = 0.0

    veg_diff = excess_green(drone_rgb) - excess_green(sat_rgb)
    return score, {
        "colour_z": colour_z,
        "structure_z": structure_z,
        "new_edges": new_edges,
        "lost_edges": lost_edges,
        "luminance_diff": luminance_diff,
        "veg_diff": veg_diff - float(np.median(veg_diff[valid])),
    }


# ---------------------------------------------------------
# 5. REGIONS
# ---------------------------------------------------------

def hysteresis(score, high, low):
    weak = (score >= low).astype(np.uint8)
    count, labels = cv2.connectedComponents(weak, connectivity=8)
    if count <= 1:
        return np.zeros(score.shape, bool)
    seeded = np.zeros(count, bool)
    seeded[np.unique(labels[score >= high])] = True
    seeded[0] = False
    return seeded[labels]


def extract_regions(mask, score, parts, gsd, min_area_m2):
    """Clean the mask and return per-region records plus a label image."""
    open_r = max(1, int(round(0.75 / gsd)))
    close_r = max(1, int(round(1.5 / gsd)))
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1,) * 2)
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1,) * 2)
    )

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    pixel_area = gsd * gsd
    regions = []
    class_image = np.zeros(mask.shape, np.uint8)

    for label in range(1, count):
        area_m2 = stats[label, cv2.CC_STAT_AREA] * pixel_area
        if area_m2 < min_area_m2:
            continue
        x, y, w, h = stats[label, :4]
        region = labels[y:y + h, x:x + w] == label

        contours, _ = cv2.findContours(
            region.astype(np.uint8), cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        contour = max(contours, key=cv2.contourArea)
        (_, _), (side_a, side_b), _ = cv2.minAreaRect(contour)
        short_m = min(side_a, side_b) * gsd
        long_m = max(side_a, side_b) * gsd
        # Long, thin, straight strips are almost always mosaic seams or
        # exposure steps between drone frames, not real changes.
        if short_m < 3.0 and long_m > 6 * max(short_m, 0.5):
            continue

        def mean_of(key):
            return float(parts[key][y:y + h, x:x + w][region].mean())

        new_e, lost_e = mean_of("new_edges"), mean_of("lost_edges")
        veg = mean_of("veg_diff")
        lum = mean_of("luminance_diff")
        structure_z = mean_of("structure_z")
        colour_z = mean_of("colour_z")

        # Edge evidence first: a new building also lowers greenness, so
        # vegetation is only the label when colour clearly dominates.
        edge_led = structure_z >= 0.8 * colour_z
        if edge_led and new_e > 1.5 * lost_e:
            klass = 1
        elif edge_led and lost_e > 1.5 * new_e:
            klass = 2
        elif veg < -0.04:
            klass = 3
        elif veg > 0.04:
            klass = 4
        else:
            klass = 5

        class_image[y:y + h, x:x + w][region] = klass
        contour_full = contour + np.array([[x, y]])
        regions.append({
            "label": int(label),
            "class_id": klass,
            "class": CLASS_NAMES[klass],
            "area_m2": round(float(area_m2), 1),
            "score_mean": round(float(score[y:y + h, x:x + w][region].mean()), 2),
            "score_max": round(float(score[y:y + h, x:x + w][region].max()), 2),
            "brightness_change": round(lum, 2),
            "vegetation_change": round(veg, 3),
            "bbox_px": [int(x), int(y), int(w), int(h)],
            "centroid_px": [float(centroids[label][0]),
                            float(centroids[label][1])],
            "contour_px": contour_full.reshape(-1, 2),
        })

    regions.sort(key=lambda r: r["score_mean"] * math.sqrt(r["area_m2"]),
                 reverse=True)
    for number, region in enumerate(regions, start=1):
        region["id"] = number
    return regions, class_image


def detect_changes(drone_rgb_u8, sat_rgb_u8, valid, gsd, args):
    """Core detector on HxWx3 uint8 arrays already on the same grid."""
    drone = drone_rgb_u8.astype(np.float32) / 255.0
    sat = sat_rgb_u8.astype(np.float32) / 255.0

    # Match sharpness: the satellite is softer than the downsampled drone.
    blur = max(0.5, 0.4 / gsd)
    drone = cv2.GaussianBlur(drone, (0, 0), blur)
    sat = cv2.GaussianBlur(sat, (0, 0), blur * 0.5)

    print("\nCo-registering satellite to drone...")
    drone_gray = cv2.cvtColor(drone, cv2.COLOR_RGB2GRAY)
    sat_gray = cv2.cvtColor(sat, cv2.COLOR_RGB2GRAY)
    field_x, field_y, good, total = estimate_shift_field(
        drone_gray, sat_gray, valid,
        block_px=odd(args.block_m / gsd) - 1,
        max_shift_px=args.max_shift_m / gsd,
    )
    magnitude = np.hypot(field_x, field_y)[valid] * gsd
    print(
        f"  {good}/{total} blocks reliable; applied shift median "
        f"{np.median(magnitude):.2f} m, max {magnitude.max():.2f} m"
    )
    sat = apply_shift_field(sat, field_x, field_y)
    sat_valid = apply_shift_field(
        valid.astype(np.float32), field_x, field_y
    ) > 0.99
    valid = valid & sat_valid

    border = max(1, int(round(args.border_m / gsd)))
    valid = cv2.erode(
        valid.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * border + 1,) * 2)
    ).astype(bool)

    print("Scoring change...")
    score, parts = compute_change_score(
        drone, sat, valid, gsd, args.norm_window_m, args.edge_tolerance_m
    )
    mask = hysteresis(score, args.threshold, args.threshold_low) & valid
    regions, class_image = extract_regions(
        mask, score, parts, gsd, args.min_area_m2
    )
    return {
        "score": score,
        "valid": valid,
        "sat_aligned": (np.clip(sat, 0, 1) * 255).astype(np.uint8),
        "regions": regions,
        "class_image": class_image,
        "shift_median_m": float(np.median(magnitude)),
        "blocks": [good, total],
    }


# ---------------------------------------------------------
# 6. OUTPUTS
# ---------------------------------------------------------

def draw_marked_map(drone_rgb, regions, valid, thickness, label_scale,
                    scale=1.0):
    """Drone mosaic (BGR out) with class-coloured outlines and id numbers.

    scale < 1 draws directly at a reduced size, so outlines and labels keep
    a readable thickness in previews.
    """
    canvas = cv2.cvtColor(drone_rgb, cv2.COLOR_RGB2BGR)
    dim = ~valid
    if scale != 1.0:
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_AREA)
        dim = cv2.resize(dim.astype(np.uint8), (canvas.shape[1],
                         canvas.shape[0]),
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    canvas = canvas.copy()
    # Dim pixels that were not compared so it is clear what was analysed.
    canvas[dim] = (canvas[dim] * 0.45).astype(np.uint8)
    for region in regions:
        colour = CLASS_COLOURS_BGR[region["class_id"]]
        contour = np.round(region["contour_px"] * scale).astype(np.int32)
        cv2.drawContours(canvas, [contour.reshape(-1, 1, 2)],
                         -1, colour, thickness, cv2.LINE_AA)
        x, y, w, h = (np.array(region["bbox_px"]) * scale).astype(int)
        org = (int(x + w + 3), max(int(y) + 12, 12))
        text = str(region["id"])
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, label_scale,
                    (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, label_scale,
                    colour, thickness, cv2.LINE_AA)
    return canvas


def add_legend(image_bgr, counts):
    lines = [(k, f"{CLASS_NAMES[k]} ({counts.get(k, 0)})")
             for k in CLASS_NAMES]
    pad, row = 12, 30
    width = 420
    height = pad * 2 + row * (len(lines) + 1)
    cv2.rectangle(image_bgr, (10, 10), (10 + width, 10 + height),
                  (255, 255, 255), -1)
    cv2.putText(image_bgr, "Changes vs satellite", (22, 10 + pad + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    for index, (klass, text) in enumerate(lines, start=1):
        y = 10 + pad + row * index + 18
        cv2.rectangle(image_bgr, (22, y - 14), (42, y + 2),
                      CLASS_COLOURS_BGR[klass], -1)
        cv2.putText(image_bgr, text, (52, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return image_bgr


def save_chips(folder, drone_rgb, sat_rgb, regions, count, gsd):
    """Side-by-side satellite | drone crops for the strongest changes."""
    os.makedirs(folder, exist_ok=True)
    height, width = drone_rgb.shape[:2]
    margin = int(round(15 / gsd))
    for region in regions[:count]:
        x, y, w, h = region["bbox_px"]
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(width, x + w + margin), min(height, y + h + margin)
        contour = region["contour_px"] - np.array([x0, y0])
        tiles = []
        for source in (sat_rgb, drone_rgb):
            tile = cv2.cvtColor(source[y0:y1, x0:x1], cv2.COLOR_RGB2BGR).copy()
            cv2.drawContours(tile, [contour.reshape(-1, 1, 2)], -1,
                             CLASS_COLOURS_BGR[region["class_id"]], 2)
            scale = max(1.0, 300.0 / max(tile.shape[:2]))
            tiles.append(cv2.resize(tile, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_LINEAR))
        gap = np.full((tiles[0].shape[0], 8, 3), 255, np.uint8)
        chip = np.hstack([tiles[0], gap, tiles[1]])
        header = np.full((34, chip.shape[1], 3), 255, np.uint8)
        cv2.putText(header, "SATELLITE (reference)", (6, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(header, "DRONE (now)", (tiles[0].shape[1] + 14, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        footer = np.full((30, chip.shape[1], 3), 255, np.uint8)
        cv2.putText(footer,
                    f"#{region['id']} {region['class']}, "
                    f"{region['area_m2']:.0f} m2, score {region['score_mean']}",
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    CLASS_COLOURS_BGR[region["class_id"]], 1, cv2.LINE_AA)
        chip = np.vstack([header, chip, footer])
        cv2.imwrite(
            os.path.join(folder, f"change_{region['id']:03d}.png"), chip
        )


def region_to_feature(region, transform, crs):
    pts = region["contour_px"].astype(np.float64)
    xs, ys = transform * (pts[:, 0] + 0.5, pts[:, 1] + 0.5)
    lon, lat = warp_transform(crs, "EPSG:4326", list(xs), list(ys))
    ring = [[float(a), float(b)] for a, b in zip(lon, lat)]
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0])
    cx, cy = transform * (region["centroid_px"][0] + 0.5,
                          region["centroid_px"][1] + 0.5)
    clon, clat = warp_transform(crs, "EPSG:4326", [cx], [cy])
    properties = {k: v for k, v in region.items()
                  if k not in ("contour_px", "label")}
    properties.update({"latitude": clat[0], "longitude": clon[0]})
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": properties,
    }


def write_raster(path, array, profile, count, dtype):
    profile = dict(profile)
    profile.update({"count": count, "dtype": dtype, "compress": "lzw"})
    profile.pop("nodata", None)
    with rasterio.open(path, "w", **profile) as destination:
        if count == 1:
            destination.write(array.astype(dtype), 1)
        else:
            destination.write(array.astype(dtype))


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Mark changes between the drone mosaic and satellite"
    )
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--mosaic", default=None,
                        help="Default: <root>/stitched_output/"
                             "updated_mosaic.tif")
    parser.add_argument("--coverage", default=None,
                        help="Default: coverage_mask.tif next to the mosaic")
    parser.add_argument("--satellite-glob", default=DEFAULT_SATELLITE_GLOB)
    parser.add_argument("--output", default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="Seed threshold on the combined z-score")
    parser.add_argument("--threshold-low", type=float,
                        default=DEFAULT_THRESHOLD_LOW,
                        help="Grow threshold on the combined z-score")
    parser.add_argument("--min-area-m2", type=float,
                        default=DEFAULT_MIN_AREA_M2)
    parser.add_argument("--norm-window-m", type=float,
                        default=DEFAULT_NORM_WINDOW_M)
    parser.add_argument("--block-m", type=float, default=DEFAULT_BLOCK_M)
    parser.add_argument("--max-shift-m", type=float,
                        default=DEFAULT_MAX_SHIFT_M)
    parser.add_argument("--edge-tolerance-m", type=float,
                        default=DEFAULT_EDGE_TOLERANCE_M)
    parser.add_argument("--border-m", type=float, default=DEFAULT_BORDER_M)
    parser.add_argument("--chips", type=int, default=25,
                        help="Save satellite|drone crops of the N strongest "
                             "changes (0 disables)")
    return parser.parse_args()


def main():
    args = parse_args()
    stitched = os.path.join(args.root, "stitched_output")
    mosaic_path = args.mosaic or os.path.join(stitched, "updated_mosaic.tif")
    coverage_path = args.coverage or os.path.join(
        os.path.dirname(mosaic_path), "coverage_mask.tif"
    )
    output_dir = args.output or os.path.join(args.root, "change_detection")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("CHANGE DETECTION: drone mosaic vs satellite")
    print("=" * 60)

    with rasterio.open(mosaic_path) as source:
        drone = source.read([1, 2, 3])
        transform, crs = source.transform, source.crs
        profile = source.profile
    with rasterio.open(coverage_path) as source:
        covered = source.read(1) > 0
    if covered.shape != drone.shape[1:]:
        raise ValueError("Coverage mask and mosaic sizes differ")
    gsd = abs(transform.a)
    height, width = covered.shape
    print(f"Mosaic: {width}x{height} at {gsd:.2f} m, "
          f"{covered.sum() * gsd * gsd / 1e4:.1f} ha of drone imagery")

    paths = sorted(set(glob.glob(args.satellite_glob)))
    if not paths:
        raise FileNotFoundError(f"No satellite tiles match {args.satellite_glob}")
    print(f"Satellite: {len(paths)} tile(s)")
    satellite, have = load_satellite_background(
        paths, transform, width, height, crs
    )
    valid = covered & have & (drone.sum(axis=0) > 0)
    if not np.any(valid):
        raise RuntimeError("Drone coverage and satellite do not overlap")

    drone_rgb = np.ascontiguousarray(np.moveaxis(drone, 0, -1))
    sat_rgb = np.ascontiguousarray(np.moveaxis(satellite, 0, -1))
    result = detect_changes(drone_rgb, sat_rgb, valid, gsd, args)
    regions = result["regions"]

    counts = {}
    for region in regions:
        counts[region["class_id"]] = counts.get(region["class_id"], 0) + 1
    print(f"\nChanges found: {len(regions)}")
    for klass, name in CLASS_NAMES.items():
        print(f"  {name}: {counts.get(klass, 0)}")

    # Marked map at full resolution (georeferenced) and a preview.
    thickness = max(2, int(round(0.8 / gsd)))
    marked = draw_marked_map(drone_rgb, regions, result["valid"],
                             thickness, label_scale=max(0.8, 0.6 / gsd))
    write_raster(os.path.join(output_dir, "change_map.tif"),
                 np.moveaxis(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB), -1, 0),
                 profile, 3, "uint8")
    preview_scale = min(1.0, 2000.0 / max(height, width))
    preview = draw_marked_map(drone_rgb, regions, result["valid"], 3, 0.7,
                              scale=preview_scale)
    add_legend(preview, counts)
    cv2.imwrite(os.path.join(output_dir, "change_map_preview.png"), preview)

    write_raster(os.path.join(output_dir, "change_classes.tif"),
                 result["class_image"], profile, 1, "uint8")
    write_raster(os.path.join(output_dir, "change_score.tif"),
                 result["score"], profile, 1, "float32")

    features = [region_to_feature(r, transform, crs) for r in regions]
    with open(os.path.join(output_dir, "changes.geojson"), "w",
              encoding="utf-8") as output:
        json.dump({"type": "FeatureCollection", "features": features},
                  output, indent=1)

    if args.chips > 0:
        save_chips(os.path.join(output_dir, "chips"), drone_rgb,
                   result["sat_aligned"], regions, args.chips, gsd)

    report = {
        "mosaic": mosaic_path,
        "satellite_tiles": paths,
        "settings": {k: v for k, v in vars(args).items()},
        "compared_area_ha": round(result["valid"].sum() * gsd * gsd / 1e4, 2),
        "coregistration": {
            "reliable_blocks": result["blocks"][0],
            "total_blocks": result["blocks"][1],
            "median_shift_m": round(result["shift_median_m"], 2),
        },
        "counts": {CLASS_NAMES[k]: counts.get(k, 0) for k in CLASS_NAMES},
        "changes": [
            {k: v for k, v in r.items() if k not in ("contour_px", "label")}
            for r in regions
        ],
    }
    with open(os.path.join(output_dir, "change_report.json"), "w",
              encoding="utf-8") as output:
        json.dump(report, output, indent=2)

    print(f"\nMarked map: {os.path.join(output_dir, 'change_map.tif')}")
    print(f"Preview: {os.path.join(output_dir, 'change_map_preview.png')}")
    print(f"Polygons: {os.path.join(output_dir, 'changes.geojson')}")
    print(f"Report: {os.path.join(output_dir, 'change_report.json')}")


if __name__ == "__main__":
    main()