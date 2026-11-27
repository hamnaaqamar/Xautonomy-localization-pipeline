#!/usr/bin/env python3
"""Fast dense-first localization with one ROI-guided learned fallback.

Compatible with Kornia 0.8.2. Accepted dense registrations return immediately.
A rejected but plausible dense peak triggers either DISK-LightGlue or LoFTR on
a downscaled local ROI. Traditional feature detectors are never executed.
"""

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rasterio
import torch
from pyproj import Transformer
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_ROOT = "/home/hamburger/Documents/localization-pipeline-xautonomy/ortho_output"
FRAME_DIRECTORY_PREFIX = "frame_"

DENSE_MIN_SCORE = 0.32
DENSE_MIN_PSR = 3.0
DENSE_MIN_VALID_FRACTION = 0.95
# Overlapping template positions are strongly correlated. Exclude the central
# response lobe, while capping its radius so a small search area still retains
# enough sidelobe samples for a meaningful PSR.
DENSE_PSR_EXCLUSION_FRACTION = 0.25
# Reject the dense peak when the best score outside its main lobe is this
# close to it. On repetitive crop rows a second, almost equal peak means the
# translation is ambiguous even if PSR looks fine. 1.0 disables the check.
DENSE_MAX_SECOND_PEAK_RATIO = 0.92

RANSAC_THRESHOLD_PX = 4.0
MIN_INLIERS = 10
MIN_INLIER_RATIO = 0.25
MIN_COVERAGE = 0.02
MAX_RMSE_PX = 4.0
MIN_SCALE, MAX_SCALE = 0.60, 1.40
MAX_ABS_ROTATION_DEG = 30.0

# Fast cascade: accepted dense matches return immediately. Only plausible dense
# rejections invoke one learned matcher on a reduced local ROI.
SPARSE_TRIGGER_MIN_SCORE = 0.24
SPARSE_TRIGGER_MIN_PSR = 2.0
SPARSE_ROI_SCALE = 1.50
SPARSE_MAX_DIM = 320
LEARNED_MATCHER = "lightglue"

KORNIA_LIGHTGLUE_ENABLED = True
KORNIA_MAX_KEYPOINTS = 512
KORNIA_MIN_MATCHES = 10

LOFTR_ENABLED = True
LOFTR_MIN_CONFIDENCE = 0.30
LOFTR_MAX_MATCHES = 1500


@dataclass
class DenseResult:
    score: float
    psr: float
    x: int
    y: int
    accepted: bool
    rejection_reason: str
    peak_valid_fraction: float = 0.0
    second_peak_ratio: float = 0.0


@dataclass
class MatchResult:
    name: str
    representation: str
    points0: np.ndarray
    points1: np.ndarray
    inliers: np.ndarray
    affine: np.ndarray
    raw_matches: int
    inlier_count: int
    inlier_ratio: float
    rmse: float
    coverage: float
    scale: float
    rotation_deg: float
    score: float
    accepted: bool
    rejection_reason: str


# ---------------------------------------------------------------------------
# Image, geometry, and reporting helpers
# ---------------------------------------------------------------------------

def load_gray(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def load_mask(path: str, shape: Tuple[int, int]) -> np.ndarray:
    mask = load_gray(path)
    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match image {shape}")
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def spatial_coverage(
    points: np.ndarray, inliers: np.ndarray, mask_area: int
) -> float:
    selected = points[inliers]
    if len(selected) < 3 or mask_area <= 0:
        return 0.0
    hull = cv2.convexHull(selected.astype(np.float32))
    return float(cv2.contourArea(hull) / mask_area)


def fit_and_score(
    name: str,
    representation: str,
    points0: np.ndarray,
    points1: np.ndarray,
    mask_area: int,
) -> Optional[MatchResult]:
    if len(points0) < 4 or len(points0) != len(points1):
        return None

    affine, inlier_column = cv2.estimateAffinePartial2D(
        points0,
        points1,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD_PX,
        maxIters=10000,
        confidence=0.999,
        refineIters=20,
    )
    if affine is None or inlier_column is None:
        return None

    inliers = inlier_column.ravel().astype(bool)
    inlier_count = int(inliers.sum())
    predicted = cv2.transform(points0.reshape(-1, 1, 2), affine).reshape(-1, 2)
    residual = np.linalg.norm(predicted[inliers] - points1[inliers], axis=1)
    rmse = float(np.sqrt(np.mean(residual**2))) if inlier_count else np.inf
    inlier_ratio = inlier_count / len(points0)
    coverage = spatial_coverage(points0, inliers, mask_area)
    scale = float(np.hypot(affine[0, 0], affine[1, 0]))
    rotation_deg = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))

    failures = []
    if inlier_count < MIN_INLIERS:
        failures.append(f"{inlier_count} < {MIN_INLIERS} inliers")
    if inlier_ratio < MIN_INLIER_RATIO:
        failures.append(f"inlier ratio {inlier_ratio:.2f}")
    if coverage < MIN_COVERAGE:
        failures.append(f"coverage {coverage:.3f}")
    if rmse > MAX_RMSE_PX:
        failures.append(f"RMSE {rmse:.2f}px")
    if not MIN_SCALE <= scale <= MAX_SCALE:
        failures.append(f"scale {scale:.3f}")
    if abs(rotation_deg) > MAX_ABS_ROTATION_DEG:
        failures.append(f"rotation {rotation_deg:.1f}deg")

    score = (
        inlier_count
        * inlier_ratio
        * np.sqrt(max(coverage, 1e-6))
        / (1.0 + rmse)
    )
    return MatchResult(
        name=name,
        representation=representation,
        points0=points0,
        points1=points1,
        inliers=inliers,
        affine=affine,
        raw_matches=len(points0),
        inlier_count=inlier_count,
        inlier_ratio=inlier_ratio,
        rmse=rmse,
        coverage=coverage,
        scale=scale,
        rotation_deg=rotation_deg,
        score=float(score),
        accepted=not failures,
        rejection_reason=", ".join(failures),
    )


def serializable_result(result: MatchResult) -> Dict[str, Any]:
    return {
        "algorithm": result.name,
        "representation": result.representation,
        "raw_matches": result.raw_matches,
        "inliers": result.inlier_count,
        "inlier_ratio": result.inlier_ratio,
        "rmse_px": result.rmse,
        "coverage": result.coverage,
        "scale": result.scale,
        "rotation_deg": result.rotation_deg,
        "score": result.score,
        "accepted": result.accepted,
        "rejection_reason": result.rejection_reason,
        "affine": result.affine.tolist(),
    }


def transform_point(point: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return affine @ np.array([point[0], point[1], 1.0], dtype=np.float64)


def valid_mask_center(mask: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError("Cannot calculate the center of an empty mask")
    return np.array(
        [(cols.min() + cols.max()) / 2.0, (rows.min() + rows.max()) / 2.0],
        dtype=np.float64,
    )


def geolocate_query_center(
    query_center: np.ndarray, affine: np.ndarray, geotiff_path: str
) -> Dict[str, Any]:
    satellite_pixel = transform_point(query_center, affine)
    with rasterio.open(geotiff_path) as source:
        easting, northing = source.transform * (
            float(satellite_pixel[0]) + 0.5,
            float(satellite_pixel[1]) + 0.5,
        )
        crs = source.crs
        if crs is None:
            raise ValueError(f"GeoTIFF has no CRS: {geotiff_path}")
        transformer = Transformer.from_crs(
            crs, "EPSG:4326", always_xy=True
        )
        longitude, latitude = transformer.transform(easting, northing)
    return {
        "query_center_pixel": query_center.tolist(),
        "satellite_pixel": satellite_pixel.tolist(),
        "easting": easting,
        "northing": northing,
        "longitude": longitude,
        "latitude": latitude,
        "crs": str(crs),
    }


def filter_points_with_masks(
    points0: np.ndarray,
    points1: np.ndarray,
    mask0: np.ndarray,
    mask1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(points0) == 0:
        return points0, points1
    rounded0 = np.rint(points0).astype(int)
    rounded1 = np.rint(points1).astype(int)
    valid = (
        (rounded0[:, 0] >= 0)
        & (rounded0[:, 0] < mask0.shape[1])
        & (rounded0[:, 1] >= 0)
        & (rounded0[:, 1] < mask0.shape[0])
        & (rounded1[:, 0] >= 0)
        & (rounded1[:, 0] < mask1.shape[1])
        & (rounded1[:, 1] >= 0)
        & (rounded1[:, 1] < mask1.shape[0])
    )
    indices = np.flatnonzero(valid)
    valid[indices] &= (
        mask0[rounded0[indices, 1], rounded0[indices, 0]] > 0
    ) & (mask1[rounded1[indices, 1], rounded1[indices, 0]] > 0)
    return points0[valid], points1[valid]


def proposal_roi(
    query_shape: Tuple[int, int],
    reference: np.ndarray,
    reference_mask: np.ndarray,
    dense_result: DenseResult,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    query_h, query_w = query_shape
    roi_h = min(reference.shape[0], max(query_h, round(query_h * SPARSE_ROI_SCALE)))
    roi_w = min(reference.shape[1], max(query_w, round(query_w * SPARSE_ROI_SCALE)))
    center_x = dense_result.x + query_w / 2.0
    center_y = dense_result.y + query_h / 2.0
    roi_x = int(
        np.clip(round(center_x - roi_w / 2.0), 0, reference.shape[1] - roi_w)
    )
    roi_y = int(
        np.clip(round(center_y - roi_h / 2.0), 0, reference.shape[0] - roi_h)
    )
    return (
        reference[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w],
        reference_mask[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w],
        roi_x,
        roi_y,
    )


def resize_sparse_inputs(
    image0: np.ndarray,
    image1: np.ndarray,
    mask0: np.ndarray,
    mask1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Downscale both sparse inputs equally while preserving coordinates."""
    largest_dimension = max(*image0.shape, *image1.shape)
    scale = min(1.0, SPARSE_MAX_DIM / float(largest_dimension))
    if scale >= 1.0:
        return image0, image1, mask0, mask1, 1.0

    def resize_image(image: np.ndarray, interpolation: int) -> np.ndarray:
        width = max(8, int(round(image.shape[1] * scale)))
        height = max(8, int(round(image.shape[0] * scale)))
        return cv2.resize(image, (width, height), interpolation=interpolation)

    return (
        resize_image(image0, cv2.INTER_AREA),
        resize_image(image1, cv2.INTER_AREA),
        resize_image(mask0, cv2.INTER_NEAREST),
        resize_image(mask1, cv2.INTER_NEAREST),
        scale,
    )


def should_run_sparse(dense_result: DenseResult) -> bool:
    """Avoid expensive learned inference for implausible dense proposals."""
    return (
        dense_result.score >= SPARSE_TRIGGER_MIN_SCORE
        and dense_result.psr >= SPARSE_TRIGGER_MIN_PSR
        and dense_result.peak_valid_fraction >= DENSE_MIN_VALID_FRACTION
    )


# ---------------------------------------------------------------------------
# Strict dense translation registration
# ---------------------------------------------------------------------------

def dense_translation_registration_strict(
    query: np.ndarray,
    reference: np.ndarray,
    query_mask: np.ndarray,
    reference_mask: np.ndarray,
) -> DenseResult:
    if query.shape[0] > reference.shape[0] or query.shape[1] > reference.shape[1]:
        return DenseResult(0.0, 0.0, 0, 0, False, "query larger than reference")

    valid_query = (query_mask > 0).astype(np.float32)
    valid_count = float(valid_query.sum())
    if valid_count == 0:
        return DenseResult(0.0, 0.0, 0, 0, False, "empty query mask")

    scores = cv2.matchTemplate(
        reference, query, cv2.TM_CCORR_NORMED, mask=query_mask
    )
    coverage = cv2.matchTemplate(
        (reference_mask > 0).astype(np.float32),
        valid_query,
        cv2.TM_CCORR,
    )
    coverage /= valid_count
    scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
    scores[coverage < DENSE_MIN_VALID_FRACTION] = -1.0

    _, peak_score, _, peak = cv2.minMaxLoc(scores)
    peak_x, peak_y = peak
    peak_valid_fraction = float(coverage[peak_y, peak_x])

    sidelobes = scores.copy()
    target_exclusion_x = max(
        10, int(round(query.shape[1] * DENSE_PSR_EXCLUSION_FRACTION))
    )
    target_exclusion_y = max(
        10, int(round(query.shape[0] * DENSE_PSR_EXCLUSION_FRACTION))
    )
    exclusion_x = min(
        target_exclusion_x, max(1, (scores.shape[1] - 1) // 3)
    )
    exclusion_y = min(
        target_exclusion_y, max(1, (scores.shape[0] - 1) // 3)
    )
    x0 = max(0, peak_x - exclusion_x)
    x1 = min(scores.shape[1], peak_x + exclusion_x + 1)
    y0 = max(0, peak_y - exclusion_y)
    y1 = min(scores.shape[0], peak_y + exclusion_y + 1)
    sidelobes[y0:y1, x0:x1] = np.nan
    finite = sidelobes[np.isfinite(sidelobes) & (sidelobes >= 0)]
    psr = (
        float((peak_score - finite.mean()) / (finite.std() + 1e-6))
        if finite.size >= 2
        else 0.0
    )
    # Height of the strongest rival above the sidelobe floor, relative to the
    # main peak's height above that floor. TM_CCORR_NORMED is not
    # mean-subtracted, so a raw second/peak ratio sits near 1 everywhere.
    if finite.size >= 2 and peak_score > finite.mean():
        floor = float(finite.mean())
        second_peak_ratio = float(
            (finite.max() - floor) / (peak_score - floor)
        )
    else:
        second_peak_ratio = 1.0 if finite.size else 0.0

    failures = []
    if peak_score < DENSE_MIN_SCORE:
        failures.append(f"score {peak_score:.3f} < {DENSE_MIN_SCORE}")
    if psr < DENSE_MIN_PSR:
        failures.append(f"PSR {psr:.2f} < {DENSE_MIN_PSR}")
    if peak_valid_fraction < DENSE_MIN_VALID_FRACTION:
        failures.append(f"valid fraction {peak_valid_fraction:.3f}")
    if second_peak_ratio > DENSE_MAX_SECOND_PEAK_RATIO:
        failures.append(
            f"second peak {second_peak_ratio:.2f} > "
            f"{DENSE_MAX_SECOND_PEAK_RATIO}"
        )

    return DenseResult(
        score=float(peak_score),
        psr=psr,
        x=peak_x,
        y=peak_y,
        accepted=not failures,
        rejection_reason=", ".join(failures),
        peak_valid_fraction=peak_valid_fraction,
        second_peak_ratio=second_peak_ratio,
    )


# ---------------------------------------------------------------------------
# Kornia 0.8.2 DISK + LightGlueMatcher
# ---------------------------------------------------------------------------

_DISK_MODEL = None
_LIGHTGLUE_MATCHER = None
_KORNIA_DEVICE = None
_KORNIA_LIGHTGLUE_ERROR = None


def get_disk_lightglue():
    global _DISK_MODEL, _LIGHTGLUE_MATCHER, _KORNIA_DEVICE
    global _KORNIA_LIGHTGLUE_ERROR

    if not KORNIA_LIGHTGLUE_ENABLED or _KORNIA_LIGHTGLUE_ERROR is not None:
        return None
    if _DISK_MODEL is not None:
        return _DISK_MODEL, _LIGHTGLUE_MATCHER, _KORNIA_DEVICE
    try:
        import kornia.feature as KF

        _KORNIA_DEVICE = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        _DISK_MODEL = (
            KF.DISK.from_pretrained("depth").eval().to(_KORNIA_DEVICE)
        )
        _LIGHTGLUE_MATCHER = (
            KF.LightGlueMatcher("disk").eval().to(_KORNIA_DEVICE)
        )
        print(f"Loaded DISK + LightGlue once on {_KORNIA_DEVICE}")
        return _DISK_MODEL, _LIGHTGLUE_MATCHER, _KORNIA_DEVICE
    except Exception as error:
        _KORNIA_LIGHTGLUE_ERROR = str(error)
        print(f"DISK-LightGlue unavailable: {error}")
        return None


def image_to_disk_tensor(
    image: np.ndarray, mask: np.ndarray, device: torch.device
) -> torch.Tensor:
    masked = image.copy()
    masked[mask == 0] = 0
    rgb = cv2.cvtColor(masked, cv2.COLOR_GRAY2RGB)
    return (
        torch.from_numpy(rgb)
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        .unsqueeze(0)
        .to(device)
    )


def evaluate_disk_lightglue(
    image0: np.ndarray,
    image1: np.ndarray,
    mask0: np.ndarray,
    mask1: np.ndarray,
    destination_offset: Tuple[int, int],
    coordinate_scale: float = 1.0,
    original_mask_area: Optional[int] = None,
) -> Optional[MatchResult]:
    models = get_disk_lightglue()
    if models is None:
        return None
    disk, matcher, device = models
    try:
        import kornia.feature as KF

        tensor0 = image_to_disk_tensor(image0, mask0, device)
        tensor1 = image_to_disk_tensor(image1, mask1, device)
        with torch.inference_mode():
            # DISK returns list[DISKFeatures], one item per batch image.
            features0 = disk(
                tensor0,
                KORNIA_MAX_KEYPOINTS,
                pad_if_not_divisible=True,
            )[0]
            features1 = disk(
                tensor1,
                KORNIA_MAX_KEYPOINTS,
                pad_if_not_divisible=True,
            )[0]
            keypoints0 = features0.keypoints
            keypoints1 = features1.keypoints
            descriptors0 = features0.descriptors
            descriptors1 = features1.descriptors
            if (
                len(keypoints0) < KORNIA_MIN_MATCHES
                or len(keypoints1) < KORNIA_MIN_MATCHES
            ):
                return None

            lafs0 = KF.laf_from_center_scale_ori(
                keypoints0[None],
                torch.ones(1, len(keypoints0), 1, 1, device=device),
            )
            lafs1 = KF.laf_from_center_scale_ori(
                keypoints1[None],
                torch.ones(1, len(keypoints1), 1, 1, device=device),
            )
            # Pass plain tuples. LightGlueMatcher constructs tensors internally;
            # passing tensors here triggers avoidable copy-construction warnings.
            hw0 = (int(tensor0.shape[-2]), int(tensor0.shape[-1]))
            hw1 = (int(tensor1.shape[-2]), int(tensor1.shape[-1]))
            _, match_indices = matcher(
                descriptors0,
                descriptors1,
                lafs0,
                lafs1,
                hw1=hw0,
                hw2=hw1,
            )

        if len(match_indices) < KORNIA_MIN_MATCHES:
            return None
        indices = match_indices.detach().cpu().numpy()
        keypoints0_np = keypoints0.detach().cpu().numpy()
        keypoints1_np = keypoints1.detach().cpu().numpy()
        points0_scaled = np.float32(keypoints0_np[indices[:, 0]])
        points1_scaled = np.float32(keypoints1_np[indices[:, 1]])
        points0_scaled, points1_scaled = filter_points_with_masks(
            points0_scaled, points1_scaled, mask0, mask1
        )
        if len(points0_scaled) < KORNIA_MIN_MATCHES:
            return None
        points0 = points0_scaled / coordinate_scale
        points1_local = points1_scaled / coordinate_scale
        points1 = points1_local + np.float32(destination_offset)
        return fit_and_score(
            "DISK-LightGlue",
            "gray",
            points0,
            points1,
            (
                original_mask_area
                if original_mask_area is not None
                else int(np.count_nonzero(mask0)) / (coordinate_scale**2)
            ),
        )
    except Exception as error:
        print(f"    DISK-LightGlue error: {type(error).__name__}: {error}")
        return None


# ---------------------------------------------------------------------------
# LoFTR backup
# ---------------------------------------------------------------------------

_LOFTR_MODEL = None
_LOFTR_DEVICE = None
_LOFTR_ERROR = None


def get_loftr():
    global _LOFTR_MODEL, _LOFTR_DEVICE, _LOFTR_ERROR
    if not LOFTR_ENABLED or _LOFTR_ERROR is not None:
        return None
    if _LOFTR_MODEL is not None:
        return _LOFTR_MODEL
    try:
        from kornia.feature import LoFTR

        _LOFTR_DEVICE = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        _LOFTR_MODEL = (
            LoFTR(pretrained="outdoor").eval().to(_LOFTR_DEVICE)
        )
        print(f"Loaded LoFTR outdoor once on {_LOFTR_DEVICE}")
        return _LOFTR_MODEL
    except Exception as error:
        _LOFTR_ERROR = str(error)
        print(f"LoFTR unavailable: {error}")
        return None


def loftr_tensor(image: np.ndarray) -> torch.Tensor:
    pad_h = (-image.shape[0]) % 8
    pad_w = (-image.shape[1]) % 8
    padded = cv2.copyMakeBorder(
        image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101
    )
    return torch.from_numpy(padded).float()[None, None].div(255.0).to(
        _LOFTR_DEVICE
    )


def evaluate_loftr_roi(
    image0: np.ndarray,
    roi_image: np.ndarray,
    mask0: np.ndarray,
    roi_mask: np.ndarray,
    destination_offset: Tuple[int, int],
    coordinate_scale: float = 1.0,
    original_mask_area: Optional[int] = None,
) -> Optional[MatchResult]:
    model = get_loftr()
    if model is None:
        return None
    try:
        with torch.inference_mode():
            output = model(
                {
                    "image0": loftr_tensor(image0),
                    "image1": loftr_tensor(roi_image),
                }
            )
        points0 = output["keypoints0"].detach().cpu().numpy()
        points1_local = output["keypoints1"].detach().cpu().numpy()
        confidence = output["confidence"].detach().cpu().numpy()
    except Exception as error:
        print(f"    LoFTR error: {type(error).__name__}: {error}")
        return None

    valid = confidence >= LOFTR_MIN_CONFIDENCE
    points0 = points0[valid]
    points1_local = points1_local[valid]
    confidence = confidence[valid]
    if len(points0) > LOFTR_MAX_MATCHES:
        strongest = np.argsort(confidence)[-LOFTR_MAX_MATCHES:]
        points0 = points0[strongest]
        points1_local = points1_local[strongest]
    points0, points1_local = filter_points_with_masks(
        points0, points1_local, mask0, roi_mask
    )
    if len(points0) < 4:
        return None
    points0 = points0.astype(np.float32) / coordinate_scale
    points1 = (
        points1_local.astype(np.float32) / coordinate_scale
        + np.float32(destination_offset)
    )
    return fit_and_score(
        f"LoFTR@{destination_offset[0]},{destination_offset[1]}",
        "gray",
        points0,
        points1,
        (
            original_mask_area
            if original_mask_area is not None
            else int(np.count_nonzero(mask0)) / (coordinate_scale**2)
        ),
    )


def run_sparse_matching(
    image0: np.ndarray,
    image1: np.ndarray,
    mask0: np.ndarray,
    mask1: np.ndarray,
    dense_result: DenseResult,
) -> Tuple[Optional[MatchResult], List[MatchResult]]:
    """Run one learned matcher in a reduced dense-proposed satellite ROI."""
    roi_image, roi_mask, roi_x, roi_y = proposal_roi(
        image0.shape, image1, mask1, dense_result
    )
    offset = (roi_x, roi_y)
    original_mask_area = int(np.count_nonzero(mask0))
    (
        sparse_image0,
        sparse_image1,
        sparse_mask0,
        sparse_mask1,
        coordinate_scale,
    ) = resize_sparse_inputs(image0, roi_image, mask0, roi_mask)
    print(
        f"  Sparse ROI: ({roi_x},{roi_y}) "
        f"{roi_image.shape[1]}x{roi_image.shape[0]}, "
        f"inference={sparse_image1.shape[1]}x{sparse_image1.shape[0]}"
    )
    candidates: List[MatchResult] = []

    if LEARNED_MATCHER == "lightglue":
        print("  Running DISK-LightGlue...")
        result = evaluate_disk_lightglue(
            sparse_image0,
            sparse_image1,
            sparse_mask0,
            sparse_mask1,
            offset,
            coordinate_scale,
            original_mask_area,
        )
    elif LEARNED_MATCHER == "loftr":
        print("  Running LoFTR...")
        result = evaluate_loftr_roi(
            sparse_image0,
            sparse_image1,
            sparse_mask0,
            sparse_mask1,
            offset,
            coordinate_scale,
            original_mask_area,
        )
    else:
        raise ValueError(f"Unknown learned matcher: {LEARNED_MATCHER}")

    if result is None:
        print(f"    no {LEARNED_MATCHER} result")
        return None, candidates
    candidates.append(result)
    print_sparse_result(result)
    return (result if result.accepted else None), candidates


def print_sparse_result(result: MatchResult) -> None:
    status = "PASS" if result.accepted else "REJECT"
    suffix = "" if result.accepted else f" ({result.rejection_reason})"
    print(
        f"    {status} {result.name}: {result.inlier_count}/"
        f"{result.raw_matches} inliers, RMSE={result.rmse:.2f}px, "
        f"coverage={result.coverage:.3f}{suffix}"
    )


# ---------------------------------------------------------------------------
# Frame processing
# ---------------------------------------------------------------------------

def discover_frame_directories(root_dir: str) -> List[str]:
    processing_manifest = os.path.join(root_dir, "processing_manifest.csv")
    if os.path.isfile(processing_manifest):
        with open(processing_manifest, newline="", encoding="utf-8") as source:
            discovered = sorted(
                {
                    row["output_dir"]
                    for row in csv.DictReader(source)
                    if row.get("status") == "ok" and row.get("output_dir")
                }
            )
        print(f"Using successful frames from: {os.path.basename(processing_manifest)}")
    else:
        discovered = sorted(
            os.path.join(root_dir, name)
            for name in os.listdir(root_dir)
            if name.startswith(FRAME_DIRECTORY_PREFIX)
            and os.path.isdir(os.path.join(root_dir, name))
        )
    required = (
        "drone_query_gray.png",
        "satellite_search_gray.png",
        "drone_query_mask.png",
        "satellite_search_mask.png",
        "satellite_search_gray.tif",
    )
    directories = [
        path
        for path in discovered
        if all(os.path.isfile(os.path.join(path, name)) for name in required)
    ]
    if len(discovered) != len(directories):
        print(f"Skipping {len(discovered) - len(directories)} incomplete frames")
    if directories:
        return directories
    if all(os.path.isfile(os.path.join(root_dir, name)) for name in required):
        return [root_dir]
    raise FileNotFoundError(f"No complete frame directories under: {root_dir}")


def finalize_match(
    frame_dir: str,
    match_result: MatchResult,
    method: str,
    timing: Dict[str, float],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result_dir = os.path.join(frame_dir, "feature-matching-result")
    geotiff_path = os.path.join(frame_dir, "satellite_search_gray.tif")
    gray = load_gray(os.path.join(frame_dir, "drone_query_gray.png"))
    mask = load_mask(os.path.join(frame_dir, "drone_query_mask.png"), gray.shape)
    position = geolocate_query_center(
        valid_mask_center(mask), match_result.affine, geotiff_path
    )
    summary = {
        "method": method,
        "best": serializable_result(match_result),
        "timing_seconds": timing,
        **(extra or {}),
        **position,
    }
    with open(
        os.path.join(result_dir, "estimated_position.json"),
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(summary, output, indent=2)
    return {
        "frame_dir": frame_dir,
        "status": "matched",
        "method": method,
        "algorithm": match_result.name,
        "inliers": match_result.inlier_count,
        "score": match_result.score,
        "latitude": position["latitude"],
        "longitude": position["longitude"],
        "timing_seconds": timing,
        **(extra or {}),
    }


def dense_as_match(
    dense_result: DenseResult, representation: str
) -> MatchResult:
    return MatchResult(
        name="DenseTranslation",
        representation=representation,
        points0=np.empty((0, 2), dtype=np.float32),
        points1=np.empty((0, 2), dtype=np.float32),
        inliers=np.empty(0, dtype=bool),
        affine=np.array(
            [
                [1.0, 0.0, dense_result.x],
                [0.0, 1.0, dense_result.y],
            ],
            dtype=np.float64,
        ),
        raw_matches=0,
        inlier_count=0,
        inlier_ratio=0.0,
        rmse=0.0,
        coverage=0.0,
        scale=1.0,
        rotation_deg=0.0,
        score=dense_result.score,
        accepted=True,
        rejection_reason="",
    )


def process_frame_hybrid(frame_dir: str) -> Dict[str, Any]:
    frame_start = time.perf_counter()
    result_dir = os.path.join(frame_dir, "feature-matching-result")
    os.makedirs(result_dir, exist_ok=True)

    gray0 = load_gray(os.path.join(frame_dir, "drone_query_gray.png"))
    gray1 = load_gray(os.path.join(frame_dir, "satellite_search_gray.png"))
    mask0 = load_mask(
        os.path.join(frame_dir, "drone_query_mask.png"), gray0.shape
    )
    mask1 = load_mask(
        os.path.join(frame_dir, "satellite_search_mask.png"), gray1.shape
    )
    if gray0.shape[0] > gray1.shape[0] or gray0.shape[1] > gray1.shape[1]:
        return {
            "frame_dir": frame_dir,
            "status": "invalid_geometry",
            "error": f"query {gray0.shape} exceeds reference {gray1.shape}",
        }

    dense_representation = "gray"
    dense_query, dense_reference = gray0, gray1
    structure0_path = os.path.join(frame_dir, "drone_query_structure.png")
    structure1_path = os.path.join(frame_dir, "satellite_search_structure.png")
    if os.path.isfile(structure0_path) and os.path.isfile(structure1_path):
        structure0 = load_gray(structure0_path)
        structure1 = load_gray(structure1_path)
        if structure0.shape != gray0.shape or structure1.shape != gray1.shape:
            raise ValueError("Structure and grayscale image dimensions differ")
        dense_representation = "structure"
        dense_query, dense_reference = structure0, structure1

    dense_start = time.perf_counter()
    dense_result = dense_translation_registration_strict(
        dense_query, dense_reference, mask0, mask1
    )
    dense_seconds = time.perf_counter() - dense_start
    with open(
        os.path.join(result_dir, "dense_registration.json"),
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(
            {
                "representation": dense_representation,
                "score": dense_result.score,
                "psr": dense_result.psr,
                "x": dense_result.x,
                "y": dense_result.y,
                "peak_valid_fraction": dense_result.peak_valid_fraction,
                "second_peak_ratio": dense_result.second_peak_ratio,
                "accepted": dense_result.accepted,
                "rejection_reason": dense_result.rejection_reason,
                "processing_seconds": dense_seconds,
            },
            output,
            indent=2,
        )
    dense_status = "accepted" if dense_result.accepted else "rejected"
    print(
        f"  Dense {dense_status}: score={dense_result.score:.3f}, "
        f"PSR={dense_result.psr:.2f}, representation={dense_representation}, "
        f"time={dense_seconds:.3f}s"
    )

    matching_report_path = os.path.join(
        result_dir, "matching_report_kornia.json"
    )

    # Dense success is terminal in the fast cascade. Running neural matching
    # here previously consumed several seconds without changing most results.
    if dense_result.accepted:
        with open(matching_report_path, "w", encoding="utf-8") as output:
            json.dump([], output)
        timing = {
            "dense": dense_seconds,
            "sparse": 0.0,
            "total": time.perf_counter() - frame_start,
        }
        print("  Using accepted dense translation; sparse stage skipped")
        return finalize_match(
            frame_dir,
            dense_as_match(dense_result, dense_representation),
            "dense_translation",
            timing,
            {
                "dense_psr": dense_result.psr,
                "dense_second_peak_ratio": dense_result.second_peak_ratio,
            },
        )

    if not should_run_sparse(dense_result):
        with open(matching_report_path, "w", encoding="utf-8") as output:
            json.dump([], output)
        timing = {
            "dense": dense_seconds,
            "sparse": 0.0,
            "total": time.perf_counter() - frame_start,
        }
        print(
            "  Sparse stage skipped: dense proposal is below the "
            "learned-matcher trigger"
        )
        return {
            "frame_dir": frame_dir,
            "status": "no_match",
            "dense_score": dense_result.score,
            "dense_psr": dense_result.psr,
            "dense_second_peak_ratio": dense_result.second_peak_ratio,
            "rejection_reason": dense_result.rejection_reason,
            "timing_seconds": timing,
        }

    sparse_start = time.perf_counter()
    sparse_result, candidates = run_sparse_matching(
        gray0, gray1, mask0, mask1, dense_result
    )
    sparse_seconds = time.perf_counter() - sparse_start
    with open(matching_report_path, "w", encoding="utf-8") as output:
        json.dump(
            [serializable_result(candidate) for candidate in candidates],
            output,
            indent=2,
        )

    timing = {
        "dense": dense_seconds,
        "sparse": sparse_seconds,
        "total": time.perf_counter() - frame_start,
    }

    if sparse_result is not None:
        print(f"  Using independently verified {sparse_result.name} result")
        return finalize_match(
            frame_dir,
            sparse_result,
            "sparse_features",
            timing,
            {
                "dense_psr": dense_result.psr,
                "dense_second_peak_ratio": dense_result.second_peak_ratio,
            },
        )

    print(f"  No geometrically accepted {LEARNED_MATCHER} match")
    return {
        "frame_dir": frame_dir,
        "status": "no_match",
        "dense_score": dense_result.score,
        "dense_psr": dense_result.psr,
        "dense_second_peak_ratio": dense_result.second_peak_ratio,
        "rejection_reason": dense_result.rejection_reason,
        "timing_seconds": timing,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def apply_flight_controls(controls) -> None:
    """Apply a validated FlightControls snapshot between frames."""
    global DENSE_MIN_SCORE, DENSE_MIN_PSR, DENSE_MIN_VALID_FRACTION
    global SPARSE_TRIGGER_MIN_SCORE, SPARSE_TRIGGER_MIN_PSR
    global SPARSE_ROI_SCALE, SPARSE_MAX_DIM, LEARNED_MATCHER
    global KORNIA_MAX_KEYPOINTS, LOFTR_MAX_MATCHES
    global MIN_INLIERS, MIN_INLIER_RATIO, MIN_COVERAGE, MAX_RMSE_PX

    DENSE_MIN_SCORE = controls.dense_min_score
    DENSE_MIN_PSR = controls.dense_min_psr
    DENSE_MIN_VALID_FRACTION = controls.dense_min_valid_fraction
    SPARSE_TRIGGER_MIN_SCORE = controls.sparse_trigger_min_score
    SPARSE_TRIGGER_MIN_PSR = controls.sparse_trigger_min_psr
    SPARSE_ROI_SCALE = controls.sparse_roi_scale
    SPARSE_MAX_DIM = controls.sparse_max_dim
    LEARNED_MATCHER = controls.learned_matcher
    KORNIA_MAX_KEYPOINTS = controls.kornia_max_keypoints
    LOFTR_MAX_MATCHES = controls.loftr_max_matches
    MIN_INLIERS = controls.min_inliers
    MIN_INLIER_RATIO = controls.min_inlier_ratio
    MIN_COVERAGE = controls.min_coverage
    MAX_RMSE_PX = controls.max_rmse_px


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast dense-first localization with one learned fallback"
    )
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument(
        "--matcher",
        choices=("lightglue", "loftr"),
        default=LEARNED_MATCHER,
        help=f"Learned fallback matcher (default: {LEARNED_MATCHER})",
    )
    parser.add_argument(
        "--sparse-max-dim",
        type=int,
        default=SPARSE_MAX_DIM,
        help=f"Maximum learned-inference image dimension (default: {SPARSE_MAX_DIM})",
    )
    parser.add_argument(
        "--sparse-trigger-score",
        type=float,
        default=SPARSE_TRIGGER_MIN_SCORE,
        help="Do not run learned fallback below this dense score",
    )
    parser.add_argument(
        "--sparse-trigger-psr",
        type=float,
        default=SPARSE_TRIGGER_MIN_PSR,
        help="Do not run learned fallback below this dense PSR",
    )
    parser.add_argument(
        "--dense-min-score",
        type=float,
        default=DENSE_MIN_SCORE,
        help=f"Dense correlation threshold (default: {DENSE_MIN_SCORE})",
    )
    parser.add_argument(
        "--dense-min-psr",
        type=float,
        default=DENSE_MIN_PSR,
        help=f"Dense PSR threshold (default: {DENSE_MIN_PSR})",
    )
    parser.add_argument(
        "--dense-max-second-peak",
        type=float,
        default=DENSE_MAX_SECOND_PEAK_RATIO,
        help="Reject dense peaks whose best rival is at least this fraction "
        f"of the peak; 1.0 disables (default: {DENSE_MAX_SECOND_PEAK_RATIO})",
    )
    parser.add_argument(
        "--min-inliers",
        type=int,
        default=MIN_INLIERS,
        help=f"Minimum learned-match inliers (default: {MIN_INLIERS})",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=MIN_COVERAGE,
        help=f"Minimum learned-match query coverage (default: {MIN_COVERAGE})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N frames for testing",
    )
    parser.add_argument(
        "--runtime-config",
        help="Hot-reload settings from this flight_config.json",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Start the runtime-control dashboard",
    )
    parser.add_argument("--dashboard-host", default="127.0.0.1")
    parser.add_argument("--dashboard-port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    global DENSE_MIN_SCORE, DENSE_MIN_PSR, MIN_INLIERS, MIN_COVERAGE
    global LEARNED_MATCHER, SPARSE_MAX_DIM
    global DENSE_MAX_SECOND_PEAK_RATIO
    global SPARSE_TRIGGER_MIN_SCORE, SPARSE_TRIGGER_MIN_PSR
    args = parse_args()
    DENSE_MIN_SCORE = args.dense_min_score
    DENSE_MIN_PSR = args.dense_min_psr
    DENSE_MAX_SECOND_PEAK_RATIO = args.dense_max_second_peak
    MIN_INLIERS = args.min_inliers
    MIN_COVERAGE = args.min_coverage
    LEARNED_MATCHER = args.matcher
    SPARSE_MAX_DIM = args.sparse_max_dim
    SPARSE_TRIGGER_MIN_SCORE = args.sparse_trigger_score
    SPARSE_TRIGGER_MIN_PSR = args.sparse_trigger_psr
    config_store = None
    runtime_metrics = None
    dashboard_server = None
    active_revision = None
    if args.dashboard and not args.runtime_config:
        args.runtime_config = "flight_config.json"
    if args.runtime_config:
        from uav_runtime import AtomicConfigStore, RuntimeMetrics

        config_store = AtomicConfigStore(args.runtime_config)
        runtime_metrics = RuntimeMetrics()
        controls, active_revision = config_store.snapshot()
        apply_flight_controls(controls)
    if args.dashboard:
        from uav_dashboard import start_dashboard_thread

        dashboard_server, _ = start_dashboard_thread(
            config_store,
            runtime_metrics,
            args.dashboard_host,
            args.dashboard_port,
        )
        print(
            f"Dashboard: http://{args.dashboard_host}:{args.dashboard_port}"
        )
    if not 0.0 <= DENSE_MIN_SCORE <= 1.0:
        raise ValueError("--dense-min-score must be between 0 and 1")
    if DENSE_MIN_PSR < 0:
        raise ValueError("--dense-min-psr must be non-negative")
    if not 0.0 < DENSE_MAX_SECOND_PEAK_RATIO <= 1.0:
        raise ValueError("--dense-max-second-peak must be in (0, 1]")
    if MIN_INLIERS < 4:
        raise ValueError("--min-inliers must be at least 4")
    if not 0.0 <= MIN_COVERAGE <= 1.0:
        raise ValueError("--min-coverage must be between 0 and 1")
    if SPARSE_MAX_DIM < 128:
        raise ValueError("--sparse-max-dim must be at least 128")

    print("=" * 80)
    print("FAST CASCADE: dense translation + one learned fallback")
    print("=" * 80)
    print(f"Dense score threshold: {DENSE_MIN_SCORE}")
    print(f"Dense PSR threshold: {DENSE_MIN_PSR}")
    print(f"Dense max second-peak ratio: {DENSE_MAX_SECOND_PEAK_RATIO}")
    print(
        f"Learned-match thresholds: {MIN_INLIERS} inliers, "
        f"{MIN_COVERAGE:.3f} coverage"
    )
    print(
        f"Learned fallback: {LEARNED_MATCHER}, max dimension={SPARSE_MAX_DIM}, "
        f"trigger score/PSR={SPARSE_TRIGGER_MIN_SCORE}/"
        f"{SPARSE_TRIGGER_MIN_PSR}"
    )
    print(f"Sparse ROI scale: {SPARSE_ROI_SCALE}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    # Load once before per-frame timing begins.
    if LEARNED_MATCHER == "lightglue":
        get_disk_lightglue()
    else:
        get_loftr()
    active_matcher = LEARNED_MATCHER

    frame_directories = discover_frame_directories(args.output_root)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        frame_directories = frame_directories[: args.limit]
    print(f"Found {len(frame_directories)} frame directories")

    results = []
    if runtime_metrics is not None:
        runtime_metrics.set_state("running")
    for index, frame_dir in enumerate(
        tqdm(frame_directories, desc="Processing frames"), start=1
    ):
        print(f"\n[{index}/{len(frame_directories)}] {os.path.basename(frame_dir)}")
        if config_store is not None:
            controls, revision = config_store.snapshot()
            if revision != active_revision:
                apply_flight_controls(controls)
                active_revision = revision
                if LEARNED_MATCHER != active_matcher:
                    if LEARNED_MATCHER == "lightglue":
                        get_disk_lightglue()
                    else:
                        get_loftr()
                    active_matcher = LEARNED_MATCHER
                print(f"  Applied runtime configuration revision {revision}")
        try:
            result = process_frame_hybrid(frame_dir)
        except Exception as error:
            print(f"  ERROR: {type(error).__name__}: {error}")
            result = {
                "frame_dir": frame_dir,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        results.append(result)
        if runtime_metrics is not None:
            runtime_metrics.record(result)

    manifest_path = os.path.join(
        args.output_root, "feature_matching_manifest_kornia.json"
    )
    with open(manifest_path, "w", encoding="utf-8") as output:
        json.dump(results, output, indent=2)

    matched = sum(item["status"] == "matched" for item in results)
    dense = sum(
        item.get("method") == "dense_translation" for item in results
    )
    sparse = sum(item.get("method") == "sparse_features" for item in results)
    failed = sum(item["status"] == "failed" for item in results)
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Matched: {matched}/{len(results)}")
    print(f"  Dense translation: {dense}")
    print(f"  Sparse features: {sparse}")
    print(f"Failed: {failed}")
    print(f"Manifest: {manifest_path}")
    if runtime_metrics is not None:
        runtime_metrics.set_state("complete")
    if dashboard_server is not None:
        dashboard_server.shutdown()
        dashboard_server.server_close()


if __name__ == "__main__":
    main()