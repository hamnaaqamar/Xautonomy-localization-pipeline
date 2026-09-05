#!/usr/bin/env python3
"""Visualize local-feature evidence for already accepted localization results.

This program is deliberately read-only with respect to localization. It does
not accept, reject, or change a frame position. For each dense match recorded
in feature_matching_manifest.json, it draws RANSAC-verified RootSIFT inliers
when available. Otherwise it shows the original drone image, matched satellite
crop, dense alignment overlay, and full satellite search context.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = load_gray(path)
    if mask.shape != shape:
        raise ValueError(f"Mask {path} has shape {mask.shape}, expected {shape}")
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def rootsift(descriptors: np.ndarray) -> np.ndarray:
    descriptors = descriptors.astype(np.float32)
    descriptors /= np.sum(np.abs(descriptors), axis=1, keepdims=True) + 1e-12
    return np.sqrt(descriptors)


def symmetric_ratio_matches(
    descriptors0: np.ndarray | None,
    descriptors1: np.ndarray | None,
    ratio: float,
) -> list[cv2.DMatch]:
    """Apply Lowe's ratio test in both directions and retain mutual matches."""
    if (
        descriptors0 is None
        or descriptors1 is None
        or min(len(descriptors0), len(descriptors1)) < 2
    ):
        return []

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward_knn = matcher.knnMatch(descriptors0, descriptors1, k=2)
    reverse_knn = matcher.knnMatch(descriptors1, descriptors0, k=2)
    forward = {
        pair[0].queryIdx: pair[0]
        for pair in forward_knn
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    }
    reverse = {
        pair[0].queryIdx: pair[0]
        for pair in reverse_knn
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    }
    return [
        match
        for query_index, match in forward.items()
        if match.trainIdx in reverse
        and reverse[match.trainIdx].trainIdx == query_index
    ]


def local_roi(
    reference_shape: tuple[int, int],
    query_shape: tuple[int, int],
    dense_x: int,
    dense_y: int,
    scale: float,
) -> tuple[int, int, int, int]:
    """Return a clipped ROI centered on the recorded dense footprint."""
    reference_h, reference_w = reference_shape
    query_h, query_w = query_shape
    roi_w = min(reference_w, max(query_w, int(round(query_w * scale))))
    roi_h = min(reference_h, max(query_h, int(round(query_h * scale))))
    center_x = dense_x + query_w / 2.0
    center_y = dense_y + query_h / 2.0
    x = int(np.clip(round(center_x - roi_w / 2.0), 0, reference_w - roi_w))
    y = int(np.clip(round(center_y - roi_h / 2.0), 0, reference_h - roi_h))
    return x, y, roi_w, roi_h


def draw_text_block(
    canvas: np.ndarray, lines: list[str], color: tuple[int, int, int]
) -> np.ndarray:
    line_height = 25
    header_height = 14 + line_height * len(lines)
    output = cv2.copyMakeBorder(
        canvas, header_height, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 18, 18)
    )
    for index, line in enumerate(lines):
        cv2.putText(
            output,
            line,
            (12, 27 + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color if index == 0 else (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return output


def make_canvas(
    query: np.ndarray,
    roi: np.ndarray,
    points0: np.ndarray,
    points1_roi: np.ndarray,
    inliers: np.ndarray,
    title_lines: list[str],
    verified: bool,
) -> np.ndarray:
    left = cv2.cvtColor(query, cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    height = max(left.shape[0], right.shape[0])
    canvas = np.zeros((height, left.shape[1] + right.shape[1], 3), np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] :] = right

    rng = np.random.default_rng(7)
    right_offset = np.array([left.shape[1], 0])
    for point0, point1 in zip(points0[inliers], points1_roi[inliers]):
        color = tuple(int(channel) for channel in rng.integers(70, 256, 3))
        start = tuple(np.rint(point0).astype(int))
        end = tuple(np.rint(point1).astype(int) + right_offset)
        cv2.circle(canvas, start, 5, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, end, 5, color, 2, cv2.LINE_AA)
        cv2.line(canvas, start, end, color, 2, cv2.LINE_AA)

    return draw_text_block(
        canvas, title_lines, (80, 220, 100) if verified else (80, 80, 255)
    )


def make_dense_canvas(
    query_image: np.ndarray,
    matched_satellite_image: np.ndarray,
    dense_query: np.ndarray,
    dense_satellite_footprint: np.ndarray,
    full_satellite_image: np.ndarray,
    query_mask: np.ndarray,
    matched_satellite_mask: np.ndarray,
    full_satellite_mask: np.ndarray,
    dense_x: int,
    dense_y: int,
    title_lines: list[str],
) -> np.ndarray:
    """Show source images, accepted crop, alignment, and full search context."""
    expected_shape = query_image.shape
    if any(
        image.shape != expected_shape
        for image in (
            matched_satellite_image,
            dense_query,
            dense_satellite_footprint,
        )
    ):
        raise ValueError(
            "Dense query and satellite footprint panels must have identical "
            f"shapes; expected {expected_shape}"
        )

    # Contrast normalization is for display only and does not affect localization.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    query_display = clahe.apply(query_image)
    satellite_display = clahe.apply(matched_satellite_image)
    dense_query_display = clahe.apply(dense_query)
    dense_satellite_display = clahe.apply(dense_satellite_footprint)
    query_display[query_mask == 0] = 0
    satellite_display[matched_satellite_mask == 0] = 0
    dense_query_display[query_mask == 0] = 0
    dense_satellite_display[matched_satellite_mask == 0] = 0

    valid = (query_mask > 0) & (matched_satellite_mask > 0)
    overlay = np.zeros((*expected_shape, 3), dtype=np.uint8)
    # Query is magenta and satellite is green. Co-located, similar structure
    # therefore tends toward gray/white; disagreement remains colored.
    overlay[..., 0][valid] = dense_query_display[valid]
    overlay[..., 1][valid] = dense_satellite_display[valid]
    overlay[..., 2][valid] = dense_query_display[valid]

    query_bgr = cv2.cvtColor(query_display, cv2.COLOR_GRAY2BGR)
    satellite_bgr = cv2.cvtColor(satellite_display, cv2.COLOR_GRAY2BGR)
    full_display = clahe.apply(full_satellite_image)
    full_display[full_satellite_mask == 0] = 0
    full_bgr = cv2.cvtColor(full_display, cv2.COLOR_GRAY2BGR)
    query_h, query_w = expected_shape
    cv2.rectangle(
        full_bgr,
        (dense_x, dense_y),
        (dense_x + query_w - 1, dense_y + query_h - 1),
        (0, 80, 255),
        max(2, round(min(full_bgr.shape[:2]) / 180)),
        cv2.LINE_AA,
    )

    context_scale = query_h / full_bgr.shape[0]
    context_width = max(1, int(round(full_bgr.shape[1] * context_scale)))
    full_bgr = cv2.resize(
        full_bgr, (context_width, query_h), interpolation=cv2.INTER_AREA
    )

    def label_panel(panel: np.ndarray, label: str) -> np.ndarray:
        panel = panel.copy()
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 30), (18, 18, 18), -1)
        cv2.putText(
            panel,
            label,
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return panel

    panels = [
        label_panel(query_bgr, "Drone image"),
        label_panel(satellite_bgr, "Matched satellite image"),
        label_panel(overlay, "Dense alignment overlay"),
        label_panel(full_bgr, "Full satellite search (match boxed)"),
    ]
    separator = np.full((query_h, 4, 3), 255, dtype=np.uint8)
    canvas_parts = []
    for index, panel in enumerate(panels):
        if index:
            canvas_parts.append(separator)
        canvas_parts.append(panel)
    canvas = np.hstack(canvas_parts)
    return draw_text_block(canvas, title_lines, (80, 210, 255))


def visualize_frame(task: dict[str, Any]) -> dict[str, Any]:
    """Create one visualization and a machine-readable diagnostic report."""
    cv2.setNumThreads(1)
    frame_dir = Path(task["frame_dir"])
    result_dir = frame_dir / "feature-matching-result"
    output_path = result_dir / task["output_name"]
    report_path = result_dir / task["report_name"]

    query = load_gray(frame_dir / "drone_query_gray.png")
    reference = load_gray(frame_dir / "satellite_search_gray.png")
    query_mask = load_mask(frame_dir / "drone_query_mask.png", query.shape)
    reference_mask = load_mask(
        frame_dir / "satellite_search_mask.png", reference.shape
    )
    with (result_dir / "dense_registration.json").open(encoding="utf-8") as source:
        dense = json.load(source)
    dense_x, dense_y = int(dense["x"]), int(dense["y"])
    dense_representation = dense.get("representation", "gray")
    dense_query, dense_reference = query, reference
    if dense_representation == "structure":
        structure_query_path = frame_dir / "drone_query_structure.png"
        structure_reference_path = frame_dir / "satellite_search_structure.png"
        if structure_query_path.exists() and structure_reference_path.exists():
            dense_query = load_gray(structure_query_path)
            dense_reference = load_gray(structure_reference_path)
            if (
                dense_query.shape != query.shape
                or dense_reference.shape != reference.shape
            ):
                raise ValueError(
                    "Structural images do not match grayscale image dimensions"
                )

    roi_x, roi_y, roi_w, roi_h = local_roi(
        reference.shape, query.shape, dense_x, dense_y, task["roi_scale"]
    )
    roi = reference[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
    roi_mask = reference_mask[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]

    # CLAHE changes only the detector input used by this visualization.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    detector_query = clahe.apply(query) if task["clahe"] else query
    detector_roi = clahe.apply(roi) if task["clahe"] else roi
    sift = cv2.SIFT_create(
        nfeatures=task["max_features"], contrastThreshold=0.015, edgeThreshold=12
    )
    keypoints0, descriptors0 = sift.detectAndCompute(detector_query, query_mask)
    keypoints1, descriptors1 = sift.detectAndCompute(detector_roi, roi_mask)
    if descriptors0 is not None:
        descriptors0 = rootsift(descriptors0)
    if descriptors1 is not None:
        descriptors1 = rootsift(descriptors1)
    matches = symmetric_ratio_matches(descriptors0, descriptors1, task["ratio"])

    points0 = np.float32([keypoints0[m.queryIdx].pt for m in matches])
    points1_roi = np.float32([keypoints1[m.trainIdx].pt for m in matches])
    points1_global = points1_roi + np.float32([roi_x, roi_y])
    affine = None
    inliers = np.zeros(len(matches), dtype=bool)
    if len(matches) >= 4:
        affine, inlier_column = cv2.estimateAffinePartial2D(
            points0,
            points1_global,
            method=cv2.RANSAC,
            ransacReprojThreshold=task["ransac_threshold"],
            maxIters=10000,
            confidence=0.999,
            refineIters=20,
        )
        if affine is not None and inlier_column is not None:
            inliers = inlier_column.ravel().astype(bool)

    inlier_count = int(inliers.sum())
    scale = rotation = center_error = rmse = None
    reasons: list[str] = []
    if affine is None:
        reasons.append("no similarity transform")
    else:
        scale = float(np.hypot(affine[0, 0], affine[1, 0]))
        rotation = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))
        query_center = np.array(
            [query.shape[1] / 2.0, query.shape[0] / 2.0, 1.0]
        )
        feature_center = affine @ query_center
        dense_center = np.array(
            [dense_x + query.shape[1] / 2.0, dense_y + query.shape[0] / 2.0]
        )
        center_error = float(np.linalg.norm(feature_center - dense_center))
        predicted = cv2.transform(points0.reshape(-1, 1, 2), affine).reshape(-1, 2)
        residuals = np.linalg.norm(predicted[inliers] - points1_global[inliers], axis=1)
        rmse = float(np.sqrt(np.mean(residuals**2))) if inlier_count else None

    if inlier_count < task["min_inliers"]:
        reasons.append(f"{inlier_count} < {task['min_inliers']} inliers")
    if scale is not None and not 0.5 <= scale <= 1.5:
        reasons.append(f"implausible scale {scale:.3f}")
    if rotation is not None and abs(rotation) > 45.0:
        reasons.append(f"implausible rotation {rotation:.1f} deg")
    max_center_error = max(
        task["max_center_error"],
        0.10 * float(np.hypot(query.shape[1], query.shape[0])),
    )
    if center_error is not None and center_error > max_center_error:
        reasons.append(
            f"feature/dense center disagreement {center_error:.1f} px"
        )
    verified = not reasons

    first_line = (
        f"RANSAC-verified RootSIFT - {inlier_count} inliers"
        if verified
        else "NO VERIFIED LOCAL-FEATURE CORRESPONDENCES"
    )
    details = (
        f"mutual matches={len(matches)}, RMSE={rmse:.2f}px, "
        f"scale={scale:.3f}, rotation={rotation:+.1f}deg"
        if affine is not None and rmse is not None
        else f"mutual matches={len(matches)}"
    )
    title_lines = [
        first_line,
        f"{frame_dir.name} | dense score={float(dense['score']):.3f}, "
        f"PSR={float(dense['psr']):.2f}",
        details if verified else "; ".join(reasons),
    ]
    if verified:
        visualization_mode = "ransac_feature_correspondences"
        canvas = make_canvas(
            query,
            roi,
            points0,
            points1_roi,
            inliers,
            title_lines,
            verified=True,
        )
    else:
        visualization_mode = "dense_match_images_context_and_overlay"
        query_h, query_w = dense_query.shape
        matched_satellite_image = reference[
            dense_y : dense_y + query_h,
            dense_x : dense_x + query_w,
        ]
        dense_satellite_footprint = dense_reference[
            dense_y : dense_y + query_h,
            dense_x : dense_x + query_w,
        ]
        footprint_mask = reference_mask[
            dense_y : dense_y + query_h,
            dense_x : dense_x + query_w,
        ]
        dense_title_lines = [
            "DENSE ALIGNMENT (local features not independently verified)",
            f"{frame_dir.name} | dense score={float(dense['score']):.3f}, "
            f"PSR={float(dense['psr']):.2f} | {dense_representation}",
            (
                "drone image | matched satellite image | dense overlay | "
                "full search context"
            ),
        ]
        canvas = make_dense_canvas(
            query,
            matched_satellite_image,
            dense_query,
            dense_satellite_footprint,
            reference,
            query_mask,
            footprint_mask,
            reference_mask,
            dense_x,
            dense_y,
            dense_title_lines,
        )
    result_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write visualization: {output_path}")

    report = {
        "frame_dir": str(frame_dir),
        "localization_method": task["method"],
        "localization_unchanged": True,
        "visualization_mode": visualization_mode,
        "visual_feature_verification": verified,
        "dense_translation": [dense_x, dense_y],
        "satellite_roi": [roi_x, roi_y, roi_w, roi_h],
        "query_keypoints": len(keypoints0),
        "satellite_roi_keypoints": len(keypoints1),
        "mutual_ratio_matches": len(matches),
        "ransac_inliers": inlier_count,
        "ransac_rmse_px": rmse,
        "feature_scale": scale,
        "feature_rotation_deg": rotation,
        "feature_to_dense_center_error_px": center_error,
        "rejection_reasons": reasons,
        "visualization": str(output_path),
    }
    with report_path.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Draw verified RootSIFT correspondences or a dense false-color "
            "alignment with source-image context for accepted localizations."
        )
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Directory containing feature_matching_manifest.json",
    )
    parser.add_argument(
        "--manifest",
        help="Manifest path (default: OUTPUT_ROOT/feature_matching_manifest.json)",
    )
    parser.add_argument("--output-name", default="matched_features.png")
    parser.add_argument("--report-name", default="matched_features_report.json")
    parser.add_argument("--roi-scale", type=float, default=1.5)
    parser.add_argument("--ratio", type=float, default=0.85)
    parser.add_argument("--ransac-threshold", type=float, default=4.0)
    parser.add_argument("--min-inliers", type=int, default=4)
    parser.add_argument("--max-center-error", type=float, default=40.0)
    parser.add_argument("--max-features", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="Disable contrast normalization before visualization-only detection",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Regenerate existing images"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).expanduser().resolve()
    manifest_path = (
        Path(args.manifest).expanduser().resolve()
        if args.manifest
        else output_root / "feature_matching_manifest.json"
    )
    with manifest_path.open(encoding="utf-8") as source:
        manifest = json.load(source)
    if not isinstance(manifest, list):
        raise ValueError(f"Expected a JSON list in {manifest_path}")

    tasks = []
    skipped_existing = 0
    skipped_non_dense = 0
    for item in manifest:
        if item.get("status") != "matched":
            continue
        method = item.get("method")
        if method != "dense_translation":
            skipped_non_dense += 1
            continue
        frame_dir = Path(item["frame_dir"]).expanduser()
        if not frame_dir.is_absolute():
            frame_dir = output_root / frame_dir
        output_path = (
            frame_dir / "feature-matching-result" / args.output_name
        )
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue
        tasks.append(
            {
                "frame_dir": str(frame_dir),
                "method": method,
                "output_name": args.output_name,
                "report_name": args.report_name,
                "roi_scale": args.roi_scale,
                "ratio": args.ratio,
                "ransac_threshold": args.ransac_threshold,
                "min_inliers": args.min_inliers,
                "max_center_error": args.max_center_error,
                "max_features": args.max_features,
                "clahe": not args.no_clahe,
            }
        )

    print(f"Manifest: {manifest_path}")
    print(f"Dense matched frames to process: {len(tasks)}")
    verified = dense_overlays = failed = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(visualize_frame, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                report = future.result()
                if report["visual_feature_verification"]:
                    verified += 1
                    status = "VERIFIED"
                else:
                    dense_overlays += 1
                    status = "DENSE"
                print(
                    f"[{index}/{len(tasks)}] {status:10} "
                    f"{Path(task['frame_dir']).name}: "
                    f"{report['ransac_inliers']} inliers"
                )
            except Exception as error:
                failed += 1
                print(
                    f"[{index}/{len(tasks)}] FAILED     "
                    f"{Path(task['frame_dir']).name}: {error}"
                )

    print(
        f"Done: {verified} feature-line plots, {dense_overlays} dense overlays, "
        f"{failed} failed, {skipped_existing} existing skipped"
    )
    if skipped_non_dense:
        print(
            f"Skipped {skipped_non_dense} non-dense matches; those already have "
            "feature visualizations from the localization pipeline."
        )


if __name__ == "__main__":
    main()
