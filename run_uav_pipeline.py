#!/usr/bin/env python3
"""Run orthorectification and localization with flight-time controls.

The orthorectification script remains the source of static calibration and
map/video inputs. This adapter replaces its process_frame function at runtime,
applies validated controls before each frame, and invokes the dense-first
localizer immediately after orthorectification.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

from uav_dashboard import start_dashboard_thread
from uav_runtime import AtomicConfigStore, FlightControls, RuntimeMetrics


ORTHORECT_BINDINGS = {
    "HEADING_CORRECTION_DEG": "heading_correction_deg",
    "CAMERA_OFFSET_EAST_M": "camera_offset_east_m",
    "CAMERA_OFFSET_NORTH_M": "camera_offset_north_m",
    "CONTEXT_SCALE": "context_scale",
    "CROP_OFFSET_EAST_M": "crop_offset_east_m",
    "CROP_OFFSET_NORTH_M": "crop_offset_north_m",
    "FOOTPRINT_MARGIN_M": "footprint_margin_m",
    "MATCH_MASK_EROSION_PX": "match_mask_erosion_px",
    "SATELLITE_SEARCH_EXTENT_M": "satellite_search_extent_m",
    "SATELLITE_GSD_M": "satellite_gsd_m",
    "PROCESS_EVERY_N_ROWS": "process_every_n_rows",
    "SAVE_PREVIEW_FIGURES": "save_preview_figures",
}


def load_script(path: str) -> ModuleType:
    script_path = Path(path).expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Orthorectification script not found: {path}")
    spec = importlib.util.spec_from_file_location(
        "uav_orthorectification", script_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def apply_orthorect_controls(
    module: ModuleType, controls: FlightControls
) -> None:
    missing = [name for name in ORTHORECT_BINDINGS if not hasattr(module, name)]
    if missing:
        raise AttributeError(
            "Orthorectification script is missing controls: "
            + ", ".join(missing)
        )
    for module_name, control_name in ORTHORECT_BINDINGS.items():
        setattr(module, module_name, getattr(controls, control_name))


def install_spatial_mosaic_filter(module: ModuleType) -> None:
    """Avoid reprojecting map tiles that do not intersect the requested grid."""
    if not hasattr(module, "mosaic_satellite_to_grid"):
        raise AttributeError(
            "Orthorectification script must define mosaic_satellite_to_grid()"
        )
    from rasterio.warp import transform_bounds

    original_mosaic = module.mosaic_satellite_to_grid
    bounds_cache: dict[tuple[str, str], tuple[float, float, float, float]] = {}

    def filtered_mosaic(sources, metric_crs, grid):
        grid_bounds = (
            grid.west,
            grid.north - grid.height * grid.gsd_m,
            grid.west + grid.width * grid.gsd_m,
            grid.north,
        )
        relevant = []
        for source in sources:
            key = (str(getattr(source, "name", id(source))), str(metric_crs))
            bounds = bounds_cache.get(key)
            if bounds is None:
                if source.crs is None:
                    continue
                bounds = transform_bounds(
                    source.crs,
                    metric_crs,
                    *source.bounds,
                    densify_pts=21,
                )
                bounds_cache[key] = bounds
            if not (
                bounds[2] <= grid_bounds[0]
                or bounds[0] >= grid_bounds[2]
                or bounds[3] <= grid_bounds[1]
                or bounds[1] >= grid_bounds[3]
            ):
                relevant.append(source)
        return original_mosaic(relevant, metric_crs, grid)

    module.mosaic_satellite_to_grid = filtered_mosaic


def append_json_line(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        json.dump(value, output, separators=(",", ":"))
        output.write("\n")
        output.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flight-configurable orthorectification and localization"
    )
    parser.add_argument(
        "--orthorect-script",
        required=True,
        help="Path to the orthorectification Python script",
    )
    parser.add_argument("--config", default="flight_config.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--orthorect-only",
        action="store_true",
        help="Disable dense/learned localization after orthorectification",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    orthorect = load_script(args.orthorect_script)
    if not hasattr(orthorect, "process_frame") or not hasattr(orthorect, "main"):
        raise AttributeError(
            "Orthorectification script must define process_frame() and main()"
        )

    store = AtomicConfigStore(args.config)
    metrics = RuntimeMetrics()
    controls, revision = store.snapshot()
    apply_orthorect_controls(orthorect, controls)
    install_spatial_mosaic_filter(orthorect)

    matcher = None
    active_matcher = controls.learned_matcher
    if not args.orthorect_only:
        import hybrid_feature_matching as matcher_module

        matcher = matcher_module
        matcher.apply_flight_controls(controls)
        # Model initialization is deliberately outside per-frame latency.
        if active_matcher == "lightglue":
            matcher.get_disk_lightglue()
        else:
            matcher.get_loftr()

    output_root = Path(orthorect.OUTPUT_DIR).expanduser().resolve()
    live_manifest = output_root / "flight_localization_results.jsonl"
    if live_manifest.exists():
        live_manifest.unlink()
    original_process_frame = orthorect.process_frame
    active_revision = revision

    def controlled_process_frame(
        frame_bgr,
        telemetry,
        sources_by_path,
        map_paths,
        output_dir,
        save_previews=False,
    ):
        nonlocal active_revision, active_matcher
        frame_started = time.perf_counter()
        current_controls, current_revision = store.snapshot()
        if current_revision != active_revision:
            apply_orthorect_controls(orthorect, current_controls)
            if matcher is not None:
                matcher.apply_flight_controls(current_controls)
                if current_controls.learned_matcher != active_matcher:
                    if current_controls.learned_matcher == "lightglue":
                        matcher.get_disk_lightglue()
                    else:
                        matcher.get_loftr()
                    active_matcher = current_controls.learned_matcher
            active_revision = current_revision
            print(f"Applied flight configuration revision {active_revision}")

        orthorect_started = time.perf_counter()
        ortho_result = original_process_frame(
            frame_bgr,
            telemetry,
            sources_by_path,
            map_paths,
            output_dir,
            save_previews=current_controls.save_preview_figures,
        )
        orthorect_seconds = time.perf_counter() - orthorect_started

        if matcher is None:
            result = {
                "frame_dir": output_dir,
                "status": "orthorectified",
                "method": None,
                "timing_seconds": {
                    "orthorectification": orthorect_seconds,
                    "total": time.perf_counter() - frame_started,
                },
            }
        else:
            try:
                result = matcher.process_frame_hybrid(output_dir)
            except Exception as error:
                result = {
                    "frame_dir": output_dir,
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                }
            timing = result.setdefault("timing_seconds", {})
            timing["orthorectification"] = orthorect_seconds
            timing["total"] = time.perf_counter() - frame_started

        result["config_revision"] = active_revision
        metrics.record(result)
        append_json_line(live_manifest, result)
        ortho_result["localization"] = result
        return ortho_result

    orthorect.process_frame = controlled_process_frame
    server, _ = start_dashboard_thread(
        store, metrics, args.host, args.port
    )
    metrics.set_state("running")
    print(f"Dashboard: http://{args.host}:{args.port}")
    print(f"Live results: {live_manifest}")
    try:
        orthorect.main()
        metrics.set_state("complete")
    except KeyboardInterrupt:
        metrics.set_state("stopped")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
