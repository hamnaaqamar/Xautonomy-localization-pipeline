#!/usr/bin/env python3
"""Thread-safe runtime controls and telemetry for UAV localization."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class FlightControls:
    # Orthorectification controls that are safe to adjust between frames.
    heading_correction_deg: float = 10.0
    camera_offset_east_m: float = 0.0
    camera_offset_north_m: float = 30.0
    context_scale: float = 1.20
    crop_offset_east_m: float = 10.0
    crop_offset_north_m: float = 10.0
    footprint_margin_m: float = 2.0
    match_mask_erosion_px: int = 16
    satellite_search_extent_m: float = 300.0
    satellite_gsd_m: float = 0.37
    process_every_n_rows: int = 1
    save_preview_figures: bool = False

    # Dense-first localization controls.
    dense_min_score: float = 0.32
    dense_min_psr: float = 3.0
    dense_min_valid_fraction: float = 0.95
    sparse_trigger_min_score: float = 0.24
    sparse_trigger_min_psr: float = 2.0
    sparse_roi_scale: float = 1.50
    sparse_max_dim: int = 320
    learned_matcher: str = "lightglue"
    kornia_max_keypoints: int = 512
    loftr_max_matches: int = 1500

    # Sparse-only geometric validation.
    min_inliers: int = 10
    min_inlier_ratio: float = 0.25
    min_coverage: float = 0.02
    max_rmse_px: float = 4.0

    def validated(self) -> "FlightControls":
        integer_fields = {
            "match_mask_erosion_px",
            "process_every_n_rows",
            "sparse_max_dim",
            "kornia_max_keypoints",
            "loftr_max_matches",
            "min_inliers",
        }
        for name in integer_fields:
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if type(self.save_preview_figures) is not bool:
            raise ValueError("save_preview_figures must be true or false")
        ranges = {
            "heading_correction_deg": (-45.0, 45.0),
            "camera_offset_east_m": (-150.0, 150.0),
            "camera_offset_north_m": (-150.0, 150.0),
            "context_scale": (1.0, 3.0),
            "crop_offset_east_m": (-150.0, 150.0),
            "crop_offset_north_m": (-150.0, 150.0),
            "footprint_margin_m": (0.0, 50.0),
            "match_mask_erosion_px": (0, 128),
            "satellite_search_extent_m": (50.0, 1500.0),
            "satellite_gsd_m": (0.05, 5.0),
            "process_every_n_rows": (1, 1000),
            "dense_min_score": (0.0, 1.0),
            "dense_min_psr": (0.0, 25.0),
            "dense_min_valid_fraction": (0.5, 1.0),
            "sparse_trigger_min_score": (0.0, 1.0),
            "sparse_trigger_min_psr": (0.0, 25.0),
            "sparse_roi_scale": (1.0, 3.0),
            "sparse_max_dim": (128, 2048),
            "kornia_max_keypoints": (128, 8192),
            "loftr_max_matches": (128, 10000),
            "min_inliers": (4, 1000),
            "min_inlier_ratio": (0.0, 1.0),
            "min_coverage": (0.0, 1.0),
            "max_rmse_px": (0.1, 20.0),
        }
        for name, (minimum, maximum) in ranges.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if not minimum <= value <= maximum:
                raise ValueError(
                    f"{name} must be between {minimum} and {maximum}; got {value}"
                )
        if self.learned_matcher not in {"lightglue", "loftr"}:
            raise ValueError("learned_matcher must be 'lightglue' or 'loftr'")
        if self.sparse_trigger_min_score > self.dense_min_score:
            raise ValueError(
                "sparse_trigger_min_score cannot exceed dense_min_score"
            )
        if self.sparse_trigger_min_psr > self.dense_min_psr:
            raise ValueError("sparse_trigger_min_psr cannot exceed dense_min_psr")
        return self


CONTROL_SCHEMA = {
    "heading_correction_deg": ("Pose", -45, 45, 0.5),
    "camera_offset_east_m": ("Pose", -150, 150, 0.5),
    "camera_offset_north_m": ("Pose", -150, 150, 0.5),
    "context_scale": ("Orthorectification", 1.0, 3.0, 0.05),
    "crop_offset_east_m": ("Orthorectification", -150, 150, 0.5),
    "crop_offset_north_m": ("Orthorectification", -150, 150, 0.5),
    "footprint_margin_m": ("Orthorectification", 0, 50, 0.5),
    "match_mask_erosion_px": ("Orthorectification", 0, 128, 1),
    "satellite_search_extent_m": ("Orthorectification", 50, 1500, 10),
    "satellite_gsd_m": ("Orthorectification", 0.05, 5.0, 0.01),
    "process_every_n_rows": ("Processing", 1, 1000, 1),
    "dense_min_score": ("Dense matching", 0, 1, 0.01),
    "dense_min_psr": ("Dense matching", 0, 25, 0.1),
    "dense_min_valid_fraction": ("Dense matching", 0.5, 1, 0.01),
    "sparse_trigger_min_score": ("Learned fallback", 0, 1, 0.01),
    "sparse_trigger_min_psr": ("Learned fallback", 0, 25, 0.1),
    "sparse_roi_scale": ("Learned fallback", 1, 3, 0.05),
    "sparse_max_dim": ("Learned fallback", 128, 2048, 16),
    "kornia_max_keypoints": ("Learned fallback", 128, 8192, 128),
    "loftr_max_matches": ("Learned fallback", 128, 10000, 128),
    "min_inliers": ("Geometry", 4, 1000, 1),
    "min_inlier_ratio": ("Geometry", 0, 1, 0.01),
    "min_coverage": ("Geometry", 0, 1, 0.005),
    "max_rmse_px": ("Geometry", 0.1, 20, 0.1),
}


class AtomicConfigStore:
    """Validated JSON configuration with atomic updates and hot reload."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path).expanduser().resolve()
        self._lock = threading.RLock()
        self._controls = FlightControls().validated()
        self._revision = 0
        self._mtime_ns: Optional[int] = None
        self._reload_error: Optional[str] = None
        if self.path.exists():
            self.reload(force=True)
        else:
            self._write_locked()

    def snapshot(self) -> tuple[FlightControls, int]:
        self.reload()
        with self._lock:
            return self._controls, self._revision

    def reload(self, force: bool = False) -> bool:
        try:
            mtime_ns = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            return False
        with self._lock:
            if not force and mtime_ns == self._mtime_ns:
                return False
            try:
                with self.path.open(encoding="utf-8") as source:
                    document = json.load(source)
                if not isinstance(document, dict):
                    raise ValueError("runtime configuration must be an object")
                raw_controls = document.get("controls", document)
                if not isinstance(raw_controls, dict):
                    raise ValueError("'controls' must be an object")
                unknown = set(raw_controls) - set(asdict(FlightControls()))
                if unknown:
                    raise ValueError(
                        f"Unknown runtime controls: "
                        f"{', '.join(sorted(unknown))}"
                    )
                controls = replace(FlightControls(), **raw_controls).validated()
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
                if force:
                    raise
                self._mtime_ns = mtime_ns
                self._reload_error = str(error)
                return False
            self._controls = controls
            self._revision = int(document.get("revision", self._revision))
            self._mtime_ns = mtime_ns
            self._reload_error = None
            return True

    def update(
        self, changes: dict[str, Any], expected_revision: Optional[int] = None
    ) -> tuple[FlightControls, int]:
        with self._lock:
            self.reload()
            if (
                expected_revision is not None
                and expected_revision != self._revision
            ):
                raise RuntimeError(
                    f"configuration changed: expected revision "
                    f"{expected_revision}, current {self._revision}"
                )
            unknown = set(changes) - set(asdict(self._controls))
            if unknown:
                raise ValueError(
                    f"Unknown runtime controls: {', '.join(sorted(unknown))}"
                )
            self._controls = replace(self._controls, **changes).validated()
            self._revision += 1
            self._write_locked()
            return self._controls, self._revision

    def document(self) -> dict[str, Any]:
        controls, revision = self.snapshot()
        return {
            "revision": revision,
            "controls": asdict(controls),
            "schema": {
                name: {
                    "group": spec[0],
                    "min": spec[1],
                    "max": spec[2],
                    "step": spec[3],
                }
                for name, spec in CONTROL_SCHEMA.items()
            },
            "enums": {
                "learned_matcher": ["lightglue", "loftr"],
            },
            "reload_error": self._reload_error,
        }

    def _write_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        document = {
            "revision": self._revision,
            "updated_at_unix_s": time.time(),
            "controls": asdict(self._controls),
        }
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(document, output, indent=2)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, self.path)
        self._mtime_ns = self.path.stat().st_mtime_ns
        self._reload_error = None


class RuntimeMetrics:
    """Small in-memory metric registry suitable for the dashboard."""

    def __init__(self, history_size: int = 120):
        self._lock = threading.Lock()
        self._history: deque[dict[str, Any]] = deque(maxlen=history_size)
        self._started = time.monotonic()
        self._processed = 0
        self._matched = 0
        self._failed = 0
        self._dropped = 0
        self._state = "idle"

    def set_state(self, state: str) -> None:
        with self._lock:
            self._state = state

    def increment_dropped(self) -> None:
        with self._lock:
            self._dropped += 1

    def record(self, result: dict[str, Any]) -> None:
        timing = result.get("timing_seconds", {})
        sample = {
            "timestamp_unix_s": time.time(),
            "status": result.get("status", "unknown"),
            "method": result.get("method"),
            "frame_dir": result.get("frame_dir"),
            "total_seconds": timing.get("total"),
            "dense_seconds": timing.get("dense"),
            "sparse_seconds": timing.get("sparse"),
        }
        with self._lock:
            self._processed += 1
            self._matched += result.get("status") == "matched"
            self._failed += result.get("status") in {"failed", "invalid_geometry"}
            self._history.append(sample)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            recent_times = [
                item["total_seconds"]
                for item in self._history
                if isinstance(item.get("total_seconds"), (int, float))
            ]
            return {
                "state": self._state,
                "uptime_seconds": time.monotonic() - self._started,
                "processed": self._processed,
                "matched": self._matched,
                "failed": self._failed,
                "dropped": self._dropped,
                "mean_recent_latency_seconds": (
                    sum(recent_times) / len(recent_times)
                    if recent_times
                    else None
                ),
                "latest": self._history[-1] if self._history else None,
                "history": list(self._history),
            }


class LatestItemQueue:
    """One-slot queue that drops stale frames instead of growing latency."""

    def __init__(self, on_drop: Optional[Callable[[], None]] = None):
        self._condition = threading.Condition()
        self._item: Any = None
        self._closed = False
        self._on_drop = on_drop

    def put(self, item: Any) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("queue is closed")
            if self._item is not None and self._on_drop is not None:
                self._on_drop()
            self._item = item
            self._condition.notify()

    def get(self, timeout: Optional[float] = None) -> Any:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._item is None and not self._closed:
                remaining = (
                    None if deadline is None else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    raise TimeoutError
                self._condition.wait(remaining)
            if self._item is None:
                raise EOFError
            item, self._item = self._item, None
            return item

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class RealtimeWorker:
    """Background worker for live sources with bounded, latest-frame latency."""

    def __init__(
        self,
        processor: Callable[[Any, FlightControls], dict[str, Any]],
        store: AtomicConfigStore,
        metrics: RuntimeMetrics,
    ):
        self.processor = processor
        self.store = store
        self.metrics = metrics
        self.queue = LatestItemQueue(metrics.increment_dropped)
        self._thread = threading.Thread(
            target=self._run, name="uav-localization", daemon=True
        )
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self.metrics.set_state("running")
        self._thread.start()

    def submit(self, item: Any) -> None:
        if not self._started:
            self.start()
        self.queue.put(item)

    def close(self, timeout: Optional[float] = None) -> None:
        self.queue.close()
        if self._started:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TimeoutError("localization worker did not stop")
        self.metrics.set_state("stopped")

    def _run(self) -> None:
        while True:
            try:
                item = self.queue.get()
            except EOFError:
                return
            try:
                controls, revision = self.store.snapshot()
                result = self.processor(item, controls)
                result.setdefault("config_revision", revision)
            except Exception as error:
                result = {
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                }
            self.metrics.record(result)
