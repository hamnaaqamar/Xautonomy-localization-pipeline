# Flight-configurable UAV localization

The flight runner connects the orthorectification script to the dense-first
localizer and applies validated controls between frames. It also exposes a
small browser dashboard without adding a web-framework dependency.

## Run the recorded-video simulator


```bash
python run_uav_pipeline.py \
  --orthorect-script orthorectification.py \
  --config flight_config.json
```

Open `http://127.0.0.1:8765`. Changes are written atomically and take effect at
the next frame boundary. The pipeline writes one result per line to
`flight_localization_results.jsonl`, so a partial run remains readable.

To run only the already-produced orthorectified frames:

```bash
python hybrid_feature_matching.py \
  --output-root /path/to/ortho_output \
  --runtime-config flight_config.json \
  --dashboard
```

Bind the dashboard to a network interface only on a trusted flight network:

```bash
python run_uav_pipeline.py ... --host 0.0.0.0 --port 8765
```

The dashboard has no authentication and should not be exposed to the public
internet.

## Real camera/telemetry integration

`RealtimeWorker` implements a one-frame queue. If acquisition outpaces
localization, it replaces the waiting frame instead of accumulating stale
results:

```python
from uav_runtime import (
    AtomicConfigStore,
    RealtimeWorker,
    RuntimeMetrics,
)

store = AtomicConfigStore("flight_config.json")
metrics = RuntimeMetrics()

def localize(frame_and_telemetry, controls):
    frame, telemetry = frame_and_telemetry
    # Orthorectify and match in memory here. Return the same result dictionary
    # as hybrid_feature_matching.process_frame_hybrid().
    return processor.localize(frame, telemetry, controls)

worker = RealtimeWorker(localize, store, metrics)
worker.start()
worker.submit((frame, telemetry))
```

Use monotonic capture timestamps and interpolate telemetry to the camera
timestamp before submission. Do not use workbook rows as a live telemetry
transport.

## Performance and accuracy policy

- Dense translation is always attempted first. An accepted dense result exits
  immediately; only a plausible rejection invokes DISK-LightGlue or LoFTR.
- The learned fallback runs on the dense-proposed ROI, capped by
  `sparse_max_dim`, with bounded keypoint/match counts.
- Learned models are loaded before frame timing starts. Switching matcher in
  the dashboard may still require a one-time model load.
- Map quadrants outside the requested metric grid are excluded before
  reprojection.
- Preview figures are off by default. Keep them off during flight.
- Camera intrinsics, mount rotation, altitude safety limits and CRS selection
  stay in the static script. Changing them through an unauthenticated runtime
  UI would make results difficult to validate.

An under-three-second deadline cannot be guaranteed from software settings
alone. It depends on image dimensions, map storage and hardware. For predictable
latency, use CUDA, warm both map data and the selected model before takeoff,
and measure end-to-end p95 latency from `flight_localization_results.jsonl`.
If CPU-only inference misses the deadline, lower `sparse_max_dim` to 256 and
`kornia_max_keypoints` to 256, or reduce how often fallback is triggered only
after evaluating localization recall on a representative flight.
