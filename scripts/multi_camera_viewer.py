#!/usr/bin/env python3
"""Run RAVEN perception against four separate camera streams concurrently."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from raven.multi_camera import (  # noqa: E402
    EXPECTED_CAMERAS,
    MultiCameraCapture,
    build_observation_bundle,
    load_camera_config,
)
from raven.pipeline import RavenPipeline  # noqa: E402
from raven.segmentation import MODEL_ID, SegFormerSegmenter  # noqa: E402


def compose_dashboard(frames, results, status, stale_after_ms: float, tile_size=(640, 360)):
    """Compose four camera results while keeping each view and frame age visible."""
    tiles = []
    for name in EXPECTED_CAMERAS:
        sample = frames.get(name)
        result = results.get(name)
        if sample is not None and result is not None:
            image = result["annotated"].copy()
            age_ms = (time.monotonic() - sample.received_monotonic) * 1000.0
            title = f"{name} | seq={sample.sequence} | age={age_ms:.0f} ms"
            stale = age_ms is None or age_ms > stale_after_ms
            color = (0, 0, 255) if stale else (0, 220, 0)
        else:
            image = np.zeros((tile_size[1], tile_size[0], 3), dtype=np.uint8)
            error = status[name].get("error") or "waiting for first frame"
            title = f"{name} | {error[:52]}"
            color = (0, 0, 255)
        image = cv2.resize(image, tile_size, interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, 0), (tile_size[0], 30), (20, 20, 20), -1)
        cv2.putText(image, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        tiles.append(image)
    return np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/cameras.yaml", help="Four-camera YAML config")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-id", default=MODEL_ID, help="Hugging Face model or local reviewed candidate directory")
    parser.add_argument("--confidence", type=float, default=0.0)
    parser.add_argument("--inference-batch-size", type=int, default=4, help="Frames per shared SegFormer call; reduce to 1 if memory is limited")
    parser.add_argument("--max-bundles", type=int, default=0, help="Stop after this many capture updates; 0 runs until Q/ESC")
    parser.add_argument("--no-display", action="store_true", help="Run without the OpenCV window (use with --max-bundles)")
    parser.add_argument("--save", action="store_true", help="Save the 2x2 dashboard to output/annotated/four_camera_test.mp4")
    args = parser.parse_args()
    if args.no_display and args.max_bundles <= 0:
        parser.error("--no-display requires a positive --max-bundles")
    if args.inference_batch_size < 1:
        parser.error("--inference-batch-size must be positive")
    try:
        config = load_camera_config(args.config)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(f"Invalid camera configuration: {exc}")

    width, height = config["image_width"], config["image_height"]
    capture = MultiCameraCapture(config["sources"], width=width, height=height, backend=config["backend"])
    try:
        capture.start()
    except RuntimeError as exc:
        parser.error(f"Camera startup failed: {exc}. Check that four distinct devices are connected and not held by another app.")

    writer = None
    try:
        segmenter = SegFormerSegmenter(args.device, model_id=args.model_id, confidence_threshold=args.confidence)
        pipelines = {name: RavenPipeline(segmenter) for name in EXPECTED_CAMERAS}
    except Exception as exc:
        capture.release()
        parser.error(f"Could not load the perception model: {exc}")

    output_dir = Path("output/annotated")
    if args.save:
        output_dir.mkdir(parents=True, exist_ok=True)
    latest_results = {}
    last_sequences = {name: 0 for name in EXPECTED_CAMERAS}
    latency_ms = {name: [] for name in EXPECTED_CAMERAS}
    bundles = 0
    skew_samples = []
    started = time.monotonic()
    try:
        while args.max_bundles <= 0 or bundles < args.max_bundles:
            frames = capture.snapshot(timeout=1.0, after_sequences=last_sequences)
            if not frames:
                state = capture.status()
                raise RuntimeError(f"No camera produced a frame: {state}")
            changed_names = [name for name in EXPECTED_CAMERAS if name in frames and frames[name].sequence != last_sequences[name]]
            updated_any = bool(changed_names)
            for start_index in range(0, len(changed_names), args.inference_batch_size):
                batch_names = changed_names[start_index:start_index + args.inference_batch_size]
                batch_frames = [frames[name].frame for name in batch_names]
                tick = time.perf_counter()
                segmentations = segmenter.infer_batch(batch_frames)
                batch_latency_per_frame = (time.perf_counter() - tick) * 1000.0 / len(batch_names)
                for name, sample, segmentation in zip(batch_names, (frames[n] for n in batch_names), segmentations):
                    latest_results[name] = pipelines[name].process(
                        sample.frame, segmentation=segmentation, segmentation_latency_ms=batch_latency_per_frame
                    )
                    latency_ms[name].append(latest_results[name]["latency_ms"])
                    last_sequences[name] = sample.sequence
            if not updated_any:
                status = capture.status()
                if not any(item["running"] for item in status.values()):
                    break
                continue
            bundle = build_observation_bundle(
                latest_results, frames, max_skew_ms=config["max_host_receive_skew_ms"],
                stale_after_ms=config["stale_after_ms"],
            )
            if bundle["host_receive_skew_ms"] is not None:
                skew_samples.append(bundle["host_receive_skew_ms"])
            bundles += 1
            status = capture.status()
            dashboard = compose_dashboard(frames, latest_results, status, config["stale_after_ms"], (width, height))
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(str(output_dir / "four_camera_test.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width * 2, height * 2))
                writer.write(dashboard)
            if not args.no_display:
                mode = "HOST-SKEW-WARN" if not bundle["within_configured_skew"] else "HOST-SKEW-OK"
                skew = bundle["host_receive_skew_ms"]
                skew_text = "n/a" if skew is None else f"{skew:.1f} ms"
                cv2.putText(dashboard, f"{mode} {skew_text} | spatial fusion OFF (calibration required)",
                            (12, dashboard.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("RAVEN v2 - Four Camera Perception Test", dashboard)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    output_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(output_dir / "four_camera_snapshot.jpg"), dashboard)
            if bundles % 10 == 0:
                logging.info("bundle=%d host_receive_skew_ms=%s status=%s", bundles, bundle["host_receive_skew_ms"], status)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    elapsed = max(time.monotonic() - started, 1e-9)
    summary = {
        "bundles_processed": bundles,
        "elapsed_sec": elapsed,
        "overall_bundle_rate_hz": bundles / elapsed,
        "per_camera_model_latency_ms_avg": {name: (sum(values) / len(values) if values else None) for name, values in latency_ms.items()},
        "host_receive_skew_ms_avg": (sum(skew_samples) / len(skew_samples) if skew_samples else None),
        "final_camera_status": capture.status(),
        "fusion_note": "semantic observations are bundled per camera; no spatial/metric cross-camera fusion is performed",
    }
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
