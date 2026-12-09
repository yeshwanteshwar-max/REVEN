"""Concurrent camera capture with timestamped, source-preserving observations.

Frames are captured on separate reader threads. This module does not claim
hardware synchronization or geometric camera fusion: timestamps are host-side
monotonic receive times and cross-camera geometry requires calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Mapping

import numpy as np

from .capture import VideoCapture

EXPECTED_CAMERAS = ("front_center", "front_left", "front_right", "rear")


def load_camera_config(path: str) -> dict:
    """Load and validate the four-source OpenCV camera configuration."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Camera YAML loading requires PyYAML; install requirements.txt") from exc
    with open(path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    cameras = config.get("cameras")
    if not isinstance(cameras, dict) or set(cameras) != set(EXPECTED_CAMERAS):
        raise ValueError(f"cameras must define exactly: {', '.join(EXPECTED_CAMERAS)}")
    sources = {}
    for name in EXPECTED_CAMERAS:
        entry = cameras[name]
        if not isinstance(entry, dict) or not entry.get("enabled", False):
            raise ValueError(f"Camera {name} must be enabled and include a source")
        source = entry.get("source")
        if source is None or (isinstance(source, str) and not source.strip()):
            raise ValueError(f"Camera {name} has no source configured")
        sources[name] = source
    if len({str(source) for source in sources.values()}) != len(sources):
        raise ValueError("Each camera must have a distinct source/device ID")
    width, height = int(config.get("image_width", 640)), int(config.get("image_height", 480))
    if width < 1 or height < 1:
        raise ValueError("image_width and image_height must be positive")
    config["image_width"], config["image_height"] = width, height
    config["backend"] = str(config.get("backend", "auto")).lower()
    if config["backend"] not in {"auto", "dshow", "msmf", "v4l2"}:
        raise ValueError("backend must be auto, dshow, msmf, or v4l2")
    config["max_host_receive_skew_ms"] = float(config.get("max_host_receive_skew_ms", 100.0))
    config["stale_after_ms"] = float(config.get("stale_after_ms", 1000.0))
    if config["max_host_receive_skew_ms"] <= 0 or config["stale_after_ms"] <= 0:
        raise ValueError("camera skew and stale thresholds must be positive")
    config["sources"] = sources
    return config


@dataclass(frozen=True)
class CameraFrame:
    camera_name: str
    frame: np.ndarray
    sequence: int
    received_monotonic: float


class MultiCameraCapture:
    """Read one frame stream per source and retain only the freshest frame.

    Capture threads avoid waiting on camera A before camera B can be read.
    Readers replace stale frames rather than building unbounded queues. One
    shared condition notifies the consumer when fresh frames arrive.
    """

    def __init__(self, sources: Mapping[str, int | str], *, width: int = 1280, height: int = 720,
                 backend: str = "auto", max_consecutive_failures: int = 10):
        if set(sources) != set(EXPECTED_CAMERAS):
            missing = sorted(set(EXPECTED_CAMERAS) - set(sources))
            extra = sorted(set(sources) - set(EXPECTED_CAMERAS))
            raise ValueError(f"Configure exactly four named cameras; missing={missing}, extra={extra}")
        normalized = {name: str(source) for name, source in sources.items()}
        if len(set(normalized.values())) != len(normalized):
            raise ValueError("Each camera must use a distinct source/device ID")
        self.sources = dict(sources)
        self.width, self.height = int(width), int(height)
        if backend not in {"auto", "dshow", "msmf", "v4l2"}:
            raise ValueError(f"Unsupported camera backend: {backend}")
        self.backend = backend
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._captures: dict[str, VideoCapture] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._reader_owned: set[str] = set()
        self._latest: dict[str, CameraFrame] = {}
        self._sequence = {name: 0 for name in EXPECTED_CAMERAS}
        self._running = {name: False for name in EXPECTED_CAMERAS}
        self._errors: dict[str, str | None] = {name: None for name in EXPECTED_CAMERAS}
        self._started = False

    def start(self) -> "MultiCameraCapture":
        if self._started:
            return self
        if any(thread.is_alive() for thread in self._threads.values()):
            raise RuntimeError("Previous camera readers are still stopping; do not restart this capture manager yet")
        self._threads.clear()
        self._reader_owned.clear()
        self._stop_event.clear()
        self._latest.clear()
        self._sequence = {name: 0 for name in EXPECTED_CAMERAS}
        self._errors = {name: None for name in EXPECTED_CAMERAS}
        try:
            for name in EXPECTED_CAMERAS:
                self._captures[name] = VideoCapture(self.sources[name], self.width, self.height, backend=self.backend)
        except Exception as exc:
            self.release()
            raise RuntimeError(f"Could not open all four camera sources: {exc}") from exc
        self._started = True
        for name in EXPECTED_CAMERAS:
            self._running[name] = True
            thread = threading.Thread(target=self._reader, args=(name,), name=f"raven-camera-{name}", daemon=True)
            self._threads[name] = thread
            self._reader_owned.add(name)
            thread.start()
        return self

    def _reader(self, name: str) -> None:
        failures = 0
        capture = self._captures[name]
        try:
            while not self._stop_event.is_set():
                try:
                    frame = capture.read()
                except Exception as exc:  # keep failure isolated to its source
                    frame = None
                    error = str(exc)
                else:
                    error = "capture returned no frame"
                if frame is None:
                    failures += 1
                    with self._condition:
                        if failures >= self.max_consecutive_failures:
                            self._errors[name] = error
                            self._running[name] = False
                            self._condition.notify_all()
                            return
                    time.sleep(0.02)
                    continue
                failures = 0
                received = time.monotonic()
                with self._condition:
                    self._sequence[name] += 1
                    self._latest[name] = CameraFrame(name, frame, self._sequence[name], received)
                    self._condition.notify_all()
        finally:
            # OpenCV capture teardown is owned by its reader thread. Releasing a
            # VideoCapture from another thread while read() is active can crash
            # some backends (observed on local file-backed multi-reader tests).
            capture.release()
            with self._condition:
                self._running[name] = False
                self._condition.notify_all()

    def snapshot(self, timeout: float = 0.0, after_sequences: Mapping[str, int] | None = None) -> dict[str, CameraFrame]:
        """Return latest frames, optionally waiting for a new camera update."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            def has_update() -> bool:
                if after_sequences is None or all(after_sequences.get(name, 0) == 0 for name in EXPECTED_CAMERAS):
                    return len(self._latest) == len(EXPECTED_CAMERAS)
                return any(name in self._latest and self._latest[name].sequence > after_sequences.get(name, 0) for name in EXPECTED_CAMERAS)
            while not has_update() and any(self._running.values()):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            return dict(self._latest)

    def status(self) -> dict[str, dict[str, object]]:
        now = time.monotonic()
        with self._condition:
            result = {}
            for name in EXPECTED_CAMERAS:
                latest = self._latest.get(name)
                result[name] = {
                    "source": self.sources[name],
                    "running": self._running[name],
                    "sequence": self._sequence[name],
                    "age_ms": (now - latest.received_monotonic) * 1000.0 if latest else None,
                    "error": self._errors[name],
                }
            return result

    def release(self) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        # Captures without a started reader (e.g. partial startup failure) are
        # still owned here. Active readers release their own OpenCV handles.
        for name, capture in self._captures.items():
            thread = self._threads.get(name)
            if thread is None or thread.ident is None:
                try:
                    capture.release()
                except Exception:
                    pass
        for thread in self._threads.values():
            if thread.is_alive():
                thread.join(timeout=2.0)
        live_threads = {name: thread for name, thread in self._threads.items() if thread.is_alive()}
        with self._condition:
            for name in self._running:
                self._running[name] = False
            for name in live_threads:
                self._errors[name] = "reader did not stop before shutdown timeout"
            self._condition.notify_all()
        self._threads = live_threads
        self._reader_owned = set(live_threads)
        self._captures.clear()
        self._started = False

    def __enter__(self) -> "MultiCameraCapture":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.release()


def host_timestamp_skew_ms(frames: Mapping[str, CameraFrame]) -> float | None:
    """Return arrival-time spread. This is not camera hardware sync accuracy."""
    if len(frames) < 2:
        return None
    timestamps = [sample.received_monotonic for sample in frames.values()]
    return (max(timestamps) - min(timestamps)) * 1000.0


def build_observation_bundle(results: Mapping[str, dict], frames: Mapping[str, CameraFrame], *, max_skew_ms: float,
                             stale_after_ms: float = 1000.0) -> dict:
    """Bundle per-camera model outputs without unsafe cross-view geometry claims."""
    skew = host_timestamp_skew_ms(frames)
    complete = set(results) == set(EXPECTED_CAMERAS) and set(frames) == set(EXPECTED_CAMERAS)
    now = time.monotonic()
    frame_age_ms = {name: max(0.0, (now - sample.received_monotonic) * 1000.0) for name, sample in frames.items()}
    all_fresh = complete and all(age <= stale_after_ms for age in frame_age_ms.values())
    return {
        "complete": complete,
        "fusion_mode": "time_checked_semantic_observation_bundle",
        "timestamp_basis": "host_monotonic_frame_receive_time",
        "host_receive_skew_ms": skew,
        "frame_age_ms": frame_age_ms,
        "all_frames_fresh": all_fresh,
        "within_configured_skew": bool(all_fresh and skew is not None and skew <= max_skew_ms),
        "spatial_fusion_enabled": False,
        "reason_spatial_fusion_disabled": "camera intrinsics/extrinsics and validated synchronization are not configured",
        "cameras": {name: {"sequence": frames[name].sequence, "result": results[name]} for name in EXPECTED_CAMERAS if name in frames and name in results},
    }
