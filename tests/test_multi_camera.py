import threading
import time

import cv2
import numpy as np
import pytest
import yaml

import raven.multi_camera as multi_camera
from raven.multi_camera import (
    EXPECTED_CAMERAS,
    CameraFrame,
    MultiCameraCapture,
    build_observation_bundle,
    host_timestamp_skew_ms,
    load_camera_config,
)


def _write_clip(path, color):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    if not writer.isOpened():
        pytest.skip("VideoWriter codec unavailable")
    for _ in range(6):
        writer.write(np.full((24, 32, 3), color, dtype=np.uint8))
    writer.release()


def test_load_four_camera_config_requires_four_unique_enabled_sources(tmp_path):
    config_path = tmp_path / "cameras.yaml"
    config = {
        "image_width": 32,
        "image_height": 24,
        "cameras": {name: {"source": index, "enabled": True} for index, name in enumerate(EXPECTED_CAMERAS)},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded = load_camera_config(str(config_path))
    assert tuple(loaded["sources"]) == EXPECTED_CAMERAS
    assert loaded["image_width"] == 32

    config["cameras"]["rear"]["source"] = 0
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="distinct"):
        load_camera_config(str(config_path))


def test_four_camera_capture_reads_sources_concurrently_and_releases(tmp_path):
    sources = {}
    for index, name in enumerate(EXPECTED_CAMERAS):
        path = tmp_path / f"{name}.avi"
        _write_clip(path, 30 + index * 40)
        sources[name] = str(path)

    capture = MultiCameraCapture(sources, width=32, height=24)
    try:
        capture.start()
        frames = capture.snapshot(timeout=3.0)
        assert set(frames) == set(EXPECTED_CAMERAS)
        assert all(sample.sequence >= 1 for sample in frames.values())
        assert all(sample.frame.shape == (24, 32, 3) for sample in frames.values())
        assert host_timestamp_skew_ms(frames) is not None
    finally:
        capture.release()
    assert not any(item["running"] for item in capture.status().values())


def test_reader_threads_own_video_capture_release(monkeypatch):
    created = []

    class ThreadOwnedCapture:
        def __init__(self, source, width, height, backend="auto"):
            self.release_thread = None
            created.append(self)

        def read(self):
            time.sleep(0.002)
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def release(self):
            self.release_thread = threading.get_ident()

    monkeypatch.setattr(multi_camera, "VideoCapture", ThreadOwnedCapture)
    capture = MultiCameraCapture({name: index for index, name in enumerate(EXPECTED_CAMERAS)})
    main_thread = threading.get_ident()
    capture.start()
    capture.snapshot(timeout=1.0)
    capture.release()
    assert len(created) == 4
    assert all(item.release_thread is not None and item.release_thread != main_thread for item in created)


def test_observation_bundle_requires_all_four_for_skew_approval():
    now = time.monotonic()
    frames = {
        name: CameraFrame(name, np.zeros((2, 2, 3), dtype=np.uint8), 1, now + index * 0.001)
        for index, name in enumerate(EXPECTED_CAMERAS)
    }
    results = {name: {"confidence": 0.9} for name in EXPECTED_CAMERAS}
    bundle = build_observation_bundle(results, frames, max_skew_ms=10.0)
    assert bundle["complete"]
    assert bundle["within_configured_skew"]
    assert bundle["spatial_fusion_enabled"] is False
    partial = build_observation_bundle(results, dict(list(frames.items())[:2]), max_skew_ms=10.0)
    assert not partial["complete"]
    assert not partial["within_configured_skew"]
    stale_frames = {name: CameraFrame(name, sample.frame, sample.sequence, now - 5.0) for name, sample in frames.items()}
    stale = build_observation_bundle(results, stale_frames, max_skew_ms=10.0, stale_after_ms=500.0)
    assert not stale["all_frames_fresh"]
    assert not stale["within_configured_skew"]
