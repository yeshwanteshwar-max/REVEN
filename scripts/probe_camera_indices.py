#!/usr/bin/env python3
"""Explicitly test OpenCV camera indices; this opens camera devices briefly."""
from __future__ import annotations

import argparse
import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-index", type=int, default=8, help="Test indices from zero up to (but not including) this value")
    parser.add_argument("--backend", choices=("default", "dshow", "msmf", "v4l2"), default="default")
    args = parser.parse_args()
    backends = {
        "default": cv2.CAP_ANY,
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
    }
    found = 0
    for index in range(max(0, args.max_index)):
        capture = cv2.VideoCapture(index, backends[args.backend])
        try:
            if not capture.isOpened():
                print(f"index={index}: not open")
                continue
            ok, frame = capture.read()
            if not ok or frame is None:
                print(f"index={index}: opened but no frame")
                continue
            found += 1
            height, width = frame.shape[:2]
            print(f"index={index}: frame OK ({width}x{height}); set this integer as a source in config/cameras.yaml")
        finally:
            capture.release()
    print(f"Working camera indices detected: {found}. Enumeration is a local test; indices can change after reconnect/reboot.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
