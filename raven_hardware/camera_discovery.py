"""Passive camera inventory. Never opens camera indices to search for devices."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def discover_cameras() -> dict[str, Any]:
    system = os.name
    if system == "nt":
        tool = shutil.which("pnputil")
        if not tool:
            return {"status": "unavailable", "method": "Windows PnP enumeration", "devices": [], "reason": "pnputil was not found"}
        try:
            result = subprocess.run([tool, "/enum-devices", "/connected", "/class", "Camera"], capture_output=True, text=True, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"status": "unavailable", "method": "Windows PnP enumeration", "devices": [], "reason": str(exc)}
        if result.returncode != 0:
            return {"status": "unavailable", "method": "Windows PnP enumeration", "devices": [], "reason": result.stderr.strip() or result.stdout.strip() or f"pnputil exit {result.returncode}"}
        devices = []
        description = instance_id = None
        for line in result.stdout.splitlines() + [""]:
            match = re.match(r"\s*Device Description:\s*(.*)", line, re.I)
            if match:
                description = match.group(1).strip()
            match = re.match(r"\s*Instance ID:\s*(.*)", line, re.I)
            if match:
                instance_id = match.group(1).strip()
            if not line.strip() and (description or instance_id):
                devices.append({"name": description, "device_id": instance_id, "status": "enumerated_not_opened", "supported_resolutions": None, "frame_rates": None})
                description = instance_id = None
        return {"status": "enumerated" if devices else "none_detected", "method": "Windows PnP enumeration", "devices": devices}

    if os.name == "posix" and Path("/dev").exists():
        paths = sorted(Path("/dev").glob("video*"), key=lambda p: p.name)
        devices = [{"path": str(path), "status": "device_node_present_not_opened", "supported_resolutions": None, "frame_rates": None} for path in paths]
        return {"status": "enumerated" if devices else "none_detected", "method": "passive /dev/video* listing", "devices": devices}
    return {"status": "unsupported", "method": None, "devices": [], "reason": "No passive enumerator for this operating system"}
