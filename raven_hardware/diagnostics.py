"""Combine passive discovery with configured-but-not-probed sensor inventory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any
import yaml
from .camera_discovery import discover_cameras
from .serial_discovery import discover_serial_ports
from .system_inventory import collect_system_inventory
from .ultrasonic_interface import ULTRASONIC_POSITIONS
from .hardware_health import classify_health

def load_profile(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError("hardware profile root must be a mapping")
    return data

def collect_diagnostics(profile: dict[str, Any], disk_path: str | None = None) -> dict[str, Any]:
    sensors = profile.get("sensors", {})
    camera_profiles = profile.get("cameras", {}) or {}
    ultrasonic_profile = sensors.get("ultrasonic", {}) if isinstance(sensors, dict) else {}
    ultrasonic = {}
    for position in ULTRASONIC_POSITIONS:
        item = ultrasonic_profile.get(position, {}) or {}
        configured = bool(item.get("model") and item.get("interface"))
        ultrasonic[position] = {"profile": item, "health": classify_health(configured=configured, connected=None, valid=None)}
    imu = sensors.get("imu", {}) or {}
    encoder = sensors.get("encoders", {}) or {}
    return {
        "system": collect_system_inventory(disk_path),
        "cameras": discover_cameras(),
        "camera_profiles": {
            role: {"profile": item, "health": classify_health(configured=bool(item.get("enabled") and item.get("device_id")), connected=None, valid=None)}
            for role, item in camera_profiles.items()
        },
        "serial_ports": discover_serial_ports(),
        "configured_sensors": {
            "imu": {"profile": imu, "health": classify_health(configured=bool(imu.get("model") and imu.get("interface")), connected=None, valid=None)},
            "encoders": {"profile": encoder, "health": classify_health(configured=bool(encoder.get("model") and encoder.get("interface")), connected=None, valid=None)},
            "ultrasonic": ultrasonic,
        },
        "discovery_policy": "passive_only_no_sensor_bus_or_serial_queries",
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Passively inventory RAVEN host and configured hardware")
    parser.add_argument("--profile", default="config/hardware_profile.yaml")
    parser.add_argument("--disk-path", default=None)
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    args = parser.parse_args()
    report = json.dumps(collect_diagnostics(load_profile(args.profile), args.disk_path), indent=2)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report + "\n", encoding="utf-8")
        print(f"Hardware inventory saved to {path}")
    else:
        print(report)
