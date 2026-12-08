"""Enumerate serial port names only; no serial port is opened or queried."""
from __future__ import annotations
from typing import Any


def discover_serial_ports() -> dict[str, Any]:
    try:
        from serial.tools import list_ports
    except ImportError:
        return {"status": "dependency_missing", "devices": [], "reason": "Install pyserial to enumerate operating-system serial ports"}
    try:
        ports = list(list_ports.comports(include_links=True))
    except (OSError, RuntimeError) as exc:
        return {"status": "unavailable", "devices": [], "reason": str(exc)}
    devices = [{"device": p.device, "description": p.description, "manufacturer": p.manufacturer,
                "serial_number": p.serial_number, "vid": p.vid, "pid": p.pid, "status": "enumerated_not_opened"} for p in ports]
    return {"status": "enumerated" if devices else "none_detected", "devices": devices}
