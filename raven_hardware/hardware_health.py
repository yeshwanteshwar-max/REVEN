"""Conservative health classification for configured or observed devices."""
from __future__ import annotations
from typing import Any

HEALTH_STATES = {"OK", "DEGRADED", "ERROR", "UNCONFIGURED", "UNKNOWN"}

def classify_health(*, configured: bool, connected: bool | None, timed_out: bool = False, valid: bool | None = None) -> dict[str, Any]:
    if not configured:
        state = "UNCONFIGURED"
    elif connected is False or valid is False:
        state = "ERROR"
    elif timed_out or connected is None or valid is None:
        state = "DEGRADED" if connected is True else "UNKNOWN"
    else:
        state = "OK"
    return {"state": state, "configured": configured, "connected": connected, "timed_out": timed_out, "valid": valid}
