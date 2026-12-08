"""Deterministic error events from explicit diagnostics, not raw disagreement."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

ERROR_TYPES = ("VISION_ERROR", "ROAD_BOUNDARY_ERROR", "LANE_ESTIMATION_ERROR", "IMU_ERROR", "ENCODER_ERROR", "EKF_INCONSISTENCY", "SLAM_DRIFT", "MAP_INCONSISTENCY", "ULTRASONIC_ERROR", "OBSTACLE_MISCLASSIFICATION", "PATH_DEVIATION", "NAVIGATION_FAILURE", "CONTROL_OSCILLATION", "SYSTEM_LATENCY_ERROR")

@dataclass(frozen=True)
class ErrorEvent:
    timestamp: str
    error_type: str
    severity: str
    sensor_context: dict[str, Any]
    system_state: dict[str, Any]
    model_version: str | None
    related_measurements: dict[str, Any]
    confidence: float
    recovery_status: str = "unhandled"
    confirmed_by: tuple[str, ...] = ()
    def to_dict(self): return asdict(self)

class ErrorDetector:
    """Consumes verified diagnostic flags; cross-sensor faults need independent evidence."""
    def detect(self, report: dict[str, Any]) -> list[ErrorEvent]:
        events=[]; now=datetime.now(timezone.utc).isoformat()
        for item in report.get("diagnostic_events",[]):
            kind=item.get("error_type")
            if kind not in ERROR_TYPES: continue
            confirmed=tuple(item.get("confirmed_by",()))
            if kind in {"EKF_INCONSISTENCY","SLAM_DRIFT","MAP_INCONSISTENCY","OBSTACLE_MISCLASSIFICATION"} and not confirmed: continue
            confidence=float(item.get("confidence",0.0))
            if not 0<=confidence<=1: continue
            events.append(ErrorEvent(item.get("timestamp",now),kind,item.get("severity","warning"),dict(item.get("sensor_context",{})),dict(report.get("system_state",{})),report.get("model_version"),dict(item.get("measurements",{})),confidence,item.get("recovery_status","unhandled"),confirmed))
        return events
