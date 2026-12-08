"""Deterministic safety gate for high-level navigation command proposals."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class CommandProposal:
    linear_velocity_mps: float
    angular_velocity_rad_s: float
    source: str = "nav2"


@dataclass(frozen=True)
class SafetyState:
    emergency_stop: bool
    road_confidence: float | None
    closest_obstacle_m: float | None
    localization_std_m: float | None
    pose_xy_m: tuple[float, float] | None
    sensor_ages_sec: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SafetyConfig:
    max_linear_velocity_mps: float | None
    max_angular_velocity_rad_s: float | None
    min_obstacle_clearance_m: float | None
    max_localization_std_m: float | None
    max_sensor_age_sec: float
    min_road_confidence: float
    cautious_road_confidence: float
    cautious_max_linear_velocity_mps: float
    critical_sensors: tuple[str, ...]
    geofence_polygon_xy_m: tuple[tuple[float, float], ...]

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "SafetyConfig":
        polygon = tuple((float(p[0]), float(p[1])) for p in data.get("geofence_polygon_xy_m", []))
        return cls(
            max_linear_velocity_mps=_optional_positive(data.get("max_linear_velocity_mps")),
            max_angular_velocity_rad_s=_optional_positive(data.get("max_angular_velocity_rad_s")),
            min_obstacle_clearance_m=_optional_positive(data.get("min_obstacle_clearance_m")),
            max_localization_std_m=_optional_positive(data.get("max_localization_std_m")),
            max_sensor_age_sec=float(data.get("max_sensor_age_sec", 0.5)),
            min_road_confidence=float(data.get("min_road_confidence", 0.3)),
            cautious_road_confidence=float(data.get("cautious_road_confidence", 0.6)),
            cautious_max_linear_velocity_mps=float(data.get("cautious_max_linear_velocity_mps", 0.1)),
            critical_sensors=tuple(data.get("critical_sensors", [])),
            geofence_polygon_xy_m=polygon,
        )


def _optional_positive(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("safety speed, clearance, and uncertainty limits must be finite and positive")
    return result


def _inside_polygon(point: tuple[float, float], polygon: tuple[tuple[float, float], ...]) -> bool:
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        cross = (x - xi) * (yj - yi) - (y - yi) * (xj - xi)
        if abs(cross) < 1e-9 and min(xi, xj) - 1e-9 <= x <= max(xi, xj) + 1e-9 and min(yi, yj) - 1e-9 <= y <= max(yi, yj) + 1e-9:
            return True
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


class SafetySupervisor:
    """Reject unsafe/unknown motion requests; only emits bounded high-level proposals."""

    def __init__(self, config: SafetyConfig):
        self.config = config

    def evaluate(self, proposal: CommandProposal, state: SafetyState) -> dict[str, Any]:
        reasons: list[str] = []
        cfg = self.config
        numeric = (proposal.linear_velocity_mps, proposal.angular_velocity_rad_s)
        if not all(math.isfinite(v) for v in numeric):
            reasons.append("non_finite_command")
        required_limits = (cfg.max_linear_velocity_mps, cfg.max_angular_velocity_rad_s,
                           cfg.min_obstacle_clearance_m, cfg.max_localization_std_m)
        if any(v is None for v in required_limits) or len(cfg.geofence_polygon_xy_m) < 3 or not cfg.critical_sensors:
            reasons.append("safety_profile_incomplete")
        if state.emergency_stop:
            reasons.append("emergency_stop_engaged")
        if cfg.critical_sensors:
            missing = [name for name in cfg.critical_sensors if name not in state.sensor_ages_sec]
            stale = [name for name in cfg.critical_sensors if name in state.sensor_ages_sec and
                     (not math.isfinite(state.sensor_ages_sec[name]) or state.sensor_ages_sec[name] < 0 or state.sensor_ages_sec[name] > cfg.max_sensor_age_sec)]
            if missing: reasons.append("missing_critical_sensor_age:" + ",".join(missing))
            if stale: reasons.append("stale_critical_sensors:" + ",".join(stale))
        if state.road_confidence is None or not math.isfinite(state.road_confidence) or not 0 <= state.road_confidence <= 1:
            reasons.append("road_confidence_unknown_or_invalid")
        elif state.road_confidence < cfg.min_road_confidence:
            reasons.append("road_confidence_below_minimum")
        if state.closest_obstacle_m is None or not math.isfinite(state.closest_obstacle_m) or state.closest_obstacle_m < 0:
            reasons.append("obstacle_distance_unknown_or_invalid")
        elif cfg.min_obstacle_clearance_m is not None and state.closest_obstacle_m < cfg.min_obstacle_clearance_m:
            reasons.append("obstacle_clearance_violation")
        if state.localization_std_m is None or not math.isfinite(state.localization_std_m) or state.localization_std_m < 0:
            reasons.append("localization_uncertainty_unknown_or_invalid")
        elif cfg.max_localization_std_m is not None and state.localization_std_m > cfg.max_localization_std_m:
            reasons.append("localization_uncertainty_exceeded")
        if state.pose_xy_m is None or len(cfg.geofence_polygon_xy_m) < 3 or not _inside_polygon(state.pose_xy_m, cfg.geofence_polygon_xy_m):
            reasons.append("outside_or_unknown_geofence")
        if cfg.max_linear_velocity_mps is not None and abs(proposal.linear_velocity_mps) > cfg.max_linear_velocity_mps:
            reasons.append("linear_velocity_limit_exceeded")
        if cfg.max_angular_velocity_rad_s is not None and abs(proposal.angular_velocity_rad_s) > cfg.max_angular_velocity_rad_s:
            reasons.append("angular_velocity_limit_exceeded")

        if reasons:
            return {"accepted": False, "command": {"linear_velocity_mps": 0.0, "angular_velocity_rad_s": 0.0},
                    "source": proposal.source, "reasons": reasons, "safety_gate_active": True}

        linear = proposal.linear_velocity_mps
        if state.road_confidence < cfg.cautious_road_confidence:
            linear = math.copysign(min(abs(linear), cfg.cautious_max_linear_velocity_mps), linear)
            reasons.append("reduced_speed_low_road_confidence")
        return {"accepted": True, "command": {"linear_velocity_mps": linear,
                "angular_velocity_rad_s": proposal.angular_velocity_rad_s}, "source": proposal.source,
                "reasons": reasons, "safety_gate_active": True}
