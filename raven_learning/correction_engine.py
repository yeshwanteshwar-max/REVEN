"""Offline correction workflow. It cannot edit source or deploy a live policy."""
from __future__ import annotations
from typing import Any, Callable
from .error_detector import ErrorEvent

WORKFLOW = ("OBSERVE", "DETECT_ERROR", "CLASSIFY_ERROR", "COLLECT_EXPERIENCE", "SELECT_CORRECTIVE_ACTION", "RUN_SAFETY_CHECK", "VALIDATE_IN_SIMULATION", "COMPARE_AGAINST_BASELINE", "APPROVE_OR_REJECT", "DEPLOY_OR_ROLLBACK")
HARDWARE_ERRORS = {"IMU_ERROR", "ENCODER_ERROR", "ULTRASONIC_ERROR"}
LABEL_ERRORS = {"VISION_ERROR", "ROAD_BOUNDARY_ERROR", "LANE_ESTIMATION_ERROR", "OBSTACLE_MISCLASSIFICATION"}
NAVIGATION_ERRORS = {"PATH_DEVIATION", "NAVIGATION_FAILURE", "CONTROL_OSCILLATION", "SLAM_DRIFT", "EKF_INCONSISTENCY", "MAP_INCONSISTENCY", "SYSTEM_LATENCY_ERROR"}

class CorrectionEngine:
    """Select deterministic diagnostics or simulation candidates from confirmed events."""
    def run(self, event: ErrorEvent, *, safety_check: Callable[[dict[str, Any]], bool],
            validate_in_simulation: Callable[[dict[str, Any]], dict[str, Any]],
            compare_with_baseline: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        trace = [{"stage": stage, "status": "pending"} for stage in WORKFLOW]
        trace[0]["status"] = "observed"
        trace[1]["status"] = "detected"
        if event.error_type in HARDWARE_ERRORS:
            action = {"kind": "hardware_diagnostic", "changes_active_policy": False}
        elif event.error_type in LABEL_ERRORS:
            action = {"kind": "verified_label_review", "changes_active_policy": False}
        elif event.error_type in NAVIGATION_ERRORS:
            action = {"kind": "simulation_policy_candidate", "changes_active_policy": False}
        else:
            action = {"kind": "manual_review", "changes_active_policy": False}
        trace[2].update(status="classified", error_type=event.error_type)
        trace[3]["status"] = "event_and_measurements_attached"
        trace[4].update(status="selected", action=action)
        if not safety_check(action):
            trace[5]["status"] = "rejected"
            trace[8]["status"] = "rejected"
            trace[9]["status"] = "rollback_or_no_deployment"
            return {"accepted": False, "action": action, "trace": trace, "deployment": "not_deployed"}
        trace[5]["status"] = "passed"
        if action["kind"] != "simulation_policy_candidate":
            trace[6]["status"] = "not_applicable"
            trace[7]["status"] = "not_applicable"
            trace[8]["status"] = "diagnostic_action_only"
            trace[9]["status"] = "no_policy_deployment"
            return {"accepted": True, "action": action, "trace": trace, "deployment": "not_deployed"}
        validation = validate_in_simulation(action)
        trace[6].update(status="passed" if validation.get("passed") else "failed", result=validation)
        if not validation.get("passed"):
            trace[7]["status"] = "not_run"
            trace[8]["status"] = "rejected"
            trace[9]["status"] = "rollback_or_no_deployment"
            return {"accepted": False, "action": action, "trace": trace, "deployment": "not_deployed"}
        comparison = bool(compare_with_baseline(validation))
        trace[7].update(status="better_or_equal" if comparison else "regressed")
        trace[8]["status"] = "eligible_for_policy_manager_approval" if comparison else "rejected"
        trace[9]["status"] = "awaiting_policy_manager_and_explicit_approval" if comparison else "rollback_or_no_deployment"
        return {"accepted": comparison, "action": action, "trace": trace, "deployment": "not_deployed", "simulation_result": validation}
