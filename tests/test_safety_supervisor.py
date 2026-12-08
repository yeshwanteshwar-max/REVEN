import pytest
from raven_safety.supervisor import CommandProposal, SafetyConfig, SafetyState, SafetySupervisor


@pytest.fixture
def supervisor():
    return SafetySupervisor(SafetyConfig.from_mapping({
        "max_linear_velocity_mps": 0.8, "max_angular_velocity_rad_s": 1.2,
        "min_obstacle_clearance_m": 0.5, "max_localization_std_m": 0.4,
        "max_sensor_age_sec": 0.5, "min_road_confidence": 0.3,
        "cautious_road_confidence": 0.6, "cautious_max_linear_velocity_mps": 0.1,
        "critical_sensors": ["camera", "imu", "wheel_odom"],
        "geofence_polygon_xy_m": [[0, 0], [5, 0], [5, 5], [0, 5]],
    }))


def safe_state(**overrides):
    values = dict(emergency_stop=False, road_confidence=0.9, closest_obstacle_m=2.0,
                  localization_std_m=0.1, pose_xy_m=(2, 2),
                  sensor_ages_sec={"camera": 0.0, "imu": 0.0, "wheel_odom": 0.0})
    values.update(overrides)
    return SafetyState(**values)


def test_safe_command_passes(supervisor):
    result = supervisor.evaluate(CommandProposal(0.4, 0.2, "rl"), safe_state())
    assert result["accepted"] and result["safety_gate_active"]
    assert result["command"]["linear_velocity_mps"] == 0.4


def test_emergency_stop_and_stale_sensor_force_zero(supervisor):
    for state in (safe_state(emergency_stop=True), safe_state(sensor_ages_sec={"camera": 1.0, "imu": 0.0, "wheel_odom": 0.0})):
        result = supervisor.evaluate(CommandProposal(0.4, 0.2), state)
        assert not result["accepted"]
        assert result["command"] == {"linear_velocity_mps": 0.0, "angular_velocity_rad_s": 0.0}


def test_obstacle_localization_geofence_and_command_limits(supervisor):
    scenarios = [safe_state(closest_obstacle_m=0.2), safe_state(localization_std_m=0.8),
                 safe_state(pose_xy_m=(8, 8))]
    commands = [CommandProposal(0.4, 0.2), CommandProposal(0.4, 0.2), CommandProposal(0.9, 0.2)]
    for state, command in zip(scenarios, commands):
        assert not supervisor.evaluate(command, state)["accepted"]


def test_low_confidence_reduces_speed(supervisor):
    result = supervisor.evaluate(CommandProposal(0.5, 0.2), safe_state(road_confidence=0.45))
    assert result["accepted"]
    assert result["command"]["linear_velocity_mps"] == pytest.approx(0.1)
    assert "reduced_speed_low_road_confidence" in result["reasons"]


def test_unknown_profile_fails_closed():
    supervisor = SafetySupervisor(SafetyConfig.from_mapping({}))
    result = supervisor.evaluate(CommandProposal(0.1, 0.0), safe_state())
    assert not result["accepted"]
    assert "safety_profile_incomplete" in result["reasons"]
