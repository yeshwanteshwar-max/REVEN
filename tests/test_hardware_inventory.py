import pytest

from raven_hardware.encoder_interface import EncoderInterface, MockEncoder
from raven_hardware.hardware_health import classify_health
from raven_hardware.imu_interface import IMUInterface, MockIMU
from raven_hardware.interfaces import FixtureExhausted, HardwareNotConfigured
from raven_hardware.ultrasonic_interface import MockUltrasonic, ULTRASONIC_POSITIONS, UltrasonicInterface
from raven_hardware.diagnostics import load_profile, collect_diagnostics


def test_default_profile_keeps_hardware_unknown():
    profile = load_profile("config/hardware_profile.yaml")
    report = collect_diagnostics(profile)
    assert len(report["configured_sensors"]["ultrasonic"]) == 8
    assert all(sensor["health"]["state"] == "UNCONFIGURED" for sensor in report["configured_sensors"]["ultrasonic"].values())
    assert report["configured_sensors"]["imu"]["health"]["state"] == "UNCONFIGURED"
    assert report["configured_sensors"]["encoders"]["health"]["state"] == "UNCONFIGURED"
    assert report["discovery_policy"] == "passive_only_no_sensor_bus_or_serial_queries"


def test_unconfigured_interfaces_do_not_fabricate_measurements():
    for driver in (IMUInterface(), EncoderInterface(), UltrasonicInterface("front_left")):
        assert not driver.connected
        with pytest.raises(HardwareNotConfigured):
            driver.read()


def test_mock_drivers_use_only_explicit_samples():
    imu = MockIMU([{"angular_velocity_rad_s": [0, 0, 0], "linear_acceleration_m_s2": [0, 0, 9.81]}])
    reading = imu.read()
    assert reading["source"] == "mock_fixture"
    assert reading["angular_velocity_rad_s"] == [0, 0, 0]
    with pytest.raises(FixtureExhausted):
        imu.read()
    encoder = MockEncoder([{"left_ticks": 10, "right_ticks": 11}])
    assert encoder.read()["left_ticks"] == 10
    sonar = MockUltrasonic([{"range_m": 0.5, "valid": True}])
    assert sonar.read()["range_m"] == 0.5


def test_ultrasonic_slots_are_named_and_configurable():
    assert len(ULTRASONIC_POSITIONS) == 8
    assert len(set(ULTRASONIC_POSITIONS)) == 8
    with pytest.raises(ValueError):
        UltrasonicInterface("front_center")


def test_health_distinguishes_unknown_timeout_and_failure():
    assert classify_health(configured=False, connected=None)["state"] == "UNCONFIGURED"
    assert classify_health(configured=True, connected=None)["state"] == "UNKNOWN"
    assert classify_health(configured=True, connected=True, timed_out=True)["state"] == "DEGRADED"
    assert classify_health(configured=True, connected=True, valid=False)["state"] == "ERROR"
