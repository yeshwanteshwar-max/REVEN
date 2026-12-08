"""Eight profile-driven Range sensor slots with no default readings."""
from __future__ import annotations
from typing import Any
from .interfaces import FixtureReader, UnconfiguredInterface

ULTRASONIC_POSITIONS = ("front_left", "front_center_left", "front_center_right", "front_right", "left_side", "right_side", "rear_left", "rear_right")

class UltrasonicInterface(UnconfiguredInterface):
    def __init__(self, position: str, profile: dict[str, Any] | None = None):
        if position not in ULTRASONIC_POSITIONS:
            raise ValueError(f"Unknown ultrasonic position: {position}")
        super().__init__(f"ultrasonic.{position}", profile)
        self.position = position

class MockUltrasonic(FixtureReader):
    """Fixture source for explicitly supplied sensor_msgs/Range-like samples."""
