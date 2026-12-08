"""IMU interface types. Real protocol drivers must be selected by configured model."""
from __future__ import annotations
from typing import Any
from .interfaces import FixtureReader, UnconfiguredInterface

class IMUInterface(UnconfiguredInterface):
    def __init__(self, profile: dict[str, Any] | None = None):
        super().__init__("imu", profile)

class MockIMU(FixtureReader):
    """Explicit, deterministic IMU fixture reader for tests/simulation only."""
