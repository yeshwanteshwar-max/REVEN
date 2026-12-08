"""Wheel encoder interface types; counts/geometry require a selected device model."""
from __future__ import annotations
from typing import Any
from .interfaces import FixtureReader, UnconfiguredInterface

class EncoderInterface(UnconfiguredInterface):
    def __init__(self, profile: dict[str, Any] | None = None):
        super().__init__("wheel_encoders", profile)

class MockEncoder(FixtureReader):
    """Explicit, deterministic encoder fixture reader for tests/simulation only."""
