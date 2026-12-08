"""Common explicit hardware states and fixture-only mock base."""
from __future__ import annotations
from collections import deque
from typing import Any, Iterable


class HardwareNotConfigured(RuntimeError):
    pass


class FixtureExhausted(RuntimeError):
    pass


class UnconfiguredInterface:
    def __init__(self, sensor_name: str, profile: dict[str, Any] | None = None):
        self.sensor_name = sensor_name
        self.profile = profile or {}
        self.source = "unconfigured"

    @property
    def connected(self) -> bool:
        return False

    def read(self):
        raise HardwareNotConfigured(f"{self.sensor_name} has no configured hardware driver")


class FixtureReader:
    """Deterministic simulation/mock sample source. It synthesizes no readings."""
    source = "mock_fixture"

    def __init__(self, samples: Iterable[dict[str, Any]]):
        self._samples = deque(dict(sample) for sample in samples)

    def read(self) -> dict[str, Any]:
        if not self._samples:
            raise FixtureExhausted("No explicit mock samples remain")
        sample = self._samples.popleft()
        sample["source"] = self.source
        return sample
