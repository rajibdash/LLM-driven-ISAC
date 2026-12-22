# Author: Rajib Dash
"""Detects regime shifts from receiver telemetry (no ground truth involved)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TELEMETRY = ("paths_found", "los_power_share", "max_doppler_bin", "rms_delay_bin")

# (telemetry field, direction of the shift) -> regime. These are symptoms, not causes: a weak LoS
# share follows from blockage but also from stronger reflections or more users.
_REGIMES = {
    ("max_doppler_bin", 1): "high_mobility",
    ("los_power_share", -1): "weak_los",
    ("paths_found", 1): "dense_users",
    ("rms_delay_bin", 1): "long_delay_spread",
}


@dataclass
class DriftReport:
    regimes: list[str]
    z_scores: dict[str, float]
    telemetry: dict[str, float]

    @property
    def drifted(self) -> bool:
        return bool(self.regimes)


@dataclass
class EnvMonitorAgent:
    """Compares the mean of a telemetry window with nominal statistics.

    The z-score uses the standard error of the window mean, plus a floor of `min_effect`
    nominal standard deviations so that large windows do not flag negligible changes.
    """

    threshold: float = 4.0
    min_effect: float = 0.4
    mean: np.ndarray | None = field(default=None)
    std: np.ndarray | None = field(default=None)

    def fit(self, telemetry: np.ndarray) -> "EnvMonitorAgent":
        self.mean = telemetry.mean(0)
        self.std = np.maximum(telemetry.std(0), 1e-3)
        return self

    def observe(self, telemetry: np.ndarray) -> DriftReport:
        if self.mean is None:
            raise RuntimeError("call fit() with nominal telemetry first")
        window = telemetry.mean(0)
        effect = (window - self.mean) / self.std
        z = effect * np.sqrt(len(telemetry))
        regimes = []
        for (name, sign), regime in _REGIMES.items():
            i = TELEMETRY.index(name)
            if sign * z[i] > self.threshold and sign * effect[i] > self.min_effect:
                regimes.append(regime)
        return DriftReport(regimes, dict(zip(TELEMETRY, map(float, z))),
                           dict(zip(TELEMETRY, map(float, window))))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist()}))

    @classmethod
    def load(cls, path: Path) -> "EnvMonitorAgent":
        raw = json.loads(Path(path).read_text())
        return cls(mean=np.array(raw["mean"]), std=np.array(raw["std"]))
