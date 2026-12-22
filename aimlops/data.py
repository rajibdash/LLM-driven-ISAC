# Author: Rajib Dash
"""Batches of simulated frames as tensors, with the normalizations used by every model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

import isac_physical

from .config import Environment

AOA_SCALE = math.pi / 3
GAIN_SCALE_DB = 20.0
TARGET_FIELDS = ("range", "velocity", "aoa", "gain")


@dataclass(frozen=True)
class GridSpec:
    """The sizes a model is built for."""

    n_rx: int
    n_delay: int
    n_doppler: int
    n_targets: int
    max_delay_bin: int
    modulation_order: int

    @classmethod
    def from_environment(cls, env: Environment) -> "GridSpec":
        c = env.sim_config()
        return cls(c.n_rx, c.n_subcarriers, c.n_symbols, c.n_report, c.max_delay_bin,
                   c.modulation_order)


@dataclass
class Batch:
    cube: torch.Tensor  # [B, 2, Nr, M, N], compressed amplitude
    equalized: torch.Tensor  # [B, 2, M, N]
    labels: torch.Tensor  # [B, M, N], -1 outside data
    snr_db: torch.Tensor  # [B]
    targets: dict[str, torch.Tensor]  # normalized, each [B, P]
    raw: dict[str, np.ndarray]

    def to(self, device) -> "Batch":
        return Batch(self.cube.to(device), self.equalized.to(device), self.labels.to(device),
                     self.snr_db.to(device), {k: v.to(device) for k, v in self.targets.items()},
                     self.raw)


def compress(cube: torch.Tensor) -> torch.Tensor:
    """Maps complex amplitude r to log(1 + r), keeping the phase; tames pilot peaks."""
    magnitude = torch.linalg.vector_norm(cube, dim=1, keepdim=True)
    return cube * torch.log1p(magnitude) / magnitude.clamp_min(1e-6)


class FrameSource:
    """Deterministic stream of simulated batches for one environment.

    Range and velocity targets are grid indices divided by `max_delay_bin` and N/2, so a model
    carries over to other numerologies; `to_physical` converts back to metres and m/s.
    """

    def __init__(self, env: Environment):
        self.env = env
        self.config = env.sim_config()
        self.generator = isac_physical.MultiUserDDSGenerator(self.config)

    def batch(self, size: int, seed: int) -> Batch:
        raw = self.generator.generate_batch(size, seed)
        targets = {
            "range": raw["delay_bins"] / self.config.max_delay_bin,
            "velocity": raw["doppler_bins"] / (self.config.n_symbols / 2),
            "aoa": raw["aoa_rad"] / AOA_SCALE,
            "gain": raw["gain_db"] / GAIN_SCALE_DB,
        }
        return Batch(
            compress(torch.from_numpy(raw["cube"])),
            torch.from_numpy(raw["equalized"]),
            torch.from_numpy(raw["labels"]),
            torch.from_numpy(raw["snr_db"]),
            {k: torch.from_numpy(v.astype(np.float32)) for k, v in targets.items()},
            raw,
        )

    def to_physical(self, name: str, value):
        scale = {
            "range": self.config.max_delay_bin * self.config.range_resolution_m,
            "velocity": self.config.n_symbols / 2 * self.config.velocity_resolution_mps,
            "aoa": math.degrees(AOA_SCALE),
            "gain": GAIN_SCALE_DB,
        }[name]
        return value * scale
