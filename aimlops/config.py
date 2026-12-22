# Author: Rajib Dash
"""YAML configuration for environments and training."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

import isac_physical

_PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Environment:
    """One simulated deployment: PHY parameters plus the context given to the LLM."""

    name: str
    sim: dict
    context: dict = field(default_factory=dict)
    waveforms: tuple[str, ...] = ("ofdm", "otfs")

    def with_sim(self, **overrides) -> "Environment":
        return replace(self, sim={**self.sim, **overrides})

    def sim_config(self) -> isac_physical.SimConfig:
        config = isac_physical.SimConfig()
        for key, value in self.sim.items():
            if not hasattr(config, key):
                raise ValueError(f"environment '{self.name}': unknown sim parameter '{key}'")
            # YAML 1.1 reads "3.5e9" (no sign in the exponent) as text, so convert by type.
            kind = type(getattr(config, key))
            setattr(config, key, kind(value) if kind is float else value)
        config.validate()
        return config


def resolve_config(path: str | Path) -> Path:
    """Finds a config as given, or by name in the repository or installed package."""
    path = Path(path)
    for candidate in (
        path,
        _PACKAGE_DIR.parent / "configs" / path.name,
        _PACKAGE_DIR / "configs" / path.name,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"config not found: {path}")


def load_yaml(path: str | Path) -> dict:
    with open(resolve_config(path), encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_environment(path: str | Path, waveform: str | None = None) -> Environment:
    raw = load_yaml(path)
    env = Environment(raw["name"], raw["sim"], raw.get("context", {}))
    return env.with_sim(waveform=waveform) if waveform else env


def load_scenarios(path: str | Path, waveform: str | None = None) -> list[Environment]:
    """Loads the unseen scenarios that apply to the chosen waveform."""
    path = resolve_config(path)
    raw = load_yaml(path)
    base = load_environment(path.parent / raw["base"], waveform)
    scenarios = [
        Environment(
            item["name"],
            {**base.sim, **item.get("sim", {})},
            {**base.context, **item.get("context", {})},
            tuple(item.get("waveforms", base.waveforms)),
        )
        for item in raw["scenarios"]
    ]
    return [s for s in scenarios if s.sim["waveform"] in s.waveforms]
