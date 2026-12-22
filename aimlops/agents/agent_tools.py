# Author: Rajib Dash
"""PHY tools an agent may call. Guardrails keep every request inside what the PHY supports."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import Environment

# Approximate half-power beamwidth of an n-element half-wavelength ULA is 102/n degrees.
_BEAMWIDTH_ONE_ELEMENT_DEG = 102.0
_MAX_CONTROL_FRACTION = 0.25
_MIN_PILOT_BOOST_DB = 10.0


@dataclass(frozen=True)
class ToolResult:
    tool: str
    accepted: bool
    message: str


class PhyToolbox:
    """Applies validated changes to a copy of the environment."""

    def __init__(self, env: Environment, allowed_waveforms: tuple[str, ...] = ("ofdm", "otfs")):
        self.env = env
        self.allowed_waveforms = allowed_waveforms
        self.tools = {
            "set_beamwidth": self.set_beamwidth,
            "set_pilot_stride": self.set_pilot_stride,
            "set_pilot_boost": self.set_pilot_boost,
            "set_control_ratio": self.set_control_ratio,
            "set_waveform": self.set_waveform,
        }

    def call(self, tool: str, arguments: dict) -> ToolResult:
        if tool not in self.tools:
            return ToolResult(tool, False, f"unknown tool '{tool}'")
        try:
            return self.tools[tool](**arguments)
        except (TypeError, ValueError) as error:  # wrong arguments or an invalid PHY setup
            return ToolResult(tool, False, str(error))

    def _commit(self, tool: str, message: str, **sim) -> ToolResult:
        candidate = self.env.with_sim(**sim)
        candidate.sim_config()  # raises ValueError when the PHY rejects it
        self.env = candidate
        return ToolResult(tool, True, message)

    def set_beamwidth(self, degrees: float) -> ToolResult:
        n_tx = self.env.sim_config().n_tx
        active = min(max(round(_BEAMWIDTH_ONE_ELEMENT_DEG / max(float(degrees), 1.0)), 1), n_tx)
        return self._commit("set_beamwidth", f"{active} of {n_tx} TX elements active",
                            n_tx_active=active)

    def set_pilot_boost(self, db: float) -> ToolResult:
        """OTFS pilot power over a data symbol, clamped to the energy the guard region frees."""
        c = self.env.sim_config()
        if c.waveform != "otfs":
            return ToolResult("set_pilot_boost", False, "only OTFS has an embedded pilot")
        limit = 10 * math.log10((2 * c.max_delay_bin + 1) * c.n_symbols)
        boost = min(max(float(db), _MIN_PILOT_BOOST_DB), limit)
        return self._commit("set_pilot_boost", f"pilot boost {boost:.1f} dB", pilot_boost_db=boost)

    def set_pilot_stride(self, stride: int) -> ToolResult:
        """OFDM comb spacing. Rejected when it would alias the delay range (M / stride too small)."""
        if self.env.sim_config().waveform != "ofdm":
            return ToolResult("set_pilot_stride", False, "only OFDM has a pilot comb")
        return self._commit("set_pilot_stride", f"pilot every {stride} subcarriers",
                            pilot_stride=int(stride))

    def set_control_ratio(self, ratio: float) -> ToolResult:
        """Fraction of OFDM symbols given to control, clamped to [0, 0.25]."""
        if self.env.sim_config().waveform != "ofdm":
            return ToolResult("set_control_ratio", False, "only OFDM has a control region")
        ratio = min(max(float(ratio), 0.0), _MAX_CONTROL_FRACTION)
        symbols = round(ratio * self.env.sim_config().n_symbols)
        return self._commit("set_control_ratio", f"{symbols} control symbols",
                            control_symbols=symbols)

    def set_waveform(self, waveform: str) -> ToolResult:
        if waveform not in self.allowed_waveforms:
            return ToolResult("set_waveform", False,
                              f"'{waveform}' not in allowed waveforms {self.allowed_waveforms}")
        return self._commit("set_waveform", f"waveform {waveform}", waveform=waveform)
