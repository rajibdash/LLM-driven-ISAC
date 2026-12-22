# Author: Rajib Dash
"""Builds the ISAC-specific context prompt (paper Sec. III-B, Fig. 3)."""

from __future__ import annotations

import json
from xml.etree import ElementTree

import numpy as np

from ..config import Environment


def build_context(env: Environment, telemetry: np.ndarray | None = None) -> dict:
    """Collects configured parameters and, if given, measured channel statistics [B, 4].

    Path count, delay and Doppler ranges come from the receiver when telemetry is available,
    otherwise from the configured limits. Ground truth is never used.
    """
    c = env.sim_config()
    delay_bin_ns = 1e9 / (c.n_subcarriers * c.subcarrier_spacing_hz)
    doppler_bin_khz = c.subcarrier_spacing_hz / (c.n_symbols * c.symbol_stride) / 1e3
    if telemetry is not None:
        paths = [int(telemetry[:, 0].min()), int(telemetry[:, 0].max())]
        delay = [float(telemetry[:, 3].min()), float(telemetry[:, 3].max())]
        doppler = [float(telemetry[:, 2].min()), float(telemetry[:, 2].max())]
    else:
        paths, delay, doppler = [1, c.n_users + 1], [0, c.max_delay_bin], [0, c.max_doppler_bin]
    ctx = env.context
    return {
        "signal": {
            "modulation": c.waveform.upper(), "subcarriers": c.n_subcarriers,
            "symbols": c.n_symbols, "qam_order": c.modulation_order,
            "bandwidth_mhz": round(c.n_subcarriers * c.subcarrier_spacing_hz / 1e6, 2),
            "carrier_ghz": round(c.carrier_hz / 1e9, 2),
            "antennas": [c.n_rx, c.n_tx], "spacing": "half-wavelength",
        },
        "channel": {
            "paths": paths,
            "delay_spread_ns": [round(d * delay_bin_ns) for d in delay],
            "doppler_khz": [round(d * doppler_bin_khz, 3) for d in doppler],
        },
        "deployment": {
            "scenario": ctx.get("deployment", "unknown"),
            "building_spacing_m": ctx.get("building_spacing_m", [0, 0]),
            "max_acceleration_mps2": ctx.get("max_acceleration_mps2", 0.0),
            "max_speed_kmh": round(c.max_speed_mps * 3.6, 1),
        },
        "objectives": {"alpha_comm": ctx.get("alpha_comm", 0.5),
                       "alpha_sense": ctx.get("alpha_sense", 0.5)},
    }


def to_text(context: dict) -> str:
    """The structured prompt of Fig. 3."""
    s, c, d, o = (context[k] for k in ("signal", "channel", "deployment", "objectives"))
    return (
        "<Signal Parameters>:\n"
        f"- Modulation: {s['modulation']} with M = {s['subcarriers']} subcarriers, "
        f"N = {s['symbols']} symbols, {s['qam_order']}QAM\n"
        f"- Bandwidth: {s['bandwidth_mhz']} MHz at {s['carrier_ghz']} GHz carrier\n"
        f"- Antenna array: {s['antennas'][0]}x{s['antennas'][1]} ULA with {s['spacing']} spacing\n"
        "<Channel Conditions>:\n"
        f"- Expected paths: {c['paths'][0]} to {c['paths'][1]} (LOS + NLOS reflections)\n"
        f"- Delay spread: {c['delay_spread_ns'][0]} to {c['delay_spread_ns'][1]} ns\n"
        f"- Doppler characteristics: {c['doppler_khz'][0]} to {c['doppler_khz'][1]} kHz\n"
        "<Deployment Conditions>:\n"
        f"- Scenario: {d['scenario']} with {d['building_spacing_m'][0]} to "
        f"{d['building_spacing_m'][1]} m building spacing\n"
        f"- Mobility constraints: a_max = {d['max_acceleration_mps2']} m/s^2, "
        f"v_max = {d['max_speed_kmh']} km/h\n"
        f"<Task Objectives>: Joint optimization with alpha_comm = {o['alpha_comm']}, "
        f"alpha_sense = {o['alpha_sense']} weighting."
    )


def to_json(context: dict) -> str:
    return json.dumps(context, sort_keys=True)


def to_xml(context: dict) -> str:
    root = ElementTree.Element("isac_context")
    for section, values in context.items():
        node = ElementTree.SubElement(root, section)
        for key, value in values.items():
            text = " ".join(map(str, value)) if isinstance(value, list) else str(value)
            ElementTree.SubElement(node, key).text = text
    return ElementTree.tostring(root, encoding="unicode")
