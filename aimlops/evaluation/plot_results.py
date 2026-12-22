# Author: Rajib Dash
"""Figures from a benchmark report: paper Figs. 4-7, rate robustness, and DDS maps."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config import Environment  # noqa: E402
from ..data import FrameSource  # noqa: E402

# Fixed colour, marker and label per method, so a method looks the same in every figure.
STYLE = {
    "llm_isac": ("LLM-ISAC", "#257de0", "o"),
    "conv_joint": ("Joint CNN (ISAC-NET role)", "#f47230", "s"),
    "cnn3d": ("3D-CNN", "#00b894", "^"),
    "conv_comm": ("Comm-only CNN (SG-ODDM role)", "#f2a600", "D"),
    "classical": ("Classical (peak + LMMSE)", "#666666", "x"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SCENARIO_LABELS = {
    "nominal": "Seen\n(nominal)", "paper_unseen": "TDL-B\n20–40 m/s", "v2x_fast": "V2X\n40–50 m/s",
    "blockage_60": "60 %\nblockage", "users_8": "8 users", "combined": "Combined",
    "sub_thz": "140 GHz",
}


def _axes(title: str, ylabel: str, xlabel: str = "", width: float = 6.4):
    fig, ax = plt.subplots(figsize=(width, 4.2), constrained_layout=True)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    return fig, ax


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def _subtitle(report: dict) -> str:
    return f"{report['waveform'].upper()}, {report['llm']} backbone, {report['frames']} frames/point"


def plot_sweep(report: dict, metric: str, title: str, path: Path) -> Path:
    sweep = report["snr_sweep"]
    snrs = [float(s) for s in sweep]
    fig, ax = _axes(f"{title}\n{_subtitle(report)}", title, "SNR (dB)")
    zeros = []
    for name, (label, color, marker) in STYLE.items():
        values = [point[name].get(metric) for point in sweep.values()]
        if values[0] is None:
            continue
        if min(values) <= 0:
            zeros.append(label)
        shown = [v if v > 0 else np.nan for v in values]  # a log axis cannot show zero
        ax.plot(snrs, shown, color=color, marker=marker, markersize=6, linewidth=2, label=label,
                linestyle="--" if name == "classical" else "-")
    ax.set_yscale("log")
    if zeros:
        ax.annotate(f"{', '.join(zeros)}: points with zero error are not drawn", (0.01, 0.01),
                    xycoords="axes fraction", fontsize=7.5, color=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    return _save(fig, path)


def plot_scenarios(report: dict, metric: str, title: str, path: Path) -> Path:
    scenarios = report["scenarios"]
    names = [m for m in STYLE if metric in scenarios[report["seen"]]["methods"][m]]
    fig, ax = _axes(f"{title} at {report['scenario_snr_db']:g} dB, no retraining\n"
                    f"{_subtitle(report)}", title, width=1.9 + 1.25 * len(scenarios))
    width = 0.84 / len(names)
    for i, name in enumerate(names):
        label, color, _ = STYLE[name]
        x = np.arange(len(scenarios)) + (i - (len(names) - 1) / 2) * width
        values = [s["methods"][name][metric] for s in scenarios.values()]
        ax.bar(x, values, width * 0.9, color=color, label=label)
        for xi, value in zip(x, values):
            ax.annotate(f"{value:.2f}", (xi, value), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=6, color=MUTED)
    ax.set_xticks(range(len(scenarios)), [SCENARIO_LABELS.get(s, s) for s in scenarios],
                  fontsize=8)
    ax.margins(y=0.12)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=len(names),
               frameon=False, fontsize=8, labelcolor=INK)
    return _save(fig, path)


def plot_dds_map(env: Environment, path: Path, seed: int = 3) -> Path:
    """Received pilot response of one 10 dB frame, averaged over antennas."""
    source = FrameSource(env.with_sim(snr_min_db=10.0, snr_max_db=10.0))
    c, raw = source.config, source.generator.generate_batch(1, seed)
    lmax, n = c.max_delay_bin, c.n_symbols
    power = (raw["cube"][0] ** 2).sum(0).mean(0)[lmax:2 * lmax + 1]
    fig, ax = _axes(f"Delay-Doppler map, {c.waveform.upper()}, SNR 10 dB",
                    "Bistatic range relative to LoS (km)", "Radial velocity (m/s)")
    dr, dv = c.range_resolution_m / 1e3, c.velocity_resolution_mps
    extent = ((-n / 2 - 0.5) * dv, (n / 2 - 0.5) * dv, -0.5 * dr, (lmax + 0.5) * dr)
    image = ax.imshow(10 * np.log10(power + 1e-3), origin="lower", aspect="auto", cmap="Blues",
                      vmin=0, extent=extent)
    ax.grid(False)
    ax.scatter(raw["doppler_bins"][0] * dv, raw["delay_bins"][0] * dr, s=130, facecolors="none",
               edgecolors="#f47230", linewidths=1.8, label="True targets")
    fig.colorbar(image, ax=ax, label="Power over noise (dB)")
    ax.legend(frameon=True, fontsize=8, loc="upper right")
    return _save(fig, path)


def plot_all(results: Path, nominal: Environment, out_dir: Path) -> list[Path]:
    report = json.loads(Path(results).read_text())
    return [
        plot_sweep(report, "range_nmse", "NMSE of range", out_dir / "fig4_range_nmse.png"),
        plot_sweep(report, "velocity_nmse", "NMSE of velocity", out_dir / "fig5_velocity_nmse.png"),
        plot_sweep(report, "ber", "BER", out_dir / "fig6_ber.png"),
        plot_scenarios(report, "velocity_nmse", "NMSE of velocity",
                       out_dir / "fig7_generalization_velocity.png"),
        plot_scenarios(report, "range_nmse", "NMSE of range",
                       out_dir / "generalization_range.png"),
        plot_scenarios(report, "rate_bit_per_re", "Achievable rate (bit/RE)",
                       out_dir / "rate_robustness.png"),
        plot_dds_map(nominal, out_dir / "dds_map.png"),
    ]
