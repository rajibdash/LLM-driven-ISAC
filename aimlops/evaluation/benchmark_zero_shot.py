# Author: Rajib Dash
"""Evaluates every method on nominal and unseen environments without any retraining."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import isac_physical

from ..agents.env_monitor_agent import EnvMonitorAgent
from ..agents.prompt_constructor import build_context
from ..agents.semantic_isac_agent import SemanticISACAgent
from ..config import Environment
from ..data import TARGET_FIELDS, FrameSource, GridSpec
from ..metrics import achievable_rate, count_bit_errors, nmse, rmse
from ..models.baseline_dl_isac import BASELINES
from ..training.common import EVAL_SEED, build_model, load_checkpoint, pick_device, predict

CLASSICAL = "classical"  # pilot peak detector + LMMSE equalizer from the C++ engine
MONITOR_WINDOW = 64


def load_models(spec: GridSpec, config: dict, checkpoint_dir: Path) -> dict[str, torch.nn.Module]:
    models = {}
    for name in ("llm_isac", *BASELINES):
        path = checkpoint_dir / f"{name}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: train first (llm-isac align / baseline)")
        model = build_model(name, spec, config["model"])
        load_checkpoint(path, model)
        models[name] = model.to(pick_device()).eval()
    return models


class _Score:
    """Accumulates one method's predictions over an environment."""

    def __init__(self):
        self.estimates = {name: [] for name in TARGET_FIELDS}
        self.bit_errors = self.bits = 0

    def summary(self, source: FrameSource, truth: dict[str, np.ndarray],
                data_fraction: float) -> dict:
        out = {}
        for name, chunks in self.estimates.items():
            if not chunks:
                continue
            estimate = source.to_physical(name, np.concatenate(chunks))
            reference = source.to_physical(name, truth[name])
            out[f"{name}_rmse"] = rmse(estimate, reference)
            if name in ("range", "velocity"):
                out[f"{name}_nmse"] = nmse(estimate, reference)
        if self.bits:
            ber = self.bit_errors / self.bits
            out["ber"] = ber
            out["rate_bit_per_re"] = achievable_rate(ber, source.config.modulation_order,
                                                     data_fraction)
        return out


@torch.no_grad()
def evaluate(env: Environment, models: dict[str, torch.nn.Module], frames: int, batch_size: int,
             seed: int = EVAL_SEED) -> dict[str, dict]:
    """Scores all models and the classical receiver on the same frames."""
    source, device = FrameSource(env), pick_device()
    order = source.config.modulation_order
    c = torch.from_numpy(isac_physical.constellation(order))
    points = torch.stack([c.real, c.imag], -1).float().to(device)
    scores = {name: _Score() for name in (CLASSICAL, *models)}
    truth: dict[str, list] = {name: [] for name in TARGET_FIELDS}
    data_cells = cells = 0
    for index in range(-(-frames // batch_size)):
        batch = source.batch(batch_size, seed + index)
        data_cells += int((batch.labels >= 0).sum())
        cells += batch.labels.numel()
        for name in TARGET_FIELDS:
            truth[name].append(batch.targets[name].numpy())

        classical = scores[CLASSICAL]
        classical.estimates["range"].append(
            batch.raw["est_delay_bins"] / source.config.max_delay_bin)
        classical.estimates["velocity"].append(
            batch.raw["est_doppler_bins"] / (source.config.n_symbols / 2))
        batch = batch.to(device)
        x = batch.equalized.permute(0, 2, 3, 1)[..., None, :]
        decided = (x - points).square().sum(-1).argmin(-1)
        errors, bits = count_bit_errors(decided, batch.labels, order)
        classical.bit_errors += errors
        classical.bits += bits

        for name, model in models.items():
            out, score = predict(model, source, batch), scores[name]
            for field in TARGET_FIELDS:
                if field in out:
                    score.estimates[field].append(out[field].cpu().numpy())
            if "logits" in out:
                errors, bits = count_bit_errors(out["logits"].argmax(-1), batch.labels, order)
                score.bit_errors += errors
                score.bits += bits
    joined = {name: np.concatenate(chunks) for name, chunks in truth.items()}
    return {name: score.summary(source, joined, data_cells / cells)
            for name, score in scores.items()}


def run(nominal: Environment, scenarios: list[Environment], config: dict, checkpoint_dir: Path,
        output: Path, agent: SemanticISACAgent | None = None) -> dict:
    """Runs the SNR sweep, the unseen scenarios and the agent loop; writes a JSON report."""
    e = config["eval"]
    models = load_models(GridSpec.from_environment(nominal), config, checkpoint_dir)
    waveform = nominal.sim["waveform"]
    # The models are waveform-specific, so the agent may not switch waveform here.
    agent = agent or SemanticISACAgent()
    agent.allowed_waveforms = (waveform,)

    def score(env: Environment) -> dict:
        return evaluate(env, models, e["frames"], e["batch_size"])

    sweep = {}
    for snr in e["snr_db"]:
        sweep[str(snr)] = score(nominal.with_sim(snr_min_db=float(snr), snr_max_db=float(snr)))
        print(f"[eval {waveform}] SNR {snr} dB done", flush=True)

    at_snr = {"snr_min_db": e["scenario_snr_db"], "snr_max_db": e["scenario_snr_db"]}
    seen = nominal.with_sim(**at_snr)
    monitor = EnvMonitorAgent().fit(
        FrameSource(seen).batch(512, EVAL_SEED + 50_000_000).raw["telemetry"])
    monitor.save(checkpoint_dir / "monitor.json")
    results = {}
    for env in (seen, *(s.with_sim(**at_snr) for s in scenarios)):
        telemetry = FrameSource(env).batch(MONITOR_WINDOW, EVAL_SEED + 60_000_000).raw["telemetry"]
        report = monitor.observe(telemetry)
        outcome = agent.act(env, build_context(env, telemetry), report)
        entry = {
            "methods": score(env),
            "regimes": report.regimes,
            "agent": {"source": outcome.source, "decision": outcome.decision,
                      "results": [vars(r) for r in outcome.results]},
        }
        if outcome.env != env:
            entry["methods_after_agent"] = score(outcome.env)
        results[env.name] = entry
        print(f"[eval {waveform}] {env.name}: regimes {report.regimes}", flush=True)

    report = {"waveform": waveform, "llm": config["model"]["llm"], "frames": e["frames"],
              "scenario_snr_db": e["scenario_snr_db"], "seen": nominal.name,
              "snr_sweep": sweep, "scenarios": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    return report
