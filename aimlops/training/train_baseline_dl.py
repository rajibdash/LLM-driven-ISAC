# Author: Rajib Dash
"""Trains the conventional DL baselines on the same nominal frames as LLM-ISAC."""

from __future__ import annotations

from pathlib import Path

import torch

from ..config import Environment
from ..data import FrameSource, GridSpec
from ..models.baseline_dl_isac import BASELINES
from .common import (TRAIN_SEED, build_model, joint_loss, optimize, pick_device, predict,
                     save_checkpoint)


def run(env: Environment, config: dict, out_dir: Path,
        names: tuple[str, ...] = tuple(BASELINES)) -> dict[str, list[dict]]:
    device, stage, histories = pick_device(), config["baseline"], {}
    source = FrameSource(env)
    for name in names:
        torch.manual_seed(config["seed"])
        model = build_model(name, GridSpec.from_environment(env), config["model"]).to(device)

        def step_loss(step: int):
            batch = source.batch(stage["batch_size"], TRAIN_SEED + step).to(device)
            return joint_loss(predict(model, source, batch), batch, config["loss"])

        histories[name] = optimize(model, step_loss, stage["steps"], stage["lr"], name)
        save_checkpoint(out_dir / f"{name}.pt", model, {"history": histories[name]})
    return histories
