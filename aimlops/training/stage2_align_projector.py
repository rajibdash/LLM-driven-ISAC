# Author: Rajib Dash
"""Stage 2: aligns signal tokens with the frozen LLM.

Trains the fusion layer, projector, LoRA matrices and task heads. The base LLM never changes.
The pre-trained encoder is fine-tuned too unless `freeze_encoder` is set.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..config import Environment
from ..data import FrameSource, GridSpec
from .common import (TRAIN_SEED, build_model, joint_loss, load_checkpoint, optimize, pick_device,
                     predict, save_checkpoint)


def run(env: Environment, config: dict, out_dir: Path) -> list[dict]:
    torch.manual_seed(config["seed"])
    device, stage = pick_device(), config["stage2"]
    source = FrameSource(env)
    model = build_model("llm_isac", GridSpec.from_environment(env), config["model"])
    encoder_path = out_dir / "dds_encoder.pt"
    if not encoder_path.is_file():
        raise FileNotFoundError(f"{encoder_path} is missing: run stage 1 first (llm-isac pretrain)")
    load_checkpoint(encoder_path, model.encoder)
    model.encoder.requires_grad_(not stage["freeze_encoder"])
    model.to(device)

    def step_loss(step: int):
        batch = source.batch(stage["batch_size"], TRAIN_SEED + step).to(device)
        return joint_loss(predict(model, source, batch), batch, config["loss"])

    history = optimize(model, step_loss, stage["steps"], stage["lr"], "stage2")
    save_checkpoint(out_dir / "llm_isac.pt", model, {"model": config["model"], "history": history})
    return history
