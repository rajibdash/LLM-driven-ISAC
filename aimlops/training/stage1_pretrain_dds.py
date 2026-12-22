# Author: Rajib Dash
"""Stage 1: self-supervised pre-training of the DDS encoder by masked reconstruction."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ..config import Environment
from ..data import FrameSource, GridSpec
from ..models.dds_transformer import DDSTransformer
from .common import PRETRAIN_SEED, optimize, pick_device, save_checkpoint


class MaskedDDS(nn.Module):
    def __init__(self, encoder: DDSTransformer):
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.Linear(encoder.d_model, 2 * encoder.patch[0] * encoder.patch[1])

    def forward(self, cube: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        """Mean squared error on masked patches. Masks are drawn per antenna."""
        b, _, n_rx = cube.shape[:3]
        mask = torch.rand(b, n_rx, self.encoder.n_tokens, device=cube.device) < mask_ratio
        error = (self.decoder(self.encoder(cube, mask)) - self.encoder.patchify(cube)).square()
        return (error.mean(-1) * mask).sum() / mask.sum().clamp_min(1)


def run(env: Environment, config: dict, out_dir: Path) -> list[dict]:
    torch.manual_seed(config["seed"])
    device, stage, m = pick_device(), config["stage1"], config["model"]
    source = FrameSource(env)
    encoder = DDSTransformer(GridSpec.from_environment(env), m["d_model"], m["n_heads"],
                             m["n_blocks"], tuple(m["patch"]))
    model = MaskedDDS(encoder).to(device)

    def step_loss(step: int):
        batch = source.batch(stage["batch_size"], PRETRAIN_SEED + step).to(device)
        loss = model(batch.cube, stage["mask_ratio"])
        return loss, {"mse": float(loss.detach())}

    history = optimize(model, step_loss, stage["steps"], stage["lr"], "stage1")
    save_checkpoint(out_dir / "dds_encoder.pt", encoder, {"history": history})
    return history
