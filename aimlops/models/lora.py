# Author: Rajib Dash
"""Low-rank adaptation of frozen linear layers: W' = W + alpha A B (paper Eq. 15)."""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Wraps nn.Linear or the GPT-2 Conv1D layer. The scaling factor is alpha / rank."""

    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        if isinstance(base, nn.Linear):
            d_in, d_out = base.in_features, base.out_features
        else:  # transformers Conv1D stores [in, out]
            d_in, d_out = base.weight.shape
        self.a = nn.Parameter(torch.empty(d_in, rank))
        self.b = nn.Parameter(torch.zeros(rank, d_out))  # zero: starts as the base model
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (x.to(self.a.dtype) @ self.a) @ self.b * self.scale
        base = self.base(x)
        return base + update.to(base.dtype)


# Attention projections by architecture: GPT-2, LLaMA-style models, and the built-in tiny LLM.
LORA_TARGETS = ("c_attn", "q_proj", "v_proj", "qkv")


def add_lora(model: nn.Module, rank: int, alpha: float,
             targets: tuple[str, ...] = LORA_TARGETS) -> int:
    """Freezes `model`, wraps its attention projections in place, returns how many."""
    model.requires_grad_(False)
    matches = [(parent, name, child) for parent in model.modules()
               for name, child in parent.named_children() if name in targets]
    if not matches:
        raise ValueError(f"no layer named any of {targets} to adapt")
    for parent, name, child in matches:
        setattr(parent, name, LoRALinear(child, rank, alpha))
    return len(matches)
