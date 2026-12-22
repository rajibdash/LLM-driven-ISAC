# Author: Rajib Dash
"""Task output layers shared by LLM-ISAC and the baselines (paper Eq. 16-17)."""

from __future__ import annotations

import torch
from torch import nn

import isac_physical

from ..data import TARGET_FIELDS, GridSpec


class SensingHead(nn.Module):
    """Regresses normalized range, velocity, AoA and gain per target from T token features."""

    def __init__(self, d_in: int, n_tokens: int, n_targets: int, d_token: int = 32,
                 d_hidden: int = 256):
        super().__init__()
        self.reduce = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_token), nn.GELU())
        self.mlps = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(d_token * n_tokens, d_hidden), nn.GELU(),
                                nn.Linear(d_hidden, n_targets))
            for name in TARGET_FIELDS
        })

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        flat = self.reduce(tokens).flatten(1)
        return {name: mlp(flat) for name, mlp in self.mlps.items()}


class SymbolHead(nn.Module):
    """Symbol classifier on top of the C++ LMMSE equalizer.

    The network predicts a per-cell correction and a confidence; logits are scaled negative
    distances to the constellation. At initialization decisions equal the LMMSE decisions.
    """

    def __init__(self, d_in: int, grid: tuple[int, int], patch: tuple[int, int], order: int,
                 d_token: int = 16, d_hidden: int = 48):
        super().__init__()
        self.grid, self.patch = grid, patch
        self.reduce = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_token), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(d_token + 3, d_hidden), nn.GELU(),
                                 nn.Linear(d_hidden, 3))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        points = torch.from_numpy(isac_physical.constellation(order))
        self.register_buffer("points", torch.stack([points.real, points.imag], -1).float(),
                             persistent=False)

    def forward(self, tokens: torch.Tensor, equalized: torch.Tensor,
                snr_db: torch.Tensor) -> torch.Tensor:
        """Returns logits [B, M, N, order]."""
        b, m, n = equalized.shape[0], *equalized.shape[2:]
        context = self.reduce(tokens).view(b, *self.grid, -1)
        context = context.repeat_interleave(self.patch[0], 1).repeat_interleave(self.patch[1], 2)
        x = equalized.permute(0, 2, 3, 1)
        snr = (snr_db / 10.0).view(b, 1, 1, 1).expand(b, m, n, 1)
        delta = self.mlp(torch.cat([context, x, snr], -1))
        x = x + delta[..., :2]
        distance = (x[..., None, :] - self.points).square().sum(-1)
        precision = torch.exp(delta[..., 2:] + 0.23 * snr_db.view(b, 1, 1, 1))
        return -precision * distance


def build_heads(d_in: int, grid: tuple[int, int], patch: tuple[int, int], spec: GridSpec,
                sensing: bool = True, comm: bool = True) -> nn.ModuleDict:
    heads = nn.ModuleDict()
    if sensing:
        heads["sensing"] = SensingHead(d_in, grid[0] * grid[1], spec.n_targets)
    if comm:
        heads["comm"] = SymbolHead(d_in, grid, patch, spec.modulation_order)
    return heads


def apply_heads(heads: nn.ModuleDict, tokens: torch.Tensor, equalized: torch.Tensor,
                snr_db: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {}
    if "sensing" in heads:
        out.update(heads["sensing"](tokens))
    if "comm" in heads:
        out["logits"] = heads["comm"](tokens, equalized, snr_db)
    return out
