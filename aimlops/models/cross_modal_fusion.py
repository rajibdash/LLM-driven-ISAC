# Author: Rajib Dash
"""Cross-modal fusion of signal tokens and prompt embeddings (paper Sec. III-C)."""

from __future__ import annotations

import math

import torch
from torch import nn


class CrossModalFusion(nn.Module):
    """Dual-path cross-attention with a gate driven by SNR and task weights, Eq. (13)-(14).

    Eq. (14) concatenates F_enc and P_embed, whose lengths differ. Here the prompt is first
    grounded in the signal by the prompt-to-signal path, then averaged to one context vector
    that is concatenated to every signal token.
    """

    def __init__(self, d_signal: int, d_prompt: int, d_model: int):
        super().__init__()
        self.align_signal = nn.Sequential(nn.Linear(d_signal, d_model), nn.LayerNorm(d_model))
        self.align_prompt = nn.Sequential(nn.LayerNorm(d_prompt), nn.Linear(d_prompt, d_model),
                                          nn.LayerNorm(d_model))
        self.query_sp = nn.Linear(d_model, d_model, bias=False)
        self.key_sp = nn.Linear(d_model, d_model, bias=False)
        self.query_ps = nn.Linear(d_model, d_model, bias=False)
        self.key_ps = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Sequential(nn.Linear(2 * d_model, 2 * d_model), nn.GELU(),
                                 nn.Linear(2 * d_model, d_model))
        self.gate = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, signal: torch.Tensor, prompt: torch.Tensor, snr_db: torch.Tensor,
                task_weights: torch.Tensor) -> torch.Tensor:
        """signal [B, T, ds], prompt [B, L, dp], task_weights [B, 2] -> [B, T, d]."""
        f, p = self.align_signal(signal), self.align_prompt(prompt)
        a_sp = (self.query_sp(f) @ self.key_sp(p).transpose(1, 2) * self.scale).softmax(-1)
        a_ps = (self.query_ps(p) @ self.key_ps(f).transpose(1, 2) * self.scale).softmax(-1)
        context = (p + a_ps @ f).mean(1, keepdim=True).expand_as(f)
        gate = torch.sigmoid(self.gate(torch.cat([snr_db[:, None] / 10.0, task_weights], -1)))
        gate = gate[:, None]
        return gate * (a_sp @ p) + (1 - gate) * self.mlp(torch.cat([f, context], -1))
