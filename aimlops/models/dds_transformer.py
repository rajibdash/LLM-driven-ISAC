# Author: Rajib Dash
"""Delay-Doppler-spatial signal encoder (paper Sec. III-A)."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..data import GridSpec


class DelayDopplerAttention(nn.Module):
    """Eq. (8)-(9): attention over delay-Doppler patches with a learned bias B_dd.

    The bias depends on the relative (delay, Doppler) offset between two patches.
    """

    def __init__(self, d_model: int, n_heads: int, grid: tuple[int, int]):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        rows, cols = grid
        self.bias = nn.Parameter(torch.zeros(n_heads, (2 * rows - 1) * (2 * cols - 1)))
        r = torch.arange(rows).repeat_interleave(cols)
        c = torch.arange(cols).repeat(rows)
        index = (r[:, None] - r[None] + rows - 1) * (2 * cols - 1) + (c[:, None] - c[None] + cols - 1)
        self.register_buffer("bias_index", index, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, d]
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2) + self.bias[:, self.bias_index]) / math.sqrt(self.d_head)
        return self.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d))


class SpatialAttention(nn.Module):
    """Eq. (10)-(11): attention across RX antennas with a log-distance bias.

    D_ij = (1 + |i - j|)^(-gamma), with spacing in half wavelengths and learned gamma per head.
    """

    def __init__(self, d_model: int, n_heads: int, n_rx: int):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.gamma = nn.Parameter(torch.ones(n_heads))
        position = torch.arange(n_rx, dtype=torch.float32)
        self.register_buffer("log_distance", torch.log1p((position[:, None] - position[None]).abs()),
                             persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, Nr, d]
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        log_d = -self.gamma[:, None, None] * self.log_distance
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head) + log_d
        return self.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(b, n, d))


class DDSBlock(nn.Module):
    """Delay-Doppler attention, then spatial attention, then a feed-forward layer.

    Normalization, residuals and the feed-forward layer are the usual transformer additions
    that make the paper's cascade trainable when stacked.
    """

    def __init__(self, d_model: int, n_heads: int, grid: tuple[int, int], n_rx: int):
        super().__init__()
        self.norm_dd, self.norm_s, self.norm_ff = (nn.LayerNorm(d_model) for _ in range(3))
        self.delay_doppler = DelayDopplerAttention(d_model, n_heads, grid)
        self.spatial = SpatialAttention(d_model, n_heads, n_rx)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(),
                                nn.Linear(2 * d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, Nr, T, d]
        b, n, t, d = x.shape
        x = x + self.delay_doppler(self.norm_dd(x).reshape(b * n, t, d)).view(b, n, t, d)
        by_patch = self.norm_s(x).transpose(1, 2).reshape(b * t, n, d)
        x = x + self.spatial(by_patch).view(b, t, n, d).transpose(1, 2)
        return x + self.ff(self.norm_ff(x))


class DDSTransformer(nn.Module):
    """Encodes a cube [B, 2, Nr, M, N] into antenna-resolved patch tokens [B, Nr, T, d].

    The paper lets every delay-Doppler cell attend to every other; patches keep that affordable.
    """

    def __init__(self, spec: GridSpec, d_model: int = 128, n_heads: int = 4, n_blocks: int = 2,
                 patch: tuple[int, int] = (8, 8)):
        super().__init__()
        if spec.n_delay % patch[0] or spec.n_doppler % patch[1]:
            raise ValueError(f"patch {patch} does not tile a {spec.n_delay}x{spec.n_doppler} grid")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.patch = tuple(patch)
        self.grid = (spec.n_delay // patch[0], spec.n_doppler // patch[1])
        self.n_tokens = self.grid[0] * self.grid[1]
        self.d_model = d_model
        self.embed = nn.Conv3d(2, d_model, (1, *patch), (1, *patch))
        self.position = nn.Parameter(0.02 * torch.randn(1, 1, self.n_tokens, d_model))
        self.antenna = nn.Parameter(0.02 * torch.randn(1, spec.n_rx, 1, d_model))
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        self.blocks = nn.ModuleList(
            DDSBlock(d_model, n_heads, self.grid, spec.n_rx) for _ in range(n_blocks))
        self.norm = nn.LayerNorm(d_model)  # Eq. (12)

    def forward(self, cube: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """`mask` [B, Nr, T] marks patches hidden from the encoder (stage-1 pre-training)."""
        x = self.embed(cube).flatten(3).permute(0, 2, 3, 1)
        if mask is not None:
            x = torch.where(mask[..., None], self.mask_token.to(x.dtype), x)
        x = x + self.position + self.antenna
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def patchify(self, cube: torch.Tensor) -> torch.Tensor:
        """Raw patch contents [B, Nr, T, 2 * patch cells], the reconstruction target."""
        b, _, n, _, _ = cube.shape
        (rows, cols), (pr, pc) = self.grid, self.patch
        x = cube.view(b, 2, n, rows, pr, cols, pc).permute(0, 2, 3, 5, 1, 4, 6)
        return x.reshape(b, n, rows * cols, 2 * pr * pc)
