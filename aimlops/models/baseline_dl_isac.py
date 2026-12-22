# Author: Rajib Dash
"""Conventional deep-learning baselines trained on the nominal environment only.

These are compact re-implementations in the spirit of the methods the paper compares with,
not the original authors' networks:

* CNN3D     - sensing only, after the 3D-CNN of [9]
* ConvJoint - joint sensing and communication, taking the role of ISAC-NET [12]
* ConvComm  - communication only, taking the role of SG-ODDM [10]; it is not a GAN
"""

from __future__ import annotations

import torch
from torch import nn

from ..data import GridSpec
from .heads import apply_heads, build_heads

PATCH = (8, 8)


class _Residual(nn.Module):
    def __init__(self, conv, norm, channels: int):
        super().__init__()
        self.body = nn.Sequential(conv(channels, channels, 3, padding=1), norm(8, channels),
                                  nn.GELU(), conv(channels, channels, 3, padding=1),
                                  norm(8, channels))

    def forward(self, x):
        return nn.functional.gelu(x + self.body(x))


def _grid(spec: GridSpec) -> tuple[int, int]:
    if spec.n_delay % PATCH[0] or spec.n_doppler % PATCH[1]:
        raise ValueError("grid dimensions must be multiples of 8")
    return spec.n_delay // PATCH[0], spec.n_doppler // PATCH[1]


class CNN3D(nn.Module):
    sensing, comm = True, False

    def __init__(self, spec: GridSpec, width: int = 32):
        super().__init__()
        layers, channels = [], 2
        for out in (width, 2 * width, 2 * width):
            layers += [nn.Conv3d(channels, out, 3, stride=(1, 2, 2), padding=1),
                       nn.GroupNorm(8, out), nn.GELU()]
            channels = out
        self.trunk = nn.Sequential(*layers, _Residual(nn.Conv3d, nn.GroupNorm, channels))
        self.heads = build_heads(channels * spec.n_rx, _grid(spec), PATCH, spec, comm=False)

    def forward(self, cube, equalized, snr_db, prompt=None, task_weights=None):
        tokens = self.trunk(cube).flatten(1, 2).flatten(2).transpose(1, 2)
        return apply_heads(self.heads, tokens, equalized, snr_db)


class _Conv2dModel(nn.Module):
    def __init__(self, spec: GridSpec, width: int, blocks: int):
        super().__init__()
        layers, channels = [], 2 * spec.n_rx + 2
        for out in (width, 2 * width, 2 * width):
            layers += [nn.Conv2d(channels, out, 3, stride=2, padding=1), nn.GroupNorm(8, out),
                       nn.GELU()]
            channels = out
        layers += [_Residual(nn.Conv2d, nn.GroupNorm, channels) for _ in range(blocks)]
        self.trunk = nn.Sequential(*layers)
        self.heads = build_heads(channels, _grid(spec), PATCH, spec, self.sensing, self.comm)

    def forward(self, cube, equalized, snr_db, prompt=None, task_weights=None):
        tokens = self.trunk(torch.cat([cube.flatten(1, 2), equalized], 1))
        return apply_heads(self.heads, tokens.flatten(2).transpose(1, 2), equalized, snr_db)


class ConvJoint(_Conv2dModel):
    sensing, comm = True, True

    def __init__(self, spec: GridSpec, width: int = 64):
        super().__init__(spec, width, blocks=2)


class ConvComm(_Conv2dModel):
    sensing, comm = False, True

    def __init__(self, spec: GridSpec, width: int = 32):
        super().__init__(spec, width, blocks=1)


BASELINES = {"cnn3d": CNN3D, "conv_joint": ConvJoint, "conv_comm": ConvComm}
