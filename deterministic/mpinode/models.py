"""Deterministic-only model: the structured Lotka–Volterra field (UDE oracle)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_SOFTPLUS_INV_ONE = math.log(math.exp(1.0) - 1.0)


class StructuredField(nn.Module):

    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.full((4,), _SOFTPLUS_INV_ONE))

    @property
    def coeffs(self) -> torch.Tensor:
        return F.softplus(self.raw)

    def params_dict(self) -> dict:
        c = self.coeffs.detach()
        return dict(alpha=c[0].item(), beta=c[1].item(),
                    gamma=c[2].item(), delta=c[3].item())

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x, y = z[..., 0], z[..., 1]
        a, b, g, d = self.coeffs
        return torch.stack([a * x - b * x * y,
                            d * x * y - g * y], dim=-1)
