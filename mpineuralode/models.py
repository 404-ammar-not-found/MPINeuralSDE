"""Neural ODE field, positivity wrapper, structured Lotka–Volterra field."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_SOFTPLUS_INV_ONE = math.log(math.exp(1.0) - 1.0)


class NeuralODEField(nn.Module):

    def __init__(
        self,
        state_dim: int = 2,
        hidden:    int = 128,
        layers:    int = 4,
        neg_mode:  str = "clamp",
    ):
        super().__init__()
        if layers < 2:
            raise ValueError("layers must be >= 2 (input + output)")
        if neg_mode not in PositivityWrapper.MODES:
            raise ValueError(f"unknown neg_mode: {neg_mode!r}")

        self.state_dim = state_dim
        self.hidden, self.layers = hidden, layers
        self.neg_mode = neg_mode

        mods: list[nn.Module] = [nn.Linear(state_dim, hidden), nn.Tanh()]
        for _ in range(layers - 2):
            mods += [nn.Linear(hidden, hidden), nn.Tanh()]
        mods.append(nn.Linear(hidden, state_dim))
        self.net = nn.Sequential(*mods)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        self._wrapper = PositivityWrapper(neg_mode)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self._wrapper(self.net(z))


class PositivityWrapper(nn.Module):

    MODES = ("none", "sigmoid", "squared", "clamp")

    def __init__(self, mode: str = "clamp"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown mode: {mode!r}")
        self.mode = mode

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return r
        if self.mode == "sigmoid":
            return 18.0 * torch.tanh(r / 18.0)
        if self.mode == "squared":
            return r * r.abs()
        return torch.clamp(r, -20.0, 20.0)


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
