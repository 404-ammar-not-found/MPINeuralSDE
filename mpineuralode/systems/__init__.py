"""Ground-truth dynamical systems."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class DynamicalSystem(nn.Module, ABC):

    @property
    @abstractmethod
    def state_dim(self) -> int:
        ...

    @abstractmethod
    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        ...

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        return torch.full(z.shape[:-1], float("nan"),
                          dtype=z.dtype, device=z.device)


class LotkaVolterra(DynamicalSystem):

    def __init__(self, alpha=1.5, beta=1.0, gamma=3.0, delta=1.0):
        super().__init__()
        for name, val in [("alpha", alpha), ("beta", beta),
                          ("gamma", gamma), ("delta", delta)]:
            self.register_buffer(name, torch.tensor(val, dtype=torch.float32))

    @property
    def state_dim(self) -> int:
        return 2

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        return torch.stack([self.alpha * x - self.beta * x * y,
                            self.delta * x * y - self.gamma * y], dim=-1)

    def hamiltonian(self, z):
        x = z[..., 0].clamp(min=1e-10)
        y = z[..., 1].clamp(min=1e-10)
        return (self.delta * x - self.gamma * torch.log(x)
                + self.beta * y - self.alpha * torch.log(y))

    @property
    def equilibrium(self):
        return float(self.gamma / self.delta), float(self.alpha / self.beta)


class Lorenz63(DynamicalSystem):

    def __init__(self, sigma=10.0, rho=28.0, beta=8.0/3.0):
        super().__init__()
        self.register_buffer("sigma", torch.tensor(sigma, dtype=torch.float32))
        self.register_buffer("rho",   torch.tensor(rho,   dtype=torch.float32))
        self.register_buffer("beta",  torch.tensor(beta,  dtype=torch.float32))

    @property
    def state_dim(self) -> int:
        return 3

    def forward(self, t, z):
        x_, y_, zc = z[..., 0], z[..., 1], z[..., 2]
        return torch.stack([
            self.sigma * (y_ - x_),
            x_ * (self.rho - zc) - y_,
            x_ * y_ - self.beta * zc,
        ], dim=-1)

    @property
    def equilibria(self):
        if self.rho.item() <= 1.0:
            return [(0.0, 0.0, 0.0)]
        s = float(torch.sqrt(self.beta * (self.rho - 1.0)))
        r = float(self.rho.item() - 1.0)
        return [(0.0, 0.0, 0.0), (s, s, r), (-s, -s, r)]


class FitzHughNagumo(DynamicalSystem):

    def __init__(self, a=0.7, b=0.8, epsilon=0.08, i_ext=0.5):
        super().__init__()
        self.register_buffer("a",       torch.tensor(a,       dtype=torch.float32))
        self.register_buffer("b",       torch.tensor(b,       dtype=torch.float32))
        self.register_buffer("epsilon", torch.tensor(epsilon, dtype=torch.float32))
        self.register_buffer("i_ext",   torch.tensor(i_ext,   dtype=torch.float32))

    @property
    def state_dim(self) -> int:
        return 2

    def forward(self, t, z):
        v, w = z[..., 0], z[..., 1]
        return torch.stack([
            v - (v ** 3) / 3.0 - w + self.i_ext,
            self.epsilon * (v + self.a - self.b * w),
        ], dim=-1)


__all__ = ["DynamicalSystem", "LotkaVolterra", "Lorenz63", "FitzHughNagumo"]
