from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LotkaVolterra(nn.Module):
    """Ground-truth LV:  dx = αx - βxy,  dy = δxy - γy."""

    def __init__(self, a, b, g, d):
        super().__init__()
        for n, v in [("a", a), ("b", b), ("g", g), ("d", d)]:
            self.register_buffer(n, torch.tensor(v, dtype=torch.float32))

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        return torch.stack(
            [self.a * x - self.b * x * y, self.d * x * y - self.g * y], dim=-1
        )


class ODEFuncMLP(nn.Module):
    """f_θ(z) — autonomous neural ODE right-hand side."""

    def __init__(self, hidden=64, layers=3):
        super().__init__()
        mods = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(layers - 2):
            mods += [nn.Linear(hidden, hidden), nn.Tanh()]
        mods.append(nn.Linear(hidden, 2))
        self.net = nn.Sequential(*mods)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t, z):
        return self.net(z)


class ODEFuncMLPNegClamp(ODEFuncMLP):
    def forward(self, t, z):
        return torch.clamp(super().forward(t, z), -20.0, 20.0)


class ODEFuncMLPNegSoftplus(ODEFuncMLP):
    def forward(self, t, z):
        r = super().forward(t, z)
        return 18.0 * torch.tanh(r / 18.0)


class ODEFuncMLPNegSquared(ODEFuncMLP):
    def forward(self, t, z):
        r = super().forward(t, z)
        return r * torch.abs(r)


_SP1 = math.log(math.exp(1.0) - 1.0)


class StructuredLV(nn.Module):
    """Parametric LV with 4 learnable coefficients via softplus (positive by construction).
    Initialized at (1,1,1,1); true values are (1.5, 1.0, 3.0, 1.0)."""

    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.full((4,), _SP1))

    @property
    def coeffs(self):
        return F.softplus(self.raw)

    def params_dict(self):
        c = self.coeffs.detach()
        return dict(
            alpha=c[0].item(),
            beta=c[1].item(),
            gamma=c[2].item(),
            delta=c[3].item(),
        )

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        a, b, g, d = self.coeffs
        return torch.stack([a * x - b * x * y, d * x * y - g * y], dim=-1)
