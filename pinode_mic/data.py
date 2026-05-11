from __future__ import annotations

import numpy as np
import torch
from torchdiffeq import odeint

from .config import Config


def integrate(model, z0, times, cfg: Config, train=False):
    """Integrate model; dopri5 with RK4 fallback."""
    rtol = cfg.rtol if train else cfg.rtol_eval
    atol = cfg.atol if train else cfg.atol_eval
    try:
        return odeint(model, z0, times, method="dopri5", rtol=rtol, atol=atol)
    except (AssertionError, RuntimeError):
        return odeint(
            model, z0, times, method="rk4", options={"step_size": cfg.rk4_step}
        )


def make_times(cfg: Config, t_end, device):
    return torch.arange(0, t_end + cfg.dt, cfg.dt, dtype=torch.float32, device=device)


def sample_ics(n, cfg: Config, device):
    return torch.empty(n, 2, device=device).uniform_(cfg.ic_lo, cfg.ic_hi)


def fixed_val_ics(cfg: Config, device):
    g = torch.Generator(device=device).manual_seed(cfg.seed)
    return cfg.ic_lo + (cfg.ic_hi - cfg.ic_lo) * torch.rand(
        cfg.n_val, 2, generator=g, device=device
    )


def hamiltonian(x, y, cfg: Config):
    """Conserved quantity: H = δx - γ ln x + βy - α ln y."""
    x, y = np.clip(x, 1e-10, None), np.clip(y, 1e-10, None)
    return cfg.delta * x - cfg.gamma * np.log(x) + cfg.beta * y - cfg.alpha * np.log(y)
