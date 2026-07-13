"""Ground-truth systems for the Neural-SDE pipeline (pure torch).

Re-exports the deterministic torch systems from ``mpineuralode.systems`` and
adds ``TrueDiagonalSDE`` — a known drift wrapped with a *known* diagonal
diffusion, so it generates data from a genuine stochastic process:

- ``additive``: g(z) = sigma (constant). Ito == Stratonovich (Claim 1), so
  the Heun solver integrates it unbiased. This is the canonical mode.
- ``multiplicative``: g(z) = sigma * |z| (noise vanishes at z=0, keeping
  populations positive), but carries a non-zero Stratonovich->Ito
  correction (Claim 2) — offered, not the default.

This module is pure torch (no jax/diffrax/equinox); the ``*Jax`` names are
back-compat aliases so existing drivers keep importing.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mpineuralode.systems import FitzHughNagumo, Lorenz63, LotkaVolterra

# torch systems; *Jax aliases kept so existing drivers keep working.
LotkaVolterraJax = LotkaVolterra
Lorenz63Jax = Lorenz63
FitzHughNagumoJax = FitzHughNagumo


class TrueDiagonalSDE(nn.Module):
    """A deterministic drift wrapped with a *known* diagonal diffusion, so it
    generates data from a genuine stochastic process.

    - ``additive``: g(z) = sigma (constant). Ito == Stratonovich (Claim 1), so
      the Heun solver integrates it unbiased. This is the canonical mode.
    - ``multiplicative``: g(z) = sigma * |z| (noise vanishes at z=0, keeping
      populations positive), but carries a non-zero Stratonovich->Ito
      correction (Claim 2) — offered, not the default.

    Exposes the same ``f``/``g``/``__call__`` interface the solver and the
    sigma-recovery metric expect, plus ``hamiltonian`` delegated to the drift.
    ``system`` is registered as a submodule so ``.to(device)`` moves it.
    """

    def __init__(self, system, sigma: float = 0.05, mode: str = "additive"):
        super().__init__()
        if mode not in ("additive", "multiplicative"):
            raise ValueError(
                f"unknown noise mode {mode!r}; use additive|multiplicative")
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        self.system = system
        self.sigma = float(sigma)
        self.mode = mode

    @property
    def state_dim(self) -> int:
        return self.system.state_dim

    def f(self, t, z):
        return self.system(t, z)

    def g(self, t, z):
        if self.mode == "additive":
            return torch.full_like(z, self.sigma)
        return self.sigma * z.abs()

    def __call__(self, t, z):
        # bare call == drift, matching SDEField and the deterministic systems
        return self.system(t, z)

    def hamiltonian(self, z):
        return self.system.hamiltonian(z)


def make_true_sde(system, cfg) -> TrueDiagonalSDE:
    """Build the true data-generating SDE from a deterministic system + cfg.

    Callers should only invoke this when ``cfg.sde_true_noise != "none"``.
    """
    return TrueDiagonalSDE(system, sigma=cfg.sde_true_sigma,
                           mode=cfg.sde_true_noise)


__all__ = [
    "LotkaVolterra", "Lorenz63", "FitzHughNagumo",
    "LotkaVolterraJax", "Lorenz63Jax", "FitzHughNagumoJax",
    "TrueDiagonalSDE", "make_true_sde",
]
