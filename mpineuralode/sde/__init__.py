"""Neural SDE extension (JAX/diffrax pipeline).

Optional subpackage: requires the ``sde`` extra (jax, diffrax, equinox,
optax). The deterministic torch pipeline in the parent package is untouched.

Stage 0: Euler–Maruyama solver (diffrax) with a diffusion head g_theta
initialised near zero — reproduces the deterministic baseline in the
low-noise limit.
Stage 1: cfg.sde_loss == "em_nll" replaces pathwise trajectory MSE with the
Euler–Maruyama transition pseudo-likelihood as L_data.
"""
from __future__ import annotations

from mpineuralode.sde.evaluation import evaluate_sde
from mpineuralode.sde.fields import (
    DiffusionHead,
    DriftMLP,
    SDEField,
    drift_from_torch,
    make_sde_field,
)
from mpineuralode.sde.integrate import integrate_ode, integrate_sde
from mpineuralode.sde.losses import (
    continuity_loss,
    data_mse,
    em_nll_loss,
    l1_penalty,
    physics_residual,
)
from mpineuralode.sde.systems import (
    FitzHughNagumoJax,
    Lorenz63Jax,
    LotkaVolterraJax,
    TrueDiagonalSDE,
    make_true_sde,
)
from mpineuralode.sde.training import METHODS_SDE, train_sde

__all__ = [
    "METHODS_SDE",
    "DriftMLP", "DiffusionHead", "SDEField",
    "make_sde_field", "drift_from_torch",
    "integrate_ode", "integrate_sde",
    "data_mse", "em_nll_loss", "physics_residual",
    "continuity_loss", "l1_penalty",
    "train_sde", "evaluate_sde",
    "LotkaVolterraJax", "FitzHughNagumoJax", "Lorenz63Jax",
    "TrueDiagonalSDE", "make_true_sde",
]
