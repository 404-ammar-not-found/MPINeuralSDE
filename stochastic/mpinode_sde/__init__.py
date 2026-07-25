"""Neural SDE extension (pure PyTorch pipeline).

A torch-native re-implementation of the Neural SDE experiment (formerly a
JAX/diffrax pipeline). It has no jax dependency and runs on cpu, cuda and mps
via the ``device`` argument of ``train_sde``/``evaluate_sde``.

Model: ``SDEField = DriftMLP + DiffusionHead``. ``DriftMLP`` subclasses the base
``NeuralODEField`` (clamp mode) so torch checkpoints transfer verbatim via
``drift_from_torch``; ``DiffusionHead`` is softplus-positive diagonal noise,
zero-init final layer so ``g_theta == g_min + sde_g0`` at init (low-noise limit).

Solver: ``integrate_sde`` is a hand-written fixed-step Euler-Maruyama / Heun
integrator (``cfg.sde_solver``). Heun reads the noise as Stratonovich and its
order-2 drift accuracy lets the ``g -> 0`` limit reproduce the dopri5 ODE.

Loss: ``cfg.sde_loss="em_nll"`` uses the Euler-Maruyama transition pseudo-NLL
(identifies drift AND diffusion from transition statistics); ``"mse"`` keeps
pathwise MSE. Physics residual (drift-only, symmetric), MIC continuity and L1
mirror the torch losses.
"""
from __future__ import annotations

from mpinode_sde.baselines import BASELINES, DeepEnsemble, score_predictor
from mpinode_sde.device import enable_tf32, maybe_compile, resolve_device
from mpinode_sde.evaluation import evaluate_sde
from mpinode_sde.fields import (
    DiffusionHead,
    DriftMLP,
    SDEField,
    drift_from_torch,
    make_sde_field,
)
from mpinode_sde.integrate import integrate_ode, integrate_sde
from mpinode_sde.losses import (
    continuity_loss,
    data_mse,
    em_nll_loss,
    l1_penalty,
    physics_residual,
)
from mpinode_sde.systems import (
    FitzHughNagumo,
    FitzHughNagumoJax,
    Lorenz63,
    Lorenz63Jax,
    LotkaVolterra,
    LotkaVolterraJax,
    TrueDiagonalSDE,
    make_true_sde,
)
from mpinode_sde.training import METHODS_SDE, train_sde

__all__ = [
    "METHODS_SDE",
    "resolve_device", "enable_tf32", "maybe_compile",
    "BASELINES", "DeepEnsemble", "score_predictor",
    "DriftMLP", "DiffusionHead", "SDEField",
    "make_sde_field", "drift_from_torch",
    "integrate_ode", "integrate_sde",
    "data_mse", "em_nll_loss", "physics_residual",
    "continuity_loss", "l1_penalty",
    "train_sde", "evaluate_sde",
    "LotkaVolterra", "Lorenz63", "FitzHughNagumo",
    "LotkaVolterraJax", "Lorenz63Jax", "FitzHughNagumoJax",
    "TrueDiagonalSDE", "make_true_sde",
]
