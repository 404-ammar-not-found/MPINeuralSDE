"""Torch drift and diffusion fields for the Neural SDE extension.

``DriftMLP`` subclasses ``mpineuralode.models.NeuralODEField`` layer-for-layer
(same dims, tanh, clamp(-20, 20) output, and identical ``net.{2i}`` state_dict
keys) so torch checkpoints transfer verbatim via ``drift_from_torch``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mpineuralode.models import NeuralODEField


def _softplus_inv(x: float) -> float:
    return math.log(math.expm1(x))


def _xavier_normal_(weight: torch.Tensor, generator: torch.Generator) -> None:
    """Reproducible xavier-normal fill using a CPU generator.

    Mirrors ``nn.init.xavier_normal_`` (gain=1) but sources randomness from the
    passed generator so inits are identical across cpu/cuda/mps.  The parameter
    lives on CPU at construction time; we draw on CPU then copy in.
    """
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(weight)
    std = math.sqrt(2.0 / float(fan_in + fan_out))
    with torch.no_grad():
        noise = torch.randn(weight.shape, generator=generator) * std
        weight.copy_(noise.to(weight.device))


class DriftMLP(NeuralODEField):
    """f_theta: NeuralODEField with the ``clamp`` positivity wrapper fixed.

    Same architecture and state_dict keys as the base field, so
    ``drift_from_torch`` loads torch checkpoints verbatim.  ``forward(t, z)``
    (inherited) returns the clamped drift, and the bare call == drift, giving
    the ".f == drift" semantics the physics residual relies on.
    """

    def __init__(self, state_dim: int = 2, hidden: int = 128,
                 layers: int = 4, *, generator: torch.Generator | None = None):
        super().__init__(state_dim=state_dim, hidden=hidden,
                         layers=layers, neg_mode="clamp")
        if generator is not None:
            # Re-seed xavier init reproducibly; iterate in net.modules() order
            # to match NeuralODEField's own init loop.
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    _xavier_normal_(m.weight, generator)
                    with torch.no_grad():
                        m.bias.zero_()


class DiffusionHead(nn.Module):
    """g_theta: state-dependent diagonal diffusion, softplus-positive.

    The final layer is zero-initialised and ``raw_bias`` starts at
    softplus^-1(g0), so g_theta(z) == g_min + g0 everywhere at init —
    the near-deterministic limit stage 0 requires.
    """

    def __init__(self, state_dim: int = 2, hidden: int = 64,
                 g0: float = 1e-3, g_min: float = 1e-5, *,
                 generator: torch.Generator | None = None):
        super().__init__()
        if g0 <= 0:
            raise ValueError("g0 must be positive")
        self.g_min = float(g_min)  # plain float attr, not a parameter

        self.linear0 = nn.Linear(state_dim, hidden)
        self.linear1 = nn.Linear(hidden, state_dim)

        with torch.no_grad():
            if generator is not None:
                _xavier_normal_(self.linear0.weight, generator)
            else:
                nn.init.xavier_normal_(self.linear0.weight)
            self.linear0.bias.zero_()
            self.linear1.weight.zero_()
            self.linear1.bias.zero_()

        self.raw_bias = nn.Parameter(
            torch.full((state_dim,), _softplus_inv(g0)))

    def forward(self, t, y):
        h = torch.tanh(self.linear0(y))
        raw = self.linear1(h) + self.raw_bias
        return self.g_min + F.softplus(raw)


class SDEField(nn.Module):
    """dz = f_theta(z) dt + g_theta(z) dW  (diagonal noise)."""

    def __init__(self, drift: DriftMLP, diffusion: DiffusionHead):
        super().__init__()
        self.drift = drift
        self.diffusion = diffusion

    def f(self, t, y):
        return self.drift(t, y)

    def g(self, t, y):
        return self.diffusion(t, y)

    def forward(self, t, y):
        # bare call == drift, so the physics residual sees f_theta
        return self.drift(t, y)


def make_sde_field(state_dim: int, cfg, *,
                   generator: torch.Generator | None = None) -> SDEField:
    # Threading one generator through both heads mirrors the jax key split:
    # sequential draws advance the generator, so drift and diffusion inits
    # differ yet stay reproducible.
    drift = DriftMLP(state_dim, cfg.hidden, cfg.layers, generator=generator)
    diffusion = DiffusionHead(state_dim, cfg.sde_hidden,
                              cfg.sde_g0, cfg.sde_g_min, generator=generator)
    return SDEField(drift, diffusion)


def drift_from_torch(state_dict, state_dim: int = 2, hidden: int = 128,
                     layers: int = 4, neg_mode: str = "clamp") -> DriftMLP:
    """Build a DriftMLP carrying the weights of a torch NeuralODEField.

    DriftMLP *is* a NeuralODEField, so the ``net.{2i}`` Linear entries copy
    verbatim via ``load_state_dict``.

    DriftMLP hard-codes the ``clamp`` positivity wrapper, so only checkpoints
    trained with ``neg_handling="clamp"`` transfer faithfully; pass the source
    model's mode so a mismatch fails loudly instead of diverging silently.
    """
    if neg_mode != "clamp":
        raise ValueError(
            f"drift_from_torch only mirrors neg_handling='clamp'; got {neg_mode!r} "
            "(sigmoid/squared/none checkpoints would transfer with silently wrong outputs)"
        )
    drift = DriftMLP(state_dim, hidden, layers)
    drift.load_state_dict(state_dict, strict=False)
    return drift


__all__ = [
    "DriftMLP",
    "DiffusionHead",
    "SDEField",
    "make_sde_field",
    "drift_from_torch",
]
