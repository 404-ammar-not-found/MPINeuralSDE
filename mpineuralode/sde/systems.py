"""JAX mirrors of the ground-truth systems (drift functions f(t, z))."""
from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp


class LotkaVolterraJax(eqx.Module):
    alpha: float = 1.5
    beta: float = 1.0
    gamma: float = 3.0
    delta: float = 1.0

    @property
    def state_dim(self) -> int:
        return 2

    def __call__(self, t, z):
        x, y = z[..., 0], z[..., 1]
        return jnp.stack([self.alpha * x - self.beta * x * y,
                          self.delta * x * y - self.gamma * y], axis=-1)

    def hamiltonian(self, z):
        x = jnp.clip(z[..., 0], min=1e-10)
        y = jnp.clip(z[..., 1], min=1e-10)
        return (self.delta * x - self.gamma * jnp.log(x)
                + self.beta * y - self.alpha * jnp.log(y))


class FitzHughNagumoJax(eqx.Module):
    a: float = 0.7
    b: float = 0.8
    epsilon: float = 0.08
    i_ext: float = 0.5

    @property
    def state_dim(self) -> int:
        return 2

    def __call__(self, t, z):
        v, w = z[..., 0], z[..., 1]
        return jnp.stack([v - (v ** 3) / 3.0 - w + self.i_ext,
                          self.epsilon * (v + self.a - self.b * w)], axis=-1)

    def hamiltonian(self, z):
        return jnp.full(z.shape[:-1], jnp.nan)


class Lorenz63Jax(eqx.Module):
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0

    @property
    def state_dim(self) -> int:
        return 3

    def __call__(self, t, z):
        x, y, zc = z[..., 0], z[..., 1], z[..., 2]
        return jnp.stack([self.sigma * (y - x),
                          x * (self.rho - zc) - y,
                          x * y - self.beta * zc], axis=-1)

    def hamiltonian(self, z):
        return jnp.full(z.shape[:-1], jnp.nan)


class TrueDiagonalSDE(eqx.Module):
    """A deterministic drift wrapped with a *known* diagonal diffusion, so it
    generates data from a genuine stochastic process.

    - ``additive``: g(z) = sigma (constant). Ito == Stratonovich (Claim 1), so
      the Heun solver integrates it unbiased. This is the canonical mode.
    - ``multiplicative``: g(z) = sigma * |z| (noise vanishes at z=0, keeping
      populations positive), but carries a non-zero Stratonovich->Ito
      correction (Claim 2) — offered, not the default.

    Exposes the same ``f``/``g``/``__call__`` interface the solver and the
    sigma-recovery metric expect, plus ``hamiltonian`` delegated to the drift.
    """

    system: eqx.Module
    sigma: float = eqx.field(static=True)
    mode: str = eqx.field(static=True)

    def __init__(self, system, sigma: float = 0.05, mode: str = "additive"):
        if mode not in ("additive", "multiplicative"):
            raise ValueError(
                f"unknown noise mode {mode!r}; use additive|multiplicative")
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        self.system = system
        self.sigma = sigma
        self.mode = mode

    @property
    def state_dim(self) -> int:
        return self.system.state_dim

    def f(self, t, z):
        return self.system(t, z)

    def g(self, t, z):
        if self.mode == "additive":
            return jnp.full(jnp.shape(z), self.sigma, dtype=jnp.asarray(z).dtype)
        return self.sigma * jnp.abs(z)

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


__all__ = ["LotkaVolterraJax", "FitzHughNagumoJax", "Lorenz63Jax",
           "TrueDiagonalSDE", "make_true_sde"]
