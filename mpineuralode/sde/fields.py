"""JAX/equinox drift and diffusion fields for the Neural SDE extension.

``DriftMLP`` mirrors ``mpineuralode.models.NeuralODEField`` layer-for-layer
(same dims, tanh, clamp(-20, 20) output) so torch checkpoints transfer
via ``drift_from_torch``.
"""
from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def _softplus_inv(x: float) -> float:
    return math.log(math.expm1(x))


class DriftMLP(eqx.Module):
    """f_theta: same architecture as the torch NeuralODEField (clamp mode)."""

    weights: list
    biases: list

    def __init__(self, state_dim: int = 2, hidden: int = 128,
                 layers: int = 4, *, key: jax.Array):
        if layers < 2:
            raise ValueError("layers must be >= 2 (input + output)")
        dims = [state_dim] + [hidden] * (layers - 1) + [state_dim]
        self.weights, self.biases = [], []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            key, sub = jax.random.split(key)
            std = math.sqrt(2.0 / (d_in + d_out))  # xavier normal
            self.weights.append(std * jax.random.normal(sub, (d_out, d_in)))
            self.biases.append(jnp.zeros(d_out))

    def __call__(self, t, y):
        h = y
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = jnp.tanh(h @ w.T + b)
        out = h @ self.weights[-1].T + self.biases[-1]
        return jnp.clip(out, -20.0, 20.0)


class DiffusionHead(eqx.Module):
    """g_theta: state-dependent diagonal diffusion, softplus-positive.

    The final layer is zero-initialised and ``raw_bias`` starts at
    softplus^-1(g0), so g_theta(z) == g_min + g0 everywhere at init —
    the near-deterministic limit stage 0 requires.
    """

    weights: list
    biases: list
    raw_bias: jax.Array
    g_min: float = eqx.field(static=True)

    def __init__(self, state_dim: int = 2, hidden: int = 64,
                 g0: float = 1e-3, g_min: float = 1e-5, *, key: jax.Array):
        if g0 <= 0:
            raise ValueError("g0 must be positive")
        std = math.sqrt(2.0 / (state_dim + hidden))
        self.weights = [std * jax.random.normal(key, (hidden, state_dim)),
                        jnp.zeros((state_dim, hidden))]
        self.biases = [jnp.zeros(hidden), jnp.zeros(state_dim)]
        self.raw_bias = jnp.full((state_dim,), _softplus_inv(g0))
        self.g_min = g_min

    def __call__(self, t, y):
        h = jnp.tanh(y @ self.weights[0].T + self.biases[0])
        raw = h @ self.weights[1].T + self.biases[1]
        return self.g_min + jax.nn.softplus(raw + self.raw_bias)


class SDEField(eqx.Module):
    """dz = f_theta(z) dt + g_theta(z) dW  (diagonal noise)."""

    drift: DriftMLP
    diffusion: DiffusionHead

    def f(self, t, y):
        return self.drift(t, y)

    def g(self, t, y):
        return self.diffusion(t, y)

    def __call__(self, t, y):
        # bare call == drift, so the physics residual sees f_theta
        return self.drift(t, y)


def make_sde_field(state_dim: int, cfg, *, key: jax.Array) -> SDEField:
    k_f, k_g = jax.random.split(key)
    drift = DriftMLP(state_dim, cfg.hidden, cfg.layers, key=k_f)
    diffusion = DiffusionHead(state_dim, cfg.sde_hidden,
                              cfg.sde_g0, cfg.sde_g_min, key=k_g)
    return SDEField(drift, diffusion)


def drift_from_torch(state_dict, state_dim: int = 2, hidden: int = 128,
                     layers: int = 4) -> DriftMLP:
    """Build a DriftMLP carrying the weights of a torch NeuralODEField.

    Both sides use y @ W.T + b with W of shape (out, in), so weights copy
    verbatim from the ``net.{2i}`` Linear entries of the state_dict.
    """
    drift = DriftMLP(state_dim, hidden, layers, key=jax.random.PRNGKey(0))
    ws, bs = [], []
    for i in range(layers):
        ws.append(jnp.asarray(np.asarray(state_dict[f"net.{2 * i}.weight"])))
        bs.append(jnp.asarray(np.asarray(state_dict[f"net.{2 * i}.bias"])))
    return eqx.tree_at(lambda m: (m.weights, m.biases), drift, (ws, bs))
