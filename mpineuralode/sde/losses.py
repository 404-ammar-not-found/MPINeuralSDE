"""SDE-mode losses.

``em_nll_loss`` is the stage-1 replacement for pathwise trajectory MSE: the
Euler–Maruyama transition pseudo-likelihood, which identifies drift AND
diffusion from the transition statistics of the observed trajectory —
no model rollout is needed for the data term.

The physics residual, continuity, and L1 terms mirror
``mpineuralode.losses`` and apply to the drift unchanged.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def data_mse(pred, true):
    return jnp.mean((pred - true) ** 2)


def em_nll_loss(field, traj, ts, *, var_eps: float = 1e-10):
    """Mean per-transition Gaussian NLL under the Euler–Maruyama scheme.

    traj: observed states, shape (T, ..., d); ts: (T,).
    Transition model: z_{k+1} | z_k ~ N(z_k + f(z_k) dt_k, diag(g(z_k)^2 dt_k)).
    """
    dt = (ts[1:] - ts[:-1]).reshape((-1,) + (1,) * (traj.ndim - 1))
    z, z_next = traj[:-1], traj[1:]
    f = field.f(ts[0], z)   # fields are autonomous; broadcasts over (T-1, ..., d)
    g = field.g(ts[0], z)
    mean = z + f * dt
    var = g ** 2 * dt + var_eps
    nll = 0.5 * ((z_next - mean) ** 2 / var + jnp.log(2.0 * jnp.pi * var))
    return jnp.mean(nll)


def physics_residual(field, f_true, pred_states, true_states,
                     *, n_sample: int, key: jax.Array):
    """Symmetric drift residual: MSE(f_theta, f_true) sampled over both the
    predicted and the ground-truth collocation states (mirrors the torch loss)."""
    t0 = jnp.zeros(())
    k1, k2 = jax.random.split(key)
    loss = jnp.zeros(())
    for states, k in ((pred_states, k1), (true_states, k2)):
        flat = states.reshape(-1, states.shape[-1])
        n = min(n_sample, flat.shape[0])
        idx = jax.random.choice(k, flat.shape[0], shape=(n,), replace=False)
        pts = flat[idx]
        loss = loss + jnp.mean((field(t0, pts) - f_true(t0, pts)) ** 2)
    return loss * 0.5


def continuity_loss(seg_endpoints, seg_true_starts):
    """Ties each segment's predicted endpoint to the true state at the next
    boundary. Both args: lists of (B, d) arrays, aligned so that
    seg_endpoints[k] should equal seg_true_starts[k]."""
    if not seg_endpoints:
        return jnp.zeros(())
    terms = [jnp.mean((e - s) ** 2)
             for e, s in zip(seg_endpoints, seg_true_starts)]
    return sum(terms) / len(terms)


def l1_penalty(field):
    leaves = jax.tree_util.tree_leaves(field)
    return sum(jnp.abs(leaf).sum() for leaf in leaves)
