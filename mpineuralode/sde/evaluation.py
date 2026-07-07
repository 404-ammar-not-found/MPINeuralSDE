"""Stochastic evaluation for SDE models, mirroring mpineuralode.evaluation.

A stochastic model cannot be scored by pathwise MSE of one sample against the
deterministic ODE — that measures irreducible noise, not model error (see
docs/sde_stochastic_math.md, Claim 3/4). Instead we compare **Monte-Carlo mean
paths**: the model is rolled out for ``cfg.sde_n_paths`` independent sample
paths per IC, and the ensemble mean is compared against the ensemble mean of
the *reference* process (the true SDE when ``cfg.sde_true_noise != "none"``,
otherwise the deterministic ODE).

Reported scalars:
  in_mse, oos_mse, long_mse  mean-path MSE (ensemble mean vs reference mean)
  ham_drift                  expected relative Hamiltonian drift over paths
  sigma_rel, sigma_mae       diffusion recovery vs the true g (NaN if no noise)
  path_std                   mean marginal std across model paths (stochasticity)

``drift_only=True`` integrates f_theta as an ODE (the mean dynamics), bypassing
the diffusion — the clean apples-to-apples comparison against torch baselines.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from mpineuralode.config import Config
from mpineuralode.sde.integrate import integrate_ode, integrate_sde
from mpineuralode.sde.systems import make_true_sde


def _sde_ensemble(field, ics, times, span, key, n_paths, cfg):
    """(n_paths, T, B, d): n_paths independent Brownian realisations."""
    keys = jax.random.split(key, n_paths)

    def one(k):
        return integrate_sde(field, ics, times, dt=cfg.sde_dt,
                             solver=cfg.sde_solver, span=span, key=k)

    return jax.vmap(one)(keys)


def evaluate_sde(field, system, cfg: Config, *, key: jax.Array | None = None,
                 drift_only: bool = False) -> dict:
    if key is None:
        key = jax.random.PRNGKey(cfg.seed)

    t_train = jnp.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=jnp.float32)
    t_long = jnp.arange(0, cfg.t_eval + cfg.dt, cfg.dt, dtype=jnp.float32)
    ics_in = jnp.asarray(cfg.test_ic_in, dtype=jnp.float32)
    ics_oos = jnp.asarray(cfg.test_ic_oos, dtype=jnp.float32)
    span_train = (0.0, cfg.t_train + cfg.dt)
    span_long = (0.0, cfg.t_eval + cfg.dt)

    true_noise = cfg.sde_true_noise != "none"
    true_field = make_true_sde(system, cfg) if true_noise else None
    n_paths = 1 if drift_only else max(1, cfg.sde_n_paths)

    def _reference_mean(ics, times, span, k):
        """Ensemble mean of the reference process (true SDE or ODE)."""
        if true_noise:
            ens = _sde_ensemble(true_field, ics, times, span, k, n_paths, cfg)
            return ens.mean(axis=0)
        return integrate_ode(system, ics, times,
                             rtol=cfg.rtol_eval, atol=cfg.atol_eval)

    def _model_ensemble(ics, times, span, k):
        """(n_paths, T, B, d) model paths; drift_only collapses to one ODE path."""
        if drift_only:
            return integrate_ode(field.f, ics, times,
                                 rtol=cfg.rtol_eval, atol=cfg.atol_eval)[None]
        return _sde_ensemble(field, ics, times, span, k, n_paths, cfg)

    def _mean_mse(ics, times, span, km, kr):
        model_mean = _model_ensemble(ics, times, span, km).mean(axis=0)
        ref_mean = _reference_mean(ics, times, span, kr)
        return float(jnp.mean((model_mean - ref_mean) ** 2))

    keys = jax.random.split(key, 8)
    in_mse = _mean_mse(ics_in, t_train, span_train, keys[0], keys[1])
    oos_mse = _mean_mse(ics_oos, t_train, span_train, keys[2], keys[3])
    long_mse = _mean_mse(ics_oos, t_long, span_long, keys[4], keys[5])

    # --- expected Hamiltonian drift over the model ensemble (Claim 8) ---
    ens = _model_ensemble(ics_oos[:1], t_long, span_long, keys[6])[:, :, 0]
    ref_traj = _reference_mean(ics_oos[:1], t_long, span_long, keys[7])[:, 0]
    H0 = system.hamiltonian(ref_traj)[0]
    if bool(jnp.isnan(H0)):
        ham_drift = float("nan")
    else:
        H_paths = system.hamiltonian(ens)                 # (n_paths, T)
        rel = jnp.abs(H_paths - H0) / (jnp.abs(H0) + 1e-12)
        n = rel.shape[1]
        ham_drift = float(rel[:, -(n // 3):].mean())      # E over paths & tail

    # --- diffusion recovery: g_theta vs known g_true on eval states (Claim 9) ---
    if true_noise:
        ref_states = _reference_mean(ics_oos, t_long, span_long, keys[4])
        flat = ref_states.reshape(-1, ref_states.shape[-1])
        idx = jax.random.choice(
            keys[0], flat.shape[0],
            shape=(min(cfg.n_phys_sample, flat.shape[0]),), replace=False)
        pts = flat[idx]
        g_pred = field.g(0.0, pts)
        g_true = true_field.g(0.0, pts)
        num = jnp.sum(jnp.abs(g_pred - g_true), axis=-1)
        den = jnp.sum(jnp.abs(g_true), axis=-1) + 1e-12
        sigma_rel = float(jnp.mean(num / den))
        sigma_mae = float(jnp.mean(jnp.abs(g_pred - g_true)))
    else:
        sigma_rel = float("nan")
        sigma_mae = float("nan")

    # --- stochasticity indicator: mean marginal std across model paths ---
    if drift_only:
        path_std = 0.0
    else:
        m_ens = _model_ensemble(ics_oos, t_train, span_train, keys[2])
        path_std = float(jnp.mean(jnp.std(m_ens, axis=0)))

    return dict(in_mse=in_mse, oos_mse=oos_mse, long_mse=long_mse,
                ham_drift=ham_drift, sigma_rel=sigma_rel, sigma_mae=sigma_mae,
                path_std=path_std)
