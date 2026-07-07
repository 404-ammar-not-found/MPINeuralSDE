"""Neural SDE training loop (JAX/diffrax), mirroring mpineuralode.training.

Same composite loss L = L_data + pw*L_phys + cw*L_cont + l1*||theta||_1,
same per-epoch mixed-IC sampling, same K-segment MIC multiple-shooting with
continuity against the true boundary states, same Adam + cosine schedule.

Two deliberate differences, per the SDE extension design:
- the model rollout uses Euler–Maruyama (diffrax) instead of dopri5 (stage 0);
- with cfg.sde_loss == "em_nll", L_data is the Euler–Maruyama transition
  pseudo-NLL of the observed trajectory instead of pathwise MSE (stage 1).
  Pathwise MSE against a single sample path is not meaningful once the
  diffusion is non-negligible.

Only the neural methods are supported; "Structured" is the torch-side UDE
oracle and has no SDE counterpart.
"""
from __future__ import annotations

import json
import math
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from mpineuralode.config import Config
from mpineuralode.sde.fields import SDEField, make_sde_field
from mpineuralode.sde.integrate import integrate_ode, integrate_sde
from mpineuralode.sde.systems import make_true_sde
from mpineuralode.sde.losses import (
    continuity_loss,
    data_mse,
    em_nll_loss,
    l1_penalty,
    physics_residual,
)

METHODS_SDE = ("NN", "PINN", "MIC", "MPINODE")


def _sample_ics(key, n, cfg, *, mixed, state_dim):
    if not mixed:
        return jax.random.uniform(key, (n, state_dim),
                                  minval=cfg.ic_lo, maxval=cfg.ic_hi)
    k1, k2 = jax.random.split(key)
    half = n // 2
    normal_part = jax.random.uniform(k1, (half, state_dim),
                                     minval=cfg.ic_normal_lo,
                                     maxval=cfg.ic_normal_hi)
    edge_part = jnp.exp(jax.random.uniform(
        k2, (n - half, state_dim),
        minval=math.log(cfg.ic_log_lo), maxval=math.log(cfg.ic_log_hi)))
    return jnp.concatenate([normal_part, edge_part], axis=0)


def train_sde(
    method: str,
    system,
    cfg: Config | None = None,
    *,
    log_dir: str | None = None,
    verbose: bool = True,
) -> tuple[SDEField, dict]:
    if method not in METHODS_SDE:
        raise ValueError(
            f"unknown SDE method {method!r}; choose from {METHODS_SDE} "
            "(Structured is torch-only)")
    if cfg is None:
        cfg = Config()

    use_pinn = method in ("PINN", "MPINODE")
    use_mic = method in ("MIC", "MPINODE")
    use_nll = cfg.sde_loss == "em_nll"
    if cfg.sde_loss not in ("em_nll", "mse"):
        raise ValueError(f"unknown sde_loss {cfg.sde_loss!r}")
    n_ep = cfg.n_epochs[method]
    state_dim = system.state_dim

    key = jax.random.PRNGKey(cfg.seed)
    key, k_model, k_val = jax.random.split(key, 3)
    field = make_sde_field(state_dim, cfg, key=k_model)

    ts = jnp.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=jnp.float32)
    T = ts.shape[0]
    full_span = (0.0, cfg.t_train + cfg.dt)
    pw = cfg.physics_weight if use_pinn else 0.0
    n_ic = cfg.batch_size_mic if use_mic else cfg.batch_size
    mixed = use_mic and cfg.mic_mixed_dist

    # When true noise is requested, targets come from a genuine SDE with a
    # known diffusion (fresh noise per epoch) instead of the deterministic ODE.
    true_noise = cfg.sde_true_noise != "none"
    true_field = make_true_sde(system, cfg) if true_noise else None

    val_z0 = cfg.ic_lo + (cfg.ic_hi - cfg.ic_lo) * jax.random.uniform(
        k_val, (cfg.n_val, state_dim))
    val_true = integrate_ode(system, val_z0, ts,
                             rtol=cfg.rtol_eval, atol=cfg.atol_eval)
    val_noise_key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed), 777)

    lr = cfg.lr_neural
    schedule = optax.cosine_decay_schedule(lr, decay_steps=n_ep, alpha=0.1)
    opt = optax.chain(optax.clip_by_global_norm(cfg.grad_clip),
                      optax.adam(schedule))
    opt_state = opt.init(eqx.filter(field, eqx.is_inexact_array))

    K = max(1, cfg.mic_num_segments)
    seg_len = max(1, T // K)

    def _loss(field, z0, gt, k_noise, k_phys):
        if use_mic:
            data_acc = jnp.zeros(())
            phys_acc = jnp.zeros(())
            seg_ends, seg_starts = [], []
            next_ic = z0
            prev_end = None  # endpoint of the previous valid segment
            n_segs = 0
            for k in range(K):
                t_s = k * seg_len
                t_e = min((k + 1) * seg_len + 1, T)
                if t_e - t_s < 2:
                    prev_end = None
                    continue
                seg_ts = ts[t_s:t_e]
                seg_gt = gt[t_s:t_e]
                seg_ic = next_ic if k == 0 else jax.lax.stop_gradient(next_ic)
                seg_span = (t_s * cfg.dt, t_e * cfg.dt)
                seg_pred = integrate_sde(field, seg_ic, seg_ts,
                                         dt=cfg.sde_dt, solver=cfg.sde_solver,
                                         span=seg_span,
                                         key=jax.random.fold_in(k_noise, k))
                if use_nll:
                    data_acc = data_acc + em_nll_loss(
                        field, seg_gt, seg_ts, var_eps=cfg.sde_var_eps)
                else:
                    data_acc = data_acc + data_mse(seg_pred, seg_gt)
                if pw > 0:
                    phys_acc = phys_acc + physics_residual(
                        field, system, seg_pred[1:], seg_gt[1:],
                        n_sample=cfg.n_phys_sample,
                        key=jax.random.fold_in(k_phys, k))
                if prev_end is not None:
                    seg_ends.append(prev_end)
                    seg_starts.append(gt[t_s])
                prev_end = seg_pred[-1]
                next_ic = seg_pred[-1]
                n_segs += 1
            if n_segs > 0:
                data_acc = data_acc / n_segs
                phys_acc = phys_acc / n_segs
            c_loss = continuity_loss(seg_ends, seg_starts)
            total = (data_acc + pw * phys_acc
                     + cfg.mic_continuity_weight * c_loss)
            if cfg.l1_reg > 0:
                total = total + cfg.l1_reg * l1_penalty(field)
            return total, (data_acc, phys_acc, c_loss)

        if use_nll:
            d_loss = em_nll_loss(field, gt, ts, var_eps=cfg.sde_var_eps)
            pred = (integrate_sde(field, z0, ts, dt=cfg.sde_dt,
                                  solver=cfg.sde_solver, span=full_span,
                                  key=k_noise)
                    if use_pinn else None)
        else:
            pred = integrate_sde(field, z0, ts, dt=cfg.sde_dt,
                                 solver=cfg.sde_solver, span=full_span,
                                 key=k_noise)
            d_loss = data_mse(pred, gt)
        if use_pinn:
            p_loss = physics_residual(field, system, pred, gt,
                                      n_sample=cfg.n_phys_sample, key=k_phys)
        else:
            p_loss = jnp.zeros(())
        total = d_loss + pw * p_loss
        if cfg.l1_reg > 0:
            total = total + cfg.l1_reg * l1_penalty(field)
        return total, (d_loss, p_loss, jnp.zeros(()))

    @eqx.filter_jit
    def _step(field, opt_state, key):
        k_ic, k_noise, k_phys, k_data = jax.random.split(key, 4)
        z0 = _sample_ics(k_ic, n_ic, cfg, mixed=mixed, state_dim=state_dim)
        if true_noise:
            gt = integrate_sde(true_field, z0, ts, dt=cfg.sde_dt,
                               solver=cfg.sde_solver, span=full_span,
                               key=k_data)
        else:
            gt = integrate_ode(system, z0, ts,
                               rtol=cfg.rtol_eval, atol=cfg.atol_eval)
        gt = jax.lax.stop_gradient(gt)
        (total, (d, p, c)), grads = eqx.filter_value_and_grad(
            _loss, has_aux=True)(field, z0, gt, k_noise, k_phys)
        updates, opt_state = opt.update(
            eqx.filter(grads, eqx.is_inexact_array), opt_state,
            eqx.filter(field, eqx.is_inexact_array))
        field = eqx.apply_updates(field, updates)
        return field, opt_state, total, d, p, c

    @eqx.filter_jit
    def _validate(field):
        pred = integrate_sde(field, val_z0, ts, dt=cfg.sde_dt,
                             solver=cfg.sde_solver, span=full_span,
                             key=val_noise_key)
        return jnp.mean((pred - val_true) ** 2)

    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)

    hist: dict = dict(ep=[], total=[], data=[], phys=[], cont=[], val_mse=[],
                      lr=[])
    best_val = float("inf")
    best_field = field

    if verbose:
        n_params = sum(x.size for x in jax.tree_util.tree_leaves(
            eqx.filter(field, eqx.is_inexact_array)))
        data_src = (f"true-SDE({cfg.sde_true_noise},sigma={cfg.sde_true_sigma})"
                    if true_noise else "ODE")
        print(f"[SDE-{method}] {n_params} params, {n_ep} epochs, lr={lr}, "
              f"n_ic={n_ic}, loss={cfg.sde_loss}, solver={cfg.sde_solver} "
              f"dt={cfg.sde_dt}, g0={cfg.sde_g0}, data={data_src}")

    for ep in range(1, n_ep + 1):
        key, k_ep = jax.random.split(key)
        new_field, new_opt_state, total, d, p, c = _step(field, opt_state, k_ep)
        total = float(total)
        if not math.isfinite(total):
            # reject the step entirely — keep the last finite field/opt_state
            # rather than committing NaN/Inf updates (a rare blow-up in the
            # true-SDE targets must not corrupt the model).
            continue
        field, opt_state = new_field, new_opt_state
        vmse = float(_validate(field))

        if vmse < best_val:
            best_val = vmse
            best_field = field
            if log_dir is not None:
                eqx.tree_serialise_leaves(
                    os.path.join(log_dir, "best.eqx"), field)

        hist["ep"].append(ep)
        hist["total"].append(total)
        hist["data"].append(float(d))
        hist["phys"].append(float(p))
        hist["cont"].append(float(c))
        hist["val_mse"].append(vmse)
        hist["lr"].append(float(schedule(ep - 1)))

        if verbose and (ep == 1 or ep % max(1, n_ep // 10) == 0 or ep == n_ep):
            print(f"  ep {ep:5d}  tot={total:.3e}  data={float(d):.3e}  "
                  f"phys={float(p):.3e}  val={vmse:.3e}")

    if log_dir is not None:
        with open(os.path.join(log_dir, "history.json"), "w") as f:
            json.dump(hist, f)

    if verbose:
        print(f"[SDE-{method}] done - best val_mse = {best_val:.3e}")
    return best_field, hist
