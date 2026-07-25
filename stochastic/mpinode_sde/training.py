"""Neural SDE training loop (pure PyTorch), mirroring mpinode.training.

Same composite loss L = L_data + pw*L_phys + cw*L_cont + l1*||theta||_1,
same per-epoch mixed-IC sampling, same K-segment MIC multiple-shooting with
continuity against the true boundary states, same Adam + cosine schedule.

Two deliberate differences, per the SDE extension design:
- the model rollout uses a fixed-step SDE integrator (Euler / Heun) instead of
  dopri5 (stage 0);
- with cfg.sde_loss == "em_nll", L_data is the Euler-Maruyama transition
  pseudo-NLL of the observed trajectory instead of pathwise MSE (stage 1).
  Pathwise MSE against a single sample path is not meaningful once the
  diffusion is non-negligible.

Only the neural methods are supported; "Structured" is the torch-side UDE
oracle and has no SDE counterpart.

Randomness is reproducible on cpu/cuda/mps: every stochastic role (IC sampling,
true-SDE data noise, model-rollout noise, physics-point sampling, validation
noise) draws from its own CPU torch.Generator whose seed is a deterministic
function of (cfg.seed, role, epoch[, segment]); random tensors are generated on
CPU and moved to the input device.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

from mpinode_core.config import Config
from mpinode_sde.anchors import default_observables, martingale_residual
from mpinode_sde.continuity import (
    crn_noise,
    crn_segment_noise,
    energy_continuity_loss,
)
from mpinode_sde.device import enable_tf32, resolve_device
from mpinode_sde.fields import SDEField, make_sde_field
from mpinode_sde.integrate import integrate_ode, integrate_sde
from mpinode_sde.losses import (
    continuity_loss,
    data_mse,
    em_nll_loss,
    l1_penalty,
    physics_residual,
)
from mpinode_sde.systems import make_true_sde

METHODS_SDE = ("NN", "PINN", "MIC", "MPINODE")

# Distinct integer streams so no two random roles ever share a generator.
_ROLE_IC = 1
_ROLE_DATA = 2
_ROLE_NOISE = 3
_ROLE_PHYS = 4
_ROLE_CONT = 5


def _mk_gen(*ints: int) -> torch.Generator:
    """A CPU generator seeded deterministically from a tuple of integers.

    Plays the role of jax.random.fold_in: mixing (cfg.seed, role, epoch, ...)
    into a single reproducible seed so each stochastic role is an independent,
    epoch-deterministic stream.
    """
    seed = 0
    for i in ints:
        seed = (seed * 1_000_003 + int(i)) & 0x7FFF_FFFF_FFFF_FFFF
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def train_sde(
    method: str,
    system,
    cfg: Config | None = None,
    *,
    log_dir: str | None = None,
    verbose: bool = True,
    ckpt_every: int = 0,
    log_param_stats: bool = False,
    device: torch.device | str = "auto",
) -> tuple[SDEField, dict]:
    """Train a neural SDE method.

    ``ckpt_every`` (>0) serialises ``field.state_dict()`` to
    ``<log_dir>/checkpoints/epoch_NNNNN.pth`` every ``ckpt_every`` accepted
    epochs (plus the last), so the optimisation trajectory in parameter space
    is fully recoverable. ``log_param_stats`` records per-epoch global and
    per-parameter gradient and weight statistics into the history dict. Both
    are device-agnostic (tensors are moved to CPU before saving or reduction).
    """
    if method not in METHODS_SDE:
        raise ValueError(
            f"unknown SDE method {method!r}; choose from {METHODS_SDE} "
            "(Structured is torch-only)")
    if cfg is None:
        cfg = Config()
    if cfg.sde_loss not in ("em_nll", "mse"):
        raise ValueError(f"unknown sde_loss {cfg.sde_loss!r}")

    device = resolve_device(device)   # "auto" -> cuda | mps | cpu

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    use_pinn = method in ("PINN", "MPINODE")
    use_mic = method in ("MIC", "MPINODE")
    use_nll = cfg.sde_loss == "em_nll"
    n_ep = cfg.n_epochs[method]
    state_dim = system.state_dim

    system = system.to(device)
    field = make_sde_field(
        state_dim, cfg, generator=torch.Generator().manual_seed(cfg.seed)
    ).to(device)

    # CUDA fast path (all no-ops off CUDA -> cpu/mps numerics unchanged):
    # TF32 matmuls (opt-in) and torch.compile. The compile point is the SDE
    # *step* (integrate.py), not the drift/diffusion modules: the step is where
    # the launch-bound 3000-iteration loop lives, and compiling it once covers
    # the update arithmetic too. Compiling the modules as well would nest
    # torch.compile inside torch.compile for no gain -- the other callers
    # (em_nll, physics residual) are single large batched calls, FLOP-bound.
    enable_tf32(device, cfg.tf32)

    ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt,
                      dtype=torch.float32, device=device)
    T = ts.shape[0]
    pw = cfg.physics_weight if use_pinn else 0.0
    n_ic = cfg.batch_size_mic if use_mic else cfg.batch_size
    mixed = use_mic and cfg.mic_mixed_dist

    K = max(1, cfg.mic_num_segments)
    seg_len = max(1, T // K)
    # Segment time grids built ONCE. integrate_sde memoises its grid analysis
    # (the only device->host read in the rollout) on the tensor object, so
    # reusing the same slice objects every epoch turns K reads/epoch into K
    # reads/run.
    seg_bounds = [(k * seg_len, min((k + 1) * seg_len + 1, T))
                  for k in range(K)]
    seg_ts_all = [ts[a:b] for a, b in seg_bounds]

    # When true noise is requested, targets come from a genuine SDE with a
    # known diffusion (fresh noise per epoch) instead of the deterministic ODE.
    true_noise = cfg.sde_true_noise != "none"
    true_field = make_true_sde(system, cfg).to(device) if true_noise else None

    # --- physics anchor selection (see Config.sde_anchor) --------------------
    if cfg.sde_anchor not in ("drift", "martingale", "both"):
        raise ValueError(f"unknown sde_anchor {cfg.sde_anchor!r}")
    use_drift_anchor = use_pinn and cfg.sde_anchor in ("drift", "both")
    use_martingale = use_pinn and cfg.sde_anchor in ("martingale", "both")
    if use_martingale and cfg.sde_solver != "heun":
        raise ValueError(
            "sde_anchor='martingale' requires sde_solver='heun': Euler-Maruyama's "
            "first-order deterministic error injects H at ~16x the sigma^2 signal "
            "at sde_dt=0.01, and the anchor then reports a diffusion ~2x too "
            "large. This fails loudly rather than returning a confident wrong "
            "number.")
    observables = default_observables(system) if use_martingale else None

    # --- MIC continuity formulation (see Config.sde_continuity) --------------
    if cfg.sde_continuity not in ("pointwise", "crn", "energy"):
        raise ValueError(f"unknown sde_continuity {cfg.sde_continuity!r}")
    # CRN needs the data-generating Brownian path, so it exists only for
    # synthetic targets. With no true noise the targets are a deterministic ODE
    # and there is no path to share, so it degrades to the pointwise penalty
    # (which is correct in that case -- there is no variance to collapse).
    use_crn = use_mic and cfg.sde_continuity == "crn" and true_noise
    use_energy_cont = use_mic and cfg.sde_continuity == "energy"
    if cfg.sde_continuity == "crn" and use_mic and not true_noise:
        print("[SDE] sde_continuity='crn' with sde_true_noise='none': no "
              "data-generating noise to share, falling back to 'pointwise'.")

    # Validation ICs: a fixed set drawn once from a seeded CPU generator.
    _vg = torch.Generator().manual_seed(cfg.seed)
    val_z0 = (cfg.ic_lo + (cfg.ic_hi - cfg.ic_lo)
              * torch.rand(cfg.n_val, state_dim, generator=_vg)).to(device)
    # Held-out targets are drawn from the SAME process that generates the
    # training data -- the true SDE when there is one -- with one fixed noise
    # realisation, so the selection criterion is comparable across epochs.
    with torch.no_grad():
        if true_noise:
            val_true = integrate_sde(
                true_field, val_z0, ts, dt=cfg.sde_dt, solver=cfg.sde_solver,
                compile_step=cfg.sde_compile,
                generator=torch.Generator().manual_seed(cfg.seed + 555))
        else:
            val_true = integrate_ode(system, val_z0, ts,
                                     rtol=cfg.rtol_eval, atol=cfg.atol_eval)
    # Which criterion selects best.pth. Pathwise MSE against a noise-free
    # reference is minimised at g == 0, so it may only be used when the target
    # process really is deterministic (see _validate).
    val_criterion = "em_nll" if true_noise else "mse_vs_ode"

    lr = cfg.lr_neural
    # fused Adam is a CUDA throughput win; the `if finite:` host-side skip guard
    # (below) is preserved, so rollback-on-nonfinite still holds.
    opt = torch.optim.Adam(field.parameters(), lr=lr,
                           fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_ep, eta_min=0.1 * lr)

    def _sample_ics(gen: torch.Generator, n: int, mixed: bool) -> torch.Tensor:
        if not mixed:
            z = torch.empty(n, state_dim).uniform_(cfg.ic_lo, cfg.ic_hi,
                                                   generator=gen)
            return z.to(device)
        half = n // 2
        normal_part = torch.empty(half, state_dim).uniform_(
            cfg.ic_normal_lo, cfg.ic_normal_hi, generator=gen)
        log_lo, log_hi = math.log(cfg.ic_log_lo), math.log(cfg.ic_log_hi)
        edge_part = torch.empty(n - half, state_dim).uniform_(
            log_lo, log_hi, generator=gen).exp()
        return torch.cat([normal_part, edge_part], dim=0).to(device)

    def _phys(pred_states, true_states, traj, traj_ts, ep, k=0):
        """Physics anchor: drift residual, martingale residual, or both.

        The drift residual is flat in g_theta by construction; the martingale
        residual's generator term 0.5*sum_i g_i^2 d_ii phi is what carries it.
        """
        acc = torch.zeros((), device=device)
        if use_drift_anchor:
            acc = acc + physics_residual(
                field, system, pred_states, true_states,
                n_sample=cfg.n_phys_sample,
                generator=_mk_gen(cfg.seed, _ROLE_PHYS, ep, k))
        if use_martingale:
            acc = acc + cfg.sde_martingale_weight * martingale_residual(
                field, system, traj, traj_ts, observables=observables)
        return acc

    def _loss(z0, gt, ep, ep_noise=None):
        if use_mic:
            data_acc = torch.zeros((), device=device)
            phys_acc = torch.zeros((), device=device)
            seg_ends: list = []
            seg_starts: list = []
            next_ic = z0
            prev_end = None  # endpoint of the previous valid segment
            prev_ic = prev_ts = None   # its IC/grid, for the energy ensemble
            n_segs = 0
            for k in range(K):
                t_s, t_e = seg_bounds[k]
                if t_e - t_s < 2:
                    prev_end = None
                    continue
                seg_ts = seg_ts_all[k]
                seg_gt = gt[t_s:t_e]
                seg_ic = next_ic if k == 0 else next_ic.detach()
                # Under CRN the model segment is driven by the SAME increments
                # that generated the observation, so the pointwise endpoint
                # penalty becomes a strong (pathwise L2) comparison whose
                # minimiser is the true diffusion rather than zero.
                seg_noise = (crn_segment_noise(ep_noise, ts, seg_ts,
                                               dt=cfg.sde_dt)
                             if ep_noise is not None else None)
                seg_pred = integrate_sde(
                    field, seg_ic, seg_ts, dt=cfg.sde_dt,
                    solver=cfg.sde_solver, compile_step=cfg.sde_compile,
                    noise=seg_noise,
                    generator=(None if seg_noise is not None
                               else _mk_gen(cfg.seed, _ROLE_NOISE, ep, k)))
                if use_nll:
                    data_acc = data_acc + em_nll_loss(
                        field, seg_gt, seg_ts, var_eps=cfg.sde_var_eps)
                else:
                    data_acc = data_acc + data_mse(seg_pred, seg_gt)
                if pw > 0:
                    phys_acc = phys_acc + _phys(seg_pred[1:], seg_gt[1:],
                                                seg_gt, seg_ts, ep, k)
                if prev_end is not None:
                    if use_energy_cont:
                        # Endpoint ENSEMBLE: P independent rollouts of the same
                        # segment, folded into the batch dim (one rollout, not
                        # P). Compared to the data as a distribution, so no
                        # variance term enters as a penalty.
                        P = max(2, cfg.sde_cont_paths)
                        B = prev_ic.shape[0]
                        ens = integrate_sde(
                            field, prev_ic.repeat(P, 1), prev_ts,
                            dt=cfg.sde_dt, solver=cfg.sde_solver,
                            compile_step=cfg.sde_compile,
                            generator=_mk_gen(cfg.seed, _ROLE_CONT, ep, k))
                        seg_ends.append(ens[-1].reshape(P, B, -1))
                    else:
                        seg_ends.append(prev_end)
                    seg_starts.append(gt[t_s])
                prev_end, prev_ic, prev_ts = seg_pred[-1], seg_ic, seg_ts
                next_ic = seg_pred[-1]
                n_segs += 1
            if n_segs > 0:
                data_acc = data_acc / n_segs
                phys_acc = phys_acc / n_segs
            cont_fn = (energy_continuity_loss if use_energy_cont
                       else continuity_loss)
            c_loss = cont_fn(seg_ends, seg_starts, device=device)
            total = (data_acc + pw * phys_acc
                     + cfg.mic_continuity_weight * c_loss)
            if cfg.l1_reg > 0:
                total = total + cfg.l1_reg * l1_penalty(field)
            return total, data_acc, phys_acc, c_loss

        # non-MIC
        if use_nll:
            d_loss = em_nll_loss(field, gt, ts, var_eps=cfg.sde_var_eps)
            pred = (integrate_sde(field, z0, ts, dt=cfg.sde_dt,
                                  solver=cfg.sde_solver,
                                  compile_step=cfg.sde_compile,
                                  generator=_mk_gen(cfg.seed, _ROLE_NOISE, ep))
                    if use_pinn else None)
        else:
            pred = integrate_sde(field, z0, ts, dt=cfg.sde_dt,
                                 solver=cfg.sde_solver,
                                 compile_step=cfg.sde_compile,
                                 generator=_mk_gen(cfg.seed, _ROLE_NOISE, ep))
            d_loss = data_mse(pred, gt)
        if use_pinn:
            p_loss = _phys(pred, gt, gt, ts, ep)
        else:
            p_loss = torch.zeros((), device=device)
        total = d_loss + pw * p_loss
        if cfg.l1_reg > 0:
            total = total + cfg.l1_reg * l1_penalty(field)
        return total, d_loss, p_loss, torch.zeros((), device=device)

    @torch.no_grad()
    def _validate() -> float:
        """Held-out selection criterion (lower is better).

        Under a true stochastic process this is the Euler-Maruyama transition
        pseudo-NLL on held-out trajectories -- the same objective being trained,
        scored on data the optimiser never saw.

        It replaces pathwise MSE against the *deterministic* ODE, which was
        minimised by a dead diffusion head: for a model path z with
        E[z] = z*, E[(z - z*)^2] = bias^2 + Var(z), and the model controls
        Var(z) only through g_theta, so that criterion is strictly decreasing
        in g -> 0 regardless of how good the drift is. The NLL's
        residual^2 / (g^2 dt) and log(2 pi g^2 dt) terms both diverge as
        g -> 0 instead, so a collapsed head cannot win.

        Needs no rollout, so it is also cheaper than what it replaces.
        """
        if true_noise:
            return float(em_nll_loss(field, val_true, ts,
                                     var_eps=cfg.sde_var_eps).detach().cpu())
        # No true noise => the target really is deterministic and pathwise MSE
        # against the ODE is the right criterion.
        val_gen = torch.Generator().manual_seed(cfg.seed + 777)
        pred = integrate_sde(field, val_z0, ts, dt=cfg.sde_dt,
                             solver=cfg.sde_solver,
                             compile_step=cfg.sde_compile, generator=val_gen)
        return float(((pred - val_true) ** 2).mean().detach().cpu())

    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)

    # `val_mse` holds whatever `_validate` returns; `val_criterion` names it so
    # downstream readers never have to guess which quantity selected best.pth.
    hist: dict = dict(ep=[], total=[], data=[], phys=[], cont=[], val_mse=[],
                      lr=[], val_criterion=val_criterion)
    if log_param_stats:
        for _k in ("grad_norm", "weight_norm", "grad_leaf_norms",
                   "weight_leaf_norms", "weight_leaf_mean", "weight_leaf_std",
                   "weight_leaf_min", "weight_leaf_max"):
            hist[_k] = []
    ckpt_dir = None
    if ckpt_every and log_dir is not None:
        ckpt_dir = os.path.join(log_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
    best_val = float("inf")
    last_vmse = float("inf")
    val_every = max(1, cfg.sde_val_every)   # >1 => cheaper training (CUDA), best
    #                                          is chosen among validated epochs
    # Strip torch.compile's `_orig_mod.` so best.pth keys stay bridge-compatible.
    _clean = lambda k: k.replace("_orig_mod.", "")            # noqa: E731

    def _cpu_state() -> dict:
        """``state_dict`` on CPU, fetched in ONE device->host transfer.

        Per-tensor ``.cpu()`` is 13 separate synchronisations here, and this
        runs on every epoch that improves validation -- i.e. most early epochs.
        Flatten, copy once, unflatten: identical bytes, one sync.
        """
        items = [(_clean(k), v.detach()) for k, v in field.state_dict().items()]
        if not items or any(v.dtype != items[0][1].dtype for _, v in items):
            return {k: v.cpu().clone() for k, v in items}     # mixed dtypes
        flat = torch.cat([v.reshape(-1) for _, v in items]).cpu()
        out, off = {}, 0
        for k, v in items:
            n = v.numel()
            out[k] = flat[off:off + n].view(v.shape).clone()
            off += n
        return out

    best_state = _cpu_state()

    if verbose:
        n_params = sum(p.numel() for p in field.parameters()
                       if p.requires_grad)
        data_src = (f"true-SDE({cfg.sde_true_noise},sigma={cfg.sde_true_sigma})"
                    if true_noise else "ODE")
        print(f"[SDE-{method}] {n_params} params, {n_ep} epochs, lr={lr}, "
              f"n_ic={n_ic}, loss={cfg.sde_loss}, solver={cfg.sde_solver} "
              f"dt={cfg.sde_dt}, g0={cfg.sde_g0}, data={data_src}, "
              f"select_on={val_criterion}")

    for ep in range(1, n_ep + 1):
        field.train()
        g_ic = _mk_gen(cfg.seed, _ROLE_IC, ep)
        z0 = _sample_ics(g_ic, n_ic, mixed)

        # Under CRN the epoch's Brownian block is drawn ONCE and drives both the
        # observation and the model's segment rollouts, so the continuity
        # penalty compares paths that share noise instead of two independent
        # draws. Same cost: the block is the randn the trainer already needed.
        ep_noise = (crn_noise(ts, n_ic, state_dim, dt=cfg.sde_dt,
                              generator=_mk_gen(cfg.seed, _ROLE_DATA, ep))
                    .to(device) if use_crn else None)

        with torch.no_grad():
            if true_noise:
                gt = integrate_sde(true_field, z0, ts, dt=cfg.sde_dt,
                                   solver=cfg.sde_solver,
                                   compile_step=cfg.sde_compile,
                                   noise=ep_noise,
                                   generator=(None if ep_noise is not None else
                                              _mk_gen(cfg.seed, _ROLE_DATA, ep)))
            else:
                gt = integrate_ode(system, z0, ts,
                                   rtol=cfg.rtol_eval, atol=cfg.atol_eval)
        gt = gt.detach()

        total, d, p, c = _loss(z0, gt, ep, ep_noise)

        opt.zero_grad()
        total.backward()

        # THE per-epoch device->host sync. The four logged scalars and the
        # non-finite rollback guard come out of the SAME transfer: the guard
        # has to be host-side (Adam's moments would be poisoned by a NaN step
        # even at lr=0, so the skip cannot be expressed device-side), but it
        # costs nothing extra once the scalars are already being fetched.
        # math.isfinite of the exact float32 value == torch.isfinite on device.
        total_f, d_f, p_f, c_f = torch.stack(
            [total.detach(), d.detach(), p.detach(), c.detach()]).cpu().tolist()
        finite = math.isfinite(total_f)

        # Per-parameter grad/weight stats (grads still populated). Computed on
        # CPU so results are identical across cpu/cuda/mps. Only recorded on
        # accepted epochs (rejected epochs append nothing to history).
        stats = None
        if log_param_stats and finite:
            gln, wln, wmean, wstd, wmin, wmax, names = [], [], [], [], [], [], []
            wnorm_sq = 0.0
            for name, prm in field.named_parameters():
                w = prm.detach().cpu()
                wl = float(w.norm())
                wln.append(wl)
                wnorm_sq += wl * wl
                wmean.append(float(w.mean()))
                wstd.append(float(w.std()) if w.numel() > 1 else 0.0)
                wmin.append(float(w.min()))
                wmax.append(float(w.max()))
                gln.append(float(prm.grad.detach().cpu().norm())
                           if prm.grad is not None else 0.0)
                names.append(name)
            stats = (gln, wln, wmean, wstd, wmin, wmax, wnorm_sq ** 0.5, names)

        gnorm = torch.nn.utils.clip_grad_norm_(field.parameters(),
                                               cfg.grad_clip)
        lr_now = opt.param_groups[0]["lr"]  # lr used for this epoch's update
        if finite:
            opt.step()
        sched.step()  # epoch-indexed schedule advances every epoch

        if not finite:
            # reject the step entirely — keep the last finite field rather than
            # committing NaN/Inf updates (a rare blow-up in the true-SDE targets
            # must not corrupt the model).
            continue

        # Validate every `val_every` epochs (and always on the last); carry the
        # last value forward so history stays aligned. val_every==1 => unchanged.
        if ep % val_every == 0 or ep == n_ep:
            vmse = _validate()
            last_vmse = vmse
            if vmse < best_val:
                best_val = vmse
                best_state = _cpu_state()
                if log_dir is not None:
                    torch.save(best_state, os.path.join(log_dir, "best.pth"))
        else:
            vmse = last_vmse

        hist["ep"].append(ep)
        hist["total"].append(total_f)
        hist["data"].append(d_f)
        hist["phys"].append(p_f)
        hist["cont"].append(c_f)
        hist["val_mse"].append(vmse)
        hist["lr"].append(float(lr_now))

        if log_param_stats and stats is not None:
            gln, wln, wmean, wstd, wmin, wmax, wnorm, names = stats
            hist["grad_norm"].append(float(gnorm.detach().cpu()))
            hist["weight_norm"].append(wnorm)
            hist["grad_leaf_norms"].append(gln)
            hist["weight_leaf_norms"].append(wln)
            hist["weight_leaf_mean"].append(wmean)
            hist["weight_leaf_std"].append(wstd)
            hist["weight_leaf_min"].append(wmin)
            hist["weight_leaf_max"].append(wmax)
            if "param_names" not in hist:
                hist["param_names"] = names

        if ckpt_dir is not None and (ep % ckpt_every == 0 or ep == n_ep):
            torch.save(_cpu_state(),
                       os.path.join(ckpt_dir, f"epoch_{ep:05d}.pth"))

        if verbose and (ep == 1 or ep % max(1, n_ep // 10) == 0 or ep == n_ep):
            print(f"  ep {ep:5d}  tot={total_f:.3e}  data={d_f:.3e}  "
                  f"phys={p_f:.3e}  val={vmse:.3e}")

    # Restore best params into a fresh, uncompiled field: best_state carries
    # clean keys, so this loads cleanly whether or not the trained field's
    # submodules were torch.compile-wrapped, and returns a plain SDEField.
    field = make_sde_field(state_dim, cfg).to(device)
    field.load_state_dict(best_state)

    if log_dir is not None:
        with open(os.path.join(log_dir, "history.json"), "w") as f:
            json.dump(hist, f)

    field.eval()
    if verbose:
        print(f"[SDE-{method}] done - best val_mse = {best_val:.3e}")
    return field, hist
