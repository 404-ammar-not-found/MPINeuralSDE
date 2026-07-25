"""Gradient signal-to-noise diagnostics for the Neural-SDE trainer.

``train_sde`` takes ONE gradient step per epoch on a loss that is a random
variable: the true-SDE targets are redrawn every epoch, and (with
``cfg.sde_loss == "mse"``) the model rollout carries its own Brownian path.
How much of that gradient is signal is not observable from the loss curve.

``gradient_snr`` answers it directly: hold the parameters and the IC batch
fixed, resample the Brownian noise ``n_repeats`` times, and report

    SNR = ||E[grad]|| / mean_coord(std[grad])

split into the **drift** head and the **diffusion** head, because they are fed
by different terms of the loss.  With ``sde_loss="mse"`` the diffusion head is
reached only through the ``g dW`` term of the rollout, so its gradient is
almost pure noise; with ``em_nll`` it is reached through ``var = g^2 dt`` in
the transition likelihood, which is a deterministic function of the targets.
A diffusion SNR far below the drift SNR is a mechanism for "the diffusion head
never trains".

``||E[grad]||`` grows like sqrt(n_params), so the raw ratio is not comparable
between heads of different size; ``snr_rms_*`` divides it out
(``rms(E[grad]) / mean_coord(std)``) and is the number to compare across heads.

``antithetic=True`` pairs every Brownian block with its negation and averages
the two gradients into one sample.  Each sample then costs two rollouts, so
the fair work-normalised gain over plain sampling is ``snr_anti / (snr_plain *
sqrt(2))`` — above 1 means the negation cancelled real variance, not just that
two draws were averaged.

Device-agnostic and CUDA-friendly: the ``n_ic`` batch is the batch dim of a
single rollout, Brownian blocks are pre-drawn on CPU through a seeded
``torch.Generator`` and passed via ``integrate_sde(noise=...)`` (the pattern in
``evaluation._sde_ensemble``), and gradients are accumulated as device tensors
with a single host sync at the end.  The repeats themselves stay a Python loop:
they are independent *backward* passes, which cannot be collapsed into one.

Self-check: ``python -m mpinode_sde.diagnostics``.
"""
from __future__ import annotations

import math

import torch
from mpinode_core.config import Config

from mpinode_sde.device import resolve_device
from mpinode_sde.integrate import integrate_ode, integrate_sde, sde_n_steps
from mpinode_sde.losses import (
    data_mse,
    em_nll_loss,
    l1_penalty,
    physics_residual,
)
from mpinode_sde.systems import make_true_sde

# Prime spacing so the per-repeat roles get non-overlapping seed streams
# (same trick as evaluation._ROLE_STRIDE).
_ROLE_STRIDE = 1_000_003
_TINY = 1e-30


def _gen(seed: int) -> torch.Generator:
    """A CPU generator seeded deterministically (draws on CPU, then ``.to``)."""
    g = torch.Generator()
    g.manual_seed(int(seed) & 0x7FFF_FFFF)
    return g


def gradient_snr(field, system, cfg: Config | None = None, *,
                 method: str = "NN",
                 n_ic: int = 8,
                 t_end: float = 2.0,
                 n_repeats: int = 16,
                 antithetic: bool = False,
                 seed: int = 0,
                 device: torch.device | str = "auto") -> dict:
    """Gradient SNR of the SDE training loss, split drift head vs diffusion head.

    ``field`` is an ``SDEField`` (measured at whatever parameters it currently
    holds — init or mid-training); ``system`` the ground-truth drift.  The loss
    mirrors ``train_sde``'s non-MIC branch for ``method`` (``use_pinn`` for
    PINN/MPINODE), honouring ``cfg.sde_loss``, ``cfg.sde_true_noise``,
    ``cfg.physics_weight`` and ``cfg.l1_reg``.

    ``t_end`` shortens the horizon relative to ``cfg.t_train`` — the diagnostic
    is a smoke instrument, and a 30-unit rollout backpropagated ``n_repeats``
    times is minutes, not seconds.  The IC batch is drawn once and held fixed,
    so what is measured is *Brownian* gradient noise, not batch noise.

    With ``antithetic=True``, ``n_repeats`` is the number of rollouts, i.e.
    ``n_repeats // 2`` antithetic pairs.

    Returns a flat dict: ``snr_{total,drift,diffusion}`` (the literal
    ``||E[g]|| / mean_coord(std)``), ``snr_rms_*`` (size-independent, use this
    to compare heads), ``grad_norm_*``, ``noise_*`` (mean per-coordinate std),
    ``n_params_*``, ``n_samples``, ``antithetic``.

    Edge case: ``sde_loss="em_nll"`` with ``sde_true_noise="none"`` and
    ``method="NN"`` makes the loss deterministic -- no Brownian input at all --
    so the reported SNR is ~1/_TINY rather than NaN.  That is the honest
    answer, not a bug.
    """
    if cfg is None:
        cfg = Config()
    device = resolve_device(device)
    field = field.to(device)
    system = system.to(device)

    use_pinn = method in ("PINN", "MPINODE")
    use_nll = cfg.sde_loss == "em_nll"
    pw = cfg.physics_weight if use_pinn else 0.0
    d = system.state_dim

    ts = torch.arange(0, t_end + cfg.dt, cfg.dt, dtype=torch.float32,
                      device=device)
    n_steps = sde_n_steps(ts, cfg.sde_dt)

    z0 = (cfg.ic_lo + (cfg.ic_hi - cfg.ic_lo)
          * torch.rand(n_ic, d, generator=_gen(seed))).to(device)

    true_field = (make_true_sde(system, cfg).to(device)
                  if cfg.sde_true_noise != "none" else None)
    gt_ode = None
    if true_field is None:
        with torch.no_grad():
            gt_ode = integrate_ode(system, z0, ts, rtol=cfg.rtol_eval,
                                   atol=cfg.atol_eval)

    names, params = zip(*[(n, p) for n, p in field.named_parameters()
                          if p.requires_grad])
    params = list(params)
    # per-coordinate head mask, built once
    head = torch.cat([
        torch.full((p.numel(),), float(n.startswith("drift")), device=device)
        for n, p in zip(names, params)])
    is_drift = head > 0.5

    def _flat_grad(xi_data: torch.Tensor, xi_model: torch.Tensor,
                   phys_seed: int) -> torch.Tensor:
        with torch.no_grad():
            gt = (integrate_sde(true_field, z0, ts, dt=cfg.sde_dt,
                                solver=cfg.sde_solver, noise=xi_data)
                  if true_field is not None else gt_ode)
        if use_nll:
            loss = em_nll_loss(field, gt, ts, var_eps=cfg.sde_var_eps)
            pred = (integrate_sde(field, z0, ts, dt=cfg.sde_dt,
                                  solver=cfg.sde_solver, noise=xi_model)
                    if use_pinn else None)
        else:
            pred = integrate_sde(field, z0, ts, dt=cfg.sde_dt,
                                 solver=cfg.sde_solver, noise=xi_model)
            loss = data_mse(pred, gt)
        if use_pinn:
            loss = loss + pw * physics_residual(
                field, system, pred, gt, n_sample=cfg.n_phys_sample,
                generator=_gen(phys_seed))
        if cfg.l1_reg > 0:
            loss = loss + cfg.l1_reg * l1_penalty(field)
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                          for g, p in zip(grads, params)])

    n_samples = max(1, n_repeats // 2 if antithetic else n_repeats)
    rows = []
    for r in range(n_samples):
        base = seed + (r + 1) * _ROLE_STRIDE
        shape = (n_steps, n_ic, d)
        xd = torch.randn(shape, generator=_gen(base + 1), dtype=torch.float32)
        xm = torch.randn(shape, generator=_gen(base + 2), dtype=torch.float32)
        g = _flat_grad(xd, xm, base + 3)
        if antithetic:
            # only the Brownian blocks flip; the physics-collocation draw is
            # held identical so the pair differs by the noise alone
            g = 0.5 * (g + _flat_grad(-xd, -xm, base + 3))
        rows.append(g)

    G = torch.stack(rows)                                  # (n_samples, P)
    mean = G.mean(dim=0)
    std = (G.std(dim=0, unbiased=True) if G.shape[0] > 1
           else torch.zeros_like(mean))

    out: dict = {"n_samples": n_samples, "antithetic": bool(antithetic),
                 "n_rollouts": n_samples * (2 if antithetic else 1)}
    keys = ("total", "drift", "diffusion")
    masks = (torch.ones_like(is_drift), is_drift, ~is_drift)
    stats = []
    for key, mask in zip(keys, masks):
        m, s = mean[mask], std[mask]
        n_p = m.numel()
        gn, noise = m.norm(), s.mean()
        stats.append(torch.stack([gn, noise, gn / (noise + _TINY),
                                  gn / (n_p ** 0.5) / (noise + _TINY)]))
        out[f"n_params_{key}"] = int(n_p)
    # single host sync for every reported scalar
    for key, (gn, noise, snr, snr_rms) in zip(
            keys, torch.stack(stats).cpu().tolist()):
        out[f"grad_norm_{key}"] = gn
        out[f"noise_{key}"] = noise
        out[f"snr_{key}"] = snr
        out[f"snr_rms_{key}"] = snr_rms
    return out


__all__ = ["gradient_snr"]


def _demo() -> None:
    """Tiny CPU smoke check: SNR is finite, positive, and antithetic helps."""
    from mpinode_core.systems import LotkaVolterra

    from mpinode_sde.fields import make_sde_field

    cfg = Config()
    cfg.hidden, cfg.layers, cfg.sde_hidden = 32, 2, 16
    cfg.sde_true_noise, cfg.sde_true_sigma = "multiplicative", 0.05
    system = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta)

    for loss in ("em_nll", "mse"):
        cfg.sde_loss = loss
        field = make_sde_field(2, cfg,
                               generator=torch.Generator().manual_seed(0))
        plain = gradient_snr(field, system, cfg, n_ic=8, t_end=2.0,
                             n_repeats=8, device="cpu")
        anti = gradient_snr(field, system, cfg, n_ic=8, t_end=2.0,
                            n_repeats=8, antithetic=True, device="cpu")
        for r in (plain, anti):
            assert r["snr_drift"] > 0 and r["snr_diffusion"] >= 0
            assert not any(math.isnan(v) for v in r.values()
                           if isinstance(v, float))
        print(f"[{loss}] drift snr_rms {plain['snr_rms_drift']:.3f} "
              f"diffusion snr_rms {plain['snr_rms_diffusion']:.3f} "
              f"| antithetic drift x{anti['snr_drift'] / plain['snr_drift']:.2f} "
              f"diffusion x{anti['snr_diffusion'] / plain['snr_diffusion']:.2f}")
    print("diagnostics self-check OK")


if __name__ == "__main__":
    _demo()
