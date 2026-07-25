"""Stochastic evaluation for SDE models, mirroring mpinode.evaluation.

Pure-torch port (no jax/diffrax/equinox). A stochastic model cannot be scored by
pathwise MSE of one sample against the deterministic ODE — that measures
irreducible noise, not model error (see docs/sde_stochastic_math.md, Claim 3/4).
Instead we compare **Monte-Carlo mean paths**: the model is rolled out for
``cfg.sde_n_paths`` independent sample paths per IC, and the ensemble mean is
compared against the ensemble mean of the *reference* process (the true SDE when
``cfg.sde_true_noise != "none"``, otherwise the deterministic ODE).

Reported scalars:
  in_mse, oos_mse, long_mse  mean-path MSE (ensemble mean vs reference mean)
  ham_drift                  expected relative Hamiltonian drift over paths
  sigma_rel, sigma_mae       diffusion recovery vs the true g (NaN if no noise)
  g_ratio                    E[g_pred]/E[g_true] -- the VARIANCE-COLLAPSE GATE
  g_log_ratio                E|log(g_pred/g_true)| -- symmetric sigma error
  path_std                   mean marginal std across model paths (stochasticity)
  {oos,long}_*               distributional scores vs the reference ENSEMBLE
                             (energy distance, sliced/1-D W2, MMD, CRPS, rank
                             histogram, coverage), each with an MC stderr

CAUTION on the mean-path and sigma_rel scalars, kept for continuity with older
runs but NOT adjudicating metrics:

  * mean-path MSE is blind to spread. A model with g == 0 and a perfect drift
    scores perfectly on it, so it cannot distinguish a Neural SDE from the
    Neural ODE it may have silently collapsed into.
  * ``sigma_rel`` saturates at exactly 1.0 as g_pred -> 0 while being unbounded
    above for overshoot, so it ranks a dead diffusion head above any honest
    over-estimate. An untrained field scores ~0.97 on it. Use ``g_log_ratio``
    to adjudicate and ``g_ratio`` as a gate: a model with g_ratio -> 0 is
    degenerate and should not be eligible to win a distributional axis however
    well it scores elsewhere.

``ham_drift`` measures deviation from the INITIAL value of H. Under a genuinely
stochastic process the true H does not stay constant -- it drifts at a rate set
by Ito's lemma -- so "least drift" is not "most physical" and a frozen model
wins this metric. See PREREGISTRATION.md Amendment 1 for the exact law, which
is solver-dependent (the Heun default integrates Stratonovich, not Ito).

``drift_only=True`` integrates f_theta as an ODE (the mean dynamics), bypassing
the diffusion — the clean apples-to-apples comparison against torch baselines.
"""
from __future__ import annotations

import torch

from mpinode_core.config import Config
from mpinode_sde.device import resolve_device
from mpinode_sde.integrate import integrate_ode, integrate_sde, sde_n_steps
from mpinode_sde.systems import make_true_sde

# Prime spacing so distinct evaluation roles / paths get non-overlapping,
# deterministic CPU-generator seed streams (mirrors jax.random.split roles).
_ROLE_STRIDE = 1_000_003


def _gen(seed: int) -> torch.Generator:
    """A CPU generator seeded deterministically (draws happen on CPU, then .to)."""
    g = torch.Generator()
    g.manual_seed(int(seed) & 0x7FFF_FFFF)
    return g


def _sde_ensemble(field, ics, times, seed, n_paths, cfg):
    """(n_paths, T, B, d): n_paths independent Brownian realisations, batched.

    Each path's raw increments are still drawn with its own CPU generator
    ``_gen(seed+i)`` (bit-identical to the old per-path loop), then stacked into
    the batch dim so ONE ``integrate_sde`` over ``n_paths*B`` rows replaces
    ``n_paths`` sequential rollouts -- a large CUDA win at identical numerics.
    """
    B, d = ics.shape
    n_steps = sde_n_steps(times, cfg.sde_dt)
    noise = torch.stack(
        [torch.randn((n_steps, B, d), generator=_gen(seed + i), dtype=ics.dtype)
         for i in range(n_paths)], dim=0)                  # (P, n_steps, B, d)
    noise = noise.permute(1, 0, 2, 3).reshape(n_steps, n_paths * B, d)
    ics_tiled = ics.repeat(n_paths, 1)                     # row p*B+b == ics[b]
    out = integrate_sde(field, ics_tiled, times, dt=cfg.sde_dt,
                        solver=cfg.sde_solver, noise=noise)   # (T, P*B, d)
    T = out.shape[0]
    return out.reshape(T, n_paths, B, d).permute(1, 0, 2, 3)  # (P, T, B, d)


def evaluate_sde(field, system, cfg: Config, *,
                 generator: torch.Generator | None = None,
                 drift_only: bool = False,
                 distributional: bool = True,
                 device: torch.device | str = "auto") -> dict:
    """Three-axis + diffusion-recovery report for an SDE field.

    Caution: ``drift_only=True`` collapses ``n_paths`` to 1, so if
    ``cfg.sde_true_noise != "none"`` the reference degenerates to a *single*
    noisy true-SDE sample path — the resulting MSEs are dominated by
    reference noise, not model error. For a drift-vs-ODE comparison pass a
    cfg with ``sde_true_noise="none"`` (see ``scripts/run_full_experiment_grid.py``).
    """
    device = resolve_device(device)   # "auto" -> cuda | mps | cpu

    with torch.no_grad():
        field = field.to(device).eval()
        system = system.to(device).eval()

        # Base seed for all evaluation roles: reproducible from cfg.seed, or
        # drawn from the passed generator so callers can decorrelate runs.
        if generator is None:
            base = int(cfg.seed)
        else:
            base = int(torch.randint(0, 2**31 - 1, (1,),
                                     generator=generator).item())

        def role(r: int) -> int:
            return base + r * _ROLE_STRIDE

        t_train = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt,
                               dtype=torch.float32, device=device)
        t_long = torch.arange(0, cfg.t_eval + cfg.dt, cfg.dt,
                              dtype=torch.float32, device=device)
        ics_in = torch.tensor(cfg.test_ic_in, dtype=torch.float32, device=device)
        ics_oos = torch.tensor(cfg.test_ic_oos, dtype=torch.float32, device=device)

        true_noise = cfg.sde_true_noise != "none"
        true_field = make_true_sde(system, cfg).to(device) if true_noise else None
        n_paths = 1 if drift_only else max(1, cfg.sde_n_paths)

        def _reference_ensemble(ics, times, r):
            """(P, T, B, d) reference paths — the true SDE, else the ODE once."""
            if true_noise:
                return _sde_ensemble(true_field, ics, times, role(r), n_paths, cfg)
            return integrate_ode(system, ics, times,
                                 rtol=cfg.rtol_eval, atol=cfg.atol_eval)[None]

        def _reference_mean(ics, times, r):
            """Ensemble mean of the reference process (true SDE or ODE)."""
            return _reference_ensemble(ics, times, r).mean(dim=0)

        def _model_ensemble(ics, times, r):
            """(n_paths, T, B, d) model paths; drift_only collapses to one ODE path."""
            if drift_only:
                return integrate_ode(field.f, ics, times,
                                     rtol=cfg.rtol_eval,
                                     atol=cfg.atol_eval)[None]
            return _sde_ensemble(field, ics, times, role(r), n_paths, cfg)

        def _mean_mse(ics, times, rm, rr):
            model_mean = _model_ensemble(ics, times, rm).mean(dim=0)
            ref_mean = _reference_mean(ics, times, rr)
            return ((model_mean - ref_mean) ** 2).mean().cpu().item()

        in_mse = _mean_mse(ics_in, t_train, 0, 1)
        oos_mse = _mean_mse(ics_oos, t_train, 2, 3)
        long_mse = _mean_mse(ics_oos, t_long, 4, 5)

        # --- expected Hamiltonian drift over the model ensemble (Claim 8) ---
        ens = _model_ensemble(ics_oos[:1], t_long, 6)[:, :, 0]     # (n_paths, T, d)
        ref_traj = _reference_mean(ics_oos[:1], t_long, 7)[:, 0]   # (T, d)
        H0 = system.hamiltonian(ref_traj)[0]
        if bool(torch.isnan(H0.detach().cpu())):
            ham_drift = float("nan")
        else:
            H_paths = system.hamiltonian(ens)                     # (n_paths, T)
            rel = torch.abs(H_paths - H0) / (torch.abs(H0) + 1e-12)
            n = rel.shape[1]
            ham_drift = rel[:, -(n // 3):].mean().cpu().item()    # E over paths & tail

        # --- diffusion recovery: g_theta vs known g_true on eval states (Claim 9) ---
        if true_noise:
            t0 = torch.zeros((), dtype=torch.float32, device=device)
            ref_states = _reference_mean(ics_oos, t_long, 4)      # (T, B, d)
            flat = ref_states.reshape(-1, ref_states.shape[-1])
            N = flat.shape[0]
            n_pts = min(cfg.n_phys_sample, N)
            idx = torch.randperm(N, generator=_gen(role(0)))[:n_pts].to(device)
            pts = flat[idx]
            g_pred = field.g(t0, pts)
            g_true = true_field.g(t0, pts)
            num = torch.sum(torch.abs(g_pred - g_true), dim=-1)
            den = torch.sum(torch.abs(g_true), dim=-1) + 1e-12
            sigma_rel = (num / den).mean().cpu().item()
            sigma_mae = torch.abs(g_pred - g_true).mean().cpu().item()
            # sigma_rel saturates at exactly 1.0 as g_pred -> 0 but is unbounded
            # above for overshoot, so it ranks a DEAD diffusion head above any
            # honest over-estimate. That is provable from the definition and is
            # not a property of any particular run. Two replacements:
            #   g_log_ratio  symmetric in over/under-estimation (the adjudicator)
            #   g_ratio      the variance-collapse gate; -> 0 means the "SDE"
            #                has silently become an ODE, whatever else it scores.
            g_log_ratio = torch.abs(
                torch.log((g_pred + 1e-30) / (g_true + 1e-30))).mean().cpu().item()
            g_ratio = (g_pred.mean() / (g_true.mean() + 1e-30)).cpu().item()
        else:
            sigma_rel = float("nan")
            sigma_mae = float("nan")
            g_log_ratio = float("nan")
            g_ratio = float("nan")

        # --- stochasticity indicator: mean marginal std across model paths ---
        dist: dict = {}
        if drift_only:
            path_std = 0.0
        else:
            m_ens = _model_ensemble(ics_oos, t_train, 2)          # (n_paths, T, B, d)
            # ddof=0 to match jnp.std (population std; also avoids NaN at n_paths=1)
            path_std = m_ens.std(dim=0, unbiased=False).mean().cpu().item()

            if distributional:
                # Mean-path MSE is blind to spread -- a model with g == 0 and a
                # perfect drift scores perfectly on it. These compare the whole
                # law, each with a bootstrap MC standard error so a gap below MC
                # error can be reported as null.
                #
                # t=0 is dropped: every path starts at the same IC, so that
                # marginal is a point mass and would spike the rank histogram.
                from mpinode_sde.metrics import ensemble_report
                for tag, times, rm, rr in (("oos", t_train, 2, 3),
                                           ("long", t_long, 4, 5)):
                    mo = m_ens if tag == "oos" else _model_ensemble(ics_oos,
                                                                    times, rm)
                    ro = _reference_ensemble(ics_oos, times, rr)
                    rep = ensemble_report(mo[:, 1:], ro[:, 1:],
                                          generator=_gen(role(8)))
                    dist.update({f"{tag}_{k}": v for k, v in rep.items()})

    return dict(in_mse=in_mse, oos_mse=oos_mse, long_mse=long_mse,
                ham_drift=ham_drift, sigma_rel=sigma_rel, sigma_mae=sigma_mae,
                g_log_ratio=g_log_ratio, g_ratio=g_ratio,
                path_std=path_std, **dist)
