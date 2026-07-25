"""External stochastic baselines to compare MPINODE-SDE against.

The pipeline's own ``evaluate_sde`` scores a single ``SDEField``. Other
stochastic methods (deep ensembles, MC-dropout, latent SDEs) produce a path
ensemble a different way, so this module adds the seam that lets *any* path
producer be scored on the **same** three axes (+ diffusion recovery):

    score_predictor(predict, system, cfg) -> {oos_mse, long_mse, ham_drift,
                                              sigma_rel, path_std, ...}

where ``predict(ics, times, n_paths, seed) -> (n_paths, T, B, d)``.

Shipped baseline: ``DeepEnsemble`` (M Neural-ODE drifts, ensemble spread = the
uncertainty) — the strongest cheap UQ competitor, and proof the seam works.
``MCDropout`` and ``LatentSDE`` are registered as not-yet-built stubs; Latent
SDE needs the optional ``torchsde`` dependency. See ``RESEARCH_DIRECTION.md``.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from mpinode_core.config import Config
from mpinode_sde.device import resolve_device
from mpinode_sde.integrate import integrate_ode, integrate_sde, sde_n_steps
from mpinode_sde.systems import make_true_sde
from mpinode_sde.training import train_sde

_ROLE_STRIDE = 1_000_003


def _gen(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(seed) & 0x7FFF_FFFF)
    return g


def score_predictor(predict, system, cfg: Config, *, sigma_fn=None,
                    device: torch.device | str = "auto") -> dict:
    """Score an arbitrary path predictor on MPINODE's home-turf axes.

    ``predict(ics, times, n_paths, seed) -> (n_paths, T, B, d)`` is the only
    thing a baseline must supply. ``sigma_fn(states) -> g`` is optional; a
    baseline without an explicit diffusion (ensemble/dropout) leaves
    ``sigma_rel = NaN`` — which is itself a result (only the SDE family recovers
    the true g). Mirrors ``evaluate_sde`` so numbers are directly comparable.
    """
    device = resolve_device(device)   # "auto" -> cuda | mps | cpu
    system = system.to(device).eval()
    with torch.no_grad():
        base = int(cfg.seed)
        role = lambda r: base + r * _ROLE_STRIDE          # noqa: E731

        t_train = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt,
                               dtype=torch.float32, device=device)
        t_long = torch.arange(0, cfg.t_eval + cfg.dt, cfg.dt,
                              dtype=torch.float32, device=device)
        ics_oos = torch.tensor(cfg.test_ic_oos, dtype=torch.float32, device=device)

        true_noise = cfg.sde_true_noise != "none"
        true_field = make_true_sde(system, cfg).to(device) if true_noise else None
        n_paths = max(1, cfg.sde_n_paths)

        def ref_mean(ics, times, r):
            if true_noise:
                # Batched MC: per-path CPU generators (bit-identical to the loop),
                # folded into the batch dim so one rollout replaces n_paths.
                B, d = ics.shape
                n_steps = sde_n_steps(times, cfg.sde_dt)
                noise = torch.stack(
                    [torch.randn((n_steps, B, d), generator=_gen(role(r) + i),
                                 dtype=ics.dtype) for i in range(n_paths)],
                    dim=0).permute(1, 0, 2, 3).reshape(n_steps, n_paths * B, d)
                out = integrate_sde(true_field, ics.repeat(n_paths, 1), times,
                                    dt=cfg.sde_dt, solver=cfg.sde_solver,
                                    noise=noise)                 # (T, P*B, d)
                return out.reshape(out.shape[0], n_paths, B, d).mean(dim=1)  # (T,B,d)
            return integrate_ode(system, ics, times,
                                 rtol=cfg.rtol_eval, atol=cfg.atol_eval)

        def mean_mse(ics, times, rm, rr):
            model_mean = predict(ics, times, n_paths, role(rm)).mean(dim=0)
            return ((model_mean - ref_mean(ics, times, rr)) ** 2).mean().cpu().item()

        oos_mse = mean_mse(ics_oos, t_train, 2, 3)
        long_mse = mean_mse(ics_oos, t_long, 4, 5)

        ens = predict(ics_oos[:1], t_long, n_paths, role(6))[:, :, 0]   # (P, T, d)
        ref_traj = ref_mean(ics_oos[:1], t_long, 7)[:, 0]              # (T, d)
        H0 = system.hamiltonian(ref_traj)[0]
        if bool(torch.isnan(H0.detach().cpu())):
            ham_drift = float("nan")
        else:
            rel = torch.abs(system.hamiltonian(ens) - H0) / (torch.abs(H0) + 1e-12)
            ham_drift = rel[:, -(rel.shape[1] // 3):].mean().cpu().item()

        m_ens = predict(ics_oos, t_train, n_paths, role(2))
        path_std = m_ens.std(dim=0, unbiased=False).mean().cpu().item()

        if true_noise and sigma_fn is not None:
            t0 = torch.zeros((), device=device)
            states = ref_mean(ics_oos, t_long, 4).reshape(-1, ics_oos.shape[-1])
            idx = torch.randperm(states.shape[0], generator=_gen(role(0)))[
                :min(cfg.n_phys_sample, states.shape[0])].to(device)
            pts = states[idx]
            g_pred, g_true = sigma_fn(t0, pts), true_field.g(t0, pts)
            num = torch.sum(torch.abs(g_pred - g_true), dim=-1)
            den = torch.sum(torch.abs(g_true), dim=-1) + 1e-12
            sigma_rel = (num / den).mean().cpu().item()
        else:
            sigma_rel = float("nan")

    return dict(oos_mse=oos_mse, long_mse=long_mse, ham_drift=ham_drift,
                sigma_rel=sigma_rel, path_std=path_std)


class DeepEnsemble:
    """Deep ensemble of Neural-ODE drifts (Lakshminarayanan et al., 2017).

    M independently-seeded ``NN`` SDE fields; the ensemble of member drifts
    (integrated as ODEs) is the predictive distribution. No explicit diffusion,
    so ``sigma_rel`` is NaN — epistemic spread only.
    """

    name = "DeepEnsemble"

    def __init__(self, members: int = 5):
        self.members = members
        self.fields: list = []

    def fit(self, system, cfg: Config, *, device="auto", verbose=False):
        device = resolve_device(device)   # "auto" -> cuda | mps | cpu
        self.fields = []
        for m in range(self.members):
            cfg_m = replace(cfg, seed=cfg.seed + 100 * (m + 1))
            field, _ = train_sde("NN", system, cfg_m, verbose=verbose, device=device)
            self.fields.append(field.to(device).eval())
        return self

    def predict(self, ics, times, n_paths, seed):
        # ensemble members ARE the "paths"; n_paths/seed unused (deterministic drifts)
        return torch.stack(
            [integrate_ode(f.f, ics, times) for f in self.fields], dim=0)

    def evaluate(self, system, cfg, *, device="auto"):
        return score_predictor(self.predict, system, cfg, device=device)


# Registry: name -> zero-arg factory. Ours is scored by evaluate_sde directly.
# MCDropout and LatentSDE are appended at the bottom of this module: they live
# in baselines_extra, which imports score_predictor from here, so a top-level
# import would be a cycle.
BASELINES = {
    "DeepEnsemble": DeepEnsemble,
}


def _selfcheck():
    """Tiny end-to-end check: ensemble trains, scores finite, has real spread."""
    from mpinode_core import LotkaVolterra
    cfg = replace(Config(), sde_true_noise="multiplicative", sde_n_paths=4)
    cfg.n_epochs = {m: 3 for m in ("NN", "PINN", "MIC", "MPINODE", "Structured")}
    de = DeepEnsemble(members=2).fit(LotkaVolterra(), cfg, verbose=False)
    m = de.evaluate(LotkaVolterra(), cfg)
    import math
    assert math.isfinite(m["oos_mse"]) and math.isfinite(m["long_mse"]), m
    assert m["path_std"] > 0.0, "ensemble members collapsed to identical paths"
    assert math.isnan(m["sigma_rel"]), "ensemble has no explicit sigma"
    print("baselines self-check OK:", {k: round(v, 4) for k, v in m.items()})


if __name__ == "__main__":
    _selfcheck()

# Bottom import, deliberately: baselines_extra imports score_predictor from
# this module, so registering at the top would be an import cycle.
from mpinode_sde.baselines_extra import LatentSDE, MCDropout  # noqa: E402

BASELINES.update(MCDropout=MCDropout, LatentSDE=LatentSDE)
