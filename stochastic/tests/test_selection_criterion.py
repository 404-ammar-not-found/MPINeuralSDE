"""The checkpoint-selection criterion must not reward a dead diffusion head.

`train_sde` used to pick `best.pth` by pathwise MSE of a stochastic model
rollout against the *deterministic* ODE. For a model path z with E[z] = z*,

    E[(z - z*)^2] = bias^2 + Var(z)

and the model controls Var(z) only through g_theta, so that criterion is
strictly decreasing as g -> 0 no matter how good the drift is: it selects the
least stochastic checkpoint on offer. Every diffusion-recovery number produced
under it is an artefact of the selection rule, not of training.

These tests pin both halves of that statement: the old criterion really is
minimised by collapse, and the replacement (held-out Euler-Maruyama transition
pseudo-NLL) really is not.
"""
from __future__ import annotations

import torch

from mpinode_core import Config, LotkaVolterra
from mpinode_sde.integrate import integrate_ode, integrate_sde
from mpinode_sde.losses import em_nll_loss
from mpinode_sde.systems import TrueDiagonalSDE

# Diffusion multipliers spanning "dead" to "far too big".
_MULTS = (0.01, 0.25, 0.5, 1.0, 2.0, 4.0)


class _ScaledDiffusion:
    """True drift, diffusion scaled by `mult` — isolates g from drift error."""

    def __init__(self, true_sde: TrueDiagonalSDE, mult: float):
        self._sde = true_sde
        self._mult = float(mult)

    def f(self, t, z):
        return self._sde.f(t, z)

    def g(self, t, z):
        return self._mult * self._sde.g(t, z)


def _fixture(sigma: float = 0.05, n_ic: int = 8, t_end: float = 5.0):
    """Held-out trajectories from the true SDE, plus its noise-free ODE path."""
    cfg = Config()
    system = LotkaVolterra()
    true_sde = TrueDiagonalSDE(system, sigma=sigma, mode="multiplicative")
    ts = torch.arange(0, t_end + cfg.dt, cfg.dt, dtype=torch.float32)
    z0 = 0.5 + 2.0 * torch.rand(n_ic, 2,
                                generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        traj = integrate_sde(true_sde, z0, ts, dt=cfg.sde_dt, solver="heun",
                             generator=torch.Generator().manual_seed(555))
        ode = integrate_ode(system, z0, ts, rtol=cfg.rtol_eval,
                            atol=cfg.atol_eval)
    return cfg, true_sde, ts, z0, traj, ode


def _nll_curve(true_sde, ts, traj, cfg):
    with torch.no_grad():
        return [float(em_nll_loss(_ScaledDiffusion(true_sde, m), traj, ts,
                                  var_eps=cfg.sde_var_eps))
                for m in _MULTS]


def _mse_vs_ode_curve(true_sde, ts, z0, ode, cfg):
    """The retired criterion: stochastic rollout vs the noise-free ODE."""
    out = []
    with torch.no_grad():
        for m in _MULTS:
            pred = integrate_sde(_ScaledDiffusion(true_sde, m), z0, ts,
                                 dt=cfg.sde_dt, solver=cfg.sde_solver,
                                 generator=torch.Generator().manual_seed(777))
            out.append(float(((pred - ode) ** 2).mean()))
    return out


def test_retired_criterion_is_minimised_by_a_dead_diffusion_head():
    """Documents the defect: MSE-vs-ODE rewards collapse monotonically."""
    cfg, true_sde, ts, z0, _, ode = _fixture()
    curve = _mse_vs_ode_curve(true_sde, ts, z0, ode, cfg)

    assert curve == sorted(curve), (
        f"expected MSE-vs-ODE to increase with diffusion magnitude, got "
        f"{dict(zip(_MULTS, curve))}")
    # The dead head wins outright against the true diffusion magnitude.
    assert curve[0] < curve[_MULTS.index(1.0)], dict(zip(_MULTS, curve))


def test_held_out_nll_does_not_reward_a_dead_diffusion_head():
    """The replacement criterion strictly prefers the truth over collapse."""
    cfg, true_sde, ts, _, traj, _ = _fixture()
    curve = _nll_curve(true_sde, ts, traj, cfg)

    dead = curve[0]
    truth = curve[_MULTS.index(1.0)]
    assert dead > truth, (
        f"dead head must score WORSE than the true diffusion under the NLL; "
        f"got dead={dead:.4g} vs truth={truth:.4g}")

    # And the optimum is bounded away from collapse. (It sits above the true
    # multiplier because the Euler-Maruyama pseudo-likelihood is biased high in
    # sigma at coarse observation dt -- a separate, documented effect. What
    # matters here is only that the argmin is not at the boundary.)
    argmin = _MULTS[min(range(len(curve)), key=curve.__getitem__)]
    assert argmin >= 0.5, f"NLL argmin collapsed to {argmin}: {dict(zip(_MULTS, curve))}"


def test_train_sde_records_which_criterion_selected_the_checkpoint():
    """A criterion swap must never be silent."""
    from dataclasses import replace

    from mpinode_sde import train_sde

    cfg = replace(Config(), sde_true_noise="multiplicative", t_train=2.0,
                  n_val=4, batch_size=4)
    cfg.n_epochs = {m: 2 for m in ("NN", "PINN", "MIC", "MPINODE", "Structured")}
    _, hist = train_sde("NN", LotkaVolterra(), cfg, verbose=False, device="cpu")
    assert hist["val_criterion"] == "em_nll", hist["val_criterion"]

    cfg_det = replace(cfg, sde_true_noise="none")
    _, hist_det = train_sde("NN", LotkaVolterra(), cfg_det, verbose=False,
                            device="cpu")
    assert hist_det["val_criterion"] == "mse_vs_ode", hist_det["val_criterion"]
