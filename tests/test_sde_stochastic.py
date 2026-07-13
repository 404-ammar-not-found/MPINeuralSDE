"""Pipeline/behaviour tests for the stochastic SDE extension (mpineuralode.sde).

Complements tests/test_sde.py with value-level checks of the true-noise
pipeline: multiplicative positivity over the full training horizon, the
additive blow-up band that motivates short-horizon additive runs, solver
dispatch, the EM sigma-hat discretisation-bias curve (regression against the
independently verified reference points), evaluate_sde reference semantics,
best.pth checkpoint round-trips, non-finite epoch rejection, and both
sde_loss modes end-to-end.

The SDE pipeline is now pure PyTorch, so these always run (torch + torchdiffeq
are base dependencies). Long-running Monte-Carlo tests carry @pytest.mark.slow.
"""
from __future__ import annotations

import functools
import math
from dataclasses import replace as _replace

import numpy as np
import pytest
import torch

from mpineuralode import Config
from mpineuralode.sde import (
    LotkaVolterraJax,
    TrueDiagonalSDE,
    evaluate_sde,
    integrate_ode,
    integrate_sde,
    make_sde_field,
    train_sde,
)

_ALL_METHODS = ("NN", "PINN", "MIC", "MPINODE", "Structured")


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _toy_cfg() -> Config:
    return _replace(
        Config(),
        hidden=16, layers=3, sde_hidden=8,
        n_epochs={m: 2 for m in _ALL_METHODS},
        batch_size=4, batch_size_mic=8,
        n_phys_sample=8,
        t_train=2.0, t_eval=2.0,
        sde_n_paths=4,
    )


# --------------------------------------------------------------------------
# 1. Multiplicative noise preserves positivity over the full t_train horizon
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_multiplicative_positivity_128_paths_t30():
    """g = sigma|z| noise keeps every LV path strictly positive over t=30
    (verified path minimum ~0.3 from z0=(1,1) at sigma=0.05 — huge margin)."""
    sys_ = LotkaVolterraJax()
    ts = torch.arange(0.0, 30.0 + 0.1, 0.1)
    z0 = torch.tensor([[1.0, 1.0]]).repeat(128, 1)
    sde = TrueDiagonalSDE(sys_, sigma=0.05, mode="multiplicative")
    tr = integrate_sde(sde, z0, ts, dt=0.01, solver="heun",
                       span=(0.0, 30.1), generator=_gen(0))
    assert tr.shape == (ts.shape[0], 128, 2)
    assert bool(torch.isfinite(tr).all())
    assert bool((tr > 0.0).all())          # strictly positive, all paths/times
    assert float(tr.min()) > 1e-3          # clear of zero (measured ~0.034)


# --------------------------------------------------------------------------
# 2. Additive noise blow-up band: fine at t=5, ~5% of paths failed by t=30
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_additive_failure_fraction_band():
    """Additive g = sigma paths from (1,1): zero failures by t=5, but a
    2-9%% failure fraction (sign-crossed or non-finite) by t=30 — the fact
    that restricts additive-noise benchmark runs to short horizons.
    Verified point estimate: 5.25%% at t=30 (2000 paths)."""
    sys_ = LotkaVolterraJax()
    ts = torch.arange(0.0, 30.0 + 0.1, 0.1)
    n = 800
    z0 = torch.tensor([[1.0, 1.0]]).repeat(n, 1)
    sde = TrueDiagonalSDE(sys_, sigma=0.05, mode="additive")
    tr = integrate_sde(sde, z0, ts, dt=0.01, solver="heun",
                       span=(0.0, 30.1), generator=_gen(0)).detach().cpu().numpy()

    def fail_frac(t: float) -> float:
        st = tr[int(round(t / 0.1))]                      # states at time t
        finite = np.isfinite(st).all(axis=1)
        signcross = finite & (st <= 0.0).any(axis=1)
        return float((~finite | signcross).mean())

    assert fail_frac(5.0) == 0.0
    assert 0.02 <= fail_frac(30.0) <= 0.09


# --------------------------------------------------------------------------
# 3. Solver dispatch: euler and heun both run and differ; unknown name raises
# --------------------------------------------------------------------------

def test_solver_dispatch_euler_vs_heun():
    sys_ = LotkaVolterraJax()
    ts = torch.arange(0.0, 1.0 + 0.1, 0.1)
    z0 = torch.tensor([[1.0, 1.0], [2.0, 0.5]])
    sde = TrueDiagonalSDE(sys_, sigma=0.05, mode="multiplicative")
    out = {}
    for name in ("euler", "heun"):
        # fresh generator seeded identically -> SAME Brownian path per scheme
        tr = integrate_sde(sde, z0, ts, dt=0.02, solver=name,
                           span=(0.0, 1.1), generator=_gen(0))
        assert tr.shape == (ts.shape[0], 2, 2)
        assert bool(torch.isfinite(tr).all())
        out[name] = tr
    # same Brownian path (same seed), different schemes -> different result
    assert float(torch.abs(out["euler"] - out["heun"]).max()) > 1e-6
    with pytest.raises((KeyError, ValueError)):
        integrate_sde(sde, z0, ts, dt=0.02, solver="dopri5",
                      span=(0.0, 1.1), generator=_gen(0))


# --------------------------------------------------------------------------
# 4. EM sigma-hat discretisation bias vs observation dt (regression)
#
# Adapted from the adversarial verifier (verify_sigma-dt-bias): for
# multiplicative LV noise the EM-NLL-optimal sigma-hat is biased HIGH by the
# deterministic Euler drift-curvature error; at the benchmark obs dt=0.1 the
# bias is ~+52%, so sigma_rel ~ 0.5 in headline runs is discretisation bias,
# not model failure. Deterministic, seeded, numpy-only.
# --------------------------------------------------------------------------

_BIAS_ALPHA, _BIAS_BETA, _BIAS_GAMMA, _BIAS_DELTA = 1.5, 1.0, 3.0, 1.0
_BIAS_SIGMA = 0.05
_BIAS_T = 30.0
_BIAS_DT_FINE = 5e-4
_BIAS_Z0 = (5.0, 2.0)          # representative medium LV orbit
_BIAS_N_PATHS = 2048
_BIAS_SEED = 12345

# expected relbias(sigma) at each obs dt, medium orbit (5,2), regression tol
_BIAS_EXPECTED = {              # dt: (mean_relbias, abs_tol)
    0.025: (0.010, 0.006),
    0.05:  (0.080, 0.020),
    0.1:   (0.53,  0.06),
    0.2:   (2.50,  0.25),
    0.4:   (8.9,   1.0),
}


def _lv_drift_np(z):
    x, y = z[..., 0], z[..., 1]
    return np.stack([_BIAS_ALPHA * x - _BIAS_BETA * x * y,
                     _BIAS_DELTA * x * y - _BIAS_GAMMA * y], axis=-1)


def _simulate_milstein(z0, dt_fine, t_total, n_paths, sigma, rng):
    n_steps = int(round(t_total / dt_fine))
    z = np.broadcast_to(np.asarray(z0, float), (n_paths, 2)).copy()
    out = np.empty((n_steps + 1, n_paths, 2))
    out[0] = z
    sq = np.sqrt(dt_fine)
    for k in range(n_steps):
        f = _lv_drift_np(z)
        g = sigma * np.abs(z)
        dw = rng.standard_normal((n_paths, 2)) * sq
        z = z + f * dt_fine + g * dw + 0.5 * sigma ** 2 * z * (dw ** 2 - dt_fine)
        out[k + 1] = z
    return out


def _em_sigmahat(traj_sub, dt_obs):
    """EM-NLL-optimal scalar sigma-hat, drift fixed to truth, g = sigma|z|:
    sigmahat^2 = mean (z_{k+1} - z_k - f dt)^2 / (z^2 dt)."""
    z, znext = traj_sub[:-1], traj_sub[1:]
    r = znext - z - _lv_drift_np(z) * dt_obs
    return float(np.sqrt((r ** 2 / (z ** 2 * dt_obs)).mean()))


@functools.lru_cache(maxsize=1)
def _bias_curve():
    rng = np.random.default_rng(_BIAS_SEED)
    fine = _simulate_milstein(_BIAS_Z0, _BIAS_DT_FINE, _BIAS_T,
                              _BIAS_N_PATHS, _BIAS_SIGMA, rng)
    out = {}
    for dt in _BIAS_EXPECTED:
        stride = int(round(dt / _BIAS_DT_FINE))
        shat = _em_sigmahat(fine[::stride], dt)
        out[dt] = shat / _BIAS_SIGMA - 1.0
    return out


@pytest.mark.slow
def test_sigma_dt_bias_curve_matches_verified_points():
    curve = _bias_curve()
    for dt, (mu, tol) in _BIAS_EXPECTED.items():
        assert abs(curve[dt] - mu) < tol, \
            f"dt={dt}: got {curve[dt]:.4f}, exp {mu}+-{tol}"


@pytest.mark.slow
def test_sigma_dt_bias_positive_and_monotone_in_dt():
    curve = _bias_curve()
    dts = sorted(curve)
    vals = [curve[d] for d in dts]
    assert all(v > 0 for v in vals), "bias must be positive (high) for all dt"
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)), \
        "bias must be monotone increasing in dt"


@pytest.mark.slow
def test_sigma_dt_bias_endpoints():
    """dt=0.1 is NOT fine for multiplicative LV (>30%% bias); the bias
    vanishes toward the finest grid (<3%% at dt=0.025)."""
    curve = _bias_curve()
    assert curve[0.1] > 0.30
    assert curve[0.025] < 0.03


# --------------------------------------------------------------------------
# 5. evaluate_sde semantics
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_evaluate_sde_sigma_metrics_nan_vs_finite():
    """sigma_rel/sigma_mae must be NaN with sde_true_noise='none' (no true g
    to recover) and finite under 'multiplicative'."""
    cfg = _toy_cfg()
    field = make_sde_field(2, cfg, generator=_gen(0))
    sys_ = LotkaVolterraJax()

    sc_none = evaluate_sde(field, sys_, _replace(cfg, sde_true_noise="none"))
    assert math.isnan(sc_none["sigma_rel"])
    assert math.isnan(sc_none["sigma_mae"])
    assert math.isfinite(sc_none["oos_mse"])

    sc_mult = evaluate_sde(
        field, sys_,
        _replace(cfg, sde_true_noise="multiplicative", sde_true_sigma=0.05))
    assert math.isfinite(sc_mult["sigma_rel"])
    assert math.isfinite(sc_mult["sigma_mae"])
    assert sc_mult["sigma_rel"] >= 0.0


@pytest.mark.slow
def test_reference_mean_vs_ode_gap_multiplicative_h30():
    """The evaluation reference under noise is the true-SDE MC mean (what
    evaluate_sde's _reference_mean computes), NOT the ODE: at sigma=0.05
    multiplicative, H=30, the two differ by O(sigma^2) curvature terms —
    verified gap ~4.3 MSE over the OOS ICs (measured 4.38 at 8 paths here).
    Mean-path metrics are therefore never comparable to drift_only ones."""
    sys_ = LotkaVolterraJax()
    cfg = Config()
    ics = torch.tensor(cfg.test_ic_oos, dtype=torch.float32)
    ts = torch.arange(0.0, 30.0 + 0.1, 0.1)
    ode = integrate_ode(sys_, ics, ts, rtol=cfg.rtol_eval, atol=cfg.atol_eval)
    mul = TrueDiagonalSDE(sys_, sigma=0.05, mode="multiplicative")
    paths = [integrate_sde(mul, ics, ts, dt=0.01, solver="heun",
                           span=(0.0, 30.1), generator=_gen(42 + i))
             for i in range(8)]                            # small path count
    ref_mean = torch.stack(paths, dim=0).mean(dim=0)
    assert bool(torch.isfinite(ref_mean).all())
    gap = float(torch.mean((ref_mean - ode) ** 2))
    assert gap > 1.0


# --------------------------------------------------------------------------
# 6. Checkpoint round-trip: best.pth reproduces the returned field exactly
# --------------------------------------------------------------------------

def test_checkpoint_roundtrip_best_pth(tmp_path):
    cfg = _replace(_toy_cfg(), sde_loss="mse")
    field, hist = train_sde("NN", LotkaVolterraJax(), cfg,
                            log_dir=str(tmp_path), verbose=False)
    ckpt = tmp_path / "best.pth"
    assert ckpt.exists()
    # rebuild an identical skeleton, then load the saved state_dict into it
    skeleton = make_sde_field(2, cfg, generator=_gen(0))
    skeleton.load_state_dict(torch.load(str(ckpt)))
    skeleton.eval()
    z = torch.tensor(np.random.RandomState(0).uniform(0.1, 5.0, (16, 2)),
                     dtype=torch.float32)
    with torch.no_grad():
        assert bool(torch.equal(skeleton.f(0.0, z), field.f(0.0, z)))
        assert bool(torch.equal(skeleton.g(0.0, z), field.g(0.0, z)))


# --------------------------------------------------------------------------
# 7. Non-finite epoch rejection (end-to-end forcing)
# --------------------------------------------------------------------------

def test_nonfinite_epochs_rejected_end_to_end(tmp_path):
    """Force every epoch's targets non-finite (NaN sigma in the true SDE makes
    gt NaN from the first step, hence a NaN total loss) and check the guard:
    every epoch is rejected, nothing enters the history, no checkpoint is
    written, and the returned field is the untouched (finite) init."""
    sys_ = LotkaVolterraJax()
    n_ep = 3
    bad = _replace(_toy_cfg(), sde_loss="mse",
                   sde_true_noise="additive", sde_true_sigma=float("nan"),
                   n_epochs={m: n_ep for m in _ALL_METHODS})
    field, hist = train_sde("NN", sys_, bad, log_dir=str(tmp_path),
                            verbose=False)
    assert hist["ep"] == [] and hist["val_mse"] == []   # all epochs rejected
    assert not (tmp_path / "best.pth").exists()          # never checkpointed
    for p in field.parameters():
        assert bool(torch.isfinite(p).all())

    # control: same config with a finite sigma accepts every epoch
    ok = _replace(bad, sde_true_sigma=0.05)
    _, hist_ok = train_sde("NN", sys_, ok, verbose=False)
    assert hist_ok["ep"] == list(range(1, n_ep + 1))


# --------------------------------------------------------------------------
# 8. Both sde_loss modes train end-to-end and checkpoint
# --------------------------------------------------------------------------

# em_nll on the flagship MPINODE (pinn+mic composite around the NLL data
# term); mse on NN keeps the non-slow subtotal within budget — the mse
# composite branches are already covered by tests/test_sde.py.
@pytest.mark.parametrize("loss,method", [("em_nll", "MPINODE"), ("mse", "NN")])
def test_train_sde_two_epochs_both_losses(tmp_path, loss, method):
    cfg = _replace(_toy_cfg(), sde_loss=loss)
    field, hist = train_sde(method, LotkaVolterraJax(), cfg,
                            log_dir=str(tmp_path / loss), verbose=False)
    assert len(hist["ep"]) == 2
    assert all(math.isfinite(v) for v in hist["total"])
    assert all(math.isfinite(v) for v in hist["data"])
    assert (tmp_path / loss / "best.pth").exists()
