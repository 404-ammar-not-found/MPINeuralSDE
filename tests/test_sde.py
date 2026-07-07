"""Tests for the Neural SDE extension (mpineuralode.sde, JAX/diffrax).

Skipped entirely if the sde extra (jax/diffrax/equinox/optax) is missing.
"""
from __future__ import annotations

import math
from dataclasses import replace as _replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("diffrax")

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402

from mpineuralode import Config, NeuralODEField  # noqa: E402
from mpineuralode.sde import (  # noqa: E402
    METHODS_SDE,
    DiffusionHead,
    LotkaVolterraJax,
    SDEField,
    TrueDiagonalSDE,
    drift_from_torch,
    em_nll_loss,
    evaluate_sde,
    integrate_ode,
    integrate_sde,
    make_sde_field,
    make_true_sde,
    train_sde,
)


def _toy_cfg() -> Config:
    return _replace(
        Config(),
        hidden=16, layers=3, sde_hidden=8,
        n_epochs={m: 25 for m in ("NN", "PINN", "MIC", "MPINODE", "Structured")},
        batch_size=4, batch_size_mic=8,
        n_phys_sample=8,
        t_train=2.0, t_eval=2.0,
    )


def test_diffusion_head_initial_magnitude():
    head = DiffusionHead(2, 8, g0=1e-3, g_min=1e-5, key=jax.random.PRNGKey(0))
    z = jnp.array([[1.0, 1.0], [0.1, 9.0], [5.0, 0.3]])
    g = head(0.0, z)
    assert g.shape == z.shape
    assert bool(jnp.all(g > 0))
    assert bool(jnp.all(jnp.abs(g - 1e-3) < 5e-4))  # ~g0 everywhere at init


def test_low_noise_sde_matches_ode():
    """Stage 0: with g ~ 0 the SDE solver must recover the ODE solution."""
    sys_ = LotkaVolterraJax()
    ts = jnp.arange(0, 3.0 + 0.1, 0.1)
    z0 = jnp.array([[1.0, 1.0], [2.0, 0.5]])

    class TrueDriftSDE:
        def f(self, t, y):
            return sys_(t, y)

        def g(self, t, y):
            return jnp.full_like(y, 1e-6)

    ode = integrate_ode(sys_, z0, ts, rtol=1e-10, atol=1e-10)
    sde = integrate_sde(TrueDriftSDE(), z0, ts, dt=0.01,
                        key=jax.random.PRNGKey(0))
    assert ode.shape == sde.shape == (ts.shape[0], 2, 2)
    assert float(jnp.abs(ode - sde).max()) < 0.05


def test_torch_weight_transfer_matches_pointwise():
    torch.manual_seed(0)
    tf = NeuralODEField(state_dim=2, hidden=32, layers=3)
    jf = drift_from_torch(tf.state_dict(), state_dim=2, hidden=32, layers=3)
    zs = np.random.RandomState(0).uniform(0.1, 10, (64, 2)).astype(np.float32)
    with torch.no_grad():
        out_t = tf(torch.zeros(()), torch.from_numpy(zs)).numpy()
    out_j = np.asarray(jf(0.0, jnp.asarray(zs)))
    assert np.abs(out_t - out_j).max() < 1e-5


def test_em_nll_prefers_true_drift():
    """The EM pseudo-NLL of LV data must be lower for the true drift than
    for a perturbed one (drift identifiability, fixed small diffusion)."""
    sys_ = LotkaVolterraJax()
    ts = jnp.arange(0, 5.0 + 0.1, 0.1)
    z0 = jnp.array([[1.0, 1.0], [2.0, 0.5], [3.0, 2.0]])
    traj = integrate_ode(sys_, z0, ts, rtol=1e-10, atol=1e-10)

    class Wrapped:
        def __init__(self, drift):
            self.drift = drift

        def f(self, t, y):
            return self.drift(t, y)

        def g(self, t, y):
            return jnp.full_like(y, 0.05)

    true_nll = em_nll_loss(Wrapped(sys_), traj, ts)
    wrong = LotkaVolterraJax(alpha=2.5, beta=0.5, gamma=2.0, delta=1.5)
    wrong_nll = em_nll_loss(Wrapped(wrong), traj, ts)
    assert float(true_nll) < float(wrong_nll)


def test_em_nll_recovers_ou_diffusion():
    """On synthetic OU data with known sigma, the sigma minimising the EM
    pseudo-NLL (drift held at truth) is close to the true sigma."""
    theta, sigma_true, dt = 1.0, 0.3, 0.01
    key = jax.random.PRNGKey(0)
    n_steps, n_paths = 400, 64
    z = jnp.zeros((n_paths, 1)) + 1.0
    traj = [z]
    for i in range(n_steps):
        key, sub = jax.random.split(key)
        noise = jax.random.normal(sub, z.shape)
        z = z - theta * z * dt + sigma_true * math.sqrt(dt) * noise
        traj.append(z)
    traj = jnp.stack(traj)  # (T, B, 1)
    ts = jnp.arange(n_steps + 1, dtype=jnp.float32) * dt

    class OU:
        def __init__(self, sigma):
            self.sigma = sigma

        def f(self, t, y):
            return -theta * y

        def g(self, t, y):
            return jnp.full_like(y, self.sigma)

    sigmas = np.linspace(0.1, 0.6, 26)
    nlls = [float(em_nll_loss(OU(s), traj, ts)) for s in sigmas]
    best = sigmas[int(np.argmin(nlls))]
    assert abs(best - sigma_true) < 0.05


def test_em_nll_matches_independent_gaussian_logpdf():
    """em_nll_loss must equal the mean of -logpdf under the EM transition
    Gaussian, computed independently via scipy."""
    scipy_stats = pytest.importorskip("scipy.stats")
    field = make_sde_field(2, _toy_cfg(), key=jax.random.PRNGKey(3))
    ts = jnp.array([0.0, 0.1, 0.25, 0.3])  # non-uniform on purpose
    traj = jnp.asarray(
        np.random.RandomState(1).uniform(0.2, 5.0, (4, 3, 2)),
        dtype=jnp.float32)

    ours = float(em_nll_loss(field, traj, ts, var_eps=0.0))

    z, z_next = np.asarray(traj[:-1]), np.asarray(traj[1:])
    dt = np.asarray(ts[1:] - ts[:-1]).reshape(-1, 1, 1)
    f = np.asarray(field.f(0.0, traj[:-1]))
    g = np.asarray(field.g(0.0, traj[:-1]))
    ref = -scipy_stats.norm.logpdf(
        z_next, loc=z + f * dt, scale=g * np.sqrt(dt)).mean()
    assert abs(ours - ref) / abs(ref) < 1e-5


def test_heun_is_second_order_in_dt():
    """Order-2 guard: halving dt must ~quarter the deterministic error."""
    sys_ = LotkaVolterraJax()
    ts = jnp.arange(0, 3.0 + 0.1, 0.1)
    z0 = jnp.array([[1.0, 1.0], [2.0, 0.5]])

    class ZeroNoise:
        def f(self, t, y):
            return sys_(t, y)

        def g(self, t, y):
            return jnp.zeros_like(y)

    ref = integrate_ode(sys_, z0, ts, rtol=1e-12, atol=1e-12)
    errs = [float(jnp.abs(ref - integrate_sde(
        ZeroNoise(), z0, ts, dt=dt, key=jax.random.PRNGKey(0))).max())
        for dt in (0.02, 0.01)]
    assert 3.4 < errs[0] / errs[1] < 4.4


def test_train_sde_mse_runs_and_improves():
    cfg = _replace(_toy_cfg(), sde_loss="mse")
    field, hist = train_sde("NN", LotkaVolterraJax(), cfg, verbose=False)
    assert len(hist["ep"]) > 0
    assert hist["val_mse"][-1] < hist["val_mse"][0] + 1e-3
    assert all(math.isfinite(v) for v in hist["total"])


def test_train_sde_emnll_mpinode_runs():
    cfg = _replace(_toy_cfg(), sde_loss="em_nll")
    field, hist = train_sde("MPINODE", LotkaVolterraJax(), cfg, verbose=False)
    assert len(hist["ep"]) > 0
    assert all(math.isfinite(v) for v in hist["total"])
    assert hist["total"][-1] < hist["total"][0]  # NLL decreases
    g = field.diffusion(0.0, jnp.array([[1.0, 1.0]]))
    assert bool(jnp.all(g > 0)) and bool(jnp.all(g < 1.0))


def test_train_sde_rejects_structured():
    with pytest.raises(ValueError):
        train_sde("Structured", LotkaVolterraJax(), _toy_cfg(), verbose=False)
    assert "Structured" not in METHODS_SDE


def test_evaluate_sde_returns_finite_scalars():
    cfg = _replace(_toy_cfg(), sde_loss="mse")
    field, _ = train_sde("NN", LotkaVolterraJax(), cfg, verbose=False)
    scalars = evaluate_sde(field, LotkaVolterraJax(), cfg)
    for k in ("in_mse", "oos_mse", "long_mse", "ham_drift"):
        assert math.isfinite(scalars[k])


def test_make_sde_field_shapes():
    cfg = _toy_cfg()
    field = make_sde_field(2, cfg, key=jax.random.PRNGKey(0))
    assert isinstance(field, SDEField)
    z = jnp.ones((5, 2))
    assert field.f(0.0, z).shape == (5, 2)
    assert field.g(0.0, z).shape == (5, 2)
    assert field(0.0, z).shape == (5, 2)  # bare call == drift


# --------------------------------------------------------------------------
# Stochastic modelling: true noise, sigma recovery, evaluation, robustness
# --------------------------------------------------------------------------

def test_true_diagonal_sde_diffusion_shapes():
    sys_ = LotkaVolterraJax()
    z = jnp.array([[1.0, 2.0], [0.5, 3.0], [4.0, 0.1]])
    add = TrueDiagonalSDE(sys_, sigma=0.05, mode="additive")
    mul = TrueDiagonalSDE(sys_, sigma=0.05, mode="multiplicative")
    # additive: constant sigma everywhere
    assert bool(jnp.allclose(add.g(0.0, z), 0.05))
    # multiplicative: sigma * |z|
    assert bool(jnp.allclose(mul.g(0.0, z), 0.05 * jnp.abs(z)))
    # bare call and .f both return the deterministic drift
    assert bool(jnp.allclose(add(0.0, z), sys_(0.0, z)))
    assert bool(jnp.allclose(add.f(0.0, z), sys_(0.0, z)))
    assert add.state_dim == 2


def test_true_diagonal_sde_rejects_bad_mode():
    with pytest.raises(ValueError):
        TrueDiagonalSDE(LotkaVolterraJax(), sigma=0.05, mode="banana")


def test_make_true_sde_from_cfg():
    cfg = _replace(_toy_cfg(), sde_true_noise="multiplicative",
                   sde_true_sigma=0.1)
    tf = make_true_sde(LotkaVolterraJax(), cfg)
    z = jnp.array([[2.0, 3.0]])
    assert bool(jnp.allclose(tf.g(0.0, z), 0.1 * jnp.abs(z)))


def test_multiplicative_noise_preserves_positivity():
    """Positivity-safe claim: multiplicative noise keeps LV paths finite and
    positive over a long horizon where additive noise blows up."""
    sys_ = LotkaVolterraJax()
    ts = jnp.arange(0, 30.0 + 0.1, 0.1)
    z0 = jnp.array([[1.0, 1.0]] * 16)
    mul = TrueDiagonalSDE(sys_, sigma=0.05, mode="multiplicative")
    tr = integrate_sde(mul, z0, ts, dt=0.01, solver="heun",
                       span=(0.0, 30.1), key=jax.random.PRNGKey(0))
    assert bool(jnp.all(jnp.isfinite(tr)))
    assert bool(jnp.all(tr > -1e-3))  # stays (essentially) positive


def test_true_sde_data_has_correct_transition_variance():
    """One-step increments of the additive true SDE have variance ~ sigma^2 dt
    about the drift step (the statistic EM-NLL identifies, Claim 7)."""
    sys_ = LotkaVolterraJax()
    sigma, dt = 0.05, 0.01
    ts = jnp.arange(0, 2.0 + dt, dt)
    z0 = jnp.array([[1.0, 1.0]] * 512)
    add = TrueDiagonalSDE(sys_, sigma=sigma, mode="additive")
    tr = integrate_sde(add, z0, ts, dt=dt, solver="heun",
                       span=(0.0, 2.0 + dt), key=jax.random.PRNGKey(0))
    z, z_next = tr[:-1], tr[1:]
    f = sys_(0.0, z)
    resid = z_next - (z + f * dt)
    est_var = float(jnp.mean(resid ** 2))
    assert abs(est_var - sigma ** 2 * dt) < 0.3 * sigma ** 2 * dt


def test_em_nll_recovers_additive_lv_sigma():
    """sigma-recovery on the additive true SDE: the sigma minimising the EM
    pseudo-NLL (drift held at truth) is close to the true sigma."""
    sys_ = LotkaVolterraJax()
    sigma_true, dt = 0.08, 0.01
    ts = jnp.arange(0, 4.0 + dt, dt)
    z0 = jnp.array([[1.0, 1.0], [2.0, 0.5], [1.5, 1.5]])
    add = TrueDiagonalSDE(sys_, sigma=sigma_true, mode="additive")
    traj = integrate_sde(add, z0, ts, dt=dt, solver="heun",
                         span=(0.0, 4.0 + dt), key=jax.random.PRNGKey(1))

    class Wrapped:
        def __init__(self, s):
            self.s = s

        def f(self, t, y):
            return sys_(t, y)

        def g(self, t, y):
            return jnp.full_like(y, self.s)

    sigmas = np.linspace(0.03, 0.15, 25)
    nlls = [float(em_nll_loss(Wrapped(s), traj, ts)) for s in sigmas]
    best = sigmas[int(np.argmin(nlls))]
    assert abs(best - sigma_true) < 0.02


def test_train_sde_with_true_noise_runs():
    cfg = _replace(_toy_cfg(), sde_true_noise="multiplicative",
                   sde_true_sigma=0.05, sde_n_paths=4)
    field, hist = train_sde("MPINODE", LotkaVolterraJax(), cfg, verbose=False)
    assert len(hist["ep"]) > 0
    assert all(math.isfinite(v) for v in hist["total"])


def test_evaluate_sde_reports_sigma_recovery():
    cfg = _replace(_toy_cfg(), sde_true_noise="multiplicative",
                   sde_true_sigma=0.05, sde_n_paths=4)
    field, _ = train_sde("NN", LotkaVolterraJax(), cfg, verbose=False)
    sc = evaluate_sde(field, LotkaVolterraJax(), cfg)
    for k in ("in_mse", "oos_mse", "long_mse", "sigma_rel", "sigma_mae",
              "path_std"):
        assert math.isfinite(sc[k]), k
    assert sc["sigma_rel"] >= 0.0
    # drift-only bypasses noise: no sampling std, sigma metrics still defined
    sc_d = evaluate_sde(field, LotkaVolterraJax(), cfg, drift_only=True)
    assert sc_d["path_std"] == 0.0


def test_evaluate_sde_sigma_rel_nan_without_true_noise():
    cfg = _replace(_toy_cfg(), sde_loss="mse", sde_n_paths=4)  # noise "none"
    field, _ = train_sde("NN", LotkaVolterraJax(), cfg, verbose=False)
    sc = evaluate_sde(field, LotkaVolterraJax(), cfg)
    assert math.isnan(sc["sigma_rel"]) and math.isnan(sc["sigma_mae"])
    assert math.isfinite(sc["oos_mse"])  # mean-path metrics still finite


def test_train_sde_rolls_back_nonfinite_steps():
    """Additive noise over a long horizon blows some paths up; the loop must
    reject those steps, leaving every parameter finite (no NaN corruption)."""
    cfg = _replace(_toy_cfg(), sde_true_noise="additive", sde_true_sigma=0.1,
                   t_train=12.0, t_eval=12.0,
                   n_epochs={m: 6 for m in
                             ("NN", "PINN", "MIC", "MPINODE", "Structured")})
    field, hist = train_sde("NN", LotkaVolterraJax(), cfg, verbose=False)
    leaves = jax.tree_util.tree_leaves(
        eqx.filter(field, eqx.is_inexact_array))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
