"""Smoke tests for the two extra stochastic baselines (MC-Dropout, Latent SDE).

Plumbing only, on a tiny net over a 1-time-unit horizon: shapes, batch-fold
ordering, gradient flow, a closed-form check of the Girsanov KL path term, and
that both baselines score through the shared ``score_predictor`` seam. Real
training happens on a GPU elsewhere.
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from mpinode_core import Config, LotkaVolterra
from mpinode_sde.baselines_extra import (
    BASELINES_EXTRA,
    LatentSDE,
    MCDropout,
    _DropoutDrift,
)
from mpinode_sde.fields import make_sde_field
from mpinode_sde.integrate import integrate_ode

DEV = "cpu"


def tiny_cfg(epochs: int = 2, noise: str = "multiplicative") -> Config:
    cfg = replace(Config(), t_train=1.0, t_eval=1.0, dt=0.1, sde_dt=0.05,
                  hidden=16, layers=2, sde_hidden=8, batch_size=8,
                  sde_n_paths=3, sde_true_noise=noise, sde_compile=False,
                  n_phys_sample=16)
    cfg.n_epochs = {k: epochs
                    for k in ("NN", "PINN", "MIC", "MPINODE", "Structured")}
    return cfg


# --------------------------------------------------------------------------- #
# MC-Dropout
# --------------------------------------------------------------------------- #
def test_mcdropout_predict_shapes_and_spread():
    cfg = tiny_cfg()
    b = MCDropout(p=0.1).fit(LotkaVolterra(), cfg, device=DEV)
    ics = torch.tensor(cfg.test_ic_oos, dtype=torch.float32)
    ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=torch.float32)
    out = b.predict(ics, ts, 4, 123)
    assert out.shape == (4, len(ts), ics.shape[0], 2)
    assert torch.isfinite(out).all()
    assert out.std(dim=0).mean() > 0.0, "dropout ensemble collapsed"
    # reproducible for a fixed seed, different for a different one
    assert torch.equal(out, b.predict(ics, ts, 4, 123))
    assert not torch.equal(out, b.predict(ics, ts, 4, 124))


def test_mcdropout_batch_fold_ordering():
    """p=0 => every path is the plain ODE rollout, so the fold must be exact."""
    cfg = tiny_cfg(epochs=0)
    b = MCDropout(p=0.0).fit(LotkaVolterra(), cfg, device=DEV)
    ics = torch.tensor(cfg.test_ic_in, dtype=torch.float32)
    ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=torch.float32)
    out = b.predict(ics, ts, 3, 7)
    ones = [torch.ones(ics.shape[0], cfg.hidden)] * (cfg.layers - 1)
    ref = integrate_ode(lambda t, z: b.drift(t, z, ones), ics, ts)
    for p in range(3):
        assert torch.allclose(out[p], ref, atol=1e-5), f"path {p} misaligned"


def test_mcdropout_scores_via_seam_and_has_no_sigma():
    cfg = tiny_cfg()
    b = MCDropout().fit(LotkaVolterra(), cfg, device=DEV)
    m = b.evaluate(LotkaVolterra(), cfg, device=DEV)
    assert math.isfinite(m["oos_mse"]) and math.isfinite(m["long_mse"])
    assert m["path_std"] > 0.0
    assert math.isnan(m["sigma_rel"]), "epistemic spread must not report a sigma"


def test_mcdropout_trains():
    cfg = tiny_cfg(epochs=8)
    b = MCDropout().fit(LotkaVolterra(), cfg, device=DEV)
    val = b.history["val"]       # fixed batch => comparable across epochs
    assert all(math.isfinite(v) for v in val)
    assert min(val) < val[0], "fixed-batch loss never improved"
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in b.drift.parameters())


# --------------------------------------------------------------------------- #
# Latent SDE — the KL path term is the thing under test
# --------------------------------------------------------------------------- #
def test_latent_sde_kl_path_matches_girsanov_closed_form():
    """Flatten both drifts to constants; g is constant at init, so the KL path
    integral ``int 0.5*||(f_post - f_prior)/g||^2 dt`` has a closed form: offset
    the posterior drift by delta and the accumulated value must be
    ``0.5 * L * (delta/g)^2 * T`` exactly."""
    from mpinode_sde.baselines_extra import _AugmentedPosterior
    from mpinode_sde.integrate import integrate_sde

    cfg = tiny_cfg(epochs=0)
    L, delta = 3, 0.05
    b = LatentSDE(latent_dim=L, ctx_dim=4, g0=0.2)
    m = b.build(2, cfg, device=DEV)
    for net in (m.f_prior.net, m.f_post):        # both drifts -> constant 0
        torch.nn.init.zeros_(net[-1].weight)
        torch.nn.init.zeros_(net[-1].bias)
    ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=torch.float32)
    z0 = torch.zeros(5, L)
    ctx = torch.zeros(5, 4)
    aug0 = torch.cat([z0, torch.zeros(5, 1)], dim=-1)

    @torch.no_grad()
    def roll():
        return integrate_sde(_AugmentedPosterior(m, ctx), aug0, ts,
                             dt=cfg.sde_dt, solver=cfg.sde_solver,
                             generator=torch.Generator().manual_seed(0))

    # identical drifts => zero KL, exactly
    assert float(roll()[-1, :, -1].abs().max()) == 0.0

    m.f_post[-1].bias.data.fill_(delta)          # f_post == delta, f_prior == 0
    g = float(m.g(torch.zeros(()), z0)[0, 0].detach())
    expect = 0.5 * L * (delta / g) ** 2 * float(ts[-1] - ts[0])
    got = roll()[-1, :, -1]
    assert torch.allclose(got, torch.full_like(got, expect), rtol=1e-4), \
        f"KL path {float(got[0])} != Girsanov closed form {expect}"


def test_latent_sde_kl_path_reaches_prior_drift():
    """The prior drift enters the ELBO *only* through the KL path term, so a
    non-zero gradient on it proves the term is live (not detached / fake)."""
    cfg = tiny_cfg(epochs=1)
    b = LatentSDE(latent_dim=3, ctx_dim=4).fit(LotkaVolterra(), cfg, device=DEV)
    gnorms = {n: float(p.grad.abs().sum())
              for n, p in b.model.named_parameters() if p.grad is not None}
    prior = [v for k, v in gnorms.items() if k.startswith("f_prior")]
    assert prior and max(prior) > 0.0, "f_prior got no gradient => KL path is dead"
    for group in ("enc.", "f_post.", "diffusion.", "dec."):
        vals = [v for k, v in gnorms.items() if k.startswith(group)]
        assert vals and max(vals) > 0.0, f"no gradient reached {group}"


def test_latent_sde_predict_shapes_and_spread():
    cfg = tiny_cfg()
    b = LatentSDE(latent_dim=3, ctx_dim=4).fit(LotkaVolterra(), cfg, device=DEV)
    ics = torch.tensor(cfg.test_ic_oos, dtype=torch.float32)
    ts = torch.arange(0, cfg.t_eval + cfg.dt, cfg.dt, dtype=torch.float32)
    out = b.predict(ics, ts, 4, 5)
    assert out.shape == (4, len(ts), ics.shape[0], 2)
    assert torch.isfinite(out).all()
    assert out.std(dim=0).mean() > 0.0, "latent paths collapsed"
    # batch dim not scrambled: different ICs decode to different t=0 states
    x0 = out[0, 0]
    assert float(torch.cdist(x0, x0).max()) > 0.0
    assert torch.equal(out, b.predict(ics, ts, 4, 5))          # reproducible


def test_latent_sde_scores_via_seam_with_sigma():
    cfg = tiny_cfg()
    b = LatentSDE(latent_dim=3, ctx_dim=4).fit(LotkaVolterra(), cfg, device=DEV)
    m = b.evaluate(LotkaVolterra(), cfg, device=DEV)
    assert math.isfinite(m["oos_mse"]) and math.isfinite(m["long_mse"])
    assert m["path_std"] > 0.0
    # unlike ensemble/dropout it HAS an explicit diffusion -> a real number
    assert math.isfinite(m["sigma_rel"])
    sig = b.sigma(torch.zeros(()), torch.rand(6, 2) * 5 + 0.1)
    assert sig.shape == (6, 2) and bool((sig > 0).all())


def test_latent_sde_elbo_improves():
    cfg = tiny_cfg(epochs=8)
    b = LatentSDE(latent_dim=3, ctx_dim=4).fit(LotkaVolterra(), cfg, device=DEV)
    val = b.history["val"]       # fixed batch => comparable across epochs
    assert all(math.isfinite(v) for v in val)
    assert min(val) < val[0], "negative ELBO never improved"


# --------------------------------------------------------------------------- #
# fairness / registry
# --------------------------------------------------------------------------- #
def test_parameter_counts_are_comparable_to_the_main_method():
    """Anti-sandbagging: baselines get the same width/depth knobs, so their
    capacity must sit in the same band as MPINODE-SDE's ~34k."""
    cfg = Config()
    ours = sum(p.numel() for p in make_sde_field(2, cfg).parameters())
    drop = sum(p.numel() for p in
               _DropoutDrift(2, cfg.hidden, cfg.layers, 0.05).parameters())
    lat = LatentSDE()
    lat.build(2, cfg, device=DEV)
    n = lat.n_params()
    # exact numbers, so the counts quoted in the module docstring cannot rot
    assert (ours, drop) == (33990, 33666)
    assert n == {"total": 71650, "generative": 36446, "inference_only": 35204}
    assert 0.5 * ours <= drop <= 4 * ours
    assert 0.5 * ours <= n["total"] <= 4 * ours


@pytest.mark.parametrize("name", ["MCDropout", "LatentSDE"])
def test_registry_entries_construct_with_no_arguments(name):
    """run_baseline_comparison.py calls BASELINES[name]() with no args."""
    obj = BASELINES_EXTRA[name]()
    assert obj.name == name
    assert callable(obj.fit) and callable(obj.predict) and callable(obj.evaluate)
