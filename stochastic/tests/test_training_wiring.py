"""The physics-anchor and continuity switches must actually take effect.

A config flag that silently does nothing is worse than no flag: it makes an
ablation cell look like it ran. These tests check the wiring, not the maths
(the maths lives in test_anchors.py / test_continuity.py).
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import pytest
import torch

from mpinode_core import Config, LotkaVolterra
from mpinode_sde import evaluate_sde, train_sde
from mpinode_sde.continuity import crn_noise, crn_segment_noise
from mpinode_sde.integrate import integrate_sde
from mpinode_sde.systems import make_true_sde


def _tiny(**kw):
    cfg = replace(Config(), sde_true_noise="multiplicative", t_train=3.0,
                  n_val=4, batch_size=8, batch_size_mic=8, sde_n_paths=4, **kw)
    cfg.n_epochs = {m: 3 for m in ("NN", "PINN", "MIC", "MPINODE", "Structured")}
    return cfg


def test_crn_segment_noise_aligns_with_the_observation_block():
    """The load-bearing invariant of CRN shooting.

    If the per-segment slice of the epoch's Brownian block is misaligned by even
    one fine step, CRN silently degrades to independent noise and the continuity
    fix does nothing. Replaying the TRUE field from an observed boundary state
    with the sliced increments must reproduce the observation exactly.
    """
    cfg = _tiny()
    system = LotkaVolterra()
    true_field = make_true_sde(system, cfg)
    ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=torch.float32)
    T = ts.shape[0]
    K, z0 = 4, torch.tensor([[1.0, 1.0], [2.0, 0.5], [0.5, 2.0]])
    seg_len = max(1, T // K)

    ep_noise = crn_noise(ts, z0.shape[0], 2, dt=cfg.sde_dt,
                         generator=torch.Generator().manual_seed(7))
    gt = integrate_sde(true_field, z0, ts, dt=cfg.sde_dt,
                       solver=cfg.sde_solver, noise=ep_noise)

    checked = 0
    for k in range(K):
        t_s, t_e = k * seg_len, min((k + 1) * seg_len + 1, T)
        if t_e - t_s < 2:
            continue
        seg_ts = ts[t_s:t_e]
        replay = integrate_sde(
            true_field, gt[t_s], seg_ts, dt=cfg.sde_dt, solver=cfg.sde_solver,
            noise=crn_segment_noise(ep_noise, ts, seg_ts, dt=cfg.sde_dt))
        assert torch.equal(replay, gt[t_s:t_e]), (
            f"segment {k}: CRN replay differs from the observation by "
            f"{(replay - gt[t_s:t_e]).abs().max().item():.3e}")
        checked += 1
    assert checked >= 2, "test did not exercise enough segments"


@pytest.mark.parametrize("anchor,cont", list(itertools.product(
    ("drift", "martingale", "both"), ("pointwise", "crn", "energy"))))
def test_every_anchor_x_continuity_cell_trains_and_evaluates(anchor, cont):
    """All 9 cells of the ablation grid must run end to end."""
    cfg = _tiny(sde_anchor=anchor, sde_continuity=cont)
    field, hist = train_sde("MPINODE", LotkaVolterra(), cfg, verbose=False,
                            device="cpu")
    m = evaluate_sde(field, LotkaVolterra(), cfg, distributional=False,
                     device="cpu")
    assert hist["ep"], "no epoch was accepted"
    for key in ("oos_mse", "g_ratio", "g_log_ratio"):
        assert m[key] == m[key], f"{key} is NaN in cell ({anchor}, {cont})"


def test_martingale_anchor_changes_the_physics_term():
    """A switch that leaves the loss untouched is not wired."""
    drift = train_sde("MPINODE", LotkaVolterra(), _tiny(sde_anchor="drift"),
                      verbose=False, device="cpu")[1]["phys"][-1]
    mart = train_sde("MPINODE", LotkaVolterra(), _tiny(sde_anchor="martingale"),
                     verbose=False, device="cpu")[1]["phys"][-1]
    assert abs(drift - mart) > 1e-6 * max(abs(drift), 1.0), (drift, mart)


def test_martingale_anchor_refuses_euler():
    """Euler-Maruyama injects H at ~16x the sigma^2 signal, so the anchor would
    return a confident wrong diffusion. It must fail loudly instead."""
    cfg = _tiny(sde_anchor="martingale", sde_solver="euler")
    with pytest.raises(ValueError, match="heun"):
        train_sde("MPINODE", LotkaVolterra(), cfg, verbose=False, device="cpu")


def test_unknown_switch_values_are_rejected():
    for kw in ({"sde_anchor": "nonsense"}, {"sde_continuity": "nonsense"}):
        with pytest.raises(ValueError):
            train_sde("MPINODE", LotkaVolterra(), _tiny(**kw), verbose=False,
                      device="cpu")
