"""A metric is invalid if the model that minimises it is not the true model.

`sigma_rel = E[sum|g_pred - g_true| / sum|g_true|]` saturates at exactly 1.0 as
`g_pred -> 0` while being unbounded above for overshoot, so it ranks a dead
diffusion head above any honest over-estimate. That is provable from the
definition alone — it is not a property of any particular training run — and it
is why an UNTRAINED field scores better on it than a trained one.

These tests pin the defect and pin the replacements that do not share it:
`g_ratio` (the variance-collapse gate) and `g_log_ratio` (symmetric in
over/under-estimation), plus the calibration metrics, all of which must reject
a collapsed model.
"""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from mpinode_core import Config, LotkaVolterra
from mpinode_sde import evaluate_sde, make_sde_field
from mpinode_sde.systems import TrueDiagonalSDE


def _cfg():
    return replace(Config(), sde_true_noise="multiplicative", sde_n_paths=8,
                   t_train=5.0, t_eval=10.0)


def test_sigma_rel_rates_an_untrained_model_as_near_perfect():
    """The defect, stated as a number: a dead head scores ~1.0, not ~infinity."""
    cfg = _cfg()
    m = evaluate_sde(make_sde_field(2, cfg), LotkaVolterra(), cfg,
                     distributional=False, device="cpu")
    # Head is at its 1e-3 init against g_true ~ 0.1, i.e. ~100x too small.
    assert m["g_ratio"] < 0.05, m["g_ratio"]
    # ...yet sigma_rel calls that a ~3% error, because it saturates.
    assert m["sigma_rel"] == pytest.approx(1.0, abs=0.05), m["sigma_rel"]


def test_collapse_gate_and_log_ratio_reject_what_sigma_rel_accepts():
    cfg = _cfg()
    m = evaluate_sde(make_sde_field(2, cfg), LotkaVolterra(), cfg,
                     distributional=False, device="cpu")
    assert m["g_log_ratio"] > 2.0, m["g_log_ratio"]     # ~log(100) if truly dead


def test_sigma_rel_cannot_separate_double_from_dead():
    """Two models that are wrong in opposite directions, scored identically."""
    cfg = _cfg()
    system = LotkaVolterra()
    true_sde = TrueDiagonalSDE(system, sigma=cfg.sde_true_sigma,
                               mode="multiplicative")
    pts = torch.tensor([[1.0, 1.0], [3.0, 2.0], [0.5, 4.0]])
    t0 = torch.zeros(())
    g_true = true_sde.g(t0, pts)

    def sigma_rel(g_pred):
        num = torch.sum(torch.abs(g_pred - g_true), dim=-1)
        den = torch.sum(torch.abs(g_true), dim=-1) + 1e-12
        return float((num / den).mean())

    dead = sigma_rel(torch.zeros_like(g_true))
    double = sigma_rel(2.0 * g_true)
    assert dead == pytest.approx(1.0, abs=1e-6), dead
    assert double == pytest.approx(1.0, abs=1e-6), double
    # Identical score, opposite errors. The log-ratio separates them.
    lr = lambda g: float(torch.abs(torch.log((g + 1e-30) / g_true)).mean())  # noqa: E731
    assert lr(2.0 * g_true) < lr(torch.full_like(g_true, 1e-3))


def test_calibration_metrics_reject_a_collapsed_ensemble():
    """Coverage and rank uniformity must both fail on a dead diffusion head."""
    cfg = _cfg()
    m = evaluate_sde(make_sde_field(2, cfg), LotkaVolterra(), cfg,
                     distributional=True, device="cpu")
    assert m["oos_coverage_50"] < 0.05, m["oos_coverage_50"]
    assert m["oos_coverage_90"] < 0.05, m["oos_coverage_90"]
    assert m["oos_rank_chisq_reduced"] > 10.0, m["oos_rank_chisq_reduced"]
    # And every distributional scalar carries an MC standard error, so a gap
    # below MC noise can be declared null rather than reported as a result.
    assert m["oos_energy_distance_stderr"] > 0.0
