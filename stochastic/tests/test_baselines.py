"""Tests for the external-baseline comparison seam (stochastic MPINODE)."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from mpinode_core import Config, LotkaVolterra
from mpinode_sde.baselines import BASELINES, DeepEnsemble, score_predictor


def _dummy_predict(ics, times, n_paths, seed):
    """(n_paths, T, B, d): ics held over time with a distinct per-path offset."""
    T, B, d = len(times), ics.shape[0], ics.shape[-1]
    out = ics[None, None].expand(n_paths, T, B, d).clone()
    for p in range(n_paths):
        out[p] += 0.01 * (p + 1)          # positive states, real spread
    return out


def test_score_predictor_seam_no_training():
    cfg = replace(Config(), sde_true_noise="none", sde_n_paths=4)
    m = score_predictor(_dummy_predict, LotkaVolterra(), cfg)
    assert set(m) == {"oos_mse", "long_mse", "ham_drift", "sigma_rel", "path_std"}
    assert math.isfinite(m["oos_mse"]) and math.isfinite(m["long_mse"])
    assert m["path_std"] > 0.0                       # per-path offsets => spread
    assert math.isnan(m["sigma_rel"])                # no sigma_fn supplied


def test_registry_entries_are_built():
    """Every registered baseline constructs — no stubs left in the registry.

    A comparison that silently drops a competitor because its factory raises is
    the sandbagging failure mode; the registry is the place that has to fail
    loudly instead.
    """
    for name in ("DeepEnsemble", "MCDropout", "LatentSDE"):
        assert BASELINES[name]().name == name


@pytest.mark.slow
def test_deep_ensemble_end_to_end():
    cfg = replace(Config(), sde_true_noise="multiplicative", sde_n_paths=4)
    cfg.n_epochs = {k: 3 for k in ("NN", "PINN", "MIC", "MPINODE", "Structured")}
    de = DeepEnsemble(members=2).fit(LotkaVolterra(), cfg, verbose=False)
    m = de.evaluate(LotkaVolterra(), cfg)
    assert math.isfinite(m["oos_mse"]) and m["path_std"] > 0.0
    assert math.isnan(m["sigma_rel"])                # ensemble has no explicit g
