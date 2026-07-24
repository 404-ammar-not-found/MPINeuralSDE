"""Smoke tests for imports and short training runs."""
from __future__ import annotations

import math
from dataclasses import replace as _replace

import torch

from mpinode_core import (
    Config,
    FitzHughNagumo,
    LotkaVolterra,
    Lorenz63,
    NeuralODEField,
    PositivityWrapper,
)
from mpinode import (
    METHODS,
    StructuredField,
    data_loss,
    evaluate,
    mic_continuity_loss,
    physics_residual_loss,
    train,
)


def test_public_api_imports():
    from mpinode import __version__
    assert __version__
    assert set(METHODS) == {"NN", "PINN", "MIC", "MPINODE", "Structured"}


def test_config_defaults_match_paper_winners():
    c = Config()
    assert c.hidden == 128
    assert c.layers == 4
    assert c.time_split == "full"
    assert c.neg_handling == "clamp"


def test_neural_field_forward_shape():
    field = NeuralODEField(state_dim=2, hidden=16, layers=3)
    z = torch.randn(7, 2)
    out = field(torch.zeros(()), z)
    assert out.shape == z.shape


def test_positivity_wrapper_modes_all_work():
    z = torch.randn(5, 2)
    for mode in PositivityWrapper.MODES:
        w = PositivityWrapper(mode)
        out = w(z)
        assert out.shape == z.shape
        assert torch.isfinite(out).all()


def test_structured_field_initial_coeffs_are_unit():
    f = StructuredField()
    c = f.coeffs.detach()
    assert torch.allclose(c, torch.ones(4), atol=1e-5)


def test_data_loss_zero_at_match():
    a = torch.randn(3, 5, 2)
    assert data_loss(a, a).item() < 1e-12


def test_physics_residual_zero_at_truth():
    sys = LotkaVolterra()
    pts = torch.tensor([[1.0, 1.0], [2.0, 3.0], [0.5, 0.5]])
    loss = physics_residual_loss(sys, sys, pred_states=pts, true_states=pts, n_sample=3)
    assert loss.item() < 1e-10


def test_mic_continuity_zero_when_segments_match():
    seg_a = torch.zeros(5, 2)
    seg_b = torch.zeros(5, 2)
    assert mic_continuity_loss([seg_a, seg_b]).item() == 0.0


def _toy_cfg() -> Config:
    return _replace(
        Config(),
        hidden=16, layers=3,
        n_epochs={m: 30 for m in METHODS},
        n_epochs_ablation=30,
        batch_size=4, batch_size_mic=8,
        n_phys_sample=8,
        t_train=2.0, t_eval=2.0,
    )


def test_train_NN_runs_and_improves():
    cfg = _toy_cfg()
    sys = LotkaVolterra()
    model, hist = train("NN", sys, cfg, log_dir=None, verbose=False)
    assert hist["val_mse"][-1] < hist["val_mse"][0] + 1e-3


def test_train_MPINODE_runs():
    cfg = _toy_cfg()
    sys = LotkaVolterra()
    model, hist = train("MPINODE", sys, cfg, log_dir=None, verbose=False)
    assert len(hist["ep"]) > 0


def test_train_Structured_stays_well_conditioned():
    cfg = _toy_cfg()
    sys = LotkaVolterra()
    model, hist = train("Structured", sys, cfg, log_dir=None, verbose=False)
    final = hist["params"][-1]
    for k in ("alpha", "beta", "gamma", "delta"):
        assert 0 < final[k] < 100
    assert all(torch.isfinite(torch.tensor(v)).item() for v in hist["val_mse"])


def test_evaluate_returns_finite_scalars():
    cfg = _toy_cfg()
    sys = LotkaVolterra()
    model, _ = train("NN", sys, cfg, log_dir=None, verbose=False)
    scalars = evaluate(model, sys, cfg)
    for key in ("in_mse", "oos_mse", "long_mse", "ham_drift"):
        assert torch.isfinite(torch.tensor(scalars[key])).item()


def test_lorenz63_forward_shape_and_dim():
    sys = Lorenz63()
    assert sys.state_dim == 3
    z = torch.tensor([[1.0, 1.0, 1.0]])
    out = sys(torch.zeros(()), z)
    assert out.shape == z.shape
    expected = torch.tensor([[0.0, 26.0, 1.0 - 8.0/3.0]])
    assert torch.allclose(out, expected, atol=1e-5)


def test_lorenz63_hamiltonian_is_nan():
    sys = Lorenz63()
    z = torch.randn(5, 3)
    H = sys.hamiltonian(z)
    assert H.shape == (5,) and torch.isnan(H).all()


def test_lorenz63_equilibria_at_standard_params():
    sys = Lorenz63()
    eqs = sys.equilibria
    assert len(eqs) == 3 and eqs[0] == (0.0, 0.0, 0.0)
    e1, e2 = eqs[1], eqs[2]
    assert abs(e1[0] + e2[0]) < 1e-5
    assert abs(e1[1] + e2[1]) < 1e-5
    assert abs(e1[2] - e2[2]) < 1e-5


def test_fitzhugh_nagumo_forward_shape_and_dim():
    sys = FitzHughNagumo()
    assert sys.state_dim == 2
    z = torch.randn(4, 2)
    out = sys(torch.zeros(()), z)
    assert out.shape == z.shape and torch.isfinite(out).all()


def test_train_NN_on_lorenz63_runs():
    cfg = _toy_cfg()
    cfg = _replace(cfg, ic_lo=-5.0, ic_hi=5.0,
                   test_ic_in=[[1.0, 1.0, 1.0], [-1.0, 2.0, 5.0]],
                   test_ic_oos=[[2.0, -1.0, 8.0], [-3.0, 3.0, 10.0]])
    sys = Lorenz63()
    model, hist = train("NN", sys, cfg, log_dir=None, verbose=False)
    assert len(hist["ep"]) > 0
    out = model(torch.zeros(()), torch.tensor([[1.0, 1.0, 1.0]]))
    assert out.shape == (1, 3)


def test_train_MPINODE_on_fitzhugh_nagumo_runs():
    cfg = _toy_cfg()
    cfg = _replace(cfg, ic_lo=-2.0, ic_hi=2.0,
                   test_ic_in=[[0.0, 0.0], [1.0, 0.5]],
                   test_ic_oos=[[-1.0, -0.5], [2.0, 1.0]])
    sys = FitzHughNagumo()
    model, hist = train("MPINODE", sys, cfg, log_dir=None, verbose=False)
    assert len(hist["ep"]) > 0


def test_evaluate_returns_nan_ham_for_lorenz63():
    cfg = _toy_cfg()
    cfg = _replace(cfg, ic_lo=-5.0, ic_hi=5.0,
                   test_ic_in=[[1.0, 1.0, 1.0], [-1.0, 2.0, 5.0]],
                   test_ic_oos=[[2.0, -1.0, 8.0], [-3.0, 3.0, 10.0]])
    sys = Lorenz63()
    model, _ = train("NN", sys, cfg, log_dir=None, verbose=False)
    scalars = evaluate(model, sys, cfg)
    for k in ("in_mse", "oos_mse", "long_mse"):
        assert torch.isfinite(torch.tensor(scalars[k])).item()
    assert math.isnan(scalars["ham_drift"])


if __name__ == "__main__":
    import sys
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError:
            failed += 1
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
        except Exception:
            failed += 1
            print(f"ERROR {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(failed)
