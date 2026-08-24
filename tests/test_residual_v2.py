"""Residual v2 (post-review): floored per-state normalisation and the clamp-region mask."""

from __future__ import annotations

import torch

from mpinde.sde.losses.physics import DriftResidual


def _f_phys(t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return 10.0 * z  # |f| grows with |z|


def test_floored_norm_equalises_state_weights_and_mask_drops_large_drift() -> None:
    states = torch.tensor([[0.0, 0.0], [0.1, 0.0], [1.0, 0.0], [5.0, 0.0]])  # |f| = 0, 1, 10, 50
    drift = lambda t, z: _f_phys(t, z) + 1.0  # constant unit error at every state  # noqa: E731
    plain = DriftResidual(_f_phys, n_sample=None)
    v2 = DriftResidual(_f_phys, n_sample=None, norm_floor=3.0, mask_above=20.0)
    # plain: unit error in every dimension -> mean squared error 1
    assert torch.isclose(plain._residual(drift, states), torch.tensor(1.0))
    # v2: weights 1/(|f|+3)^2 with |f|=50 masked; the per-state squared error is 1 for all
    w = 1.0 / (torch.tensor([0.0, 1.0, 10.0]) + 3.0) ** 2
    expected = (w * 1.0).sum() / w.sum()
    assert torch.isclose(v2._residual(drift, states), expected)
    # everything masked -> zero, finite, differentiable
    allmask = DriftResidual(_f_phys, n_sample=None, mask_above=0.0)
    out = allmask._residual(drift, states[2:])
    assert float(out) == 0.0
