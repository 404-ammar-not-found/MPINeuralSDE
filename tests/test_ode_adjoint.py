"""``ODESolver(adjoint=True)`` returns the same parameter gradient as backprop through the
solver.  The only test that exercises the ``odeint_adjoint`` branch of
:class:`~mpinde.ode.solvers.ODESolver`; ``ODEConfig.adjoint`` is otherwise never set.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from mpinde.core.protocols import BaseSystem
from mpinde.ode.solvers import ODESolver


class _LinearDrift(BaseSystem):
    """``dz/dt = A z`` with a learnable ``2 x 2`` ``A``."""

    def __init__(self) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.tensor([[-0.5, 1.0], [-1.0, -0.3]], dtype=torch.float64))

    @property
    def state_dim(self) -> int:
        return 2

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        del t
        return z @ self.A.T


def _grad(adjoint: bool) -> Tensor:
    torch.manual_seed(0)
    system = _LinearDrift()
    z0 = torch.randn(8, 2, dtype=torch.float64)
    ts = torch.linspace(0.0, 0.5, 6, dtype=torch.float64)
    path = ODESolver("rk4", adjoint=adjoint, step_size=0.01).integrate(system, z0, ts)
    loss = (path**2).sum()
    (g,) = torch.autograd.grad(loss, system.A)
    return g


def test_adjoint_gradient_matches_backprop_through_solver():
    direct, adjoint = _grad(False), _grad(True)
    gap = float((direct - adjoint).abs().max())
    assert torch.allclose(direct, adjoint, atol=1e-6), f"max |diff| = {gap:.3e}"
    assert direct.abs().max() > 1e-3  # the loss must actually depend on A
