"""Lorenz-63: deterministic chaotic ODE baseline.

Paper section: §5 (testbed ladder -- deterministic systems) / §7 (``systems/ode/``).
Carried over from the published ODE codebase as a *baseline* system, not as an SDE
testbed and not as a correctness fixture: Gate 2 uses the pendulum (§2), because a
positive Lyapunov exponent makes any ODE/SDE discrepancy grow exponentially and the
resulting "failure" would measure chaos, not the seam under test.

The system (Lorenz, "Deterministic Nonperiodic Flow", *J. Atmos. Sci.* 20(2):130-141,
1963), state ``z = (x, y, w)``::

    x_dot = sigma (y - x)
    y_dot = x (rho - w) - y
    w_dot = x y - beta w

Defaults ``sigma = 10``, ``rho = 28``, ``beta = 8/3`` are Lorenz's own: the classical
chaotic regime with the two-lobed strange attractor.

NUMERICAL CONVENTION NOTES
--------------------------

* Autonomous: ``t`` is accepted and ignored.
* **Name collision, read this.** Lorenz's ``sigma`` is the Prandtl number, a *drift*
  parameter.  Everywhere else in this repository ``sigma`` is a noise amplitude.  The
  literature spelling is kept here because renaming it would make the equations
  unrecognisable, but any stochastic variant of this system must not reuse the name.
* The third state variable is named ``w`` rather than the literature's ``z`` because
  ``z`` denotes the full state vector throughout this repo (Convention 1).
* No :meth:`hamiltonian`: the flow is dissipative, so there is no first integral and the
  conservation axis is simply not defined here.  What *is* exact is the phase-volume
  contraction rate, :attr:`divergence` -- see there.
"""

from __future__ import annotations

import torch
from torch import Tensor

from mpinde.systems.base import BaseSystem

__all__ = ["Lorenz63"]

_STATE_DIM = 3  # (x, y, w)


class Lorenz63(BaseSystem):
    """Deterministic Lorenz-63 system; parameters stored as buffers so ``.to()`` works."""

    #: Annotated so mypy resolves the buffers as Tensors.  ``nn.Module.__getattr__`` is
    #: typed ``Tensor | Module``, so without these every use in an arithmetic expression
    #: is a type error.  Declarations only -- ``register_buffer`` still owns the values.
    sigma: Tensor
    rho: Tensor
    beta: Tensor

    def __init__(self, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> None:
        """Args: Prandtl number ``sigma``, Rayleigh-like ``rho``, geometric ``beta``.

        Defaults are Lorenz (1963); ``rho = 28 > rho_crit = sigma(sigma+beta+3)/
        (sigma-beta-1) ~ 24.74``, so the two non-origin fixed points are unstable and the
        attractor is chaotic.
        """
        super().__init__()
        for name, value in (("sigma", sigma), ("rho", rho), ("beta", beta)):
            # Buffers, not floats: `.to(device)` must move them or the drift is assembled
            # on the wrong device inside the solver.
            self.register_buffer(name, torch.as_tensor(float(value)))

    @property
    def state_dim(self) -> int:
        """``D = 3``."""
        return _STATE_DIM

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``(..., 3) -> (..., 3)``; ``t`` ignored (autonomous)."""
        del t
        x, y, w = z[..., 0], z[..., 1], z[..., 2]
        return torch.stack(
            (
                self.sigma * (y - x),
                x * (self.rho - w) - y,
                x * y - self.beta * w,
            ),
            dim=-1,
        )

    @property
    def divergence(self) -> Tensor:
        """``div f = -(sigma + 1 + beta)``, constant -- the one exact fact about this flow.

        ``d(x_dot)/dx = -sigma``, ``d(y_dot)/dy = -1``, ``d(w_dot)/dw = -beta``, and the
        off-diagonal terms do not enter the trace.  By Liouville's theorem a phase-space
        volume therefore contracts as ``V(t) = V(0) exp(-(sigma + 1 + beta) t)``, at the
        default parameters ``exp(-13.667 t)``.  Being state-independent and exact, this
        is the closed-form target a determinant-of-Jacobian or volume-contraction test
        asserts against; the system offers no conserved quantity to test instead.
        """
        return -(self.sigma + 1.0 + self.beta)
