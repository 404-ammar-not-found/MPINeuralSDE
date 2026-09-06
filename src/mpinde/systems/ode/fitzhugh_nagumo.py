"""FitzHugh-Nagumo: deterministic relaxation oscillator / excitable-medium ODE baseline.

Spec section: §5 (testbed ladder -- deterministic systems; the deterministic skeleton of
the Tier-4 stochastic limit cycle) / §7 (``systems/ode/``).

The system (FitzHugh, *Biophys. J.* 1(6):445-466, 1961; Nagumo, Arimoto & Yoshizawa,
*Proc. IRE* 50(10):2061-2070, 1962), state ``z = (v, w)`` -- fast "voltage" and slow
recovery variable::

    v_dot = v - v^3/3 - w + I
    w_dot = (v + a - b w) / tau

Defaults ``a = 0.7``, ``b = 0.8``, ``tau = 12.5``, ``I = 0.5`` are the classical
FitzHugh-Nagumo parameters.  ``tau >> 1`` gives the timescale separation that produces
relaxation oscillations: slow drift along a branch of the cubic ``v``-nullcline, then a
fast horizontal jump to the other branch.

Why it is here.  §5 Tier 4 wants a *stochastic* oscillator with phase diffusion as the
honest replacement for the excluded Lotka-Volterra "closed orbits" narrative.  This module
is that system's deterministic skeleton: the ODE baseline and the ``sigma -> 0`` reference
for the eventual noisy variant.  Unlike a Hamiltonian centre, the FHN limit cycle is
*structurally stable* -- it is a hyperbolic attractor, so it survives perturbation and
under noise degrades into phase diffusion rather than being destroyed, which is exactly
the property Lotka-Volterra lacks (§5, "Why not stochastic Lotka-Volterra").

NUMERICAL CONVENTION NOTES
--------------------------

* Autonomous: ``t`` is accepted and ignored.
* Stiffness.  ``tau = 12.5`` puts a 12.5x separation between the ``v`` and ``w``
  timescales, and the fast jumps are genuinely fast.  A fixed-step solver needs ``dt``
  resolving the *fast* branch, not the cycle period.  Measured at the defaults (dopri5,
  ``rtol = atol = 1e-11``, upcrossings of ``v*`` on ``t in [200, 400]``): **period =
  39.475** time units, ``v`` ranging over ``[-1.9704, 1.8521]``, reached from both
  ``(-1, 0)`` and ``(2, 1)``.  ``CoreConfig.dt = 1e-2`` is adequate; coarser is not.
* No :meth:`hamiltonian`: the flow is dissipative (it has an attracting limit cycle), so
  there is no first integral and the conservation axis is undefined here.  The invariant
  object is the cycle itself, which is what a distributional or phase-coherence metric
  should target instead.
"""

from __future__ import annotations

import torch
from torch import Tensor

from mpinde.core.protocols import BaseSystem

__all__ = ["FitzHughNagumo"]

_STATE_DIM = 2  # (v, w)


class FitzHughNagumo(BaseSystem):
    """Deterministic FitzHugh-Nagumo; parameters stored as buffers so ``.to()`` works."""

    #: Annotated so mypy resolves the buffers as Tensors.  ``nn.Module.__getattr__`` is
    #: typed ``Tensor | Module``, so without these every use in an arithmetic expression
    #: is a type error.  Declarations only -- ``register_buffer`` still owns the values.
    a: Tensor
    b: Tensor
    tau: Tensor
    current: Tensor

    def __init__(
        self,
        a: float = 0.7,
        b: float = 0.8,
        tau: float = 12.5,
        current: float = 0.5,
    ) -> None:
        """Args: ``a``, ``b`` shape the linear ``w``-nullcline, ``tau`` is the recovery
        timescale, ``current`` is the external stimulus ``I``.

        At the defaults the unique fixed point sits on the unstable middle branch of the
        cubic nullcline and the system is past its Hopf bifurcation, so the attractor is a
        limit cycle (self-oscillating regime).  Lowering ``current`` toward 0 moves the
        fixed point onto a stable branch and the system becomes *excitable* instead --
        quiescent, but firing a single large spike in response to a supra-threshold kick.
        Both regimes are useful; the default is the oscillating one because a limit cycle
        is what the long-horizon and phase-coherence evaluations need.

        ``current`` is spelled out rather than called ``I``: ruff/pep8 (E741) forbids the
        single-character name, and ``I`` reads as the identity matrix in this codebase.
        """
        super().__init__()
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        for name, value in (("a", a), ("b", b), ("tau", tau), ("current", current)):
            # Buffers, not floats: `.to(device)` must move them or the drift is assembled
            # on the wrong device inside the solver.
            self.register_buffer(name, torch.as_tensor(float(value)))

    @property
    def state_dim(self) -> int:
        """``D = 2``: the state is ``(v, w)``."""
        return _STATE_DIM

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``(..., 2) -> (..., 2)``; ``t`` ignored (autonomous)."""
        del t
        v, w = z[..., 0], z[..., 1]
        return torch.stack(
            (
                v - v * v * v / 3.0 - w + self.current,
                (v + self.a - self.b * w) / self.tau,
            ),
            dim=-1,
        )
