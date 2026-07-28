"""``torchdiffeq`` wrappers -- the deterministic half of the :class:`Solver` contract.

Paper section: §2 (the published ODE integrator: ``dopri5``, adaptive, tol ``1e-8``,
differentiable through the solver) and §2 "Gate 2 -- deterministic limit", where this
solver is the reference the ``sigma -> 0`` SDE stack is compared against.

Shapes follow ``core.protocols`` Convention 1 verbatim: ``z0`` is ``(B, D)``, ``ts`` is
``(T,)``, the return is ``(T, B, D)`` and ``out[0] == z0`` exactly (bit-exact, not to
solver tolerance -- the solver is never called on the first grid point).

**Numerical-convention note -- what "solver tolerance" means for Gate 2.**  ``dopri5`` at
``rtol = atol = 1e-8`` is an *adaptive, embedded Runge-Kutta 5(4)* scheme: its error is
controlled per step, not per unit time, so a long horizon accumulates.  Measured on 1-D
OU (``dz = -z dt``) in float64 at ``rtol = atol = 1e-12`` the deviation from the analytic
``e^{-t}`` is ``5.3e-13`` over ``t in [0, 2]``.  Euler-Maruyama at ``sigma = 0`` is
**first order in the drift** and does *not* reach that: measured ``1.84e-4`` at
``dt = 1e-3``, ``1.84e-5`` at ``dt = 1e-4``, i.e. a clean ``O(dt)`` floor with no noise
present at all.  A Gate-2 test that asserts "the SDE stack agrees with ``dopri5`` to
solver tolerance" therefore fails for reasons that have nothing to do with the ODE<->SDE
contract.  Use :meth:`ODESolver.fixed_step` to build a same-``dt`` fixed-step reference,
or assert on the ``O(dt)`` rate rather than on an absolute tolerance.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torchdiffeq import odeint, odeint_adjoint

from mpinde.core.config import ODEConfig
from mpinde.core.protocols import DynamicalSystem

__all__ = ["FIXED_STEP_METHODS", "ODESolver"]

#: ``torchdiffeq`` methods that ignore ``rtol``/``atol`` and take ``options={"step_size":}``.
#: Public because the caller has to know whether to supply a step size *before* it
#: constructs the solver -- ``ODEConfig`` carries only the method name, and the step
#: lives in ``CoreConfig.dt`` (shared with the SDE stack, which is the point).
FIXED_STEP_METHODS = frozenset({"euler", "midpoint", "rk4", "explicit_adams", "implicit_adams"})


class ODESolver:
    """Deterministic solver satisfying :class:`~mpinde.core.protocols.Solver`.

    Integrates ``dz/dt = f(t, z)`` and nothing else.  The ``generator`` and ``bm``
    keyword arguments exist only to match the protocol and are ignored, as the protocol
    specifies for deterministic solvers.

    Args:
        method: any ``torchdiffeq`` method name.  ``"dopri5"`` is the published §2 setting.
        rtol, atol: adaptive tolerances; ignored by the fixed-step methods.
        adjoint: use ``odeint_adjoint`` (``O(1)`` memory, continuous-adjoint gradients)
            instead of backpropagating through the solver's internal steps.  §2 uses
            ``False``: the published method differentiates through the solver, and the
            adjoint's gradient is only as accurate as the backward integration, which is
            a second error source nobody in the ODE baseline asked for.
        step_size: fixed step ``h``; required by the fixed-step methods, rejected by the
            adaptive ones (passing it would be silently ignored by ``torchdiffeq``, which
            is the kind of "I set it and nothing happened" bug §9 audits for).
    """

    def __init__(
        self,
        method: str = "dopri5",
        *,
        rtol: float = 1e-8,
        atol: float = 1e-8,
        adjoint: bool = False,
        step_size: float | None = None,
    ) -> None:
        is_fixed = method in FIXED_STEP_METHODS
        if is_fixed and step_size is None:
            raise ValueError(f"method={method!r} is fixed-step and requires step_size")
        if not is_fixed and step_size is not None:
            raise ValueError(
                f"method={method!r} is adaptive; step_size would be silently ignored. "
                "Drop it, or pick a fixed-step method."
            )
        self.method = method
        self.rtol = rtol
        self.atol = atol
        self.adjoint = adjoint
        self.step_size = step_size
        self.name = f"ode:{method}" + (f"@h={step_size}" if step_size is not None else "")

    @classmethod
    def from_config(cls, cfg: ODEConfig, *, step_size: float | None = None) -> ODESolver:
        """Build from the frozen :class:`~mpinde.core.config.ODEConfig`."""
        return cls(
            cfg.solver, rtol=cfg.rtol, atol=cfg.atol, adjoint=cfg.adjoint, step_size=step_size
        )

    @classmethod
    def fixed_step(cls, step_size: float, *, method: str = "rk4") -> ODESolver:
        """A fixed-step reference at a chosen ``h`` -- the honest Gate-2 comparator.

        Comparing an ``O(dt)`` fixed-step SDE integrator at ``sigma = 0`` against an
        adaptive ``dopri5`` path measures the SDE solver's discretisation error, not the
        ODE<->SDE contract (see the module docstring for the measured numbers).  Compare
        against this at the *same* ``h`` instead, or measure the convergence rate.
        """
        return cls(method, step_size=step_size)

    def integrate(
        self,
        system: DynamicalSystem,
        z0: Tensor,
        ts: Tensor,
        *,
        generator: torch.Generator | None = None,
        bm: Any | None = None,
        drift_only: bool = False,
    ) -> Tensor:
        """Integrate ``system`` from ``z0`` over ``ts``.  Returns ``(T, B, D)``.

        Args:
            drift_only: acknowledge that ``system`` is stochastic and that only its drift
                is being integrated.  Without it a stochastic system is **rejected**:
                dropping ``g dW`` silently would produce a trajectory that looks like a
                valid path of the SDE and is not one, corrupting every number derived
                from it with nothing visibly failing (§9 "core gates").
        """
        del generator, bm  # deterministic solver; the protocol says to ignore both.

        if ts.ndim != 1 or ts.numel() < 2:
            raise ValueError(f"ts must be 1-D with >= 2 points, got shape {tuple(ts.shape)}")
        if not bool(torch.all(ts[1:] > ts[:-1])):
            raise ValueError("ts must be strictly increasing")
        if z0.ndim != 2:
            raise ValueError(f"z0 must be (B, D); got shape {tuple(z0.shape)}")
        if not drift_only:
            # BaseSystem derives `is_stochastic` from the class, so the cheap attribute is
            # authoritative when present; the probe is the fallback for a bare
            # DynamicalSystem and is not run on the hot path.
            stochastic = getattr(system, "is_stochastic", None)
            if stochastic is None:
                stochastic = system.diffusion(ts[0], z0) is not None
            if stochastic:
                raise TypeError(
                    f"{type(system).__name__} is stochastic. Integrating it here drops "
                    "g dW entirely; pass drift_only=True to say that is what you meant."
                )

        kwargs: dict[str, Any] = {"method": self.method}
        if self.step_size is not None:
            kwargs["options"] = {"step_size": self.step_size}
        else:
            kwargs["rtol"] = self.rtol
            kwargs["atol"] = self.atol

        if self.adjoint:
            if not isinstance(system, nn.Module):
                raise TypeError(
                    "adjoint=True needs an nn.Module to collect parameters from; "
                    f"got {type(system).__name__}"
                )
            # BaseSystem.forward is *defined* as the drift, so passing the module itself
            # is the same function as the closure below -- odeint_adjoint just needs the
            # Module to attach the parameter list to.
            out = odeint_adjoint(
                system, z0, ts, adjoint_params=tuple(system.parameters()), **kwargs
            )
        else:
            out = odeint(system.drift, z0, ts, **kwargs)

        return out
