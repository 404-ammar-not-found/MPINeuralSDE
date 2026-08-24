"""MPINeuralODE: the learned field ``f_theta`` and the structured oracle (§2).

Paper section: §2 (model), §6 (required baselines), §9 ("oracle confusion").

The learned model is deliberately a :class:`~mpinde.core.protocols.BaseSystem`, not a bare
``nn.Module``.  A trained model and a ground-truth system are then the *same kind of
object*, so they go through the same :class:`~mpinde.ode.solvers.ODESolver` call, the same
metric signatures, and -- the reason it matters -- the same ``sigma -> 0`` comparison in
§2 Gate 2.  If the model were integrated by a different code path than the system, Gate 2
would compare two implementations rather than two laws.

**Architecture is inherited, not swept.**  §2 fixes the Phase-1 winner: ``layers = 4``
``nn.Linear`` layers (3 hidden) of width 128, ``tanh``, Xavier-normal, output through the
``clamp`` blow-up guard.  Do not re-run the sweep for the ODE.  Measured parameter count
at ``state_dim = 2``: **33,666** -- the specification's "~67k params" describes a 5-hidden-layer
net and is inconsistent with its own "3 hidden layers" (see ``core.nets.MLPField``).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from mpinde.core.config import CoreConfig
from mpinde.core.nets import MLPField
from mpinde.core.protocols import BaseSystem, WrapperName

__all__ = ["MPINeuralODE", "structured_oracle"]


class MPINeuralODE(BaseSystem):
    """The learned vector field ``dz/dt = f_theta(t, z)`` as a first-class system.

    ``diffusion`` is left at the :class:`BaseSystem` default (``None``), so
    ``is_stochastic`` is ``False`` and :class:`~mpinde.ode.solvers.ODESolver` accepts it
    without the ``drift_only`` acknowledgement.  That is the whole ODE/SDE distinction,
    expressed once, in the type.
    """

    def __init__(
        self,
        state_dim: int,
        hidden: int = 128,
        layers: int = 4,
        *,
        wrapper: WrapperName = "clamp",
        wrapper_limit: float = 20.0,
        softclamp_leak: float = 0.01,
    ) -> None:
        super().__init__()
        self.field = MLPField(
            state_dim,
            hidden,
            layers,
            wrapper=wrapper,
            wrapper_limit=wrapper_limit,
            softclamp_leak=softclamp_leak,
        )

    @classmethod
    def from_config(cls, cfg: CoreConfig) -> MPINeuralODE:
        """Build from the frozen :class:`~mpinde.core.config.CoreConfig`.

        The single place the config maps onto the architecture, so an ODE run and the
        drift of an SDE run cannot end up built from the same config with different nets.
        """
        return cls(
            cfg.state_dim,
            cfg.hidden,
            cfg.layers,
            wrapper=cfg.out_wrapper,
            wrapper_limit=cfg.wrapper_limit,
            softclamp_leak=cfg.softclamp_leak,
        )

    @property
    def state_dim(self) -> int:
        return self.field.state_dim

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``f_theta(t, z)``.  ``(B, D) -> (B, D)``; ``t`` ignored (autonomous, §5)."""
        return self.field(t, z)


def structured_oracle(
    system: BaseSystem,
    param_names: Sequence[str],
    *,
    init: Mapping[str, float] | None = None,
) -> BaseSystem:
    """The ``Structured`` method: the true functional form with its scalars set free (§2).

    Returns a **copy** of ``system`` in which each named ``register_buffer`` scalar has
    been promoted to an ``nn.Parameter``, i.e. a UDE-style oracle that knows the equations
    exactly and has only to fit a handful of numbers (4 in the published Lotka-Volterra
    setting).  It is built from the system itself rather than from a hand-written copy of
    the equations, because a second transcription of the true drift is precisely the kind
    of divergence between two stacks that ``core.protocols`` exists to prevent.

    Warning:
        **This is a ceiling for reference, never a defeated competitor** (§9, "oracle
        confusion").  It is given the exact generating law and the exact number of degrees
        of freedom the truth has; it should win by orders of magnitude, and reporting it
        as a baseline that the proposed method beats -- or being surprised that it is not
        beaten -- misreads what it is for.  It exists to show how much of the remaining
        error is model class rather than method.

    Args:
        system: the ground-truth system.  Only **top-level** buffers can be promoted;
            ``core.protocols.BaseSystem`` requires parameters to be registered as buffers
            precisely so that this (and ``.to(device)``) works.
        param_names: which buffers become free scalars.  Their current values are the
            initialisation unless overridden by ``init``.
        init: optional starting values.  Initialising at the truth makes the "oracle" a
            no-op that has nothing to learn, which flatters it beyond even its intended
            ceiling role; perturb it (or pass explicit values) if the run is meant to
            demonstrate recovery rather than an upper bound.
    """
    oracle = copy.deepcopy(system)
    buffers = dict(oracle.named_buffers(recurse=False))
    if not param_names:
        raise ValueError("param_names is empty: the oracle would have nothing to learn")
    for name in param_names:
        if name not in buffers:
            raise KeyError(
                f"{type(system).__name__} has no top-level buffer {name!r}; "
                f"available: {sorted(buffers)}"
            )
        value = buffers[name].detach().clone()
        if not value.is_floating_point():
            raise TypeError(f"buffer {name!r} is {value.dtype}, which cannot take gradients")
        if init is not None and name in init:
            value = torch.full_like(value, float(init[name]))
        # A buffer and a parameter cannot share a name, so the buffer must go first;
        # `delattr` on an nn.Module removes it from `_buffers` (no private access needed).
        delattr(oracle, name)
        setattr(oracle, name, nn.Parameter(value))
    return oracle
