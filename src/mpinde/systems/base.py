"""The system ABC, re-exported from the ODE<->SDE contract.

Paper section: §7 (repository architecture, ``systems/base.py``).

There is **deliberately no second ABC here**.  :class:`~mpinde.core.protocols.BaseSystem`
already is the concrete base the specification asks for -- an ``nn.Module`` carrying
``drift`` / ``diffusion`` (``None`` by default, i.e. deterministic), the ``f`` / ``g``
torchsde adapter, and a ``is_stochastic`` derived from the class rather than a flag.
Defining a parallel ABC in ``systems/`` would create exactly the place where the ODE and
SDE stacks can drift apart, which is the failure mode §2 Gate 2 exists to catch: the gate
is only a differential test because both stacks describe systems with the *same* type.

This module exists so that ``from mpinde.systems.base import BaseSystem`` -- the import
path the specification's tree implies -- resolves, and so that the capability markers a concrete
system may additionally satisfy are discoverable from one place.

Parameters of a concrete system (sigma, rho, beta, ...) must be stored with
``register_buffer`` so ``.to(device)`` moves them; a python float silently pins the system
to CPU and fails deep inside the solver.  Every system in ``systems/`` does this.
"""

from __future__ import annotations

from mpinde.core.protocols import (
    BaseSystem,
    DynamicalSystem,
    HasHamiltonian,
    HasPotential,
    HasStationaryLogDensity,
)

__all__ = [
    "BaseSystem",
    "DynamicalSystem",
    "HasHamiltonian",
    "HasPotential",
    "HasStationaryLogDensity",
]
