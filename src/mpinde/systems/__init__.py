"""Testbed ladder (§5).  Systems subclass ``mpinde.core.protocols.BaseSystem``.

``ode/`` holds deterministic fixtures and baselines, ``sde/`` the stochastic testbeds.
Lotka-Volterra appears nowhere in this repository (§5, §2): it was the published ODE
paper's testbed and is a degenerate stochastic one.

Import systems from their modules; nothing is re-exported here, so adding a system does
not require editing this file.  System parameters (sigma, rho, beta, ...) must be stored
with ``register_buffer`` so ``.to(device)`` moves them; a python float silently pins the
system to CPU and fails deep inside the solver.
"""

__all__: list[str] = []
