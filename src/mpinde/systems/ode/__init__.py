"""Deterministic systems (§2 Gate 2 fixtures and ODE baselines).

The undamped pendulum is the Gate-2 differential fixture: neutrally stable (zero Lyapunov
exponent), so a discrepancy between the ODE and SDE stacks is never damped away and is
still visible at t = 30 (§2, "Correctness gates").  "Never damped" rather than "constant":
a transverse kick changes the period and the two solutions dephase **linearly** -- measured
separation ratio 3.4480 at t = 30, table in :mod:`mpinde.systems.ode.pendulum`.
"""

__all__: list[str] = []
