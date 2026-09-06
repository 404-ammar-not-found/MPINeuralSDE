"""Undamped nonlinear pendulum: the Gate-2 differential-test fixture (§2), and its
additive-noise variant, which supplies the exact ``E[H(t)]`` target of §4 F4.

Spec section: §2 ("Correctness gates", Gate 2 -- deterministic limit) and §4 F4 (the
conservation axis must be rebuilt, not renamed).

The system
----------

State ``z = (q, p)`` -- angle and (unit-mass, unit-length, unit-gravity) momentum::

    q_dot =  p
    p_dot = -sin(q)

with first integral, the total energy,

    H(q, p) = 1/2 p^2 - cos(q).

Why the pendulum and not something from the experiments
-------------------------------------------------------

Gate 2 asserts that the SDE stack at ``g = 0`` reproduces the ODE stack on the *same*
system.  What such a differential test needs is **error persistence**.  The pendulum is
Hamiltonian and undamped, hence **neutrally stable**: its orbits are closed level sets of
``H``, and the Lyapunov exponent is zero -- no direction contracts and none expands
exponentially.  A discrepancy introduced between the two stacks at ``t = 0`` is therefore
never damped away; it is still there at ``t = 30``, where the test looks for it.

Measured, so the claim is exact rather than folklore.  Perturbing ``z0 = (1, 0)`` by
``1e-6`` and integrating to ``t = 30`` with ``dopri5`` at ``rtol = atol = 1e-13``, the
separation ratio ``|dz(t)| / |dz(0)|`` behaves as:

===========================  ======  ======  ======  ======
direction of the kick        t = 0   t = 10  t = 20  t = 30
===========================  ======  ======  ======  ======
tangential (same ``H``)      1.0000  1.0006  1.0023  1.0051
transverse (changes ``H``)   1.0000  1.4826  2.4104  3.4480
===========================  ======  ======  ======  ======

Note the honest reading: a *tangential* error is carried around the orbit at constant
size, while a *transverse* one grows **linearly** -- an energy error changes the period,
so the two solutions dephase at a constant rate.  Linear, not exponential (that would be
chaos, which destroys a differential test) and not decaying (which makes one vacuous).
Both are >= their initial size at ``t = 30``; that is the property the gate needs.

Contrast the Tier-1 double well at ``sigma = 0`` (§5), which Gate 2 also runs: that is a
gradient system, so it relaxes to a fixed point and *damps any stack discrepancy away*.
It can pass vacuously.  The pairing is deliberate -- one system that preserves
disagreement, one that covers the production code path -- and this module is the first
half.  The pendulum is a pure numerical fixture: it is deliberately connected to no
experiment in this paper, so no result can depend on it.

GATE-2 IMPLEMENTATION WARNING.  Do not assert an absolute tolerance at ``t = 30``.
Euler-Maruyama has an ``O(dt)`` *drift* error that is present at ``sigma = 0`` exactly,
and this system accumulates it into a phase shift rather than damping it.  Measured,
``max |sdeint(sigma=0) - dopri5|``: over ``t <= 2`` it is 6.50e-2 / 3.26e-2 / 1.63e-2 /
8.15e-3 at ``dt`` = 4e-2 / 2e-2 / 1e-2 / 5e-3 -- ratio 2.00 per halving, textbook first
order.  Over ``t <= 30`` the same sweep gives 3.25e+1 / 2.43e+1 / 5.90e+0 / 3.80e+0: the
error has saturated at the scale of the orbit itself and the ratios are meaningless.
Assert the ``O(dt)`` convergence *rate* on a short horizon, and use the long horizon only
against a fixed-step reference at the same ``dt``.

(Lotka-Volterra has the same neutral stability and was the published ODE paper's testbed,
but §5 excludes it from this repository entirely; the pendulum gives the property with
none of the baggage.)

Reference: Hairer, Lubich & Wanner, *Geometric Numerical Integration*, 2nd ed., Springer
2006, §I.1 -- the pendulum is the canonical test problem for structure preservation, for
exactly the neutral-stability reason above.

NUMERICAL CONVENTION NOTES
--------------------------

* Both classes are **autonomous**: ``t`` is accepted (the :class:`BaseSystem` signature
  requires it) and ignored.
* :class:`StochasticPendulum` declares ``noise_type="additive"``: ``g`` is a constant
  ``(D, 1)`` matrix, one driving Brownian motion entering the momentum equation only.
  Because ``g`` does not depend on ``z``, the Ito-Stratonovich drift correction
  ``1/2 sum_jk g_kj d g_ij / d z_k`` vanishes identically, so **the two stochastic
  calculi agree here** and the drift is identified exactly.  That is what makes this the
  honest fixture for a ``sigma -> 0`` limit test: the limit cannot be contaminated by a
  convention error (``core.protocols`` Convention 2).
* ``H`` is *not* conserved once ``sigma > 0``.  The truth itself drifts, at the exactly
  known rate derived in :meth:`StochasticPendulum.expected_hamiltonian`.  A metric that
  rewards "low H drift" on this system would reward ``g = 0``, which is precisely the
  §4 F4 failure this straight line exists to replace.
"""

from __future__ import annotations

import torch
from torch import Tensor

from mpinde.core.protocols import BaseSystem

__all__ = ["Pendulum", "StochasticPendulum"]

_STATE_DIM = 2  # (q, p)


class Pendulum(BaseSystem):
    """Deterministic undamped pendulum ``q_dot = p``, ``p_dot = -sin q``.

    Satisfies :class:`~mpinde.core.protocols.HasHamiltonian`.  ``diffusion`` is inherited
    from :class:`BaseSystem` and returns ``None``, so ``is_stochastic`` is ``False`` and
    :meth:`~mpinde.core.protocols.BaseSystem.g` raises -- integrate this one with the ODE
    solver.

    There are no parameters: the specification fixes the exact form, and a mass/length/gravity
    knob would only create a way for the ODE and SDE sides of Gate 2 to be configured
    differently.  :class:`StochasticPendulum` adds the one parameter that is needed, as a
    registered buffer.
    """

    @property
    def state_dim(self) -> int:
        """``D = 2``: the state is ``(q, p)``."""
        return _STATE_DIM

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``f(z) = (p, -sin q)``.  ``(..., 2) -> (..., 2)``; ``t`` ignored (autonomous)."""
        del t
        q, p = z[..., 0], z[..., 1]
        return torch.stack((p, -torch.sin(q)), dim=-1)

    def hamiltonian(self, z: Tensor) -> Tensor:
        """``H(q, p) = 1/2 p^2 - cos q``.  ``(..., 2) -> (...)``.

        Conserved exactly along the deterministic flow: ``grad H . f = p sin q - p sin q
        = 0``.  The zero offset is the usual one (``H = 0`` at the stable equilibrium
        ``(0, 0)`` would give ``-1``; here ``H(0,0) = -1`` and the separatrix sits at
        ``H = 1``), which is what makes ``H > 1`` the clean test for a rotating orbit.
        """
        q, p = z[..., 0], z[..., 1]
        return 0.5 * p * p - torch.cos(q)


class StochasticPendulum(Pendulum):
    """Pendulum with additive noise on the momentum only (§4 F4)::

        dq = p dt
        dp = -sin(q) dt + sigma dW_t

    i.e. ``g = [[0], [sigma]]``, a single driving Brownian motion (``noise_dim = 1``,
    ``noise_type = "additive"``, output shape ``(B, D, 1)`` per Convention 1).

    The drift is inherited from :class:`Pendulum` *by subclassing*, not copied: the
    ``sigma -> 0`` gate then compares one implementation of ``f`` against itself, which is
    the only way the gate measures the ODE/SDE seam rather than a transcription error.

    ``sigma = 0`` is allowed and is the Gate-2 configuration.  Note ``is_stochastic``
    stays ``True`` at ``sigma = 0`` -- it is derived from the class, not the value -- so
    the object still routes through ``sdeint`` while sampling a degenerate (deterministic)
    law.  That is the point: the gate must exercise the stochastic code path.
    """

    noise_type = "additive"

    #: Annotated so mypy resolves the buffer as a Tensor.  ``nn.Module.__getattr__`` is
    #: typed ``Tensor | Module``, so without this every use of ``self.sigma`` in an
    #: arithmetic expression is a type error.  Declaration only -- no value is bound here,
    #: ``register_buffer`` still owns it.
    sigma: Tensor

    def __init__(self, sigma: float = 0.1) -> None:
        """Args: ``sigma`` -- momentum noise amplitude, ``>= 0`` (0 is the Gate-2 case)."""
        super().__init__()
        if sigma < 0.0:
            raise ValueError(f"sigma must be >= 0, got {sigma}")
        # Buffer, not a float: `.to(device)` must move it, or the (B, D, 1) diffusion
        # matrix is assembled on the wrong device inside the solver.
        self.register_buffer("sigma", torch.as_tensor(float(sigma)))

    @property
    def noise_dim(self) -> int:
        """``M = 1``: one Brownian motion, entering the momentum equation only."""
        return 1

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        """``g = [[0], [sigma]]``, constant.  ``(..., 2) -> (..., 2, 1)``.

        Independent of both ``t`` and ``z`` -- which is what ``noise_type="additive"``
        asserts to torchsde, and torchsde does **not** check it (Convention 1).
        """
        del t
        g = torch.zeros(
            *z.shape[:-1], self.state_dim, self.noise_dim, dtype=z.dtype, device=z.device
        )
        g[..., 1, 0] = self.sigma
        return g

    def expected_hamiltonian(self, t: Tensor | float, h0: Tensor | float) -> Tensor:
        """Exact ``E[H(t)] = H(0) + 1/2 sigma^2 t`` -- the §4 F4 target, a known *line*.

        Derivation (Ito's lemma; Oksendal, *Stochastic Differential Equations*, 6th ed.,
        Theorem 4.2.1).  For ``dz = f dt + g dW`` and any ``C^2`` function ``H``,

            dH = ( grad H . f + 1/2 tr(g g^T Hess H) ) dt + (grad H)^T g dW.

        Here ``grad H = (sin q, p)`` and ``f = (p, -sin q)``, so the drift term of the
        deterministic flow cancels exactly::

            grad H . f = p sin q - p sin q = 0.

        The Ito correction does not::

            Hess H = diag(cos q, 1),   g g^T = diag(0, sigma^2)
            => tr(g g^T Hess H) = sigma^2   (state-independent -- the cos q entry is
                                             annihilated by the zero in g g^T).

        The stochastic integral is a martingale (its integrand ``sigma * p`` is square
        integrable on any finite horizon, since ``E[p^2]`` grows only linearly here), so
        it drops from the expectation, leaving the *constant* rate

            dE[H]/dt = 1/2 sigma^2   =>   E[H(t)] = H(0) + 1/2 sigma^2 t.

        Two things this buys, both of them §4 F4's point.  The rate is independent of the
        state, so the target is a straight line valid from **any** initial condition; and
        the correct target is ``+1/2 sigma^2 t``, not zero, so a collapsed ``g_phi = 0``
        model scores *worse* on this axis rather than winning it.

        Args:
            t: elapsed time, any broadcastable shape.
            h0: ``H`` at ``t = 0``; a scalar or a per-sample tensor, i.e.
                ``system.hamiltonian(z0)``.

        Returns:
            ``E[H(t)]``, broadcast over ``t`` and ``h0``.
        """
        sigma = self.sigma
        t_ = torch.as_tensor(t, dtype=sigma.dtype, device=sigma.device)
        h0_ = torch.as_tensor(h0, dtype=sigma.dtype, device=sigma.device)
        return h0_ + 0.5 * sigma * sigma * t_
