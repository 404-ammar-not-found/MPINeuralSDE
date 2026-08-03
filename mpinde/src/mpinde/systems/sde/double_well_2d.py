r"""Tier-1 2-D coupled double well: the **primary testbed** (§5 Tier 1).

Paper section: §5 Tier 1, §6 axes 2 (invariant measure), 3a (rare events) and 3b (time
reversal).  Every headline number in the paper is expected to come from this system.

The process
-----------

.. math::

    dz_t = \big(-\nabla V(z_t) + c(z_t)\big)\,dt + \sigma\,dW_t ,
    \qquad
    V(x) = \frac{\big[4(x_1+x_2)^2 - 1\big]^2 + 4(x_1-x_2)^2}{4}.

With ``circulation = 0`` this is the gradient system of the specification,

.. math::
    dx_1 &= \big[-16(x_1+x_2)^3 + 2x_1 + 6x_2\big]dt + \sigma\,dW_1 ,\\
    dx_2 &= \big[-16(x_1+x_2)^3 + 6x_1 + 2x_2\big]dt + \sigma\,dW_2 ,

verified symbolically against :math:`-\nabla V` in ``tests/test_systems_symbolic.py``.
:math:`V` is a sum of two squares, so :math:`V\ge 0` with equality **iff**
:math:`4(x_1+x_2)^2 = 1` and :math:`x_1 = x_2`, i.e. exactly at the two wells
:math:`(\pm\tfrac14, \pm\tfrac14)`.

Invariant density
-----------------

For the gradient case the invariant density is exact:
:math:`\rho_\infty \propto \exp(-2V/\sigma^2)`.  In the rotated coordinates

.. math::  u = x_1 + x_2, \qquad v = x_1 - x_2, \qquad dx_1\,dx_2 = \tfrac12\,du\,dv,

the exponent **separates**,

.. math::
    -\frac{2V}{\sigma^2}
      = -\frac{(4u^2-1)^2}{2\sigma^2} \;-\; \frac{2v^2}{\sigma^2},

so the normalising constant reduces from a 2-D quadrature to a *one*-dimensional one times
an exact Gaussian integral:

.. math::
    Z = \tfrac12 \underbrace{\int_{-\infty}^{\infty}
        e^{-(4u^2-1)^2/2\sigma^2}\,du}_{I_u,\ \text{quadrature}}
      \cdot \underbrace{\sigma\sqrt{\pi/2}}_{\int e^{-2v^2/\sigma^2}dv,\ \text{exact}} .

See :meth:`DoubleWell2D.log_partition` for the quadrature grid and the truncation bound.
The separation itself is checked against an independent 2-D ``scipy.integrate.dblquad`` in
the test module -- it is a derivation, so §8.8 requires it to be machine-checked.

Circulation: breaking detailed balance by a *known* amount
----------------------------------------------------------

§5 asks for "a controlled divergence-free circulating perturbation ... entropy production
becomes a tunable known target".  Adding :math:`c` to the drift leaves :math:`\rho_\infty`
invariant **iff**

.. math::  \nabla\cdot\big(c\,\rho_\infty\big) = 0 ,

(substitute :math:`b = -\nabla V + c` and :math:`\tfrac{\sigma^2}{2}\nabla\rho_\infty =
-\nabla V\rho_\infty` into the stationary Fokker-Planck equation; every term cancels except
:math:`-\nabla\cdot(c\rho_\infty)`).  We construct :math:`c` to satisfy this *identically*,
not approximately, by rotating the gradient through a right angle:

.. math::  c(x) = \kappa\,J\nabla V(x), \qquad
           J = \begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix},

because then both factors of the product rule vanish separately:
:math:`\nabla\cdot(J\nabla V) = -\partial_1\partial_2 V + \partial_2\partial_1 V = 0` and
:math:`\nabla\rho_\infty\cdot(J\nabla V) \propto \nabla V^\top J\nabla V = 0` (:math:`J`
antisymmetric).  So :math:`c` is divergence-free *and* orthogonal to :math:`\nabla\log
\rho_\infty` pointwise, and :math:`\rho_\infty` is unchanged for **every** :math:`\kappa`.

The resulting entropy production rate is then available in closed form (up to the same 1-D
quadrature) -- see :meth:`DoubleWell2D.entropy_production_rate`.  Two values of ``circulation``
therefore give the two-point calibration curve §5 asks for.

Non-explosion, and a warning about the solver
---------------------------------------------

:math:`V` is its own Lyapunov function and the circulation drops out of it exactly:

.. math::
    \mathcal L V = (-\nabla V + c)\cdot\nabla V + \tfrac{\sigma^2}{2}\Delta V
                 = -\lVert\nabla V\rVert^2 + \tfrac{\sigma^2}{2}\Delta V
                 \;=\; O(-\lVert x\rVert^6),

independent of :math:`\kappa` (again because :math:`c \perp \nabla V`).  Khasminskii's
criterion then gives non-explosion and geometric ergodicity for every ``circulation``.

**Numerical-convention note (superlinear drift).  MEASURED, and it bites.**  The drift is
*cubic*, and explicit Euler-Maruyama is known to diverge in :math:`L^p` for SDEs with
superlinearly growing drift at any fixed step size [Hutzenthaler, Jentzen & Kloeden,
Proc. R. Soc. A 467:1563, 2011]: a rare excursion to :math:`|u|\approx 2` already gives
:math:`|f|\approx 128`, and one Euler step from there overshoots into the divergent cascade.
Measured here at ``sigma=0.5``, ``circulation=0.8``, 512 states started from the two wells,
integrated to :math:`t = 30`, over 4 seeds:

===========  ==================================
``dt``       outcome
===========  ==================================
0.1          diverges (``max|z|`` 7.6e5)
0.05         diverges on 2 of 4 seeds
0.04         stable
0.02-0.001   stable, ``max|z| < 1.0``
===========  ==================================

``CoreConfig.dt = 1e-2`` is therefore safe by a factor of ~4, not by orders of magnitude.
Do **not** coarsen ``dt`` on this system without re-measuring, and prefer a tamed or implicit
scheme if you need to.  ``tests/test_systems_symbolic.py`` guards the ``dt = 1e-2`` claim.

**Ito vs Stratonovich.**  :math:`g \equiv \sigma I` is constant, so the correction term
vanishes and the two conventions agree.  ``noise_type="diagonal"`` (rather than the equally
valid ``"additive"``) is declared so that the *true* system and a learned
:class:`~mpinde.core.nets.DiagonalDiffusion` head share one shape contract and one Brownian
layout, which is what makes a common-random-numbers comparison between them exact (§4 F6).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.integrate import quad
from torch import Tensor

from mpinde.core.protocols import BaseSystem

__all__ = ["DoubleWell2D"]

#: Half-width of the truncated ``u``-integration range, in the rotated coordinate
#: ``u = x1 + x2``.  The integrand is ``exp(-(4u^2-1)^2 / 2 sigma^2)``; at ``u = 4`` and the
#: largest sigma anyone would use here (``sigma = 2``) the exponent is already ``-244``, and
#: :meth:`DoubleWell2D.log_partition_abs_error` returns the *actual* bound rather than
#: relying on this comment.
_U_LIMIT = 4.0

#: ``scipy.integrate.quad`` subdivision limit.  The default 50 is ample for a smooth,
#: strongly peaked 1-D integrand; raised only so that a very small sigma (sharp twin peaks)
#: does not silently return an unconverged value.
_QUAD_LIMIT = 200


class DoubleWell2D(BaseSystem):
    r"""``dz = (-grad V(z) + kappa J grad V(z)) dt + sigma dW``, Ito, ``D = 2``.

    Args:
        sigma: noise amplitude :math:`\sigma > 0`.  Sets both the barrier crossing rate
            (§6 axis 3a) and the width of :math:`\rho_\infty`.
        circulation: :math:`\kappa`.  ``0.0`` is the gradient system with detailed balance
            and exactly zero entropy production; any other value leaves :math:`\rho_\infty`
            **unchanged** (proved in the module docstring) while producing the known non-zero
            entropy production of :meth:`entropy_production_rate`.

    Both arguments are stored in buffers created at ``torch.get_default_dtype()``; see the
    precision note in :mod:`mpinde.systems.sde.ou` before using the closed forms below as
    float64 reference values.
    """

    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, sigma: float = 0.5, circulation: float = 0.0) -> None:
        super().__init__()
        if sigma <= 0.0:
            raise ValueError(f"sigma must be > 0 (a degenerate diffusion has no rho_inf), {sigma}")
        dtype = torch.get_default_dtype()
        self.register_buffer("sigma", torch.tensor(float(sigma), dtype=dtype))
        self.register_buffer("circulation", torch.tensor(float(circulation), dtype=dtype))
        self.sigma: Tensor
        self.circulation: Tensor

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def wells(self) -> Tensor:
        r"""The two minima :math:`(\tfrac14,\tfrac14)` and :math:`(-\tfrac14,-\tfrac14)`.

        ``(2, 2)``, one well per row.  Consumed by the §6 axis-3a mean-first-passage-time and
        Kramers-rate metrics, which need the basin labels; the separatrix is the line
        :math:`x_1 + x_2 = 0`, where :math:`V` has its saddle (:math:`V = 1/4`).
        """
        quarter = 0.25
        return torch.tensor(
            [[quarter, quarter], [-quarter, -quarter]],
            dtype=self.sigma.dtype,
            device=self.sigma.device,
        )

    # -- potential and drift ---------------------------------------------

    def potential(self, z: Tensor) -> Tensor:
        r""":math:`V(x) = \big([4(x_1+x_2)^2-1]^2 + 4(x_1-x_2)^2\big)/4`.  ``(..., 2) -> (...)``.

        Satisfies :class:`~mpinde.core.protocols.HasPotential`.  **Only the drift is a
        gradient**: with ``circulation != 0`` the full drift is not, and the protocol's
        "implies detailed balance" note does not apply -- consumers must read
        :meth:`entropy_production_rate` rather than assume zero.
        """
        u = z[..., 0] + z[..., 1]
        v = z[..., 0] - z[..., 1]
        return ((4.0 * u * u - 1.0) ** 2 + 4.0 * v * v) / 4.0

    def grad_potential(self, z: Tensor) -> Tensor:
        r""":math:`\nabla V`.  ``(..., 2) -> (..., 2)``.

        In the rotated coordinates :math:`\partial_1 V = p(u) + 2v` and
        :math:`\partial_2 V = p(u) - 2v` with :math:`p(u) = 16u^3 - 4u`; expanding gives the
        brief's :math:`16(x_1+x_2)^3 - 2x_1 - 6x_2` and :math:`16(x_1+x_2)^3 - 6x_1 - 2x_2`.
        """
        u = z[..., 0] + z[..., 1]
        v = z[..., 0] - z[..., 1]
        p_u = 16.0 * u**3 - 4.0 * u
        return torch.stack((p_u + 2.0 * v, p_u - 2.0 * v), dim=-1)

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`f = -\nabla V + \kappa J\nabla V`, with
        :math:`J\nabla V = (-\partial_2 V,\ \partial_1 V)`."""
        del t
        grad_v = self.grad_potential(z)
        rot = torch.stack((-grad_v[..., 1], grad_v[..., 0]), dim=-1)
        return -grad_v + self.circulation * rot

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`g \equiv \sigma I`, returned as the ``(B, 2)`` diagonal."""
        del t
        return self.sigma.expand_as(z)

    # -- exact invariant measure -----------------------------------------

    def stationary_log_density(self, z: Tensor) -> Tensor:
        r""":math:`\log\rho_\infty(z) = -2V(z)/\sigma^2 - \log Z`, returned **without** ``log Z``.

        Satisfies :class:`~mpinde.core.protocols.HasStationaryLogDensity`, which specifies
        "up to an additive constant".  The constant is :meth:`log_partition`; it is kept out
        of this method because it costs a quadrature and almost every consumer (KL against a
        self-normalised estimate, Metropolis ratios, score matching) is invariant to it.
        Exact for **any** ``circulation`` -- that is the whole point of the construction.
        """
        return -2.0 * self.potential(z) / (self.sigma * self.sigma)

    def _u_integral(self, moment: int = 0) -> tuple[float, float, float]:
        r"""``(value, quad_abserr, tail_bound)`` for
        :math:`\int p(u)^{2m}\,e^{-(4u^2-1)^2/2\sigma^2}\,du`.

        ``moment=0`` gives :math:`I_u` (the partition-function factor); ``moment=1`` gives the
        unnormalised :math:`\int p(u)^2 e^{\cdot}du` needed by
        :meth:`entropy_production_rate`, with :math:`p(u) = 16u^3-4u = \partial_1 V +
        \partial_2 V` evaluated at :math:`v = 0`.

        Grid: ``scipy.integrate.quad`` (adaptive Gauss-Kronrod, QUADPACK QAGS) on the
        symmetric truncated interval ``[-_U_LIMIT, _U_LIMIT]``; ``quad``'s own absolute error
        estimate is returned as the second element.

        Truncation error, third element.  For :math:`U > 1/2` and :math:`u \ge U` we have
        :math:`(4u^2-1)^2 \ge (4U^2-1)(4u^2-1)`, hence

        .. math::
            \int_U^\infty e^{-(4u^2-1)^2/2\sigma^2}du
              \le e^{a/2\sigma^2}\!\!\int_U^\infty\! e^{-\lambda u^2}du
              \le \frac{e^{a/2\sigma^2}}{2\lambda U}e^{-\lambda U^2},
            \quad a = 4U^2-1,\ \lambda = \frac{2a}{\sigma^2},

        doubled for the two tails.  The polynomial prefactor of the ``moment=1`` integrand is
        bounded on the tail by :math:`p(u)^2 \le p(u)^2` evaluated at the (monotone) endpoint
        times :math:`e^{-\lambda(u^2-U^2)}` decay, so the same bound scaled by
        :math:`p(U)^2 \cdot 3` is used -- deliberately loose, because the bound is ~1e-100 and
        only needs to be *reported*, not tight.
        """
        sigma = float(self.sigma)
        two_s2 = 2.0 * sigma * sigma

        def integrand(u: float) -> float:
            w = math.exp(-((4.0 * u * u - 1.0) ** 2) / two_s2)
            return w if moment == 0 else (16.0 * u**3 - 4.0 * u) ** 2 * w

        value, abserr = quad(integrand, -_U_LIMIT, _U_LIMIT, limit=_QUAD_LIMIT)
        a_tail = 4.0 * _U_LIMIT**2 - 1.0
        lam = 2.0 * a_tail / (sigma * sigma)
        tail = 2.0 * math.exp(a_tail / two_s2 - lam * _U_LIMIT**2) / (2.0 * lam * _U_LIMIT)
        if moment == 1:
            tail *= 3.0 * (16.0 * _U_LIMIT**3 - 4.0 * _U_LIMIT) ** 2
        return float(value), float(abserr), float(tail)

    def log_partition(self) -> float:
        r""":math:`\log Z` with :math:`Z = \int e^{-2V/\sigma^2}dx`, so that
        :math:`\log\rho_\infty = ` :meth:`stationary_log_density` :math:`- \log Z`.

        Computed as :math:`Z = \tfrac12 I_u \cdot \sigma\sqrt{\pi/2}` using the exact
        :math:`(u,v)` separation in the module docstring; only :math:`I_u` is numerical.  The
        grid and the truncation bound are documented on :meth:`_u_integral`; the realised
        absolute error on this return value is :meth:`log_partition_abs_error`.

        Not cached: one call is ~100 microseconds and a cache on an ``nn.Module`` whose
        ``sigma`` buffer can be mutated by ``.to()`` / ``load_state_dict`` would be a
        stale-number bug of exactly the kind §8.1 forbids.
        """
        i_u, _, _ = self._u_integral(moment=0)
        return math.log(0.5 * i_u * float(self.sigma) * math.sqrt(math.pi / 2.0))

    def log_partition_abs_error(self) -> float:
        """Absolute error bound on :meth:`log_partition` (quadrature + truncation).

        ``(abserr + tail) / I_u``: a relative error on ``Z`` is an absolute error on
        ``log Z`` to first order.  §8.5 wants every reported number to carry its error, and
        for this one the error is deterministic rather than Monte-Carlo, so it is a bound and
        not a standard error.
        """
        i_u, abserr, tail = self._u_integral(moment=0)
        return (abserr + tail) / i_u

    # -- time-reversal structure (§6 axis 3b) ----------------------------

    def entropy_production_rate(self) -> float:
        r"""Exact stationary entropy production rate :math:`e_p`.  Units: nats/time.

        At stationarity the probability current is :math:`J = c\,\rho_\infty` (the gradient
        part cancels against the diffusive flux by construction), so with
        :math:`D = \tfrac{\sigma^2}{2}I` [Seifert, Rep. Prog. Phys. 75:126001, 2012]

        .. math::
            e_p = \int \frac{J^\top D^{-1}J}{\rho_\infty}dx
                = \frac{2\kappa^2}{\sigma^2}\,
                  \mathbb E_{\rho_\infty}\!\big[\lVert\nabla V\rVert^2\big].

        In rotated coordinates :math:`\lVert\nabla V\rVert^2 = 2p(u)^2 + 8v^2` with
        :math:`p(u)=16u^3-4u`, and the :math:`v`-marginal is exactly
        :math:`\mathcal N(0,\sigma^2/4)`, so :math:`\mathbb E[8v^2] = 2\sigma^2` in closed
        form and only :math:`\mathbb E[p(u)^2]` needs the 1-D quadrature:

        .. math::
            e_p = \frac{4\kappa^2}{\sigma^2}\,\mathbb E[p(u)^2] \;+\; 4\kappa^2 .

        Returns exactly ``0.0`` at ``circulation = 0`` -- the calibration zero of axis 3b --
        without touching the quadrature.
        """
        kappa = float(self.circulation)
        if kappa == 0.0:
            return 0.0
        sigma = float(self.sigma)
        i_u, _, _ = self._u_integral(moment=0)
        i_p2, _, _ = self._u_integral(moment=1)
        return 4.0 * kappa * kappa * (i_p2 / i_u) / (sigma * sigma) + 4.0 * kappa * kappa

    def sample_stationary(
        self,
        n: int,
        *,
        generator: torch.Generator | None = None,
        n_grid: int = 4096,
    ) -> Tensor:
        r"""Exact i.i.d. draws from :math:`\rho_\infty`.  ``(n, 2)``.

        Uses the same separation: :math:`v \sim \mathcal N(0,\sigma^2/4)` exactly, and
        :math:`u` by inverse-CDF sampling of the 1-D marginal on a uniform grid of ``n_grid``
        points over ``[-_U_LIMIT, _U_LIMIT]`` (trapezoidal CDF, linear interpolation of the
        inverse).  The grid is the *only* approximation and it is 1-D, so this is a genuine
        ground-truth sampler for §6 axis 2 -- unlike a long simulation, it carries no
        discretisation bias from the SDE solver, which is exactly what a discretisation-
        artefact audit (§9) needs to compare against.

        Accuracy is :math:`O(n_{\rm grid}^{-2})` on the CDF; the default gives ~1e-7 on this
        integrand, well below the Monte-Carlo error at any practical ``n``.
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        sigma = float(self.sigma)
        grid = np.linspace(-_U_LIMIT, _U_LIMIT, n_grid, dtype=np.float64)
        w = np.exp(-((4.0 * grid**2 - 1.0) ** 2) / (2.0 * sigma * sigma))
        cdf = np.concatenate(([0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(grid))))
        cdf /= cdf[-1]
        unif = torch.rand(n, generator=generator, dtype=torch.float64).numpy()
        u = torch.as_tensor(np.interp(unif, cdf, grid))
        v = torch.randn(n, generator=generator, dtype=torch.float64) * (sigma / 2.0)
        out = torch.stack(((u + v) / 2.0, (u - v) / 2.0), dim=-1)
        return out.to(dtype=self.sigma.dtype, device=self.sigma.device)

    def extra_repr(self) -> str:
        return f"sigma={float(self.sigma):g}, circulation={float(self.circulation):g}"
