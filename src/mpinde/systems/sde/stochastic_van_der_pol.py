r"""Tier-4 stochastic Van der Pol oscillator: a limit cycle with phase diffusion (§5 Tier 4).

Paper section: §5 Tier 4 -- "the honest stochastic replacement for 'closed orbits', where
stochastic Lotka-Volterra was the dishonest one".  This tier carries the narrative continuity
with the ODE predecessor's orbit-shape figures without inheriting its degeneracy: a limit
cycle is *attracting*, so noise perturbs the phase along the cycle (marginally stable
direction, diffusive) while the amplitude is restored (contracting direction).  The result is
a genuine stochastic oscillator whose long-horizon behaviour -- loss of phase coherence -- is
a real, measurable, and physically meaningful failure axis.

The process
-----------

.. math::

    dq &= p\,dt + \sigma_q\,dW_1 ,\\
    dp &= \big[\mu(1-q^2)p - q\big]dt + \sigma_p\,dW_2 ,

Ito, ``D = 2``, state ordered :math:`z = (q, p)`.  At :math:`\sigma = 0` and :math:`\mu > 0`
the origin is an unstable focus and there is a unique attracting limit cycle; for
:math:`\mu = 1` (the default) the cycle is mildly relaxational with :math:`q`-amplitude
:math:`\approx 2`, which keeps the state bounded and the phase portrait readable.  Large
:math:`\mu` makes the system stiff and is a §4 F12 testbed-viability hazard, not a feature.

**Ito vs Stratonovich.**  Both :math:`\sigma_q` and :math:`\sigma_p` are constant, so the
Ito-Stratonovich correction vanishes and the two conventions describe the same law
(``core.protocols`` Convention 2).  ``sde_type="ito"`` is declared to match the repo default.

Degenerate noise: read this before using ``sigma_q = 0``
-------------------------------------------------------

The physically natural forcing enters through the momentum equation only
(:math:`\sigma_q = 0`, the default), because that is what a fluctuating force means.  Two
consequences that are easy to get wrong:

* **The generator is degenerate but hypoelliptic.**  With :math:`f = (p,\ \mu(1-q^2)p - q)`
  and the single noise vector field :math:`g = (0,\ \sigma_p)^\top`, the Lie bracket is
  :math:`[g,f] = (\nabla f)g = (\sigma_p,\ \mu(1-q^2)\sigma_p)^\top`, and
  :math:`\det[\,g\ \ [g,f]\,] = -\sigma_p^2 \ne 0` at **every** point.  Hormander's condition
  holds, so a smooth transition density exists and the process is ergodic -- checked
  symbolically in ``tests/test_systems_symbolic.py``.
* **But the one-step Euler-Maruyama transition covariance is singular.**  It is
  :math:`\operatorname{diag}(\sigma_q^2, \sigma_p^2)\Delta t`, which at
  :math:`\sigma_q = 0` has rank 1: the §4 F1 EM pseudo-likelihood is :math:`-\infty` for any
  observed :math:`\Delta q \ne p\Delta t`.  The smooth density that Hormander guarantees is
  the :math:`O(\Delta t^3)` one, *not* the Euler one.  A likelihood-based objective on this
  system therefore needs either the hypoelliptic (Ozaki / local-Gaussian) transition
  scheme of Ditlevsen & Samson, JRSS-B 81(2):361-384 (2019), or a strictly positive
  ``sigma_q``.  ``sigma_q > 0`` is offered for exactly that reason and is a *modelling*
  change, not a numerical trick -- say which one was used.

No invariant, deliberately (§4 F4)
---------------------------------

This class does **not** satisfy :class:`~mpinde.core.protocols.HasHamiltonian`, and that is a
statement about the physics rather than an omission.  Van der Pol pumps energy in where
:math:`|q| < 1` and dissipates it where :math:`|q| > 1`; for :math:`E = \tfrac12(q^2+p^2)` the
deterministic balance :math:`\dot E = \mu(1-q^2)p^2` is exactly what *selects* the limit-cycle
amplitude, and its Ito analogue is

.. math::
    \frac{d\,\mathbb E[E]}{dt}
      = \mu\,\mathbb E\big[(1-q^2)p^2\big] + \tfrac12\big(\sigma_q^2 + \sigma_p^2\big),

whose stationary value is not available in closed form.  §4 F4 forbids reporting a
"conservation" number here; the honest axes for this tier are orbit shape and phase coherence.

Phase
-----

:meth:`StochasticVanDerPol.phase` returns the naive polar angle :math:`\arctan2(p, q)`.  It is
a usable coordinate for a phase-coherence figure and a phase-diffusion *estimate*, but it is
**not** the asymptotic (isochron) phase: for :math:`\mu > 0` the Van der Pol cycle is not a
circle, so the naive angle advances non-uniformly and its variance picks up a bounded
periodic contamination on top of the linear-in-:math:`t` diffusive growth.  There is no
closed-form isochron for Van der Pol, so **no exact phase-diffusion coefficient is claimed
here**; any reported value must come from a fitted linear growth of the circular variance,
with the fit window stated.
"""

from __future__ import annotations

import torch
from torch import Tensor

from mpinde.core.protocols import BaseSystem

__all__ = ["StochasticVanDerPol"]


class StochasticVanDerPol(BaseSystem):
    r"""``dq = p dt + sigma_q dW1``, ``dp = [mu(1-q^2)p - q] dt + sigma_p dW2``, Ito.

    Args:
        mu: :math:`\mu > 0`, the nonlinearity / relaxation parameter.  ``1.0`` keeps the cycle
            smooth; above ~5 the system is stiff and explicit Euler-Maruyama needs a much
            smaller step (§4 F12).
        sigma_p: noise on the momentum.  Must be :math:`> 0`: it is the only channel driving
            the phase diffusion this tier exists to exhibit, and at :math:`\sigma_p = 0` the
            system is a deterministic ODE that :meth:`diffusion` would report as a rank-0
            noise -- use the ODE stack for that instead.
        sigma_q: noise on the position.  Default ``0.0`` (physically correct: the fluctuating
            force enters the momentum equation).  Set it strictly positive when a
            transition-density objective is used -- see the module docstring on degeneracy.

    All three are stored in buffers created at ``torch.get_default_dtype()``; see the
    precision note in :mod:`mpinde.systems.sde.ou`.
    """

    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, mu: float = 1.0, sigma_p: float = 0.3, sigma_q: float = 0.0) -> None:
        super().__init__()
        if mu <= 0.0:
            raise ValueError(f"mu must be > 0 for a limit cycle to exist, got {mu}")
        if sigma_p <= 0.0:
            raise ValueError(
                f"sigma_p must be > 0 (it is the only phase-diffusion channel), got {sigma_p}"
            )
        if sigma_q < 0.0:
            raise ValueError(f"sigma_q must be >= 0, got {sigma_q}")
        dtype = torch.get_default_dtype()
        self.register_buffer("mu", torch.tensor(float(mu), dtype=dtype))
        self.register_buffer(
            "sigma_diag", torch.tensor([float(sigma_q), float(sigma_p)], dtype=dtype)
        )
        self.mu: Tensor
        self.sigma_diag: Tensor

    @property
    def state_dim(self) -> int:
        return 2

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`f(q,p) = (p,\ \mu(1-q^2)p - q)`.  ``(B, 2) -> (B, 2)``; autonomous."""
        del t
        q, p = z[..., 0], z[..., 1]
        return torch.stack((p, self.mu * (1.0 - q * q) * p - q), dim=-1)

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`g \equiv \operatorname{diag}(\sigma_q, \sigma_p)`, returned as ``(B, 2)``.

        Constant in :math:`z`, so ``noise_type="additive"`` would also be legal; ``diagonal``
        is declared to match a learned :class:`~mpinde.core.nets.DiagonalDiffusion` head so
        that model and truth share one Brownian layout for common random numbers (§4 F6).
        """
        del t
        return self.sigma_diag.expand_as(z)

    def phase(self, z: Tensor) -> Tensor:
        r""":math:`\theta = \arctan2(p, q) \in (-\pi, \pi]`.  ``(..., 2) -> (...)``.

        Naive polar angle, **not** the isochron phase -- see the module docstring.  Unwrap
        along the time axis before differencing, or a phase-coherence estimate picks up
        spurious :math:`2\pi` jumps.
        """
        return torch.atan2(z[..., 1], z[..., 0])

    def extra_repr(self) -> str:
        sigma_q, sigma_p = (float(v) for v in self.sigma_diag)
        return f"mu={float(self.mu):g}, sigma_q={sigma_q:g}, sigma_p={sigma_p:g}"
