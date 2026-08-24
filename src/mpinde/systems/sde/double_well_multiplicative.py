r"""Tier-2 2-D double well with anisotropic *multiplicative* noise (§5 Tier 2).

Paper section: §5 Tier 2 -- "state-dependent, non-diagonal, correlated noise: the case where
diagonal :math:`g_\phi` parameterisations quietly fail and where Milstein's commutativity
condition matters" -- and §4 F5 (solvers) and F8 (diffusion parameterisation), both of which
this system is the counterexample for.

The process
-----------

.. math::

    dz_t = b(z_t)\,dt + \sigma(z_t)\,dW_t, \qquad
    b(x) = \begin{pmatrix} a x_1 - a x_1^3 \\ -\beta x_2 \end{pmatrix}, \qquad
    \sigma(x) = \begin{pmatrix} s_1 & \eta x_1 \\ 0 & s_2 \end{pmatrix},

Ito, with the specification's values :math:`a = 4`, :math:`\beta = 2`, :math:`s_1 = 0.7`,
:math:`s_2 = 0.5`, :math:`\eta = 1`.  All five are constructor arguments -- §7 forbids a bare
``0.7`` in the source.

**Provenance of 0.7 / 0.5.**  The brief attributes this rig to "the Koopman-generator
estimation literature"; the matching published setting is the 2-D non-reversible
double-well example used for generator EDMD (gEDMD) in Klus, Nuske, Peitz, Niemann,
Clementi & Schutte, *Data-driven approximation of the Koopman generator: model reduction,
system identification, and control*, Physica D 406:132416 (2020), and in the kernel-generator
follow-up of Klus, Nuske & Hamzi, *Kernel-based approximation of the Koopman generator and
Schrodinger operator*, Entropy 22(7):722 (2020).  The exact numerals are reproduced from
the specification verbatim and have **not** been re-derived from those papers; they are
exposed as fields precisely so that a sweep does not require touching this file.

**Why there is no ``potential`` method here.**  The drift *is* a gradient,
:math:`b = -\nabla U` with :math:`U(x) = x_1^4 - 2x_1^2 + x_2^2` (up to the scaling of
:math:`a,\beta`), and implementing :meth:`potential` would satisfy
:class:`~mpinde.core.protocols.HasPotential`.  It is deliberately **not** implemented,
because that protocol's contract states "implies detailed balance and zero stationary
entropy production" -- and that is **false** here: the noise is state-dependent and
anisotropic, the invariant density is *not* :math:`\propto e^{-2U/\cdot}`, and the stationary
entropy production is non-zero with no closed form.  An ``isinstance(sys, HasPotential)``
check in a thermodynamic metric would therefore silently assert a wrong target.  Callers who
want the deterministic landscape should call :meth:`drift_potential`, which carries the
warning in its own docstring and is *not* the protocol name.

Milstein commutativity -- it FAILS here (§4 F5)
-----------------------------------------------

Milstein's scheme drops the Levy areas :math:`\int\!\!\int dW^j dW^k` only when the noise is
*commutative*, i.e. when :math:`\mathcal L^j\sigma^{\cdot k} = \mathcal L^k\sigma^{\cdot j}`
for all :math:`j,k`, where :math:`\mathcal L^j = \sum_i \sigma_{ij}\partial_{x_i}`
[Kloeden & Platen, *Numerical Solution of SDEs*, 1992, §10.3].  Here

.. math::
    \mathcal L^1 = s_1\partial_1, \qquad
    \mathcal L^2 = \eta x_1\partial_1 + s_2\partial_2,

.. math::
    \mathcal L^1\sigma^{\cdot 2} = s_1\partial_1(\eta x_1,\ s_2)^\top = (s_1\eta,\ 0)^\top,
    \qquad
    \mathcal L^2\sigma^{\cdot 1} = (\eta x_1\partial_1 + s_2\partial_2)(s_1,\ 0)^\top
      = (0,\ 0)^\top .

The residual is the **non-zero constant** :math:`(s_1\eta, 0)^\top`, magnitude
:math:`s_1\eta = 0.7` at the defaults, everywhere in state space -- see
:meth:`DoubleWellMultiplicative.milstein_commutativity_residual`, and the SymPy proof in
``tests/test_systems_symbolic.py``.  Consequences, measured against torchsde 0.2.6:

* ``noise_type="general"`` is *required* (:math:`\sigma` is neither diagonal nor a multiple
  of a single column), and torchsde's ``milstein`` and ``srk`` both exclude ``general`` from
  their ``noise_types``, so they refuse this system outright -- the commutativity failure is
  enforced by the library rather than being a trap.
* The only Ito solver in torchsde accepting ``general`` noise is **``euler``**
  (Euler-Maruyama, strong order 0.5).  ``heun``/``midpoint``/``euler_heun``/
  ``reversible_heun`` also accept ``general`` but are Stratonovich schemes; pairing them with
  ``sde_type="ito"`` changes the law by the Ito-Stratonovich correction, which here is
  **non-zero** because :math:`\sigma` depends on :math:`x_1`
  (``core.protocols`` Convention 2).  :meth:`ito_stratonovich_correction` returns it, so a
  Stratonovich comparison can be done correctly rather than avoided.
* A genuine strong-order-1 scheme on this system needs Levy-area simulation (Wiktorsson /
  Foster approximations); none is implemented in this repository, so any claimed strong order
  above 0.5 on Tier 2 must be regarded as unsupported.

Non-explosion
-------------

The drift is superlinear (cubic in :math:`x_1`) and the diffusion grows linearly, so the
standard global-Lipschitz existence theorem does not apply.  With :math:`U = x_1^4 - 2x_1^2 +
x_2^2` one has :math:`\mathcal L U = -\lVert\nabla U\rVert^2 + \tfrac12\operatorname{tr}
(\sigma\sigma^\top\nabla^2 U) = O(-x_1^6) + O(x_1^4) \to -\infty`, giving non-explosion by
Khasminskii.  The same superlinear-drift caveat as Tier 1 applies to explicit
Euler-Maruyama [Hutzenthaler, Jentzen & Kloeden, Proc. R. Soc. A 467:1563, 2011]: divergence
in :math:`L^p` at fixed step size is a theorem, not a risk.  Measure before coarsening
``dt``.
"""

from __future__ import annotations

import torch
from torch import Tensor

from mpinde.core.protocols import BaseSystem

__all__ = ["DoubleWellMultiplicative"]


class DoubleWellMultiplicative(BaseSystem):
    r"""``dz = b(z) dt + sigma(z) dW`` with non-diagonal, state-dependent ``sigma``.

    Args:
        well_scale: :math:`a` in :math:`b_1 = a(x_1 - x_1^3)`.  Sets the barrier height
            :math:`a/4` and the well positions :math:`x_1 = \pm 1`.
        damping: :math:`\beta` in :math:`b_2 = -\beta x_2`.
        sigma_1: :math:`s_1 = \sigma_{11}`, the noise on :math:`x_1` independent of state.
        sigma_2: :math:`s_2 = \sigma_{22}`, the noise on :math:`x_2`.
        coupling: :math:`\eta` in :math:`\sigma_{12} = \eta x_1`.  This single entry is what
            makes the noise non-diagonal, state-dependent, correlated, Ito-not-Stratonovich
            and non-commutative all at once; ``coupling = 0`` recovers a plain diagonal
            constant-noise double well and is the natural ablation control.

    All five are stored in buffers created at ``torch.get_default_dtype()``; see the precision
    note in :mod:`mpinde.systems.sde.ou`.
    """

    noise_type = "general"
    sde_type = "ito"

    def __init__(
        self,
        well_scale: float = 4.0,
        damping: float = 2.0,
        sigma_1: float = 0.7,
        sigma_2: float = 0.5,
        coupling: float = 1.0,
    ) -> None:
        super().__init__()
        if sigma_1 <= 0.0 or sigma_2 <= 0.0:
            raise ValueError(
                f"sigma_1={sigma_1}, sigma_2={sigma_2} must both be > 0: a zero diagonal "
                "entry makes sigma singular, so the transition density is degenerate and "
                "the sec. 4 F1 pseudo-likelihood is -inf."
            )
        dtype = torch.get_default_dtype()
        for name, value in (
            ("well_scale", well_scale),
            ("damping", damping),
            ("sigma_1", sigma_1),
            ("sigma_2", sigma_2),
            ("coupling", coupling),
        ):
            self.register_buffer(name, torch.tensor(float(value), dtype=dtype))
        self.well_scale: Tensor
        self.damping: Tensor
        self.sigma_1: Tensor
        self.sigma_2: Tensor
        self.coupling: Tensor

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def noise_dim(self) -> int:
        """``M = 2``: :math:`\\sigma` is square, two independent driving Brownian motions."""
        return 2

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`b(x) = (a x_1 - a x_1^3,\ -\beta x_2)`.  ``(B, 2) -> (B, 2)``."""
        del t
        x1, x2 = z[..., 0], z[..., 1]
        return torch.stack(
            (self.well_scale * (x1 - x1**3), -self.damping * x2),
            dim=-1,
        )

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`\sigma(x) = \begin{pmatrix}s_1 & \eta x_1\\ 0 & s_2\end{pmatrix}`.

        ``(B, 2) -> (B, 2, 2)`` per the ``general`` noise contract (``core.protocols``
        Convention 1).  This is the *factor*, not the covariance: see :meth:`covariance`.
        """
        del t
        x1 = z[..., 0]
        zero = torch.zeros_like(x1)
        row0 = torch.stack((self.sigma_1.expand_as(x1), self.coupling * x1), dim=-1)
        row1 = torch.stack((zero, self.sigma_2.expand_as(x1)), dim=-1)
        return torch.stack((row0, row1), dim=-2)

    def covariance(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`\sigma\sigma^\top`, the instantaneous covariance rate.  ``(B, 2, 2)``.

        The **identifiable** object.  :math:`\sigma` and :math:`\sigma Q` for any orthogonal
        :math:`Q` generate the same law, so a noise-recovery metric (§6 axis 5) must compare
        covariances and never the factors entrywise (``core.nets`` note on
        :class:`~mpinde.core.nets.CholeskyDiffusion`).  Explicitly:
        :math:`\sigma\sigma^\top = \begin{psmallmatrix} s_1^2+\eta^2x_1^2 & \eta s_2 x_1 \\
        \eta s_2 x_1 & s_2^2\end{psmallmatrix}`, so the *correlation* between the two noise
        channels is a linear function of :math:`x_1` -- zero on the separatrix
        :math:`x_1 = 0` and of opposite sign in the two wells.  A diagonal :math:`g_\phi`
        cannot represent it at all, which is the §4 F8 failure this tier exists to expose.
        """
        g = self.diffusion(t, z)
        return g @ g.transpose(-1, -2)

    def drift_potential(self, z: Tensor) -> Tensor:
        r"""Deterministic landscape :math:`U` with :math:`b = -\nabla U`.

        :math:`U(x) = \tfrac{a}{4}x_1^4 - \tfrac{a}{2}x_1^2 + \tfrac{\beta}{2}x_2^2`, minima
        at :math:`(\pm 1, 0)`, saddle at the origin, barrier height :math:`a/4`.

        **This is not** :math:`-\tfrac{\sigma^2}{2}\log\rho_\infty`.  Because
        :math:`\sigma\sigma^\top` is state-dependent and anisotropic, the invariant density is
        *not* :math:`\propto e^{-2U/\cdot}`, detailed balance does **not** hold, and the
        stationary entropy production is non-zero with no closed form available.  The method
        is named ``drift_potential`` rather than ``potential`` so that this system does not
        satisfy :class:`~mpinde.core.protocols.HasPotential` and no metric can pick up the
        wrong target by an ``isinstance`` check.  Use it for plots and for the deterministic
        :math:`\sigma\to 0` limit only.
        """
        x1, x2 = z[..., 0], z[..., 1]
        return self.well_scale * (0.25 * x1**4 - 0.5 * x1**2) + 0.5 * self.damping * x2**2

    # -- numerical-convention helpers (§4 F5, Convention 2) --------------

    def milstein_commutativity_residual(self) -> float:
        r""":math:`\lVert\mathcal L^1\sigma^{\cdot 2} - \mathcal L^2\sigma^{\cdot 1}\rVert_2`.

        Zero **iff** Milstein without Levy areas is valid.  Here it is the state-independent
        constant :math:`s_1\eta` (derivation in the module docstring; SymPy proof in
        ``tests/test_systems_symbolic.py``), so it is returned as a scalar rather than a field
        -- the condition fails uniformly, not in some region one could avoid.

        Returns ``0.0`` exactly when ``coupling == 0``, which is the ablation control: that
        configuration *is* commutative (indeed diagonal), and Milstein becomes admissible.
        """
        return abs(float(self.sigma_1) * float(self.coupling))

    def ito_stratonovich_correction(self, z: Tensor) -> Tensor:
        r"""The drift correction :math:`f_{\rm Ito} - f_{\rm Strat}` for this :math:`\sigma`.

        ``(B, 2) -> (B, 2)``.  ``core.protocols`` Convention 2 gives

        .. math::
            \big(f_{\rm Ito} - f_{\rm Strat}\big)_i
              = \tfrac12\sum_{j,k}\sigma_{kj}\,\partial_{z_k}\sigma_{ij}.

        The only non-constant entry is :math:`\sigma_{12} = \eta x_1`, whose only non-zero
        derivative is :math:`\partial_{z_1}\sigma_{12} = \eta`.  The sum therefore collapses
        to :math:`i=1, j=2, k=1`, giving :math:`\tfrac12\sigma_{12}\eta =
        \tfrac12\eta^2 x_1` in the first component and :math:`0` in the second.

        Non-zero, so a Stratonovich solver applied to this system's drift samples a
        **different law**.  Exposed rather than merely warned about, so that a Stratonovich
        comparison in §4 F5 can subtract it instead of being excluded.
        """
        x1 = z[..., 0]
        half_eta2_x1 = 0.5 * self.coupling * self.coupling * x1
        return torch.stack((half_eta2_x1, torch.zeros_like(x1)), dim=-1)

    def extra_repr(self) -> str:
        return (
            f"a={float(self.well_scale):g}, beta={float(self.damping):g}, "
            f"s1={float(self.sigma_1):g}, s2={float(self.sigma_2):g}, "
            f"eta={float(self.coupling):g}"
        )
