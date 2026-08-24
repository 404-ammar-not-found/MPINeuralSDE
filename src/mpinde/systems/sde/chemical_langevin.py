r"""Tier 3 -- the Chemical Langevin Equation, where the drift--diffusion coupling is exact.

Paper section: §3 (the actual novelty: physics constrains the *noise*, and ties it to the
drift), §5 Tier 3 (domain relevance + a hard, checkable target for the consistency head).

===============================================================================
THE OBJECT
===============================================================================

A reaction network on ``D`` species with ``R`` reactions is described by a stoichiometry
matrix ``S`` (``D x R``; ``S_ij`` = net change in species ``i`` when reaction ``j`` fires)
and a propensity vector ``h(x)`` (``R``; ``h_j(x) dt`` = probability reaction ``j`` fires in
``[t, t+dt)``, per unit volume).  In **concentration** variables ``x = n / Omega`` the
Chemical Langevin Equation (Gillespie, *J. Chem. Phys.* 113:297, 2000, eq. 22) reads

    dX = S h(X) dt + Omega^{-1/2} S diag(sqrt(h(X))) dW ,      W in R^R          (CLE)

equivalently ``dX = S h dt + sqrt(Omega^{-1} S diag(h) S^T) dW`` with ``W in R^D``.  The two
forms have the *same law*: they differ only by a right-multiplication of the diffusion factor
by a rectangular isometry, which does not change ``g g^T``.

**Why this tier exists.**  The drift ``S h`` and the diffusion ``Omega^{-1} S diag(h) S^T``
are two images of the *same* propensity vector ``h``.  Nothing is free to be fitted
independently.  That is the hard structural coupling §3 wants, as opposed to the soft prior
that a drift residual alone provides.

**A correction to the specification.**  §3 says "the diffusion is *determined by the drift*".  That
is true only when ``S`` has full column rank (``R <= D`` and independent columns), because
only then does ``S h = f`` determine ``h``.  Both presets here violate it: Schlogl has
``D = 1, R = 4`` and Brusselator ``D = 2, R = 4``.  Concretely for Schlogl, ``S = (1,-1,1,-1)``,
so ``h`` and ``h + c(1,1,0,0)`` give the *same* drift and *different* diffusions for every
``c >= 0``.  The honest statement, and the one :func:`diffusion_from_drift` implements, is:

    drift and diffusion are jointly constrained to the image of the propensity cone
    ``{h >= 0}``, so CLE-consistency is a **feasibility residual**, not a function
    evaluation.

The residual is still exactly zero at the truth and strictly positive off it (verified in
``tests/test_cle.py``), which is all the Wave-1 consistency head needs to be scored against.

===============================================================================
THE MATRIX SQUARE ROOT -- and why there is not one here
===============================================================================

``C(x) = S diag(h(x)) S^T`` is ``D x D`` symmetric PSD but **generically singular**:
``rank C <= rank S <= min(D, R)``, and it degenerates further at the boundary of the state
space where propensities vanish (``h_j(0) = 0`` for every reaction consuming that species --
which is exactly where a bistable network spends its rare-event mass).  Therefore:

* ``torch.linalg.cholesky(C)`` **raises** on a singular ``C`` -- it requires strict positive
  definiteness.  Measured: Brusselator at ``x = (0, 0)`` gives ``C = diag(1/Omega, 0)`` and
  ``torch.linalg.cholesky`` raises ``_LinAlgError`` ("the input is not positive-definite").
* the symmetric root ``V diag(sqrt(lambda)) V^T`` via ``torch.linalg.eigh`` returns a
  *negative* ``lambda_min`` once cancellation enters, and ``sqrt`` of it is NaN -- which then
  propagates silently through the solver into the loss.  Measured over 4000 random networks
  (``D`` in 2..6, ``R`` in ``D``..11, integer ``S`` in -2..2, ``h`` spanning 10 decades):
  ``lambda_min`` reached ``-2.19e-5`` in float32 (1554/4000 networks negative) and
  ``-2.71e-14`` in float64 (1309/4000).  The two presets here are too sparse to trigger it --
  their eigenvalues come out at exactly ``0.0`` -- so this is a hazard for a *learned* or
  user-supplied network, not for Schlogl and Brusselator.

Both failure modes are measured in ``tests/test_cle.py``,
``test_cholesky_and_eigh_fail_where_the_rectangular_factor_does_not``.

**What this module does instead:** it never forms ``C``.  ``g(x) = Omega^{-1/2} S diag(sqrt(h))``
is a ``D x R`` *rectangular* factor satisfying ``g g^T = C / Omega`` exactly, by construction,
with no decomposition at all.  It is real whenever ``h >= 0``, which is not an approximation
but the definition of a propensity.  Non-negativity is enforced in two places
(:meth:`ChemicalLangevin.propensities`):

1. the state is projected to ``max(x, 0)`` before evaluating ``h`` -- the CLE, unlike the
   master equation it approximates, has no built-in boundary and does wander negative;
2. ``h`` is clamped to ``>= 0`` -- the combinatorial factors (below) are mildly negative in
   the half-molecule sliver ``0 < x < 1/Omega``.

So a NaN cannot escape: the only operation that could produce one is ``sqrt`` of a clamped
non-negative number.  Cost is ``O(DR)`` rather than ``O(D^3)``.  The price is that ``noise_dim``
is ``R``, not ``D`` -- ``noise_type`` must be ``"general"``, and ``M != D``.

===============================================================================
NUMERICAL CONVENTIONS -- read before using this system
===============================================================================

**Ito.**  (CLE) is an Ito SDE; it is derived by matching the first two jump moments of the
chemical master equation (Kramers--Moyal truncated at second order), and those are Ito
coefficients.  Reading it as Stratonovich changes the drift by
``1/2 sum_{j,k} g_kj d g_ij / d x_k``, which is ``O(Omega^{-1})`` here -- i.e. exactly the
same order as the CLE's own error, so the mistake is invisible in a convergence study and
lethal in a parameter estimate.  ``sde_type = "ito"``; do not pair this system with
torchsde's Stratonovich-only solvers (see ``core.protocols`` Convention 2).

**Not globally Lipschitz.**  ``sqrt(h)`` has unbounded derivative as ``h -> 0``, so the
standard strong-order-1/2 Euler--Maruyama theorem does not apply near the boundary; the
observed order degrades there.  This is a property of the CLE, not of the implementation.
Milstein is worse than useless: the noise is non-commutative for any network with two
reactions changing overlapping species, which is all of them.

**Combinatorial propensities, continued to the reals.**  The presets use the *exact* count
propensity of the master equation, divided by ``Omega`` and continued to real ``x``: e.g.
``2X -> 3X`` has count propensity ``k n(n-1)/Omega``, hence ``h(x) = k x (x - 1/Omega)``.
One propensity function therefore serves both :func:`gillespie_ssa` (where it is exact at
integer counts) and the CLE (where it is the diffusion approximation of the same jump
process).  The *only* difference between the two simulators is jump vs diffusion -- not the
rate law -- which is what makes the SSA-vs-CLE comparison in ``tests/test_cle.py`` a
measurement of the CLE approximation itself rather than of a modelling mismatch.

References
----------
Gillespie, "A general method for numerically simulating the stochastic time evolution of
    coupled chemical reactions", *J. Comput. Phys.* 22:403, 1976 (SSA).
Gillespie, "The chemical Langevin equation", *J. Chem. Phys.* 113:297, 2000 (CLE; the
    Omega^{-1/2} scaling and the two-form equivalence above).
Schlogl, "Chemical reaction models for non-equilibrium phase transitions", *Z. Physik*
    253:147, 1972; Vellela & Qian, *J. R. Soc. Interface* 6:925, 2009 (the bistable
    parameter set used here, and the Omega-dependence of the two modes).
Prigogine & Lefever, *J. Chem. Phys.* 48:1695, 1968 (Brusselator).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from scipy.optimize import nnls
from torch import Tensor

from mpinde.core.protocols import BaseSystem

__all__ = [
    "Brusselator",
    "ChemicalLangevin",
    "Schlogl",
    "birth_death_rates",
    "cle_residual",
    "cle_stationary_density",
    "diffusion_from_drift",
    "gillespie_ssa",
    "master_equation_stationary",
]

#: ``h(x, omega) -> (B, R)``.  ``omega`` is passed explicitly because the exact
#: combinatorial propensities depend on it (see the module note), so a propensity function
#: is not a pure function of concentration.
PropensityFn = Callable[[Tensor, Tensor], Tensor]


class ChemicalLangevin(BaseSystem):
    r"""``dX = S h(X) dt + Omega^{-1/2} S diag(sqrt(h(X))) dW``, Ito, in concentration units.

    Args:
        stoichiometry: ``S``, shape ``(D, R)``.  ``S_ij`` is the net change in species ``i``
            when reaction ``j`` fires, in **molecule counts** (integers, though stored as
            the working dtype).  Concentration change is ``S_ij / Omega``.
        omega: system size / volume ``Omega``.  Sets the noise amplitude
            (``Omega^{-1/2}``) and the granularity of the underlying jump process.  It is a
            *physical* parameter, not a numerical one: §5 warns the CLE loses the master
            equation's noise-induced multistability at small ``Omega``, so it must be chosen
            deliberately and reported (see the presets' docstrings for the measured values).
        propensity: optional ``h(x, omega) -> (B, R)``.  Subclasses that hard-code a network
            override :meth:`propensities` instead and leave this ``None``.

    Shapes follow ``core.protocols`` Convention 1: ``z`` is ``(B, D)``, drift ``(B, D)``,
    diffusion ``(B, D, R)`` (``noise_type = "general"``, so ``M = R = noise_dim``).
    """

    # Rectangular factor S diag(sqrt(h)) -- D x R with R != D in general, so torchsde's
    # "general" is the only admissible spelling.  "diagonal" would silently reinterpret the
    # columns as independent per-species noise and change the law.
    noise_type: str = "general"
    sde_type: str = "ito"

    # nn.Module.__getattr__ is typed `Tensor | Module`, so every use of a registered buffer
    # would otherwise be a mypy error.  Bare class-level annotations (no assignment) are the
    # supported idiom: they narrow the type for the checker and are invisible at runtime.
    stoichiometry: Tensor
    omega: Tensor

    def __init__(
        self,
        stoichiometry: Tensor,
        omega: float,
        propensity: PropensityFn | None = None,
    ) -> None:
        super().__init__()
        if stoichiometry.ndim != 2:
            raise ValueError(
                f"stoichiometry must be (D, R), got shape {tuple(stoichiometry.shape)}"
            )
        if omega <= 0:
            raise ValueError(f"omega must be > 0, got {omega}")
        # register_buffer, not a plain attribute: `.to(device)` must move these or the
        # solver dies deep inside torchsde with a device mismatch (protocols.BaseSystem).
        self.register_buffer("stoichiometry", stoichiometry.to(torch.get_default_dtype()))
        self.register_buffer("omega", torch.tensor(float(omega)))
        self._propensity = propensity

    # -- geometry ---------------------------------------------------------

    @property
    def state_dim(self) -> int:
        """``D``, the number of chemical species."""
        return int(self.stoichiometry.shape[0])

    @property
    def n_reactions(self) -> int:
        """``R``, the number of reaction channels."""
        return int(self.stoichiometry.shape[1])

    @property
    def noise_dim(self) -> int:
        """``M = R``: one driving Brownian motion per reaction channel, not per species.

        This is the shape consequence of using the rectangular factor (module docstring).
        It is *not* a modelling choice -- both forms give the same law -- but every caller
        allocating a Brownian path for this system must size it ``(B, R)``.
        """
        return self.n_reactions

    # -- the reaction network ---------------------------------------------

    def propensities(self, z: Tensor) -> Tensor:
        r"""``h(x) >= 0``, ``(B, D) -> (B, R)``, in concentration units (rate per volume).

        Two projections are applied, both of them exact statements about propensities
        rather than numerical fudges (module docstring, "THE MATRIX SQUARE ROOT"):

        * ``x <- max(x, 0)``: the CLE has no reflecting boundary and does excurse to
          negative concentrations at finite ``Omega``.  The underlying jump process cannot,
          and every propensity here is a polynomial that is meaningless (and often
          wrong-signed) off the positive orthant.
        * ``h <- max(h, 0)``: the exact combinatorial factors, continued to the reals, are
          slightly negative on ``0 < x < 1/Omega`` -- less than one molecule present.  The
          master equation gives exactly zero there.

        Without the second clamp ``sqrt(h)`` in :meth:`diffusion` returns NaN.
        """
        if self._propensity is None:
            raise NotImplementedError(
                f"{type(self).__name__} was constructed without a propensity function and "
                "does not override propensities()."
            )
        return self._propensity(z.clamp_min(0.0), self.omega).clamp_min(0.0)

    # -- SDE coefficients -------------------------------------------------

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``f(x) = S h(x)``, ``(B, D)``.  The macroscopic reaction-rate equation."""
        del t  # autonomous
        return self.propensities(z) @ self.stoichiometry.T

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        r"""``g(x) = Omega^{-1/2} S diag(sqrt(h(x)))``, ``(B, D, R)``.

        The rectangular factor, formed directly: ``g_ij = S_ij sqrt(h_j(x) / Omega)``.
        ``g g^T = S diag(h) S^T / Omega`` holds **to the floating-point rounding floor**,
        which is what :meth:`diffusion_covariance` returns and what a recovery metric must
        compare.  Not bit-exactly: the two sides are the same product written twice but
        *summed in different orders* (an explicit matmul here, an ``einsum`` there), so
        they differ by the reassociation error.  Measured 2026-07-26 over 2000 random
        states, float32: worst ``|g g^T - cov|`` is ``2.38e-07`` on Schlogl
        (``max|C| = 1.238``, 1.61 ULP) and ``1.49e-08`` on Brusselator
        (``max|C| = 0.078``, 1.61 ULP).  An equality test here must use the derived
        entrywise bound in
        ``tests/test_cle.py::test_rectangular_factor_reproduces_the_covariance_to_the_rounding_floor``
        -- an ``err < 1e-15`` literal flakes on roughly 3% of seeds.

        Only ``g g^T`` is identifiable: ``g Q`` for any ``R x R`` orthogonal ``Q`` gives the
        same law.  A metric comparing factors entrywise is measuring the gauge, not the model.
        """
        del t
        h_scaled = self.propensities(z) / self.omega
        # (1, D, R) * (B, 1, R) -- broadcasting the shared stoichiometry over the batch.
        return self.stoichiometry.unsqueeze(0) * h_scaled.sqrt().unsqueeze(1)

    def diffusion_covariance(self, t: Tensor, z: Tensor) -> Tensor:
        r"""``g g^T = Omega^{-1} S diag(h(x)) S^T``, ``(B, D, D)``.

        **This is the exact target the Wave-1 drift--diffusion consistency head is scored
        against** on this tier: it is a closed-form function of the state through the
        propensities, with no estimation and no Monte Carlo.  Compare a learned
        ``g_phi g_phi^T`` against it; never compare factors (see :meth:`diffusion`).
        """
        del t
        h_scaled = self.propensities(z) / self.omega
        return torch.einsum("ij,bj,kj->bik", self.stoichiometry, h_scaled, self.stoichiometry)


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


class Schlogl(ChemicalLangevin):
    r"""Schlogl's bistable one-species network (Schlogl 1972; Vellela & Qian 2009).

    ::

        R1:  A + 2X -> 3X       h_1 = k1 a x (x - 1/Omega)
        R2:  3X -> A + 2X       h_2 = k2 x (x - 1/Omega) (x - 2/Omega)
        R3:  B -> X             h_3 = k3 b
        R4:  X -> B             h_4 = k4 x
        S = (1, -1, 1, -1)                                      (D = 1, R = 4)

    ``A`` and ``B`` are chemostatted, so ``a`` and ``b`` are constants absorbed into the rate
    constants.  The macroscopic law ``dx/dt = k1 a x^2 - k2 x^3 + k3 b - k4 x`` has three
    positive roots for the default parameters -- **verified numerically in the test suite**,
    not asserted here: stable ``x = 0.2141``, unstable ``x = 1.0386``, stable ``x = 3.7473``.

    Defaults ``k1 = 3, k2 = 0.6, k3 = 0.25, k4 = 2.95, a = 1, b = 2`` are the Vellela--Qian
    set, chosen because the two stable states are well separated (a factor of 17) yet both
    are ``O(1)`` in concentration, so a single ``Omega`` resolves both without the low state
    collapsing onto zero molecules.

    ``S`` has rank 1 with ``R = 4`` columns, so the drift does **not** determine the
    diffusion: ``h`` and ``h + c (1, 1, 0, 0)`` are drift-equivalent for every ``c >= 0``.
    See :func:`diffusion_from_drift`.

    **Choosing Omega -- §5's warning, measured.**  §5 says the CLE can fail to reproduce the
    master equation's noise-induced multistability at small system size, so ``Omega`` must be
    picked deliberately.  Because Schlogl is a birth--death chain, both laws are available in
    closed form (:func:`master_equation_stationary`, :func:`cle_stationary_density`) and the
    trade-off can be read off exactly rather than sampled.  Measured on the count lattice
    (reproduced by ``tests/test_cle.py::test_omega_choice_is_the_measured_tradeoff``):

    ======  ======================  =======================
    Omega   TV(CLE, master eq.)     P(x > barrier) ME / CLE
    ======  ======================  =======================
    5       0.065174                0.1434 / 0.1599
    10      0.026546                0.2647 / 0.2757
    15      0.012332                0.4325 / 0.4402
    20      **0.005475**            **0.6247 / 0.6294**
    25      0.002424                0.7874 / 0.7897
    50      0.000092                0.9954 / 0.9954
    100     0.000040                1.0000 / 1.0000
    200     0.000020                1.0000 / 1.0000
    ======  ======================  =======================

    The tension is real but it does **not** point the way §5 implies.  The CLE is already
    accurate to 0.5% total variation at ``Omega = 20``; what actually dies is the
    *bistability itself* -- by ``Omega = 50`` the master equation puts 99.5% of its mass in
    the high state and by ``Omega = 100`` the low state is gone to four decimals, so a large
    ``Omega`` buys CLE fidelity by destroying the phenomenon the tier exists to test.

    Default ``omega = 20``: both modes carry real mass (62% high / 38% low), the CLE
    reproduces the master equation to ``TV = 0.0055``, and the slowest relaxation rate of the
    exact generator is ``|lambda_2| = 9.326e-3``, i.e. a barrier-crossing timescale of
    **107.2** time units -- long enough that MFPT and Kramers rate are genuine rare-event
    observables no training loss sees, short enough to sample.  The low state holds ~4.3
    molecules, which is why the combinatorial ``x(x - 1/Omega)`` propensities (rather than the
    macroscopic ``x^2``) are used throughout.
    """

    k1a: Tensor
    k2: Tensor
    k3b: Tensor
    k4: Tensor

    def __init__(
        self,
        omega: float = 20.0,
        *,
        k1: float = 3.0,
        k2: float = 0.6,
        k3: float = 0.25,
        k4: float = 2.95,
        a: float = 1.0,
        b: float = 2.0,
    ) -> None:
        stoichiometry = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
        super().__init__(stoichiometry, omega)
        self.register_buffer("k1a", torch.tensor(k1 * a))  # A is chemostatted: k1 and a merge
        self.register_buffer("k2", torch.tensor(float(k2)))
        self.register_buffer("k3b", torch.tensor(k3 * b))
        self.register_buffer("k4", torch.tensor(float(k4)))

    def propensities(self, z: Tensor) -> Tensor:
        """See :meth:`ChemicalLangevin.propensities`; ``(B, 1) -> (B, 4)``."""
        x = z.clamp_min(0.0)[:, 0]
        inv = 1.0 / self.omega
        h1 = self.k1a * x * (x - inv)
        h2 = self.k2 * x * (x - inv) * (x - 2.0 * inv)
        # `* ones_like` rather than `.expand_as`: expand keeps the buffer's dtype, and
        # torch.stack refuses mixed dtypes, which would break float64 callers (the SSA).
        h3 = self.k3b * torch.ones_like(x)
        h4 = self.k4 * x
        return torch.stack((h1, h2, h3, h4), dim=-1).clamp_min(0.0)

    def macroscopic_roots(self) -> Tensor:
        """Real positive roots of ``k1 a x^2 - k2 x^3 + k3 b - k4 x = 0``, ascending.

        The ``Omega -> inf`` fixed points, i.e. the two wells and the barrier of the
        bistable landscape.  Provided because every rare-event metric on this system (MFPT,
        Kramers rate, committor -- §7 ``metrics/rare_events.py``) needs the barrier location,
        and hard-coding it would silently lie if the rate constants were changed.
        """
        coeffs = np.array(
            [-float(self.k2), float(self.k1a), -float(self.k4), float(self.k3b)],
            dtype=np.float64,
        )
        roots = np.roots(coeffs)
        real = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
        return torch.as_tensor(real[real > 0.0], dtype=torch.get_default_dtype())


class Brusselator(ChemicalLangevin):
    r"""Brusselator: noise-induced (sub-Hopf) or deterministic (super-Hopf) oscillation.

    ::

        R1:  A -> X             h_1 = k1 a
        R2:  2X + Y -> 3X       h_2 = k2 x (x - 1/Omega) y
        R3:  B + X -> Y + D     h_3 = k3 b x
        R4:  X -> E             h_4 = k4 x
        S = [[1, 1, -1, -1],
             [0, -1, 1,  0]]                                    (D = 2, R = 4)

    Macroscopic law ``dx/dt = k1 a + k2 x^2 y - k3 b x - k4 x``, ``dy/dt = k3 b x - k2 x^2 y``,
    with the unique fixed point ``(x*, y*) = (k1 a / k4, k3 b k4 / (k2 k1 a))``.  With
    ``k = a = 1`` this is ``(1, b)`` and the Jacobian trace is ``b - 2``: a **supercritical
    Hopf bifurcation at b = 2**.

    Default ``b = 1.7`` sits *below* the bifurcation, so the macroscopic system spirals
    monotonically into a stable focus and **all oscillation in the stochastic system is
    noise-induced** -- quasi-cycles sustained by the intrinsic fluctuations (the regime §5
    Tier 3 names).  This is the interesting case for an SDE method: a learner that collapses
    ``g_phi`` reproduces the deterministic focus and loses the oscillation entirely, which is
    a visible qualitative failure rather than a small number.  Pass ``b > 2`` for a genuine
    macroscopic limit cycle.

    ``S`` has rank 2 with ``R = 4`` columns, so again the drift does not determine the
    diffusion (:func:`diffusion_from_drift`).

    **Choosing Omega.**  Default 200, putting ``x*`` at 200 molecules and ``y*`` at 340.  The
    naive ``Omega^{-1/2}`` argument would make the quasi-cycle a 7% effect there and suggest a
    much smaller ``Omega``; that argument is wrong near a Hopf bifurcation, because the weakly
    damped mode amplifies the fluctuations by its quality factor.  Measured from the linear
    noise approximation (Lyapunov equation ``J Sigma + Sigma J^T + C = 0`` at the fixed point,
    reproduced in ``tests/test_cle.py::test_brusselator_quasicycle_amplitude``): at
    ``Omega = 200``, ``eig(J) = -0.1518 +- 0.9859i`` -- damping ratio 0.154, quasi-period
    **6.373** -- and ``std(x) = 0.2466`` against ``x* = 1``, i.e. a **25%** oscillation, with
    ``corr(x, y) = -0.704``.  That is a pronounced noise-induced oscillation at an ``Omega``
    where the CLE is still faithful.  Measured against the SSA over one quasi-period
    (20000 paths from ``(1, 1.7)``, Euler-Maruyama ``dt = 1e-3``, ``t = 1, 3, 6``): means
    agree to at most **0.70** Monte-Carlo sigma and standard deviations to **1.1%** relative.
    """

    k1a: Tensor
    k2: Tensor
    k3b: Tensor
    k4: Tensor
    b: Tensor

    def __init__(
        self,
        omega: float = 200.0,
        *,
        k1: float = 1.0,
        k2: float = 1.0,
        k3: float = 1.0,
        k4: float = 1.0,
        a: float = 1.0,
        b: float = 1.7,
    ) -> None:
        stoichiometry = torch.tensor([[1.0, 1.0, -1.0, -1.0], [0.0, -1.0, 1.0, 0.0]])
        super().__init__(stoichiometry, omega)
        self.register_buffer("k1a", torch.tensor(k1 * a))
        self.register_buffer("k2", torch.tensor(float(k2)))
        self.register_buffer("k3b", torch.tensor(k3 * b))
        self.register_buffer("k4", torch.tensor(float(k4)))
        #: Hopf parameter ``b`` kept for the fixed point / bifurcation test.
        self.register_buffer("b", torch.tensor(float(b)))

    def propensities(self, z: Tensor) -> Tensor:
        """See :meth:`ChemicalLangevin.propensities`; ``(B, 2) -> (B, 4)``."""
        zc = z.clamp_min(0.0)
        x, y = zc[:, 0], zc[:, 1]
        h1 = self.k1a * torch.ones_like(x)  # dtype-preserving; see Schlogl.propensities
        h2 = self.k2 * x * (x - 1.0 / self.omega) * y
        h3 = self.k3b * x
        h4 = self.k4 * x
        return torch.stack((h1, h2, h3, h4), dim=-1).clamp_min(0.0)

    def fixed_point(self) -> Tensor:
        """Macroscopic fixed point ``(k1 a / k4, k3 b k4 / (k2 k1 a))``, shape ``(2,)``.

        This is the ``Omega -> inf`` fixed point, and :meth:`drift` does **not** vanish there
        at finite ``Omega``: the combinatorial ``x(x - 1/Omega)`` in ``R2`` displaces it by
        ``O(1/Omega)`` (measured ``|f| = 8.50e-3 = y*/Omega`` at ``Omega = 200``).  That is
        the right point at which to evaluate the linear noise approximation, which is itself
        an ``Omega -> inf`` theory, but it is the wrong point to call an equilibrium of the
        finite-size system.
        """
        x = self.k1a / self.k4
        y = self.k3b * self.k4 / (self.k2 * self.k1a)
        return torch.stack((x, y))


# ---------------------------------------------------------------------------
# The drift <-> diffusion coupling, made explicit  (§3 novelty; Wave-1 target)
# ---------------------------------------------------------------------------


def _cle_design(s_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Stacked design matrix of the CLE consistency system, and the tril bookkeeping.

    Both CLE maps are **linear in the propensity vector** ``h``::

        f       = S h                            (D rows)
        Omega C = S diag(h) S^T                  (D(D+1)/2 independent rows, symmetric)

    so consistency of a pair ``(f, C)`` is one linear system ``A h = b`` restricted to
    ``h >= 0``.  ``P[(i,k), j] = S_ij S_kj`` is the second map written out entry by entry
    over the lower triangle; off-diagonal rows are scaled by ``sqrt(2)`` because an
    off-diagonal entry appears **once** in the lower triangle but **twice** in
    ``||.||_F``, so without the scaling the stacked 2-norm would not be the Frobenius norm
    of the covariance mismatch.  Both blocks carry units of concentration/time, so they add
    without a relative weight and none is offered.

    Shared by :func:`diffusion_from_drift` (which solves it with NNLS) and
    :func:`cle_residual` (which evaluates its residual differentiably); one builder because
    two copies of this indexing would be two chances to lose the ``sqrt(2)``.

    Returns:
        ``(a_mat, weight, rows, cols)`` -- ``a_mat`` ``(D + D(D+1)/2, R)``, ``weight``
        ``(D(D+1)/2,)``, and the ``np.tril_indices(D)`` pair.
    """
    rows, cols = np.tril_indices(s_np.shape[0])
    outer = s_np[rows, :] * s_np[cols, :]  # (D(D+1)/2, R)
    weight = np.where(rows == cols, 1.0, np.sqrt(2.0))
    a_mat = np.concatenate([s_np, weight[:, None] * outer], axis=0)
    return a_mat, weight, rows, cols


def cle_residual(
    stoichiometry: Tensor,
    drift: Tensor,
    cov: Tensor,
    omega: float,
) -> Tensor:
    r"""**Squared** CLE-feasibility residual of a ``(f, C)`` pair -- differentiable, ``(B,)``.

    This is the trainable form of :func:`diffusion_from_drift`'s residual, and it is the
    quantity :class:`~mpinde.sde.losses.physics.CLEConsistency` minimises (§3, §4 F11 ii).

    .. math::

        \rho^2(f, C) \;=\; \min_{h \ge 0}
            \bigl\| S h - f \bigr\|_2^2
          + \bigl\| S \operatorname{diag}(h) S^\top - \Omega\, C \bigr\|_F^2 .

    ``rho^2 = 0`` **iff** the pair is realisable by some non-negative propensity vector,
    i.e. iff there exists a reaction network with this stoichiometry whose CLE has drift
    ``f`` and covariance rate ``C``.  It is therefore a *feasibility* residual, not a
    function evaluation: ``S`` is rank-deficient for both presets (Schlogl ``1 x 4``,
    Brusselator ``2 x 4``), so ``f`` alone does not determine ``C`` -- see
    :func:`diffusion_from_drift` for the exact statement and for what the residual is blind
    to (noise *scale* is bounded from below but not above, and not at all at a
    deterministic fixed point).

    **Squared, not the 2-norm, and that is load-bearing.**  ``diffusion_from_drift``
    returns ``rho`` because it is an audit tool.  A *loss* must return ``rho^2``: ``rho`` is
    exactly zero at the truth, which is precisely where ``d sqrt(u) / du`` is infinite, so
    training on ``rho`` puts an unbounded gradient at the optimum.

    **How it is differentiated (Danskin / envelope theorem).**  ``rho^2`` is the value of a
    convex program whose argument ``b = (f, Omega C)`` enters only the linear term.  Writing
    ``V(b) = min_{h>=0} ||A h - b||^2``, the minimising ``h^*`` is a piecewise-constant
    function of ``b`` and the envelope theorem gives ``grad_b V = 2 (b - A h^*)`` with
    ``h^*`` held fixed.  So: solve for ``h^*`` under ``no_grad`` with SciPy's NNLS, then
    re-form ``||A h^* - b||^2`` in torch with ``h^*`` **detached** and ``b`` attached.  The
    value is exact and the gradient is exact -- this is not a straight-through
    approximation.  ``h^*`` itself is non-unique when ``S`` is rank-deficient, but the
    *residual vector* ``A h^* - b`` is the projection onto a closed convex cone and is
    unique, so ``V`` is single-valued and (a.e.) differentiable regardless.

    Args:
        stoichiometry: ``S``, ``(D, R)``.
        drift: ``f_theta``, ``(B, D)``, concentration units.  May carry grad.
        cov: ``C = g_phi g_phi^T``, ``(B, D, D)``, concentration units.  May carry grad.
            Pass the **covariance**, never the factor: ``g Q`` for orthogonal ``Q`` is the
            same law, so a residual on factors would score the gauge.
        omega: system size, undoing the ``Omega^{-1}`` in ``C``.

    Returns:
        ``(B,)`` non-negative squared residual, on ``drift``'s device and dtype.

    Note:
        Only the **lower triangle** of ``cov`` is read -- the upper triangle is *discarded*,
        not averaged in.  A caller passing a non-symmetric matrix therefore does **not** get
        its symmetric part: it gets ``tril(cov) + tril(cov)^T - diag(cov)``, which is a
        different matrix.  Measured (Brusselator ``z = (1, 1.7)``, ``Omega = 200``, skew
        perturbation ``+/- 0.02`` whose symmetric part is exactly the truth)::

            rho^2(C_true)         = 9.232137781414654e-30
            rho^2(sym(C_asym))    = 9.232137781414654e-30
            rho^2(C_asym)         = 11.000000000000005

        Harmless today, because every caller reaches this through
        :func:`~mpinde.sde.losses.physics._covariance`, which returns ``g g^T`` -- symmetric
        by construction.  It is stated rather than checked because the check would cost a
        comparison on every training step; an earlier version of this note claimed the
        symmetric part was taken, and that claim was false.
    """
    # NOTE: per-sample scipy NNLS in a python loop. Measured 2026-07-27, 1 torch thread:
    # 3.9 us/sample (Schlogl) / 4.1 us/sample (Brusselator), i.e. 0.50 / 0.52 ms for the 128
    # collocation points of one CLEConsistency call, against a ~92 ms epoch -- 0.6%, not worth
    # optimising. If a much bigger collocation set or a GPU run makes it bite, replace the
    # inner solve with a batched projected-gradient / FISTA QP in torch; the envelope-theorem
    # wrapper below is unchanged by how h* is obtained, only by whether it is optimal.
    if stoichiometry.ndim != 2:
        raise ValueError(f"stoichiometry must be (D, R), got {tuple(stoichiometry.shape)}")
    d = int(stoichiometry.shape[0])
    if drift.ndim != 2 or drift.shape[1] != d:
        raise ValueError(f"drift must be (B, {d}), got {tuple(drift.shape)}")
    batch = int(drift.shape[0])
    if cov.shape != (batch, d, d):
        raise ValueError(f"cov must be ({batch}, {d}, {d}), got {tuple(cov.shape)}")
    if omega <= 0:
        raise ValueError(f"omega must be > 0, got {omega}")

    s_np = stoichiometry.detach().cpu().to(torch.float64).numpy()
    a_mat, weight, rows, cols = _cle_design(s_np)

    w = torch.as_tensor(weight, dtype=drift.dtype, device=drift.device)
    idx_r = torch.as_tensor(rows, dtype=torch.long, device=cov.device)
    idx_c = torch.as_tensor(cols, dtype=torch.long, device=cov.device)
    # b = [f ; w * (Omega C)[tril]] -- the right-hand side, still attached to the graph.
    b = torch.cat([drift, w * cov[:, idx_r, idx_c] * float(omega)], dim=1)

    with torch.no_grad():
        b_np = b.detach().cpu().to(torch.float64).numpy()
        h_star = np.stack([nnls(a_mat, b_np[i])[0] for i in range(batch)])

    a_t = torch.as_tensor(a_mat, dtype=b.dtype, device=b.device)
    h_t = torch.as_tensor(h_star, dtype=b.dtype, device=b.device)
    return (h_t @ a_t.T - b).pow(2).sum(dim=1)


def diffusion_from_drift(
    stoichiometry: Tensor,
    drift: Tensor,
    omega: float,
    *,
    cov: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Project a drift (and optionally a diffusion) onto the CLE-consistent set.

    The CLE constrains ``(f, C)`` to the image of the propensity cone:

        ``f = S h``,   ``C = Omega^{-1} S diag(h) S^T``,   ``h >= 0``.

    Both maps are **linear in h**, so consistency is a single non-negative least squares
    problem -- convex, with a unique residual value:

        ``min_{h >= 0}  || S h - f ||^2  +  || S diag(h) S^T - Omega C ||_F^2`` ,

    stacked as one ``nnls(A, b)`` with ``A = [S ; P]``, ``P[(i,k), j] = S_ij S_kj`` over the
    lower triangle (off-diagonal rows scaled by ``sqrt(2)`` so the second block is a genuine
    Frobenius norm).  Both blocks carry units of concentration/time, so no relative weighting is
    needed and none is offered.

    **Non-uniqueness is the point, and is why this returns a residual.**  ``h`` is determined
    by ``f`` only when ``S`` has full column rank; neither preset does (Schlogl ``1 x 4``,
    Brusselator ``2 x 4``).  With ``cov=None`` the returned ``cov_hat`` is therefore *a*
    CLE-consistent diffusion for that drift, not *the* one -- do not score a model against
    it.  Measured on Schlogl at ``x = 3.7473``, ``Omega = 20``: the true ``C = 4.1719`` while
    the drift-only projection returns ``0.0345``, a factor of 121.  The scorable quantity is
    the residual with ``cov`` supplied: it is exactly ``0`` iff ``(f, C)`` is realisable by
    some non-negative propensity vector, and grows with the violation otherwise.  That is the
    target for the Wave-1 consistency head.

    Supplying ``cov`` does not make ``h_hat`` the truth either.  The stacked system has
    ``D + D(D+1)/2`` rows against ``R`` unknowns: 5 vs 4 for the Brusselator (whose ``h_hat``
    *is* the true propensity vector, verified to 1e-9), but only 2 vs 4 for Schlogl, where the
    consistency set is a 2-parameter family and NNLS returns a two-support basic solution that
    is drift- and covariance-equivalent to the truth without being equal to it.  A metric that
    scores recovered *propensities* is therefore only meaningful for networks with enough
    species; a metric that scores the residual is meaningful for all of them.

    Args:
        stoichiometry: ``S``, ``(D, R)``.
        drift: ``f``, ``(B, D)``, concentration units.
        omega: system size, used to undo the ``Omega^{-1}`` in ``C``.
        cov: optional ``C = g g^T``, ``(B, D, D)``, concentration units.

    Returns:
        ``(cov_hat, h_hat, residual)`` with shapes ``(B, D, D)``, ``(B, R)``, ``(B,)``.
        ``residual`` is the 2-norm of the stacked system, i.e. ``sqrt`` of the objective above.

    What the residual does and does not see (measured, Brusselator, ``Omega = 200``):
        The achievable covariances form the cone spanned by ``{s_j s_j^T}``, which for the
        Brusselator is only **2-dimensional** inside the 3-dimensional symmetric 2x2 space --
        its columns satisfy ``s_3 = -s_2`` and ``s_4 = -s_1``, so ``C`` is forced to the form
        ``[[a+b, -b], [-b, b]]``, ``a, b >= 0``.  A covariance of the *wrong shape* is caught
        hard: at ``z = (1, 1.7)``, zeroing ``C_12`` gives residual ``2.769``, quadrupling
        ``C_22`` gives ``8.394``, and an isotropic ``I/Omega`` gives ``0.816``, against
        ``3.4e-17`` at the truth.  A covariance of the right *shape* but the wrong *scale* is
        only partly caught, because ``h >= 0`` bounds the scale from below but not above: at
        ``z = (0.5, 2.5)``, scaling ``C`` by 3 or by 0.5 leaves the residual at machine zero,
        while 0.1x gives ``0.192`` and 0.01x gives ``0.287``.  At a deterministic fixed point
        (``f = 0``) even the lower bound vanishes and **every** scale is consistent.  A Wave-1
        consistency head therefore constrains the noise *structure* everywhere and the noise
        *magnitude* only away from equilibrium -- the data loss must supply the rest.

    Note:
        SciPy's ``nnls`` is a per-sample CPU routine and this loops over the batch.  This
        function is the **audit** tool: it returns ``h_hat`` and ``cov_hat`` as well as the
        residual, and it returns the residual as a 2-norm.  For **training**, use
        :func:`cle_residual`, which returns the same objective squared and differentiates it
        exactly through the envelope theorem; the two agree to floating point
        (``cle_residual == diffusion_from_drift(..., cov=...)[2] ** 2``), which is the
        cheapest available check that neither has drifted.
    """
    # NOTE: O(B) scipy nnls loop, ~40 us/sample. Batch with a projected-gradient QP in
    # torch if this ever lands inside a training loop; today it only scores held-out points.
    if stoichiometry.ndim != 2:
        raise ValueError(f"stoichiometry must be (D, R), got {tuple(stoichiometry.shape)}")
    d, r = stoichiometry.shape
    if drift.ndim != 2 or drift.shape[1] != d:
        raise ValueError(f"drift must be (B, {d}), got {tuple(drift.shape)}")
    if omega <= 0:
        raise ValueError(f"omega must be > 0, got {omega}")

    s_np = stoichiometry.detach().cpu().to(torch.float64).numpy()
    f_np = drift.detach().cpu().to(torch.float64).numpy()
    batch = f_np.shape[0]

    if cov is None:
        a_mat = s_np
        b_mat = f_np
    else:
        if cov.shape != (batch, d, d):
            raise ValueError(f"cov must be ({batch}, {d}, {d}), got {tuple(cov.shape)}")
        # Design matrix, the sqrt(2) off-diagonal scaling and the tril bookkeeping all come
        # from _cle_design, which cle_residual also uses -- one spelling of the expansion.
        a_mat, weight, rows, cols = _cle_design(s_np)
        c_np = cov.detach().cpu().to(torch.float64).numpy() * float(omega)
        b_mat = np.concatenate(
            [f_np, weight[None, :] * c_np[:, rows, cols]],
            axis=1,
        )

    h_hat = np.empty((batch, r), dtype=np.float64)
    residual = np.empty(batch, dtype=np.float64)
    for i in range(batch):
        h_hat[i], residual[i] = nnls(a_mat, b_mat[i])

    dtype = torch.get_default_dtype()
    h_t = torch.as_tensor(h_hat, dtype=dtype)
    cov_hat = torch.einsum("ij,bj,kj->bik", stoichiometry.to(dtype), h_t, stoichiometry.to(dtype))
    return cov_hat / float(omega), h_t, torch.as_tensor(residual, dtype=dtype)


# ---------------------------------------------------------------------------
# Exact master-equation reference for one-species networks (§5's warning, made a number)
# ---------------------------------------------------------------------------


def birth_death_rates(system: ChemicalLangevin, n_max: int) -> tuple[Tensor, Tensor]:
    r"""Count birth and death rates ``b(n), d(n)`` of a one-species network, ``(n_max+1,)`` each.

    A ``D = 1`` network is a birth--death chain: every reaction changes the count by
    ``S_{0j}``, and for both presets' one-species case that is ``+-1``.  Then
    ``b(n) = sum_{j: S_j = +1} a_j(n)`` and ``d(n) = sum_{j: S_j = -1} a_j(n)``, with
    ``a_j(n) = Omega h_j(n/Omega)`` the count propensities (see :func:`gillespie_ssa`).

    Why this exists: it makes the chemical **master equation** -- the thing the CLE
    approximates -- available exactly, with no Monte Carlo.  ``b`` and ``d`` give the
    generator (tridiagonal, so ``expm`` on a truncation is cheap and exact) and hence both
    the exact transient used to validate :func:`gillespie_ssa` and the exact stationary law
    of :func:`master_equation_stationary`.  §5 warns that the CLE can lose the master
    equation's noise-induced multistability at small ``Omega``; without this, that warning
    could only be checked against a Monte-Carlo estimate of the very thing in question.

    ``b(n_max)`` is set to zero, i.e. the chain is reflected at the truncation.  Choose
    ``n_max`` well above the upper mode so the truncated and untruncated laws agree to
    machine precision; ``master_equation_stationary`` reports the mass at the boundary so
    an under-sized truncation is visible rather than silent.

    Raises:
        ValueError: if ``system.state_dim != 1`` or the stoichiometry is not ``+-1``.
    """
    if system.state_dim != 1:
        raise ValueError(f"birth-death form requires D == 1, got D = {system.state_dim}")
    stoich = system.stoichiometry[0]
    if not bool(torch.all(stoich.abs() == 1)):
        raise ValueError(f"birth-death form requires all |S_j| == 1, got {stoich.tolist()}")
    omega = float(system.omega)
    counts = torch.arange(n_max + 1, dtype=torch.float64)
    prop = system.propensities(counts.unsqueeze(1) / omega).to(torch.float64) * omega
    births = prop[:, stoich > 0].sum(dim=1)
    deaths = prop[:, stoich < 0].sum(dim=1)
    births[-1] = 0.0  # reflecting truncation; see the docstring
    return births, deaths


def master_equation_stationary(system: ChemicalLangevin, n_max: int) -> Tensor:
    r"""Exact stationary pmf of the chemical master equation for a one-species network.

    A birth--death chain satisfies detailed balance, so the stationary distribution is the
    product formula (van Kampen, *Stochastic Processes in Physics and Chemistry*, §VI.3)

        ``pi(n) / pi(0) = prod_{m=1}^{n} b(m-1) / d(m)`` .

    Computed as a cumulative sum of ``log b - log d`` and exponentiated after subtracting the
    maximum: the product spans hundreds of orders of magnitude at moderate ``Omega`` and
    overflows float64 if formed directly.

    Returns:
        ``(n_max+1,)`` pmf over **counts**, summing to 1.  Divide the index by ``Omega`` for
        concentrations.  Compare against :func:`cle_stationary_density` on the same lattice.
    """
    births, deaths = birth_death_rates(system, n_max)
    if not bool(torch.all(deaths[1:] > 0)):
        raise ValueError("stationary product formula needs d(n) > 0 for all n >= 1")
    log_ratio = torch.log(births[:-1]) - torch.log(deaths[1:])
    log_pi = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(log_ratio, dim=0)])
    log_pi = log_pi - log_pi.max()
    pi = torch.exp(log_pi)
    return (pi / pi.sum()).to(torch.get_default_dtype())


def cle_stationary_density(system: ChemicalLangevin, x: Tensor) -> Tensor:
    r"""Exact stationary density of the **CLE** for a one-species network, on the grid ``x``.

    For a scalar Ito SDE ``dX = f dt + sqrt(C) dW`` the stationary Fokker--Planck equation
    has zero probability flux in 1-D (there is nowhere for a current to circulate), so

        ``f rho = 1/2 d(C rho)/dx``  =>  ``rho(x) prop (1/C(x)) exp( int^x 2 f(y)/C(y) dy )`` ,

    with ``f = S h`` and ``C = Omega^{-1} sum_j h_j`` here.  Note the ``1/C`` prefactor: it is
    the Ito signature.  The Stratonovich reading of the same equation gives ``1/sqrt(C)``, a
    different distribution -- this is the concrete place where the convention note at the top
    of the module stops being pedantic.

    The integral is evaluated by trapezoid on the supplied grid, so the result is exact only
    in the limit of a fine grid; pass the count lattice ``arange(n_max+1)/Omega`` to compare
    directly with :func:`master_equation_stationary`.  On that lattice the returned values are
    renormalised to sum to 1, which is the correct comparison: the CLE mass in a cell of width
    ``1/Omega`` is ``rho(x)/Omega`` up to the ``O(Omega^{-2})`` midpoint error.

    Returns:
        ``(len(x),)``, normalised to sum to 1 over the supplied grid.
    """
    if system.state_dim != 1:
        raise ValueError(f"scalar stationary density requires D == 1, got {system.state_dim}")
    grid = x.reshape(-1).to(torch.float64)
    prop = system.propensities(grid.unsqueeze(1)).to(torch.float64)
    stoich = system.stoichiometry[0].to(torch.float64)
    drift = prop @ stoich
    cov = prop.sum(dim=1) / float(system.omega)
    if not bool(torch.all(cov > 0)):
        raise ValueError(
            "CLE stationary density is undefined where the diffusion vanishes; "
            "restrict the grid to states with at least one active reaction channel."
        )
    integrand = 2.0 * drift / cov
    integral = torch.cat(
        [torch.zeros(1, dtype=torch.float64), torch.cumulative_trapezoid(integrand, grid)]
    )
    log_rho = integral - torch.log(cov)
    log_rho = log_rho - log_rho.max()
    rho = torch.exp(log_rho)
    return (rho / rho.sum()).to(torch.get_default_dtype())


# ---------------------------------------------------------------------------
# Exact ground truth: the Gillespie stochastic simulation algorithm
# ---------------------------------------------------------------------------


def gillespie_ssa(
    system: ChemicalLangevin,
    x0: Tensor,
    ts: Tensor,
    *,
    n_paths: int = 1000,
    generator: torch.Generator | None = None,
    max_steps: int = 2_000_000,
) -> Tensor:
    r"""Exact simulation of the chemical master equation underlying ``system``'s CLE.

    Gillespie's direct method (*J. Comput. Phys.* 22:403, 1976): from state ``n`` with count
    propensities ``a_j(n) = Omega h_j(n / Omega)``,

        ``tau ~ Exp(a_0)``,  ``a_0 = sum_j a_j``,   ``P(reaction = j) = a_j / a_0`` ,

    then ``n <- n + S_{.j}``.  This is **exact** for the jump process -- no time
    discretisation -- and is the ground truth the CLE is an approximation *to*.

    ``a_j = Omega h_j(n / Omega)`` is not a modelling choice: ``h`` was defined as the count
    propensity divided by ``Omega`` and continued to the reals (module docstring), so at
    integer counts this recovers the master equation's rates identically.  SSA and CLE
    therefore share one rate law and differ only in jump-vs-diffusion, which is what makes
    the comparison in ``tests/test_cle.py`` a measurement of the CLE approximation.

    Vectorisation: all ``n_paths`` chains advance one reaction per iteration in lockstep
    (they desynchronise in *time*, not in step index), and the output grid is filled by
    piecewise-constant right-continuous interpolation -- ``out[k]`` is the state at
    ``ts[k]``, i.e. after every reaction with firing time ``<= ts[k]``.  The loop runs for
    the number of reactions the *slowest* chain needs, so cost is
    ``O(max_p (#reactions) x n_paths)`` tensor ops.

    Args:
        system: any :class:`ChemicalLangevin`; only ``propensities``, ``stoichiometry`` and
            ``omega`` are used.
        x0: initial **concentration**, ``(D,)`` (shared by all paths) or ``(n_paths, D)``.
            Converted to counts by ``round(Omega x0)``, so a concentration that is not a
            multiple of ``1/Omega`` is quantised -- unavoidable, the jump process lives on
            the integer lattice.
        ts: ``(T,)`` strictly increasing output grid, ``ts[0]`` the time of ``x0``.
        n_paths: number of independent chains.
        generator: seeded ``torch.Generator`` for reproducibility.  This is *not* a
            Brownian stream -- the SSA consumes uniforms, not increments, so it cannot
            participate in CRN with an SDE solve.  See :mod:`mpinde.core.seeding`.
        max_steps: guard against a runaway network; raises rather than hanging.

    Returns:
        ``(T, n_paths, D)`` in **concentration** units (counts divided by ``Omega``), matching
        ``core.protocols`` Convention 1 and directly comparable with an SDE solve of the same
        ``system``.  ``out[0] == round(Omega x0) / Omega`` exactly.

    Raises:
        RuntimeError: if ``max_steps`` is exhausted before every chain reaches ``ts[-1]``.
    """
    if ts.ndim != 1 or ts.numel() < 1:
        raise ValueError(f"ts must be a 1-D grid, got shape {tuple(ts.shape)}")
    if not bool(torch.all(ts[1:] > ts[:-1])):
        raise ValueError("ts must be strictly increasing")

    dim = system.state_dim
    omega = float(system.omega)
    x0 = x0.reshape(1, dim).expand(n_paths, dim) if x0.ndim == 1 else x0
    if x0.shape != (n_paths, dim):
        raise ValueError(f"x0 must be ({dim},) or ({n_paths}, {dim}), got {tuple(x0.shape)}")

    # float64 throughout: the time accumulator sums ~1e5 exponentials per chain, and
    # counts up to ~1e6 must stay exact under +-1 updates (float32 loses integer exactness
    # above 2**24).
    counts = torch.round(x0.to(torch.float64) * omega)
    n_grid = int(ts.numel())
    time_grid = ts.to(torch.float64)
    stoich_t = system.stoichiometry.to(torch.float64).T  # (R, D), row j = the jump of reaction j
    out = torch.empty(n_grid, n_paths, dim, dtype=torch.float64)

    clock = torch.full((n_paths,), float(time_grid[0]), dtype=torch.float64)
    write = torch.zeros(n_paths, dtype=torch.long)  # next unwritten grid index per chain
    paths = torch.arange(n_paths)
    tiny = torch.finfo(torch.float64).tiny
    inf = torch.full((n_paths,), float("inf"), dtype=torch.float64)
    zero_jump = torch.zeros_like(counts)

    steps = 0
    while True:
        # One scalar sync per iteration, not three: the loop runs ~1e5 times, and each
        # `.any()` is a kernel launch plus a device->python read.
        if int(write.min()) >= n_grid:
            break
        if steps >= max_steps:
            raise RuntimeError(
                f"gillespie_ssa exceeded max_steps={max_steps} with "
                f"{int((write < n_grid).sum())}/{n_paths} chains unfinished; raise max_steps "
                "or lower omega / t_end."
            )
        steps += 1

        prop = system.propensities(counts / omega) * omega
        total = prop.sum(dim=1)
        # total == 0 is absorbing (e.g. total extinction): the chain never moves again, so
        # its remaining grid points all take the current state.  tau = inf expresses that
        # without a special case -- searchsorted then fills the whole remaining grid.
        active = total > 0.0
        u = torch.rand(n_paths, 2, generator=generator, dtype=torch.float64)
        tau = torch.where(active, -torch.log1p(-u[:, 0]) / total.clamp_min(tiny), inf)
        fire_time = clock + tau

        # Grid points strictly before the next reaction still hold the current state.
        # searchsorted(left) counts entries < fire_time, so a grid point landing exactly on
        # a firing time gets the post-jump state -- right-continuity, the usual convention.
        target = torch.searchsorted(time_grid, fire_time).clamp_max_(n_grid)
        pending = write < target
        while bool(pending.any()):
            sel = paths[pending]
            out[write[pending], sel] = counts[pending]
            write = write + pending
            pending = write < target

        # Direct method: invert the CDF of the reaction index by one batched searchsorted.
        cdf = torch.cumsum(prop, dim=1)
        pick = torch.searchsorted(cdf, (u[:, 1] * total).unsqueeze(1)).squeeze_(1)
        pick.clamp_max_(system.n_reactions - 1)  # guards the u -> 1 rounding edge
        step = torch.where(active.unsqueeze(1), stoich_t[pick], zero_jump)
        counts = (counts + step).clamp_min_(0.0)
        clock = torch.where(active, fire_time, clock)

    return (out / omega).to(torch.get_default_dtype())
