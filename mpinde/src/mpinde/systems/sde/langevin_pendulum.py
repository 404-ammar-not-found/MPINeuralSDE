r"""Tier-1b Langevin pendulum: the **only** conservative-with-noise testbed that has a
stationary measure, hence the only system that supplies an *exact, zero-Monte-Carlo-error*
target for the Ito-corrected energy axis.  It does **not** by itself make that axis scorable
on a reported run: :func:`~mpinde.experiments.evaluation.six_axis_report` has no energy axis
at all today and never calls ``invariant_drift`` -- see gap G.

Paper section: §5 Tier 1b, §6 axes 2 (invariant measure) and 5 (noise recovery / FDT), §3
(the drift-diffusion coupling claim, which needs an exact fluctuation-dissipation target).

The process
-----------

.. math::

    dq &= p\,dt \\
    dp &= \big(-\sin q - \gamma p\big)\,dt + \sigma\,dW_t ,

Ito, one driving Brownian motion entering the **momentum only**.  The drift is
:class:`~mpinde.systems.ode.pendulum.Pendulum`'s ``(p, -sin q)`` plus a linear friction, and
:meth:`LangevinPendulum.hamiltonian` is byte-for-byte that module's
:math:`H(q,p) = \tfrac12 p^2 - \cos q`, so the two systems are directly comparable: this is
the undamped Gate-2 fixture with the *thermostat* that makes it ergodic.

Why this system exists, stated as the thing it is the only source of
--------------------------------------------------------------------

:class:`~mpinde.systems.sde.double_well_2d.DoubleWell2D` is a gradient system and has no
first integral; :class:`~mpinde.systems.ode.pendulum.StochasticPendulum` has one but no
stationary measure (its energy grows as :math:`\tfrac12\sigma^2 t` forever, which is why §4
F4 uses it as a *line* rather than a level).  This system has **both**: ``H`` is a genuine
first integral of the Hamiltonian part, and friction plus noise in the exact ratio
:math:`T = \sigma^2/(2\gamma)` gives a normalisable :math:`\rho_\infty` on the circle.  So
:func:`mpinde.metrics.deterministic.invariant_drift` has a *constant, closed-form, zero-MC-
error* target here (:meth:`LangevinPendulum.stationary_mean_energy`), which no other system
in ``systems/`` supplies -- the target, not yet the row (gap G).

Stationary density, and why the temperature is forced
------------------------------------------------------

.. math::
    \rho_\infty(q,p) = \frac{e^{-H(q,p)/T}}{Z},
    \qquad T = \frac{\sigma^2}{2\gamma},
    \qquad q \in [-\pi,\pi),\ p \in \mathbb R .

That value of :math:`T` is **necessary as well as sufficient**, and the necessity is the
whole content of the fluctuation-dissipation relation this testbed exists to test.
Substituting :math:`\rho = e^{-H/T}` into the stationary Fokker-Planck equation
:math:`0 = -\partial_q(p\rho) - \partial_p((-\sin q - \gamma p)\rho) +
\tfrac{\sigma^2}{2}\partial_p^2\rho` and dividing through by :math:`\rho` collects to

.. math::  \frac{\mathcal{FP}}{\rho} = \Big(1 - \frac{p^2}{T}\Big)
           \Big(\gamma - \frac{\sigma^2}{2T}\Big) ,

whose only :math:`p`-independent root is :math:`T = \sigma^2/(2\gamma)`.  Verified with
SymPy: ``simplify(FP.subs(T, sigma**2/(2*gamma))) == 0`` exactly, and ``solve(FP/rho, T)``
returns ``[p**2, sigma**2/(2*gamma)]`` -- the spurious root :math:`p^2` is the statement that
no other constant works.  Confirmed by BAOAB Monte Carlo (400,000 paths from exact
:math:`\rho_\infty` draws, integrated to :math:`t=20`, :math:`\gamma=1.3`,
:math:`\sigma=0.7`): ``KS(p, N(0,T))`` :math:`D=1.28\text{e-}3`, :math:`p=0.53`;
:math:`\max|\hat F(q) - F_{\mathrm{vM}}(q)| = 7.0\text{e-}4`; :math:`E[p^2] = 0.188454 \pm
0.000421` against the exact :math:`0.188462`.

**The density separates exactly** -- :math:`e^{-H/T} = e^{-p^2/2T}\,e^{\cos q/T}` on a
product domain -- so :math:`q \perp p` is exact, not asymptotic:
:math:`p \sim \mathcal N(0,T)` and :math:`q \sim \mathrm{vonMises}(0, 1/T)`.  That is what
makes :meth:`LangevinPendulum.log_partition` closed form rather than a quadrature, and
:meth:`LangevinPendulum.sample_stationary` an exact reference for §6 axis 2.

ONLY ON THE CIRCLE.  This is a hard caveat, not a formality
------------------------------------------------------------

On :math:`q \in \mathbb R` the normaliser **diverges**: :math:`e^{\cos q/T} \ge e^{-1/T} > 0`
for every :math:`q`, so :math:`\int_{\mathbb R} e^{\cos q/T}dq = \infty` and there is no
invariant *probability* measure -- :math:`q` is a null-recurrent periodic-potential diffusion
whose variance grows linearly (Lifson-Jackson).  Measured at :math:`\gamma=1.3`, :math:`T=1`:
:math:`\mathrm{Var}[q_{\text{unwrapped}}] = 1.6 \to 8.6 \to 40.8 \to 161.4` at
:math:`t = 0, 10, 50, 200`.

The solver integrates :math:`q` on :math:`\mathbb R` (it must: :math:`dq = p\,dt` has no
wrapping in it), so **every consumer that reads a density must wrap first**.
:meth:`stationary_log_density` is safe by construction -- it depends on :math:`q` only
through :math:`\cos q` -- but a *sample*-based estimator is not.  Measured with
:func:`mpinde.metrics.distributional.kl_to_log_density` on rollout samples at :math:`T=1`
(i.e. :math:`\sigma = \sqrt{2\gamma} = 1.6125`, **not** the class defaults): unwrapped gives
:math:`-0.605 / -1.411 / -2.105` at :math:`t = 10/50/200` (a negative KL, i.e. nonsense,
because the k-NN differential entropy is that of a spreading cloud), while wrapped gives
:math:`+0.0012 / +0.0041 / -0.00002 \ (\pm 0.0026)`, i.e. zero.
:mod:`mpinde.experiments.evaluation`'s axis 2 does **not** wrap; see gap A below, and note it
bites at the class defaults too, where only ~1% of samples are wound.

Equilibrium, despite a non-gradient drift
------------------------------------------

The stationary probability current is :math:`J = \rho_\infty\,(\partial_p H, -\partial_q H) =
\rho_\infty\,(p, -\sin q)`, which is **not** zero -- there is Hamiltonian circulation in phase
space -- but :math:`\nabla\cdot J = 0` identically and, under the momentum-reversing parity
:math:`\epsilon = \mathrm{diag}(+1,-1)`, the *irreversible* current
:math:`J_{\mathrm{irr}} = f_{\mathrm{irr}}\rho_\infty - D\nabla\rho_\infty` with
:math:`f_{\mathrm{irr}} = (0, -\gamma p)` vanishes **exactly**:
:math:`-\gamma p\rho + \tfrac{\sigma^2}{2T}p\rho = 0` because :math:`\sigma^2/(2T) = \gamma`.
So the system satisfies generalised detailed balance and

.. math::  e_p = \int \frac{J_{\mathrm{irr}}^\top D^{-1} J_{\mathrm{irr}}}{\rho_\infty} = 0

exactly, for every :math:`(\gamma,\sigma)` -- see :meth:`entropy_production_rate`.
Equivalently: heat rate :math:`= \gamma E[p^2] - \sigma^2/2 = \gamma T - \gamma T = 0`.
Verified two independent ways at :math:`\gamma=1.3,\ \sigma=0.7`:
:func:`~mpinde.metrics.thermo.entropy_production_score` on the momentum slice with the
irreversible drift returns :math:`8.66\text{e-}33` over 200,000 exact draws, and
:func:`~mpinde.metrics.thermo.entropy_production_path` returns :math:`+0.00012 \pm 0.00019`,
independent of ``dt_obs`` over :math:`0.025 / 0.005 / 0.001`.

**The parity split is not optional.**  The parity-*blind* Seifert current velocity
:math:`v = f - D\nabla\log\rho` is :math:`(p, -\sin q)`, which is large.  A consumer that
squares that into :math:`e_p` reports a big positive number for a system whose true rate is
zero (measured: 2.93 nats/time in the ``dt_obs \to 0`` limit).  Both ``thermo`` estimators are
parity-blind today; see gap C.

Ito vs Stratonovich
-------------------

:math:`g \equiv (0, \sigma)^\top` is constant, so the correction term
:math:`\tfrac12\sum_{j,k}g_{kj}\partial g_{ij}/\partial z_k` vanishes and the two calculi
describe the same law -- the drift is identified *exactly*, not up to a convention
(``core.protocols`` Convention 2).  ``noise_type = "additive"`` with ``noise_dim = 1`` and a
``(B, 2, 1)`` ``g`` mirrors :class:`~mpinde.systems.ode.pendulum.StochasticPendulum`
verbatim, which is what lets the two share a Brownian layout and lets
:func:`mpinde.metrics.deterministic.ito_hamiltonian_rate` consume both unchanged (verified to
:math:`8.9\text{e-}16` against the closed form over 20,000 stationary states).

GAPS A-G: WHAT THIS CLASS CANNOT FIX, AND ``missing_capabilities`` CANNOT SEE
=============================================================================

:func:`mpinde.experiments.evaluation.missing_capabilities` is ``hasattr``-based, so it
returns ``()`` for this system the moment the seven required attributes exist.  It is blind to
all of the following, each of which is a *semantic* mismatch with a harness written against
:class:`~mpinde.systems.sde.double_well_2d.DoubleWell2D`'s geometry.  A six-axis row for this
system is therefore **not producible today**; these are registered work, not accidents.

**Read the ordering first.**  These do not fail independently -- they fail in sequence, and
only the first one is ever observed.  :func:`~mpinde.experiments.evaluation.six_axis_report`
now refuses this system up front with an ``AdmissibilityError`` naming gap F, so gaps A-E are
*unreachable in a real run*: the wrong numbers quoted for them below were each produced by
calling the metric directly with the true drift/diffusion, never through the harness.  Fixing
F alone exposes B, which aborts the report; fixing B exposes A, C, D, E.

A. **Axis 2 does not wrap, and BOTH its metrics are wrong, not just the KL.**
   ``kl_to_log_density`` is handed the raw long rollout, whose ``q`` is unwrapped, so its k-NN
   entropy is the spreading cloud's; and ``w2_rho_inf`` compares that same unwrapped cloud
   against :meth:`sample_stationary`, which returns ``q`` **wrapped** -- the two samples do not
   live on the same space.  Unlike the KL, ``w2`` does not saturate: it is a monotone function
   of ``t_long``.  Measured with the *true* system as a perfect model, at the class defaults,
   through the harness's own axis-2 recipe (512 ICs uniform on ``[-2,2]^2``, ``t_long=30``,
   ``dt_obs=0.1``, euler ``dt=5e-3``, burn-in 0.5; only ~**1%** of samples are wound):

   =============  ====================  ==================
   metric         raw rollout           wrapped rollout
   =============  ====================  ==================
   ``kl_rho_inf`` ``-0.048 +- 0.010``   ``+0.012 +- 0.006``
   ``w2_rho_inf`` ``0.433 +- 0.127``    ``0.113 +- 0.010``
   =============  ====================  ==================

   The wrapped ``w2`` sits on the Monte-Carlo floor (``0.114 +- 0.011`` between two independent
   exact samples); the raw one is 3.8x above it *here*, and 12x at ``T=1``.  The fix is to wrap
   once at the top of axis 2, **before both metric calls** -- not inside ``kl_to_log_density``.
B. **Axis 3a does not report a wrong number: it raises, and destroys the whole report.**
   The hardcoded reaction coordinate is ``u = x1 + x2`` with ``level=0``, ``above=False``.
   Here :meth:`wells`\ ``[0] = (0, 0)`` gives ``u = 0`` *exactly on the level*, and
   ``level_target`` shifts the detection boundary to ``+Delta``, so **100% of paths start
   inside the target** and ``rare_events.first_passage_times`` raises a bare ``ValueError``.
   ``evaluate_run`` catches only ``AdmissibilityError``, so that propagates uncaught: no
   ``six_axis.json``, no ``incomplete: True`` artefact, no per-axis timings, and axes 3b/4/5/6
   never execute.  (``DoubleWell2D`` is immune only because its ``wells[0] = (0.25, 0.25)``
   sits at ``u = +0.5``.)  Beyond the crash the target is also wrong on its own terms: ``q + p``
   is not a reaction coordinate, ``0`` is not a separatrix, and ``q`` carries no noise, so
   ``level_target``'s BGK correction (which assumes an :math:`O(\sqrt{dt})` monitoring bias) is
   the wrong *order* -- ``dq = p dt`` makes ``q`` :math:`C^1` and the bias :math:`O(dt)`.  The
   correct target is :math:`\{|q| \ge \pi\}` (equivalently :math:`\{H \ge 1\}`), which axis 3a
   cannot express.
C. **Axis 3b is not parity-aware, and the true D is singular.**  :math:`D = \tfrac12 gg^\top
   = \mathrm{diag}(0, \sigma^2/2)` is not invertible (hypoelliptic; noise on momentum only) --
   both ``thermo`` estimators raise ``_LinAlgError`` on it.  Axis 3b sidesteps that
   accidentally by using the isotropic scalar :math:`\tfrac12 E[g^2]`, and then, being
   parity-blind, scores a **perfect** model at ~2.93 nats/time against a target of 0.
D. **Axis 5's FDT call uses the double well's convention**: ``fdt_residual(g_hat, gamma=1.0,
   temperature=0.5*sigma**2)``.  Both are wrong here (:math:`\gamma \ne 1`, and
   :math:`T = \sigma^2/2\gamma`), and a perfect model scores exactly ``0.7071``.  The only
   exact call is on the **momentum slice**: ``fdt_residual(g[:, 1:2], gamma=1/gamma_friction,
   temperature=self.temperature)``, which is ``0.0`` at truth and ``|a^2 - 1|`` under
   :math:`\sigma \to a\sigma` (measured exactly: 0.1025 at ``a=1.05``, 0.4400 at ``a=1.20``,
   1.0 at ``g=0``).  The full 2-D form **cannot** be made exact: it would need
   :math:`\gamma_{\mathrm{arg}}^{-1} = \mathrm{diag}(0, \gamma)`, which is singular.
E. **Axis 5's ``g_err`` cannot be finite on this system, for two independent reasons.**  It
   computes ``(g_hat - g_ref).norm(dim=-1) / g_ref.norm(dim=-1)``.  (i) With the config-default
   ``diffusion_head="diagonal"`` the model's ``g_hat`` is ``(B, D)`` against this system's
   ``(B, D, 1)`` and the subtraction **raises** ``RuntimeError`` -- it does not broadcast to
   ``(B, D, D)``.  (ii) With any ``(B, D, M)`` head the shapes do align and the result is
   ``inf``, because ``g_ref.norm(dim=-1)`` is ``[0, sigma]`` per row: the ``q`` row of ``g`` is
   *structurally* zero (hypoellipticity), so it is a division by zero.  ``check_admissible``
   rejects non-finite values, so (ii) is a refusal rather than a silent wrong number -- but
   ``g_err`` is unproducible for **any** system with a structurally-zero noise row until the
   metric guards the divisor (relative error only over rows with ``g_ref.norm > 0``, or a
   Frobenius ratio over the whole matrix).
F. **Axis 1 cannot build a common Brownian path at all.**  It sizes its ``BrownianSpec`` as
   ``(B, system.noise_dim) = (B, 1)`` and drives **both** the model (``noise_dim = 2``) and the
   truth with it, which torchsde rejects.  This is not a sizing bug with a one-line fix: CRN
   requires *one* Brownian path shared by both rollouts, and a 1-dimensional and a
   2-dimensional driving noise have no such path.  ``six_axis_report`` therefore refuses the
   pair explicitly (``AdmissibilityError``) rather than dying inside torchsde with a message
   that names neither the system nor the reason.  Closing it means either a model whose
   ``noise_dim`` matches the system's, or an axis-1 comparison that is not CRN.
G. **There is no energy axis, so the headline capability is still not delivered.**
   ``six_axis_report`` calls exactly one function from ``metrics.deterministic`` (``oos_mse``);
   neither ``invariant_drift`` nor ``ito_invariant_target`` appears anywhere in
   ``experiments/``, and :meth:`stationary_mean_energy` consequently has **zero consumers** in
   ``src/``.  Adding this system supplies the exact zero-Monte-Carlo-error target that axis
   needs; it does not create the axis.  Secondary: even once one exists, the constant target is
   valid only for ICs from :meth:`sample_stationary`, and the harness draws from
   ``_uniform_ics`` on ``[-2,2]^2`` -- off equilibrium the route is
   ``deterministic.ito_invariant_target``, which carries Monte-Carlo error.

A TRAP: ``detailed_balance_residual`` is NOT zero at truth here
---------------------------------------------------------------

With ``diffusion_matrix=None`` that metric reports :math:`\mathrm{rms}|\nabla\times f|`, and
here :math:`\partial_q f_p - \partial_p f_q = -(1 + \cos q)`, so the target is

.. math::  R_{db} = \sqrt{\tfrac32 + 2\tfrac{I_1(1/T)}{I_0(1/T)}
                          + \tfrac{I_2(1/T)}{2I_0(1/T)}} ,

:math:`= 1.905371` at :math:`\gamma=1.3, \sigma=0.7` (measured: :math:`1.90553 \pm 0.00091`
over 20,000 exact draws).  The drift is Hamiltonian-plus-friction, which is genuinely not a
gradient field, even though the system is in perfect thermodynamic equilibrium.  On
``DoubleWell2D`` at ``circulation = 0`` this metric *is* zero at truth, so anyone carrying
that intuition across will grade a perfect pendulum model as maximally irreversible.  The
metric is still usable as a two-point calibration, but only against the number above.

**And that number is the ``diffusion_matrix=None`` form only.**  Axis 3b does not call it that
way: it passes ``diffusion_matrix=d_model`` with ``d_model = \tfrac12 E[g^2] = \sigma^2/4 =
0.1225``, and the residual is scaled by :math:`1/d`.  The same perfect model measured through
the harness's call scores :math:`15.5553 \pm 0.0075 = 1.905371/0.1225`.  Calibrate against
whichever of the two the caller actually used.

Solver step size: measured, and ``CoreConfig.dt`` is too coarse for a stationary moment
-------------------------------------------------------------------------------------------

The drift is *globally Lipschitz* (:math:`|\sin| \le 1` plus a linear term), so the
Hutzenthaler-Jentzen-Kloeden explosion that constrains the double well's cubic drift does not
apply here: there is no step-size *stability* constraint to pin.  But "no explosion" is not
"accurate".  Measured through :class:`mpinde.sde.solvers.SDESolver` with ``method="euler"``,
``B = 200,000`` paths started from :meth:`sample_stationary` and integrated to :math:`t=20` at
the class defaults (exact :math:`E[p^2] = T = 0.188462`, :math:`E[H] = -0.805798`):

=========  ================  ==============  ============
``dt``     :math:`E[p^2]`    error           :math:`E[H]`
=========  ================  ==============  ============
``1e-2``   ``0.191762``      +1.8%, 5.4 s.e. ``-0.803317``
``5e-3``   ``0.189023``      +0.3%, 0.9 s.e. ``-0.804486``
``1e-3``   ``0.188511``      +0.03%, 0.1 s.e ``-0.805369``
=========  ================  ==============  ============

So at :data:`~mpinde.core.config.CoreConfig.dt`\ ``= 1e-2`` Euler-Maruyama carries a **+1.8%
weak bias in** :math:`E[p^2]` on this system, and the :math:`E[H]` bias (``+0.0025``) is the
same size as the ``invariant_drift`` true-path floor quoted in
:meth:`stationary_mean_energy` (``0.0025 +- 0.0006`` at ``B = 4000``).  That floor still
reproduces at ``B = 4000`` because Monte-Carlo error dominates there -- but anyone who raises
``B`` on this system is measuring Euler-Maruyama, not their model.  **Use ``dt <= 1e-3`` for
any stationary moment**, or ``milstein``/``srk``, which are strong order 1.0/1.5 on additive
noise.  Every verification trajectory in this docstring that is *not* in the table above came
from an independently written BAOAB integrator, deliberately, so that the derivation shares no
code path with the repo solver; BAOAB is exact for the Ornstein-Uhlenbeck momentum update and
is why the two disagree at coarse ``dt``.

References
----------
Risken, *The Fokker-Planck Equation*, 2nd ed., Springer 1989, §10 -- the Kramers equation and
its stationary solution.  Abramowitz & Stegun 9.6.16 -- :math:`\int_{-\pi}^{\pi}e^{k\cos q}dq
= 2\pi I_0(k)`.  Seifert, Rep. Prog. Phys. 75:126001, 2012 -- the entropy production used
here, including the parity (momentum-reversal) split.  Leimkuhler & Matthews, *Molecular
Dynamics*, Springer 2015 -- BAOAB, the reference integrator of the verification.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import ive
from torch import Tensor

from mpinde.core.protocols import BaseSystem

__all__ = ["LangevinPendulum"]

_STATE_DIM = 2  # (q, p)

#: Machine epsilon of float64, the unit of :meth:`LangevinPendulum.log_partition_abs_error`.
_EPS64 = float(np.finfo(np.float64).eps)

#: Safety factor on the ``log Z`` round-off bound.  Measured over 2,000 log-spaced ``T`` in
#: ``[1e-4, 1e4]`` against mpmath at 60 digits: the worst observed error was ``1.160 * eps *
#: (|log Z| + 1)`` (at ``T = 14.1``), so 4 leaves a factor ~3.4 of margin.
_LOGZ_ERROR_FACTOR = 4.0

#: Grid points for the inverse-CDF ``q`` sampler over ``[-pi, pi]``.  Measured at this value:
#: ``max|empirical CDF - vonMises CDF| = 1.56e-3`` over 400,000 draws, i.e. already at the
#: Monte-Carlo floor (the KS 5% critical value at that ``N`` is ``2.15e-3``).
_Q_GRID = 200_001


class LangevinPendulum(BaseSystem):
    r"""``dq = p dt``, ``dp = (-sin q - gamma p) dt + sigma dW``, Ito, ``D = 2``.

    Args:
        sigma: momentum noise amplitude :math:`\sigma > 0`.  With ``gamma`` it fixes the
            temperature :math:`T = \sigma^2/(2\gamma)` and hence *everything* stationary --
            the invariant measure, :math:`\log Z`, the mean energy and the Kramers rate.
            Must be strictly positive: at :math:`\sigma = 0` there is no stationary measure
            (the undamped/underdamped deterministic pendulum), so every closed form below
            would be a division by zero rather than a limit.
        gamma: friction :math:`\gamma > 0`.  ``0`` is :class:`~mpinde.systems.ode.pendulum.
            StochasticPendulum` -- energy grows without bound and there is again no
            :math:`\rho_\infty` -- so it is rejected here rather than silently returning
            ``inf``.

    Defaults ``(0.7, 1.3)`` give :math:`T = 0.1884615`, :math:`\kappa = 1/T = 5.3061`, and are
    the parameters for every stationary, thermodynamic, FDT and Ito-rate measurement in the
    module docstring -- those a reader reproduces by constructing the class with no arguments.
    **Two blocks are not at the defaults** and say so at the point of use: the winding-variance
    table (:math:`\mathrm{Var}[q] = 1.6 \to 161.4`) and the unwrapped-KL figures
    (:math:`-0.605/-1.411/-2.105`) are at :math:`T = 1`, i.e.
    :math:`\sigma = \sqrt{2\gamma} = 1.6125`.  At the defaults the winding is far weaker --
    measured over the harness's own axis-2 ensemble, :math:`\Pr[|q| > \pi] \approx 1\%` against
    :math:`34\%` at :math:`T = 1` -- and yet gap A still bites; its numbers are at the
    defaults.

    Buffers are created at ``torch.get_default_dtype()``; see the precision note in
    :mod:`mpinde.systems.sde.ou` before using the closed forms as float64 reference values.
    """

    noise_type = "additive"
    sde_type = "ito"

    #: Annotated so mypy resolves the buffers as Tensors -- ``nn.Module.__getattr__`` is typed
    #: ``Tensor | Module``, which makes every arithmetic use of them a type error otherwise.
    #: Declaration only; ``register_buffer`` still owns the values.
    sigma: Tensor
    gamma: Tensor

    def __init__(self, sigma: float = 0.7, gamma: float = 1.3) -> None:
        super().__init__()
        if sigma <= 0.0:
            raise ValueError(f"sigma must be > 0 (at 0 there is no rho_inf), got {sigma}")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be > 0 (at 0 the energy grows forever), got {gamma}")
        dtype = torch.get_default_dtype()
        self.register_buffer("sigma", torch.tensor(float(sigma), dtype=dtype))
        self.register_buffer("gamma", torch.tensor(float(gamma), dtype=dtype))

    @property
    def state_dim(self) -> int:
        """``D = 2``: the state is ``(q, p)``."""
        return _STATE_DIM

    @property
    def noise_dim(self) -> int:
        """``M = 1``: one Brownian motion, entering the momentum equation only."""
        return 1

    @property
    def temperature(self) -> float:
        r""":math:`T = \sigma^2/(2\gamma)`, the fluctuation-dissipation temperature.

        Not a free parameter and not a fitted one: the module docstring shows it is the
        *unique* constant for which :math:`e^{-H/T}` solves the stationary Fokker-Planck
        equation, so this is the exact target of the §3 drift-diffusion coupling claim.  A
        python float rather than a buffer because every consumer is a scalar argument
        (:func:`mpinde.metrics.thermo.fdt_residual`'s ``temperature=``) or a scipy call.
        """
        return float(self.sigma) ** 2 / (2.0 * float(self.gamma))

    @property
    def wells(self) -> Tensor:
        r"""``(2, 2)``: the basin state :math:`(0,0)` and its covering-space image
        :math:`(2\pi, 0)`.  **Read the caveat -- there is only one well.**

        Contract, traced through every consumer: ``metrics/rare_events.py`` never mentions
        ``wells`` (it takes a ``SetPredicate``), and the single reader is
        :func:`mpinde.experiments.evaluation.six_axis_report`, which does
        ``system.wells[0].to(device, dtype)`` and expands it to the axis-3a initial ensemble.
        So the contract is "a ``(K, D)`` tensor on ``sigma``'s device/dtype whose **row 0** is
        a valid state in the source basin"; nothing reads row 1.

        **On the circle the pendulum has exactly ONE well.**  :math:`q = 2\pi` is the same
        point of the state space as :math:`q = 0`, and :math:`\rho_\infty` lives on that
        circle.  Row 1 is the neighbouring minimum of the *covering space* :math:`\mathbb R`,
        which is meaningful only because the integrator is left to run :math:`q` on
        :math:`\mathbb R` (see the module docstring) -- it is **not** a second basin, and the
        two-basin geometry axis 3a is written against does not exist here.  The pendulum's
        rare event is separatrix crossing, :math:`\{|q| \ge \pi\}`, and axis 3a cannot
        currently express it (gap B).

        For reference when that gap is closed: :math:`\Delta V = 2`,
        :math:`\omega_0 = \omega_b = 1`, and the moderate-friction Kramers rate over **one**
        barrier is :math:`k = \tfrac{1}{2\pi}\big(\sqrt{\gamma^2/4+1} - \gamma/2\big)e^{-2/T}`.
        The combinatorics are the easy part to get wrong: the well at :math:`q=0` has *two*
        barriers, so escape is :math:`2k`, first arrival at a barrier top is :math:`4k`, and
        ``MFPT(0 -> |q| = pi) = 1/(4k)``.  That factor of 4 is pinned by an exact overdamped
        double quadrature (at :math:`\gamma=4, T=2/3` it gives 148.41 against the asymptotic
        :math:`1/(4k) = 126.20`, a 17.6% :math:`O(T/\Delta V)` deficit -- **not** a factor 2).
        Validity: needs :math:`2/T \gg 1` and Mel'nikov-Meshkov :math:`\delta = 16\gamma/T
        \gtrsim 10`; measured failure at :math:`\gamma=0.05, T=0.5` (:math:`\delta = 1.6`),
        where the simulated 566.7 misses both asymptotics by 6.4x and 2.6x.
        """
        return torch.tensor(
            [[0.0, 0.0], [2.0 * math.pi, 0.0]],
            dtype=self.sigma.dtype,
            device=self.sigma.device,
        )

    # -- drift, diffusion, energy ----------------------------------------

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``f(z) = (p, -sin q - gamma p)``.  ``(..., 2) -> (..., 2)``; ``t`` ignored.

        The Hamiltonian part is identical to
        :meth:`mpinde.systems.ode.pendulum.Pendulum.drift`; the friction is the only
        addition, and it is what the noise is in equilibrium with.
        """
        del t
        q, p = z[..., 0], z[..., 1]
        return torch.stack((p, -torch.sin(q) - self.gamma * p), dim=-1)

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        """``g = [[0], [sigma]]``, constant.  ``(..., 2) -> (..., 2, 1)``.

        Independent of both ``t`` and ``z``, which is exactly what ``noise_type="additive"``
        asserts to torchsde and which torchsde does **not** check (Convention 1).  The zero
        first row is the hypoellipticity: ``q`` is driven only through ``p``.  Note this makes
        the true Fokker-Planck diffusion matrix ``diag(0, sigma^2/2)`` **singular** -- gap C
        in the module docstring.
        """
        del t
        g = torch.zeros(
            *z.shape[:-1], self.state_dim, self.noise_dim, dtype=z.dtype, device=z.device
        )
        g[..., 1, 0] = self.sigma
        return g

    def hamiltonian(self, z: Tensor) -> Tensor:
        """``H(q, p) = 1/2 p^2 - cos q``.  ``(..., 2) -> (...)``.

        Satisfies :class:`~mpinde.core.protocols.HasHamiltonian`, hence
        :class:`mpinde.metrics.deterministic.ConservativeSystem`.  **Deliberately verbatim**
        :meth:`mpinde.systems.ode.pendulum.Pendulum.hamiltonian`, offset included, so an
        energy number from this system and one from the undamped fixture are the same
        quantity: ``H(0,0) = -1`` and the separatrix sits at ``H = 1``.

        Conserved by the Hamiltonian part of the drift (``grad H . (p, -sin q) = 0``) and
        *not* by the full one.  Under Ito the generator gives the exact state-dependent rate

            L H = -gamma p^2 + sigma^2 / 2

        (``grad H = (sin q, p)``; ``Hess H = diag(cos q, 1)`` whose ``cos q`` entry is
        annihilated by the zero in ``g g^T``), which is ``0`` in expectation at stationarity
        because ``E[p^2] = T``.  Verified against
        :func:`mpinde.metrics.deterministic.ito_hamiltonian_rate` to ``8.9e-16`` over 20,000
        stationary states, and pathwise: the residual ``H(t) - H(0) - int L H ds`` is the
        martingale ``int sigma p dW``, measured at ``B = 400,000``, ``t = 12`` to have mean
        ``+1.5e-3 +- 1.6e-3`` and variance ``1.03805`` against the predicted ``1.03537``.
        """
        q, p = z[..., 0], z[..., 1]
        return 0.5 * p * p - torch.cos(q)

    # -- exact invariant measure -----------------------------------------

    def stationary_log_density(self, z: Tensor) -> Tensor:
        r""":math:`\log\rho_\infty = (\cos q - p^2/2)/T`, returned **without** ``log Z``.

        Satisfies :class:`~mpinde.core.protocols.HasStationaryLogDensity`, which specifies
        "up to an additive constant"; the constant is :meth:`log_partition` and is kept out
        for the same reason as in :class:`~mpinde.systems.sde.double_well_2d.DoubleWell2D`
        (most consumers are invariant to it, and here it is not even expensive).

        **Wrapping-safe by construction**: :math:`q` enters only through :math:`\cos q`, so an
        unwrapped rollout state gives the right density.  That does *not* rescue a
        sample-based estimator -- ``kl_to_log_density`` also builds a k-NN entropy from the
        raw coordinates, and on unwrapped samples that entropy is the spreading cloud's, not
        :math:`\rho_\infty`'s.  See gap A.
        """
        q, p = z[..., 0], z[..., 1]
        return (torch.cos(q) - 0.5 * p * p) / self.temperature

    def log_partition(self) -> float:
        r""":math:`\log Z` with :math:`Z = \int e^{-H/T}\,dq\,dp` over
        :math:`[-\pi,\pi) \times \mathbb R`, so that
        :math:`\log\rho_\infty = ` :meth:`stationary_log_density` :math:`- \log Z`.

        **Closed form -- no quadrature anywhere.**  The exponent separates, the :math:`p`
        integral is Gaussian and the :math:`q` integral is A&S 9.6.16:

        .. math::  Z = \sqrt{2\pi T}\;\cdot\;2\pi I_0(1/T),

        evaluated as ``0.5*log(2*pi*T) + log(2*pi) + log(ive(0, k)) + k`` with ``k = 1/T``.
        ``ive`` (the *exponentially scaled* :math:`I_0`) is not a micro-optimisation:
        ``log(scipy.special.i0(1/T))`` overflows to ``+inf`` at :math:`T \le 10^{-3}`
        (:math:`\kappa = 1000`), whereas this form is stable to at least :math:`\kappa = 10^4`
        (:math:`T = 10^{-4}`, :math:`|\log Z| = 9992.6`, absolute error :math:`4.9\text{e-}13`).

        Verified against mpmath at 50 digits: absolute error ``5.1e-16`` (T=0.02),
        ``1.5e-15`` (T=0.05), ``6.3e-16`` (T=0.2), ``5.2e-16`` (T=1.0), ``8.7e-17`` (T=5.0),
        ``1.2e-16`` (T=50); cross-checked by ``scipy.integrate.dblquad`` of
        :math:`e^{-H/T}` (agreement to ``3.6e-15``).  The Bessel identity itself is proved by
        exact rational Taylor-coefficient matching to :math:`O(k^{24})` for
        :math:`\nu = 0,1,2` (SymPy cannot close the integral in one call).

        Not cached, for the same reason ``DoubleWell2D`` does not cache: the buffers can be
        mutated by ``.to()`` / ``load_state_dict``, and a stale number here is exactly the
        §8.1 failure.
        """
        kappa = 1.0 / self.temperature
        return (
            0.5 * math.log(2.0 * math.pi * self.temperature)
            + math.log(2.0 * math.pi)
            + math.log(float(ive(0, kappa)))
            + kappa
        )

    def log_partition_abs_error(self) -> float:
        r"""Absolute error bound on :meth:`log_partition`.  **Two terms, and the second one
        dominates at the repo's default dtype -- read on before quoting it.**

        .. math::  \varepsilon = \underbrace{4\,\epsilon_{64}\,(|\log Z| + 1)}_{\text{evaluation}}
                   \;+\; \underbrace{2\,\epsilon_{\rm buf}\,(1/T + 1/2)}_{\text{buffer precision}}

        *Evaluation term.*  There is no quadrature and no domain truncation here, so once
        :math:`T` is known exactly the only error is floating-point evaluation of ``ive``, the
        logarithm and the sum.  Measured over 2,000 log-spaced ``T`` in ``[1e-4, 1e4]`` against
        mpmath at 60 digits: worst case ``1.160`` in units of :math:`\epsilon_{64}(|\log Z|+1)`,
        worst relative error ``1.44 eps``, so the factor 4 leaves ~3.4x of margin.

        *Buffer-precision term, and why it is not optional.*  :math:`T` is **not** known
        exactly: ``sigma`` and ``gamma`` are buffers at the module dtype, and
        :func:`mpinde.experiments.evaluation.six_axis_report` calls ``system.to(dtype=...)``
        with ``CoreConfig.dtype``, which defaults to ``float32``.  That injects a relative error
        of order :math:`\epsilon_{\rm buf}` into :math:`T` (``sigma`` is squared, so ~1.5
        :math:`\epsilon_{\rm buf}` all told; 2 is the margin), and ``log Z`` amplifies it by
        :math:`|d\log Z/d\log T| = |1/2 - \kappa I_1(\kappa)/I_0(\kappa)| \le 1/T + 1/2`.  The
        cast is lossy and nothing can undo it downstream -- so the *bound* has to carry it.
        Omitting this term is not a tighter bound, it is a false one: measured against mpmath at
        60 digits with float32 buffers, the realised error is ``1.12e-08`` at the class defaults
        against an evaluation-only bound of ``5.77e-15`` (a factor ``1.9e6``), and ``4.44e-06``
        vs ``1.31e-13`` at ``sigma=0.2, gamma=3.0``.  With the second term the returned bound is
        ``1.38e-06`` and ``3.59e-05`` respectively, and both hold.

        Concrete returns **at float64 buffers**, which is what the §5 reference tables are
        computed at: ``2.7e-14`` (T=0.05), ``8.0e-15`` (T=0.2), ``4.2e-15`` (T=1.0), ``4.4e-15``
        (T=5.0).  Still four to seven orders of magnitude tighter than ``DoubleWell2D``'s, whose
        bound is quadrature-dominated (measured ``1.2e-10`` at ``sigma=0.7`` up to ``2.6e-08``
        at ``sigma=0.3``) -- but that comparison holds *only* at float64.  At float32 this
        system's bound is buffer-dominated, exactly as the double well's quadrature-dominated
        one is not.

        A **bound**, not a Monte-Carlo standard error -- same status as ``DoubleWell2D``'s,
        and §8.5 wants every reported number to carry its error either way.
        """
        eps_buf = float(torch.finfo(self.sigma.dtype).eps)
        return _LOGZ_ERROR_FACTOR * _EPS64 * (abs(self.log_partition()) + 1.0) + 2.0 * eps_buf * (
            1.0 / self.temperature + 0.5
        )

    def stationary_mean_energy(self) -> float:
        r"""Exact :math:`E_\infty[H] = T/2 - I_1(1/T)/I_0(1/T)`.  The §4 F4 target.

        **No consumer today.**  This is the quantity the system was added to *supply*, but
        :func:`~mpinde.experiments.evaluation.six_axis_report` has no energy axis: it calls one
        function from ``metrics.deterministic`` (``oos_mse``) and never ``invariant_drift`` or
        ``ito_invariant_target``, so nothing in ``src/`` reads this method.  Closing the §4 F4
        gap needs that axis added to ``evaluation.py`` -- this method is its prerequisite, not
        its closure (gap G in the module docstring).

        ``metrics.deterministic.
        invariant_drift`` takes ``target`` as a ``(T,)`` curve of ``E[H(t)]`` under the **true**
        law and has no default (``H(0)*ones_like(ts)`` is the F4 bug written out).  Whenever
        the evaluation ICs come from :meth:`sample_stationary` the true curve is *constant* and
        equal to this, so the correct call is

            invariant_drift(paths, system, ts, torch.full_like(ts, system.stationary_mean_energy()))

        which carries **zero** Monte-Carlo error -- what ``ito_invariant_target``'s own
        docstring asks for when a closed form exists.  Off equilibrium there is no closed form
        (the moment hierarchy does not close through the ``sin``/``cos`` nonlinearity) and
        ``deterministic.ito_invariant_target(system, true_paths, ts)`` is the route.

        Follows from :math:`E[p^2] = T` and :math:`E[\cos q] = I_1(1/T)/I_0(1/T)` (the same
        Bessel identity as :meth:`log_partition`, with weight :math:`\cos q`); ``ive`` is used
        for both orders so the ratio is overflow-free.  Measured at
        :math:`\gamma=1.3,\sigma=0.7`: exact ``-0.805798375`` against MC ``-0.805626 +-
        0.000309`` and ``-0.806311 +- 0.000437`` from two independent BAOAB runs.  Measured
        discrimination: ``invariant_drift`` on true paths against this flat target is
        ``0.0025 +- 0.0006`` at ``B = 4000``, against the wrong flat ``H(0)`` target ``0.178``
        -- a factor of 70.
        """
        kappa = 1.0 / self.temperature
        return 0.5 * self.temperature - float(ive(1, kappa)) / float(ive(0, kappa))

    # -- time-reversal structure (§6 axis 3b) ----------------------------

    def entropy_production_rate(self) -> float:
        r"""Exact stationary entropy production rate: :math:`0.0`, for **every**
        :math:`(\gamma, \sigma)`.  Units: nats/time.

        The Langevin pendulum is an equilibrium system.  It satisfies detailed balance with
        respect to the momentum-reversing parity :math:`(q,p) \mapsto (q,-p)`, the
        irreversible current :math:`J_{\mathrm{irr}}` vanishes identically (module docstring),
        and therefore :math:`e_p = \int J_{\mathrm{irr}}^\top D^{-1}J_{\mathrm{irr}}/\rho = 0`.
        Thermodynamically: the heat rate is :math:`\gamma E[p^2] - \sigma^2/2 = \gamma T -
        \gamma T = 0`, and :math:`e_p` is that divided by :math:`T`.

        Returned as an exact ``0.0`` rather than computed, and this is a *harder* zero than
        ``DoubleWell2D``'s: the double well's zero is a choice (``circulation = 0``), this one
        is structural and cannot be tuned away.  There is consequently **no non-zero
        calibration point on this system** -- the two-point curve §5 asks for has to come from
        the double well's circulation knob.

        **Do not compare this against the harness's axis-3b number.**  Both ``thermo``
        estimators are parity-blind, and fed the full drift they measure the Seifert form,
        whose current velocity :math:`(p, -\sin q)` is large: a perfect model scores ~2.93
        nats/time against this target of 0 (gap C).  A parity-aware call --
        ``entropy_production_score(irreversible drift ``-gamma p``, score ``-p/T``,
        ``D = sigma^2/2``) on the momentum slice -- returns ``8.66e-33``, and the independent
        path estimator returns ``+0.00012 +- 0.00019``.
        """
        return 0.0

    def sample_stationary(
        self,
        n: int,
        *,
        generator: torch.Generator | None = None,
        n_grid: int = _Q_GRID,
    ) -> Tensor:
        r"""I.i.d. draws from :math:`\rho_\infty`.  ``(n, 2)``, with ``q`` wrapped to
        :math:`[-\pi, \pi)`.

        The density factorises exactly, so the two coordinates are drawn independently:
        :math:`p \sim \mathcal N(0, T)` in closed form, and :math:`q \sim
        \mathrm{vonMises}(0, 1/T)` by inverse-CDF sampling on a uniform grid over
        :math:`[-\pi,\pi]` (trapezoidal CDF, linear interpolation of the inverse) -- the same
        construction, and the same one-dimensional :math:`O(n_{\rm grid}^{-2})` approximation,
        as :meth:`~mpinde.systems.sde.double_well_2d.DoubleWell2D.sample_stationary`.  Being a
        direct sampler rather than a long simulation, it carries **no** SDE discretisation
        bias, which is what the §9 discretisation-artefact audit needs to compare against.

        **Why not ``torch.distributions.VonMises``.**  It is available and exact
        (Best & Fisher 1979 rejection sampling, float64 internally; audited here against a
        series von Mises CDF at :math:`\kappa = 0.2,1,5,20,50`, ``N = 200,000``, two seeds
        each: all ten KS statistics below the 5% critical value).  But ``sample()`` takes **no**
        ``generator=`` argument -- it draws from the global RNG inside ``@torch.no_grad()`` --
        and this repo's sampler contract is ``(n, *, generator)`` because §8.1 requires a
        number to be reproducible from a seed.  Inlining the rejection loop would honour the
        generator but adds an unbounded loop (torch's own source notes it can hang at very low
        concentration); the grid route is template-consistent and its error is measured.

        Accuracy at the default ``n_grid``: ``max|empirical CDF - vonMises CDF| = 1.56e-3`` at
        ``N = 400,000``, i.e. at the Monte-Carlo floor (KS 5% critical value ``2.15e-3``), and
        ``KS(p, N(0,T))`` gives ``p = 0.102``.

        The grid weight is written ``exp(kappa*(cos q - 1))`` rather than ``exp(kappa*cos q)``:
        the two differ by a constant that the normalisation removes, and the shifted form does
        not overflow at small ``T`` (:math:`\kappa` large).
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        temperature = self.temperature
        kappa = 1.0 / temperature
        grid = np.linspace(-math.pi, math.pi, n_grid, dtype=np.float64)
        w = np.exp(kappa * (np.cos(grid) - 1.0))
        cdf = np.concatenate(([0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(grid))))
        cdf /= cdf[-1]
        unif = torch.rand(n, generator=generator, dtype=torch.float64).numpy()
        q = torch.as_tensor(np.interp(unif, cdf, grid))
        p = torch.randn(n, generator=generator, dtype=torch.float64) * math.sqrt(temperature)
        out = torch.stack((q, p), dim=-1)
        return out.to(dtype=self.sigma.dtype, device=self.sigma.device)

    def extra_repr(self) -> str:
        return f"sigma={float(self.sigma):g}, gamma={float(self.gamma):g}"
