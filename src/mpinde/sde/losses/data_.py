r"""Data-fit objectives: the ``sigma -> 0`` anchor, and the transition-density pseudo-likelihoods.

Spec section: §4 F1 (pathwise MSE is the wrong data loss), §2 Gate 2, approach family A
routes A1 and A2.

Three losses live here.  :class:`PathwiseMSE` is the deterministic-limit anchor and the
negative control -- not a recommended objective.  :class:`EulerMaruyamaNLL` is the first of
F1's admissible replacements (route A1): the transition-density pseudo-likelihood, which
identifies the drift **and** the diffusion from transition statistics and needs no model
rollout at all.  :class:`LocalLinearizationNLL` is route A2, the higher-order transition
expansion that removes A1's ``O(Delta)`` truncation by linearising the drift *inside* the
observation interval instead of freezing it at the left endpoint.  The remaining replacements
F1 names (signature-kernel scoring rule, MMD, Sinkhorn on marginals, latent-SDE ELBO,
SDE-GAN) are registered but not implemented.

===============================================================================
REDUCTION CONVENTION -- THE TWO LOSSES ARE NOT IN THE SAME UNITS, BY CONSTRUCTION.
===============================================================================

:class:`PathwiseMSE` is a mean over **scalars** (``T*B*D`` of them); :class:`EulerMaruyamaNLL`
is a mean over **transitions**, i.e. nats per observed ``D``-vector, summing over ``D``
inside each term.  That is not an inconsistency to be normalised away: a Gaussian log density
of a ``D``-vector is a single number, and dividing it by ``D`` breaks the identities that make
it testable (its minimum is the differential entropy ``1/2 [D log 2 pi e + log det S]``, not
that over ``D``).  Dividing by ``D`` would leave the argmin unchanged and silently rescale
``lambda_data`` by ``D`` -- which is exactly what the JAX reference implementation
(``mpineuralode/sde/losses.py::em_nll_loss``) does.

The consequence is §4 F7, and it is load-bearing: **the ODE-inherited lambdas do not
transfer.**  ``lambda_phys``/``lambda_cont`` calibrated against a squared error are
meaningless against a log-likelihood, which is unbounded above, routinely **negative**
(-1.46 nats on the rig below), and shifts by ``D log c`` under a state rescaling that
multiplies a squared-error term by ``c^2``.  Any sanity check of the form "the loss is
positive" or "the loss decreases monotonically" is wrong for this term.  Use
``cfg.sde.weighting`` = ``"gradnorm"``/``"ntk"`` rather than a fixed constant, and note
``core/weighting.py``'s own warning that :class:`~mpinde.core.weighting.UncertaintyWeights`
is **not** admissible on a likelihood term: the pseudo-NLL already contains its own
``log det g g^T`` normaliser, so wrapping it estimates the noise scale twice.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F  # noqa: N812  (torch's own conventional alias)
from torch import Tensor

from mpinde.sde.losses.physics import covariance_rate

__all__ = [
    "EulerMaruyamaNLL",
    "LocalLinearizationNLL",
    "PathwiseMSE",
    "gaussian_nll",
    "transition_covariance",
]

#: Sub-steps :class:`LocalLinearizationNLL` takes across one observation interval when the
#: caller does not say.  ``n = 1`` reproduces :class:`EulerMaruyamaNLL` exactly (asserted in
#: the test module), and the residual truncation falls like ``1/n``, so this is "an eighth of
#: A1's bias" and nothing more principled than that -- ``sde/train.py`` passes ``CoreConfig.dt``
#: explicitly rather than relying on it.
_SUB_STEPS_DEFAULT = 8


def gaussian_nll(resid: Tensor, cov: Tensor) -> Tensor:
    r"""``-log N(resid; 0, cov)``, per sample, via Cholesky.  ``(..., D), (..., D, D) -> (...)``.

    .. math::

        \ell = \tfrac12\big[\lVert L^{-1} r\rVert^2 + 2\sum_i \log L_{ii} + D\log 2\pi\big],
        \qquad L = \operatorname{chol}(C).

    Symbolically identical to ``1/2 [r^T C^-1 r + log det C + D log 2 pi]`` (SymPy check S1:
    ``simplify(nll_direct - nll_chol) = 0``) and measured to agree with it to <= 32 ULP, but
    computed without ever forming ``C^-1``: the triangular solve is backward-stable and the
    log-determinant comes free off the diagonal.  Same argument
    ``systems/sde/ou.py::_gauss_logpdf`` already makes for the reference density; batched over
    leading dimensions, which that one is not.

    Shared by :class:`EulerMaruyamaNLL` and
    :class:`~mpinde.sde.losses.continuity.LNAContinuity` so the two terms cannot drift apart
    in normalisation -- they are the same Gaussian log score with different ``(m, C)``.

    Raises:
        RuntimeError: from ``torch.linalg.cholesky`` if ``cov`` is not positive definite.
            That is the intended behaviour and the reason ``DiffusionHead.g_min > 0`` exists
            (approach family E): a singular covariance means ``ell = +inf``, and a loud
            failure beats a silent NaN forty epochs in.
    """
    chol = torch.linalg.cholesky(cov)
    sol = torch.linalg.solve_triangular(chol, resid.unsqueeze(-1), upper=False).squeeze(-1)
    log_det = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    d = resid.shape[-1]
    return 0.5 * ((sol * sol).sum(-1) + log_det + d * math.log(2.0 * math.pi))


def transition_covariance(g: Tensor, dt: float) -> Tensor:
    r"""``Sigma = g g^T dt``, ``(B, D, D)`` -- the Euler-Maruyama transition covariance.

    **Not** ``g^2 dt``.  The JAX reference writes ``var = g**2 * dt``, which is the ``(B, D)``
    diagonal contract only; on a ``(B, D, M)`` head it is wrong even on the diagonal, since
    ``diag(g)^2 != diag(g g^T)`` unless the off-diagonals vanish.  For §5 Tier 2's
    ``sigma(x) = [[0.7, x_1], [0, 0.5]]``, ``g g^T = [[0.49 + x_1^2, 0.5 x_1], [0.5 x_1,
    0.25]]`` and the correlation ``0.5 x_1`` is exactly what the diagonal form throws away.

    Raises:
        ValueError: if ``g`` is ``(B, D, M)`` with ``M < D``.  Then ``g g^T`` is *necessarily*
            rank-deficient, the transition density is undefined and every value downstream is
            ``+inf`` or ``nan``.  :class:`~mpinde.core.nets.RectangularDiffusion` documents
            this; nothing enforced it until here.
    """
    if g.ndim == 3 and g.shape[-1] < g.shape[-2]:
        raise ValueError(
            f"diffusion factor is (B, D, M) with M={g.shape[-1]} < D={g.shape[-2]}: g g^T is "
            "rank-deficient by construction, so the transition density is degenerate and the "
            "Euler-Maruyama pseudo-likelihood is undefined (+inf). Use M >= D, or a data loss "
            "that does not invert g g^T. See core/nets.py::RectangularDiffusion."
        )
    return covariance_rate(g) * dt


class PathwiseMSE:
    """``L_data = mean_{t,b,d} (z_pred - z_true)^2`` -- the published ODE data loss (§2).

    ================================================================
    READ THIS BEFORE USING IT.  §4 F1: this loss is wrong for an SDE.
    ================================================================

    Trajectories of an SDE are **random**.  Against a single realisation ``z_true``, the
    minimiser of a per-timestep squared error is the conditional *mean* path, and the only
    way a model with a stochastic term can reduce the variance of its own predictions
    around that mean is to shrink the term producing it.  So this objective pushes
    ``g_phi -> 0`` and simultaneously forces ``f_theta`` to absorb the realised noise as if
    it were signal: the fitted drift bends toward whatever excursion this particular
    Brownian path happened to take.  The model that wins is a Neural ODE.  The failure is
    silent -- the loss goes down the whole time -- and the diagnostic that catches it is
    ``MPINeuralSDE.g_phi_norm()`` logged per epoch (§4 F2).

    **Admissible only under common random numbers.**  If the *same* Brownian path drives
    the reference and the model, the map ``W -> z`` is deterministic and pathwise
    comparison is a legitimate strong-error criterion (this is exactly the strong-
    convergence setting of §4 F5, and it is what makes the ``sigma -> 0`` gate meaningful,
    where the noise is zero and CRN is vacuous).  CRN requires synthetic data -- there is
    no Brownian path to share with a real measurement -- and F1 requires that it be
    *declared*.  Hence the mandatory keyword: ``PathwiseMSE(crn=True)`` is a statement, on
    the record and greppable, that the caller has arranged a shared
    :class:`torchsde.BrownianInterval`.  ``crn=False`` raises rather than warns, because a
    warning in a training loop is a line of scrollback nobody reads.

    Passing ``crn=True`` without actually sharing the path is the §9 "CRN leakage" attack
    and cannot be checked from inside this object -- see ``core.seeding`` for the
    ``halfway_tree`` hazard that makes a shared ``BrownianInterval`` stop being shared when
    two runs query it on different time grids.

    Weighting: single-term loss, so ``__call__`` and :meth:`terms` return the same number;
    the composite objective applies ``lambda`` from :class:`~mpinde.core.config.SDEConfig`.
    Applying a weight here as well would double-count it.
    """

    name = "data_pathwise_mse"

    def __init__(self, *, crn: bool) -> None:
        if not crn:
            raise ValueError(
                "PathwiseMSE requires common random numbers (§4 F1): against an "
                "independent noise realisation it drives g_phi -> 0 and makes the drift "
                "absorb the noise. Share one BrownianInterval between reference and model "
                "and pass crn=True, or use a distributional data loss "
                "(pseudo-likelihood / sig-kernel score / MMD / Sinkhorn)."
            )
        self.crn = crn
        self._last: Tensor | None = None

    def __call__(self, pred: Tensor, true: Tensor) -> Tensor:
        """Args: ``pred``, ``true`` both ``(T, B, D)`` (Convention 1).  Returns a 0-d tensor."""
        if pred.shape != true.shape:
            raise ValueError(
                f"shape mismatch: pred {tuple(pred.shape)} vs true {tuple(true.shape)}"
            )
        loss = F.mse_loss(pred, true)
        self._last = loss
        return loss

    def terms(self) -> Mapping[str, Tensor]:
        if self._last is None:
            raise RuntimeError("terms() called before __call__")
        return {"data": self._last}


class EulerMaruyamaNLL:
    r"""``L_data = mean_k [-log N(z_{k+1}; z_k + f_theta(z_k) dt, g_phi(z_k) g_phi(z_k)^T dt)]``.

    F1's first admissible replacement for :class:`PathwiseMSE` (approach family A route A1).
    The Euler-Maruyama transition pseudo-likelihood: over one observation interval ``dt`` the
    Ito model ``dz = f dt + g dW`` gives

    .. math::

        z_{k+1}\mid z_k \sim \mathcal N\big(z_k + f_\theta(z_k)\,\Delta,\;
        g_\phi(z_k)g_\phi(z_k)^\top\Delta\big),

    and this loss is the mean of the resulting negative log densities, **per transition**
    (module docstring, "reduction convention").

    ===========================================================================
    IT SCORES OBSERVED TRANSITIONS.  IT TAKES NO MODEL ROLLOUT.
    ===========================================================================

    The signature is ``(drift, diffusion, traj)`` and not ``(pred, true)``: passing the
    model's own rollout would make the criterion self-referential -- the model's drift would
    be explaining its own increments -- with a trivial minimiser.  ``traj`` is the *observed*
    trajectory and nothing else.  Two consequences worth stating:

    * a ``NeuralSDE`` run whose only rollout consumer was ``L_data`` no longer needs one at
      all; ``sde/train.py::_terms`` skips it, and the saving is measured there.
    * the term contributes **zero** Brownian gradient variance, because it draws no Brownian
      increments (§4 F6: *"gradient variance, not bias, is what kills Neural SDE training"*).

    ===========================================================================
    THE O(dt) BIAS -- READ THIS BEFORE REPORTING A RECOVERED SIGMA.
    ===========================================================================

    The population optimum is **exact** (no ``o(Delta)``): reparameterising in the precision
    ``Omega = (G Delta)^-1`` makes the criterion ``1/2 [tr(Omega S) - log det Omega]``,
    strictly convex with the unique stationary point ``Omega = S^-1``.  Hence

    .. math::

        \hat G(z) = \frac{\operatorname{Cov}(\Delta z\mid z)}{\Delta}
                    + \Delta\,\delta f\,\delta f^\top ,\qquad
        \delta f = f_\theta(z) - \frac{\mathbb E[\Delta z\mid z]}{\Delta},

    and with the conditional-moment expansion (Ito generator ``L = f.grad + 1/2 G : grad^2``,
    ``J = df/dz``) the leading bias of the recovered covariance rate is

    .. math::

        \hat G - G = \frac{\Delta}{2}\big[JG + GJ^\top + \mathcal L G\big]
                     + \frac{\Delta^3}{4}(\mathcal L f)(\mathcal L f)^\top + O(\Delta^2).

    **The sign is system-specific and the magnitude is not small.**  The historical "+52% at
    dt = 0.1" recorded for Lotka-Volterra is the ``Delta^3 (Lf)(Lf)^T`` term amplified by LV's
    spikes plus a misspecified drift; on a stable linear system the first term dominates and
    the sign is **negative**.  Cite the formula, never the percentage.

    On Tier-0 OU everything closes: ``Ghat = Q(Delta)/Delta``, ``Ahat = (e^{A Delta} - I)/Delta``.
    Scalar ``A = -a``: ``Ghat/G = (1 - e^{-2 a Delta})/(2 a Delta) = 1 - a Delta + O(Delta^2)``.

    **Measured** on ``OrnsteinUhlenbeck.non_normal()`` (``A = [[-1, 2], [0, -3]]``,
    ``G = 0.25 I``) with exact-transition sampling, through this implementation, float64,
    drift **held at the true continuous-time field**, ``N = 200,000`` transitions per rung.
    ``chat`` is the optimal isotropic scale ``tr((G Delta)^-1 S)/D``; with a fixed true drift
    the residual carries the discretisation mismatch ``(e^{A Delta} - I - A Delta) z_0``, so
    the exact target is ``S/Delta = Q(Delta)/Delta + Delta M P M^T`` with
    ``M = A - (e^{A Delta} - I)/Delta``.  The ``Q/Delta`` column is what that target reduces
    to when the mismatch term is dropped, and it is shown because it is the natural thing to
    write down and it is **wrong at coarse Delta**:

    ==========  ============  ============  ============  ==========  ========  =========
    ``Delta``   ``chat``      target        ``Q/Delta``   MC stderr   ``z``     ``z`` vs Q
    ==========  ============  ============  ============  ==========  ========  =========
    0.4         0.654495      0.657210      0.568392      0.001522    -1.78     +56.59
    0.2         0.731050      0.734046      0.718199      0.001683    -1.78      +7.63
    0.1         0.833228      0.836527      0.834127      0.001891    -1.74      -0.48
    0.05        0.906046      0.909550      0.909219      0.002045    -1.71      -1.55
    0.025       0.948820      0.952443      0.952399      0.002139    -1.69      -1.67
    0.01        0.976697      0.980396      0.980393      0.002201    -1.68      -1.68
    ==========  ============  ============  ============  ==========  ========  =========

    Nothing there is fitted.  ``z`` is (measured - target)/stderr; the rungs share one draw,
    so the constant ``-1.7`` is one common fluctuation, not six.  **Read the middle column
    against 1.0**: the recovered diffusion is 35% low at ``Delta = 0.4`` and still 17% low at
    ``Delta = 0.1``, which is this repository's ``dt_obs``.

    **At which ``dt`` does the bias drop below the Monte-Carlo error bar?  At none, on any
    usable budget.**  For OU the residuals from the true conditional mean are exactly iid
    ``N(0, Q)``, so the relative standard error of a diagonal entry of ``S`` is exactly
    ``sqrt(2/N)``.  With a fixed time budget ``T`` and ``N = T/Delta``,

    .. math::

        \frac{|\text{relative bias}|}{\text{relative stderr}}
        = \frac{a\Delta}{\sqrt{2\Delta/T}} = a\sqrt{\Delta T/2},
        \qquad\text{bias dominates} \iff N(a\Delta)^2 > 2 \iff a^2\Delta T > 2 .

    **Measured on the ladder above** -- the crossover sample size ``N_cross`` at which the
    bias equals one standard error, and the ratio at this repository's own per-epoch budget
    (``dt_obs = 0.1``, ``t1 - t0 = 10``, ``mic_batch = 64``, so ``N ~ 6,400``):

    ==========  ==========  =====================  =============  ===============
    ``Delta``   |bias|      ``se`` at N = 6,400    bias / se      ``N_cross``
    ==========  ==========  =====================  =============  ===============
    0.4         0.3455      0.008508               40.6           3.9
    0.2         0.2690      0.009408               28.6           7.8
    0.1         0.1668      0.010571               **15.8**       25.7
    0.05        0.0940      0.011432               8.2            94.8
    0.025       0.0512      0.011957               4.3            349.3
    0.01        0.0233      0.012304               1.9            1784.2
    ==========  ==========  =====================  =============  ===============

    **At ``dt_obs = 0.1`` the bias exceeds the Monte-Carlo error bar from 26 transitions
    onward**, i.e. from a batch of one trajectory.  There is no ``Delta`` in the usable range
    at which a recovered ``sigma`` from this loss is measurement rather than discretisation:
    refining ``Delta`` at fixed ``T`` improves the ratio only as ``sqrt(Delta)``.

    Therefore, as a run-reporting rule (§8.1): **a sigma read off this loss must be quoted
    against ``Q(Delta)/Delta``, not against ``G``, or declared bias-dominated**, and it must
    be reported with ``Delta``, ``T`` and ``||J||``.  A ``Delta``-sweep showing the recovered
    ``sigma`` moving along ``1 - a Delta`` is the method working correctly, not failing.
    Correcting the ``(Delta/2)[JG + GJ^T + LG]`` term from the model itself is approach route
    A2, and it is :class:`LocalLinearizationNLL` below -- which is this loss with the drift
    linearised *inside* the interval rather than frozen at ``z_k``.  Read its docstring before
    treating it as a bias-free replacement: it is exact only where the drift is linear.

    ===========================================================================
    WHAT IS AND IS NOT IDENTIFIED.
    ===========================================================================

    * Only ``g g^T`` is identifiable: ``l(g) == l(g Q)`` for any orthogonal ``Q``, to 8 ULP
      measured.  A recovery metric comparing factors entrywise is measuring the gauge
      (family E routes E3/E4).
    * The recovered ``G`` does **not** inherit the truth's sparsity.  On ``non_normal()`` with
      ``G = 0.25 I`` -- exactly independent per-component noise -- the optimum at
      ``Delta = 0.1`` is ``[[0.229068, 0.018055], [0.018055, 0.187995]]``: the drift's
      non-normality manufactures an ``O(Delta)`` off-diagonal.  A
      :class:`~mpinde.core.nets.DiagonalDiffusion` head structurally cannot represent it, and
      a test asserting "the recovered G is diagonal because the truth is" would be wrong.
    * The gradient is **not** zero at ``(f_true, g_true)`` at finite ``Delta``; it is zero at
      ``(Ahat, Q(Delta)/Delta)``.  Asserting zero-at-truth makes a correct implementation
      fail.
    * ``g_min > 0`` is what keeps the criterion finite: the quadratic form diverges like
      ``g_min^-2`` while the log-det only falls like ``log g_min``.  For
      :class:`~mpinde.core.nets.CholeskyDiffusion` the floor bounds ``det(g g^T)`` but **not**
      ``lambda_min`` -- measured ``L = [[1e-3, 0], [1e3, 1e-3]]`` at ``Delta = 0.05`` gives
      ``lambda_min(Sigma) = 5e-20`` and ``ell = 1e17`` behind a healthy-looking ``||g||_F``.
      Log ``lambda_min(g g^T)`` whenever that head is active.

    Args:
        dt: the **observation** interval of ``traj``, i.e. ``CoreConfig.dt_obs`` -- never the
            solver step ``CoreConfig.dt``.  Passing the solver step to data sampled more
            coarsely biases the estimate by exactly their ratio (10x at the defaults); the
            same trap ``nets.quadratic_variation_init`` documents for the QV estimator.

    Weighting: single-term loss, so ``__call__`` and :meth:`terms` return the same number and
    the composite objective applies its lambda once -- identical contract to
    :class:`PathwiseMSE`.
    """

    name = "data_em_nll"

    def __init__(self, *, dt: float) -> None:
        if not dt > 0.0:
            raise ValueError(f"dt must be > 0 (it is the observation interval), got {dt}")
        self.dt = float(dt)
        self._last: Tensor | None = None

    def __call__(
        self,
        drift: Callable[[Tensor, Tensor], Tensor],
        diffusion: Callable[[Tensor, Tensor], Tensor],
        traj: Tensor,
    ) -> Tensor:
        """Args.

        drift: the learned ``f_theta``, ``(t, z) -> (B, D)`` -- e.g. ``model.drift``.
        diffusion: the learned ``g_phi``, ``(t, z) -> (B, D)`` or ``(B, D, M)``.
        traj: ``(T, B, D)`` **observed** trajectories on the ``dt`` grid (Convention 1).
            Not the model's rollout -- see the class docstring.  Every consecutive pair over
            both ``T`` and ``B`` contributes one transition.

        Returns a 0-d tensor: nats per transition.  Routinely **negative**.
        """
        if traj.ndim != 3:
            raise ValueError(f"traj must be (T, B, D); got shape {tuple(traj.shape)}")
        if traj.shape[0] < 2:
            raise ValueError(f"need >= 2 time points to form a transition, got {traj.shape[0]}")
        d = traj.shape[-1]
        z0 = traj[:-1].reshape(-1, d)
        z1 = traj[1:].reshape(-1, d)
        t0 = torch.zeros((), dtype=z0.dtype, device=z0.device)
        resid = z1 - z0 - drift(t0, z0) * self.dt
        cov = transition_covariance(diffusion(t0, z0), self.dt)
        loss = gaussian_nll(resid, cov).mean()
        self._last = loss
        return loss

    def terms(self) -> Mapping[str, Tensor]:
        if self._last is None:
            raise RuntimeError("terms() called before __call__")
        return {"data": self._last}


class LocalLinearizationNLL:
    r"""``L_data = mean_k [-log N(z_{k+1}; m(Delta), P(Delta))]`` -- approach family A route A2.

    The classical **Ozaki local-linearisation** transition density, and F1's higher-order
    replacement for :class:`EulerMaruyamaNLL`.  Same score, same reduction, same weighting
    contract; the only difference is where ``(m, P)`` come from.  A1 freezes the drift at the
    left endpoint for the whole interval and takes the covariance as ``g g^T Delta``; this
    loss propagates the model's own first two moments *across* the interval,

    .. math::

        \dot m = f_\theta(m),\; m(0) = z_k; \qquad
        \dot P = J P + P J^\top + G,\; P(0) = 0,
        \qquad J = \partial f_\theta/\partial z,\; G = g_\phi g_\phi^\top,

    and scores ``z_{k+1}`` under ``N(m(Delta), P(Delta))``.  That propagation is
    :func:`~mpinde.sde.losses.continuity.lna_moments`, reused verbatim from family C rather
    than reimplemented -- the two terms are then one moment propagator measured once, and a
    ledger row quoting the LNA's discretisation ladder describes both.

    ===========================================================================
    WHAT IT REMOVES, AND WHAT IT DOES NOT.
    ===========================================================================

    A1's own derivation (above) gives the leading bias of its recovered covariance rate as

    .. math::

        \hat G - G = \frac{\Delta}{2}\big[JG + GJ^\top + \mathcal L G\big]
                     + \frac{\Delta^3}{4}(\mathcal L f)(\mathcal L f)^\top + O(\Delta^2),

    and both terms are artefacts of the frozen-endpoint expansion: the first is the Lyapunov
    flow of ``G`` that ``g g^T Delta`` omits, the second the mean truncation that
    ``z_k + f(z_k)Delta`` omits.  Integrating the two moment ODEs is exactly the correction.
    On the OU ladder in :class:`EulerMaruyamaNLL` -- recovered diffusion **17% low in ``G``**
    at ``Delta = 0.1``, which is this repository's ``dt_obs`` -- that bias is what disappears.

    **Measured**, through this implementation, on the same rig that ladder was measured on
    (``OrnsteinUhlenbeck.non_normal()``, exact-transition sampling, float64, drift held at the
    true continuous-time field) at ``Delta = 0.1``, ``sub_dt = 1e-3``, ``N = 20,000``
    transitions -- one draw, both arms.  ``chat`` is the optimal isotropic scale of the
    recovered covariance rate against the true ``G``:

    ==================  ==================  ==========  ==============
    loss                ``chat``            MC stderr   ``z`` vs 1.0
    ==================  ==================  ==========  ==============
    A1 ``em_nll``       0.841303            0.005889    **-26.95**
    A2 ``ozaki``        1.004446            0.006974    **+0.64**
    ==================  ==================  ==========  ==============

    Nothing there is fitted.  A2's own ``O(h)`` term at this ``sub_dt`` is ``0.998221``,
    computed in closed form from the propagated ``P`` against ``Q(Delta)`` -- i.e. a fifth of
    one standard error, which is why the row above is a measurement of the estimator and not
    of the sub-stepping.  The convergence to the exact OU transition NLL is order 1 in ``h``
    with a fitted log-log slope of 0.98 over ``h = Delta/16 ... Delta/256``.

    One consequence to keep in mind when reading a *value*: the Gaussian log score is
    stationary at the true ``(m, P)``, so a relative moment error ``eps`` costs only
    ``O(eps^2)`` nats.  Measured on ``OrnsteinUhlenbeck.reversible()`` at the same ``Delta``,
    A1's loss *value* is within 4.0e-3 nats of the exact transition NLL -- close enough to
    look like agreement -- while its recovered ``G`` is wrong at first order.  **Compare the
    recovered diffusion, never the loss value.**

    **It disappears only as far as the sub-stepping goes.**  ``lna_moments`` integrates both
    ODEs with a fixed step ``h = sub_dt``, and the recursion is ``O(h)``, not exact.  At
    ``n = 1`` sub-step this class *is* :class:`EulerMaruyamaNLL`, bit for bit (the mean update
    is one Euler step and ``Phi @ 0 @ Phi^T + G h`` is ``g g^T Delta``); the residual
    truncation then falls like ``1/n``.  So "A2 removes A1's ``O(Delta)`` bias" is a statement
    about ``Delta/sub_dt``, and a run must quote it.

    **Exact for a linear drift AND a state-independent diffusion, in the ``h -> 0`` limit.**
    ``Q(Delta) = P_inf - e^{A Delta} P_inf e^{A^T Delta}`` solves the same Lyapunov ODE, so on
    §5 Tier 0 the propagated Gaussian *is* the exact OU transition density and the estimator is
    unbiased as ``h -> 0``.  **Tier 0 therefore certifies the algebra and nothing about the
    approximation.**

    **What A2 removes, and what it does not.**  The LNA propagator advances
    ``dP/dt = J P + P J^T + G(m(t))``, which removes A1's ``J G + G J^T`` terms and the
    transport half ``(f . grad) G`` of ``L G``.  The diffusion half survives:

    .. math::  \hat G - G = \frac{\Delta}{4}\, G : \nabla^2 G + O(\Delta^2),

    which is zero **iff** ``G`` is state-independent and non-zero for *any* state-dependent
    ``g`` -- including one with a perfectly linear drift.  Geometric Brownian motion is the
    closed-form counterexample: A2's population optimum tends to
    ``(e^{sigma^2 Delta} - 1) / (sigma^2 Delta) != 1`` as ``sub_dt -> 0``.  So A2 removes A1's
    ``O(Delta)`` diffusion bias for additive noise and *reduces but does not remove* it
    otherwise.  This matters because the CLE propensity cone is maximally state-dependent:
    Tiers 2-4 all live in the regime where the residual above is live.

    **The honest limitation, stated so it is not rediscovered as a surprise.**  ``m`` is the
    *macroscopic* path ``m' = f(m)``.  The exact conditional mean obeys
    ``d E[z]/dt = E[f(z)] = f(m) + 1/2 tr(G grad^2 f) + ...``, and that ``O(sigma^2)``
    curvature term is **omitted**, so ``m != E[z]`` whenever ``f`` is nonlinear -- measured 41
    MC-sigma off at ``span = 0.1`` on §5 Tier 1 (see :func:`lna_moments`).  That omission is a
    *mean* error and reaches the recovered ``G`` only at ``O(Delta^3)``; the ``O(Delta)``
    residual on ``G`` is the ``(Delta/4) G : grad^2 G`` term above, which is a separate
    mechanism.  A2 therefore *reduces* A1's bias; it is **not** an unbiased estimator of
    ``sigma`` on Tiers 2-4 (Tier 1's diffusion is additive, so there it is), and a
    null in an A1-vs-A2 recovery comparison is not evidence that either one is.  The §8.1
    run-reporting rule A1 carries applies unchanged: quote ``Delta``, ``T`` and ``||J||`` with
    any recovered ``sigma``, and here ``sub_dt`` as well.

    Everything :class:`EulerMaruyamaNLL` says about identifiability carries over verbatim,
    because ``lna_moments`` reaches ``g`` only through ``transition_covariance(g, 1.0)``:
    only ``g g^T`` is identified (``l(g) == l(g Q)`` for orthogonal ``Q``), the recovered
    ``G`` does not inherit the truth's sparsity, and the rank-deficiency guard on a
    ``(B, D, M < D)`` head is inherited from the same function.  It likewise scores
    **observed** transitions and takes no model rollout, so it draws no Brownian increments
    and contributes zero gradient variance (§4 F6).

    Cost: ``(D + 1)`` drift evaluations and an ``O(D^3)`` update per sub-step per transition,
    against A1's single drift evaluation -- i.e. ``~n`` times A1, unpriced in
    ``experiments/costing.py``.

    Args:
        dt: the **observation** interval of ``traj`` (``CoreConfig.dt_obs``), the span the
            moments are propagated over.  Never the solver step; see
            :class:`EulerMaruyamaNLL`.
        sub_dt: the propagation step *inside* that interval, i.e. the knob controlling the
            residual ``O(h)`` discretisation above.  **Not** the observation grid, and not a
            second guess at it.  ``CoreConfig.dt`` is the natural choice and what
            ``sde/train.py`` passes; ``None`` means ``dt / 8``.  A value above ``dt`` raises
            rather than silently collapsing to one step, because one step is A1 and an
            objective that silently becomes another registered level is the §8.1 failure.

    Weighting: single-term loss, so ``__call__`` and :meth:`terms` return the same number --
    identical contract to :class:`EulerMaruyamaNLL`.
    """

    name = "data_ozaki"

    def __init__(self, *, dt: float, sub_dt: float | None = None) -> None:
        if not dt > 0.0:
            raise ValueError(f"dt must be > 0 (it is the observation interval), got {dt}")
        sub = dt / _SUB_STEPS_DEFAULT if sub_dt is None else float(sub_dt)
        if not sub > 0.0:
            raise ValueError(f"sub_dt must be > 0 (it is the propagation step), got {sub_dt}")
        if sub > dt:
            raise ValueError(
                f"sub_dt={sub} exceeds the observation interval dt={dt}: the propagation "
                "would take a single step, which is EulerMaruyamaNLL exactly (route A1) "
                "under an A2 config hash. Pass sub_dt <= dt -- CoreConfig.dt is the natural "
                "choice -- or select data_loss='em_nll' deliberately (§8.1)."
            )
        # sub_dt == dt is left constructible on purpose: it is the n = 1 reduction to A1 that
        # test_ozaki_at_one_substep_is_exactly_the_euler_maruyama_loss pins.  It is refused at
        # the *wiring* instead (sde/train.py), where it can only arrive from CoreConfig.dt ==
        # dt_obs -- a legal config that would silently train A1 under an A2 run directory.
        self.dt = float(dt)
        self.sub_dt = sub
        self._last: Tensor | None = None

    def __call__(
        self,
        drift: Callable[[Tensor, Tensor], Tensor],
        diffusion: Callable[[Tensor, Tensor], Tensor],
        traj: Tensor,
    ) -> Tensor:
        """Args: as :class:`EulerMaruyamaNLL` -- ``traj`` is ``(T, B, D)`` **observed**.

        Returns a 0-d tensor: nats per transition.  Routinely **negative**.
        """
        if traj.ndim != 3:
            raise ValueError(f"traj must be (T, B, D); got shape {tuple(traj.shape)}")
        if traj.shape[0] < 2:
            raise ValueError(f"need >= 2 time points to form a transition, got {traj.shape[0]}")
        # Local import: continuity.py imports gaussian_nll/transition_covariance *from* this
        # module, so a top-level import of lna_moments here is a hard cycle (measured
        # ImportError).  The repo's own idiom for this -- experiments/grid.py:463 does the
        # same to break the losses/experiments cycle -- and it keeps both public APIs intact.
        from mpinde.sde.losses.continuity import lna_moments

        d = traj.shape[-1]
        z0 = traj[:-1].reshape(-1, d)
        z1 = traj[1:].reshape(-1, d)
        mean, cov = lna_moments(drift, diffusion, z0, span=self.dt, dt=self.sub_dt)
        loss = gaussian_nll(z1 - mean, cov).mean()
        self._last = loss
        return loss

    def terms(self) -> Mapping[str, Tensor]:
        if self._last is None:
            raise RuntimeError("terms() called before __call__")
        return {"data": self._last}
