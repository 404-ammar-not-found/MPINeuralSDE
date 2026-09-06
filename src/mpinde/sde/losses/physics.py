r"""Physics anchors: the drift residual, form (i) of five, and both instances of form (ii).

Spec section: §3 (the target object), §4 F11 (the
physics anchor has at least five distinct forms), §4 F2 (variance collapse), §2 (the
published symmetric residual).

F11 lists (i) drift residual; (ii) drift-diffusion structural coupling (FDT / CLE);
(iii) Fokker-Planck / generator residual; (iv) martingale residual; (v) stationary-measure
matching.  They are *different methods with different blind spots* and are compared, not
collapsed.  This module implements (i) -- :class:`DriftResidual`, which is the term the
``sigma -> 0`` gate needs because it is the published ODE term verbatim -- and both named
instances of (ii): :class:`FluctuationDissipation` and :class:`CLEConsistency`.

**What the paper runs.**  All four cells of the paper's 2x2 use :class:`DriftResidual`
only (``physics_anchor="drift"``, the ``L_phys`` of the paper's method section).
:class:`FluctuationDissipation` and :class:`CLEConsistency` are registered-programme
anchors exercised by no shipped arm; the argument below is why they exist.

===============================================================================
WHAT (ii) CONSTRAINS THAT (i) CANNOT
===============================================================================

In an ODE, "physics-informed" can only constrain the vector field.  :class:`DriftResidual`
constrains ``f_theta`` and says *nothing whatever* about ``g_phi``: a model that has
collapsed to ``g_phi = 0`` scores exactly as well on it as one that has not.  In an SDE
there is a second channel with **no deterministic analogue** -- physics constrains the
noise, and often ties the noise to the drift.  Two instances, both with exact targets:

**Fluctuation-dissipation / Einstein relation** (:class:`FluctuationDissipation`).  For
overdamped Langevin dynamics at temperature ``T`` with friction ``gamma``,

    ``dz = -gamma^{-1} grad U(z) dt + g dW`` ,      ``g g^T = 2 k_B T gamma^{-1}`` ,

so knowing ``T`` (and the mobility) fixes ``g`` outright.  The target is a *constant*
positive-definite matrix, so the residual is the log-determinant (Stein) divergence from it
-- **not** a Frobenius distance, which saturates at ``||target||_F^2`` and therefore prices
total collapse rather than forbidding it (measured in the class).  Applies to §5 Tier 1 (the primary
testbed *is* a gradient system, ``dz = -grad V dt + sigma dW``, i.e. this relation with
``gamma = 1`` and ``k_B T = sigma^2 / 2``) and to Tier 0's reversible OU.

**Chemical Langevin equation** (:class:`CLEConsistency`).  For a reaction network with
stoichiometry ``S`` and propensities ``h(x) >= 0``,

    ``dX = S h(X) dt + sqrt(Omega^{-1} S diag(h(X)) S^T) dW`` ,

so the diffusion is a deterministic function of the propensities that also generate the
drift.  A **hard structural constraint, not a soft prior**, and *state-dependent* -- unlike
FDT it constrains the shape of ``g g^T`` at every point of state space.  §5 Tier 3.

===============================================================================
THE STRUCTURAL ANSWER TO §4 F2 (THE COUPLING RESIDUAL, NOT RUN IN THE PAPER)
===============================================================================

F2 is the method's most likely single point of failure: ``L_cont`` stitches segment ends to
a *point* while the true segment end is a *distribution*, so a pointwise continuity penalty
is a bias term dragging ``g_phi`` toward zero -- silently turning the Neural SDE back into a
Neural ODE, and doing it to the ingredient the method is named after.  Every remedy F2 lists
(LNA transition densities, distributional W2/MMD continuity, bridges, seeded CRN) works by
*removing the bias from the continuity term*.

The coupling residual answers F2 from the other side, and this is the difference worth
stating precisely:

* A collapse *penalty* -- "add a term that punishes small ``E||g_phi||``" -- is a second
  bias fighting the first.  It sets a floor by force, needs its own weight, and the floor is
  a number nobody can derive.  Two opposed biases whose balance is a tuned constant is not a
  constraint, it is a fudge, and the §9 audit ("is the SDE secretly an ODE?") is entitled to
  ask which one won.
* The coupling residual instead **removes the degree of freedom that collapses**.  Under
  FDT, ``g g^T`` is pinned to ``2 k_B T gamma^{-1}``, a constant the physics supplies, and
  the log-determinant divergence from it diverges like ``1/C`` as ``C -> 0``: ``g_phi -> 0``
  is not a low-loss solution to be out-competed, it is an infinite-barrier violation, and no
  weight decides the outcome because there is no contest.  (With a *Frobenius* residual there
  would be: it saturates at ``||2 k_B T gamma^{-1}||_F^2``, a finite price -- 0.125 on Tier 1
  -- that a heavy enough data or continuity term simply pays.  That is why this instance is
  scored in nats and not in squared matrix entries.)

**How much of that survives contact with the CLE -- measured, because the two instances are
not equally strong and the difference matters to §6.**  The CLE constrains ``g g^T`` to the
cone spanned by ``{s_j s_j^T}``, jointly with the drift.  Decomposing that constraint:

* the noise **direction** is pinned hard and everywhere.  Brusselator at ``z = (1, 1.7)``,
  shrinking the off-diagonal ``C_12`` by a relative ``eps``: ``rho^2`` = 7.67e-8 / 7.67e-6 /
  7.67e-4 / 7.67e-2 at ``eps`` = 1e-4 / 1e-3 / 1e-2 / 1e-1 -- exactly quadratic, with no
  dead zone at the truth.
* the noise **magnitude** is bounded only from *below*, and loosely.  Isotropically shrinking
  ``C`` from the truth, the residual stays at machine zero until ``C`` falls to
  **2.5e-3** of the truth at Brusselator ``z = (1, 1.7)`` (a factor of 399), 0.33 at
  ``(0.5, 2.5)``, 0.20 at ``(1.5, 1.0)``; and to **8.3e-3** (121x) at the Schlogl high state,
  8.6e-3 (117x) at the barrier, 2.3e-2 (43x) at the low state.  At a deterministic fixed
  point (``f = 0``) even that bound vanishes and every scale is feasible.

So on Tier 3 the coupling is a guard against *total* variance collapse and against the wrong
noise **geometry**; it is **not** by itself a guard against the model quietly running at a
fifth of the true noise amplitude, and the paper must not claim it is.  The data loss
supplies the magnitude.  FDT has no such gap, because its target is absolute.

That is still the right shape of argument for the coupling -- the anchor changes what the
feasible set *is* rather than what is expensive inside it -- but the honest version is
per-instance, and §6 axis 5 (noise recovery) is where the difference shows up.

Whether the coupling, MIC, or the combination actually carries the result is an empirical
question this module exists to let the ablation grid answer (§6).  If the coupling head does
all the work and MIC contributes nothing, that is still a good paper -- a different one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F  # noqa: N812  (torch's own conventional alias)
from torch import Tensor

from mpinde.systems.sde.chemical_langevin import cle_residual

__all__ = ["CLEConsistency", "DriftResidual", "FluctuationDissipation", "covariance_rate"]

#: Collocation points drawn per set per call, matching the published ODE implementation
#: (§2).  Subsampling keeps the residual's cost independent of the rollout length; the
#: estimator is unbiased for the mean over the set, at the usual 1/sqrt(n) noise.
_DEFAULT_N_SAMPLE = 64


def _subsample(states: Tensor, n_sample: int | None, generator: torch.Generator | None) -> Tensor:
    """Flatten ``(..., D)`` to a point cloud and draw ``n_sample`` of it without replacement.

    Shared by every anchor in this module so that, at a common ``generator``, the drift
    residual and a coupling residual see the **same** collocation points -- which is what
    makes an ablation of one against the other a controlled comparison rather than two runs
    that also differed in where they were evaluated.
    """
    flat = states.reshape(-1, states.shape[-1])
    if flat.shape[0] == 0:
        raise ValueError("empty collocation set")
    if n_sample is not None and n_sample < flat.shape[0]:
        # randperm on CPU regardless of the states' device: a torch.Generator is
        # device-bound, so drawing on the device would make the subsample depend on
        # where the run happens to execute, and a CPU/MPS pair would stop being
        # comparable for reasons unrelated to the model.
        idx = torch.randperm(flat.shape[0], generator=generator)[:n_sample]
        flat = flat[idx.to(flat.device)]
    return flat


def covariance_rate(g: Tensor) -> Tensor:
    """``g g^T``, ``(B, D, D)``, from a head output in either shape convention.

    ``(B, D)`` is ``noise_type="diagonal"`` -- the entries *are* the diagonal of the factor,
    so the covariance rate is ``diag(g_i^2)``.  ``(B, D, M)`` is ``"general"`` (square
    Cholesky or rectangular) and contracts over the ``M`` Brownian channels.

    Every coupling residual here scores ``g g^T`` and never ``g``, because ``g Q`` for any
    orthogonal ``Q`` is the same law: a residual on factors would be measuring the gauge.
    """
    if g.ndim == 2:
        return torch.diag_embed(g * g)
    if g.ndim == 3:
        return g @ g.transpose(-1, -2)
    raise ValueError(f"diffusion output must be (B, D) or (B, D, M), got {tuple(g.shape)}")


class DriftResidual:
    """``L_phys = 1/2 [ MSE(f_theta, f_phys)|_pred + MSE(f_theta, f_phys)|_true ]`` (§2).

    The **symmetric** residual of the published method: the same squared drift discrepancy
    evaluated over two collocation sets and averaged, where the sets are the states the
    model's own rollout visits and the states the truth visits.

    Symmetry is doing real work and is not a cosmetic average.  Evaluated on ``true``
    states alone, the residual is a fixed regression target on a set the model does not
    control -- it never sees the region the model wandered into, which is exactly where a
    wrong field does its damage.  Evaluated on ``pred`` states alone, the model can reduce
    the loss by moving its trajectory to wherever ``f_theta`` already happens to agree with
    ``f_phys``, which is a degenerate solution rather than a fit.  Taking both closes that:
    the model is anchored where it goes *and* where it should have gone.  Under noise the
    argument gets stronger, since stochastic excursions widen the ``pred`` set relative to
    the deterministic case (§4 F10 is the same observation applied to the IC distribution).

    ``f_phys`` is approximate physics, not the answer: it is evaluated under ``no_grad``
    because in this repository it carries no trainable parameters.  A UDE-style
    ``f_phys`` with learnable constants would need that ``no_grad`` removed -- flagged
    because silently detaching a parameter that was supposed to train is invisible at
    runtime.

    ``t`` is passed as ``0`` to both fields: every system in the §5 ladder is autonomous.
    A non-autonomous residual would need the collocation *times* alongside the states, and
    should be a separate class rather than an optional argument.

    Weighting: ``__call__`` returns the symmetric average and :meth:`terms` returns the two
    unweighted halves -- which is the decomposition §4 F7 needs, since the two sets can
    contribute wildly different gradient norms once the ``pred`` set has drifted away from
    the data.  ``lambda_phys`` is applied by the composite objective, from
    :class:`~mpinde.core.config.SDEConfig` (and note F7: the ODE's ``lambda_phys = 10`` does
    not transfer -- against a log-likelihood it is not even dimensionally comparable).

    Args:
        f_phys: known approximate drift, ``(t, z) -> (B, D)``.
        n_sample: collocation points drawn per set per call; ``None`` uses every point.
        generator: seeded ``torch.Generator`` for the subsampling.  ``None`` draws from the
            global RNG, which ``core.seeding.seed_everything`` has seeded; pass one
            explicitly when the residual must be reproducible independently of how much
            randomness the rest of the training step consumed.
        norm_floor: ``c`` weights each state's squared residual by ``1 / (||f_phys|| + c)^2``
            (configs: ``physics_norm="floored"``, ``physics_floor``).
        mask_above: ``a`` drops states with ``||f_phys|| > a`` (``physics_mask *
            wrapper_limit``).  Both ``None`` reproduce the formula above, which is what the
            paper's main cells use.
        support_bandwidth: ``h`` additionally weights each state by ``1 / (rho/max rho + 0.05)``
            with ``rho`` a Gaussian kernel density (bandwidth ``h``) of the data states seen by
            ``__call__`` (configs: ``physics_support``).  Implemented and unused: no shipped run
            sets it.
    """

    name = "phys_drift_residual"

    def __init__(
        self,
        f_phys: Callable[[Tensor, Tensor], Tensor],
        *,
        n_sample: int | None = _DEFAULT_N_SAMPLE,
        generator: torch.Generator | None = None,
        norm_floor: float | None = None,
        mask_above: float | None = None,
        support_bandwidth: float | None = None,
    ) -> None:
        if n_sample is not None and n_sample < 1:
            raise ValueError(f"n_sample must be >= 1 or None, got {n_sample}")
        self.f_phys = f_phys
        self.n_sample = n_sample
        self.generator = generator
        self.norm_floor = norm_floor
        self.mask_above = mask_above
        #: Support-aware weighting: ``1 / (rho(z)/max rho + 0.05)`` with ``rho`` a Gaussian
        #: kernel density of the data states passed to ``__call__`` at this bandwidth.
        self.support_bandwidth = support_bandwidth
        self._support: Tensor | None = None
        self._terms: dict[str, Tensor] = {}

    def _residual(self, drift: Callable[[Tensor, Tensor], Tensor], states: Tensor) -> Tensor:
        flat = _subsample(states, self.n_sample, self.generator)
        t0 = torch.zeros((), dtype=flat.dtype, device=flat.device)
        with torch.no_grad():
            target = self.f_phys(t0, flat)
        if self.norm_floor is None and self.mask_above is None and self._support is None:
            return F.mse_loss(drift(t0, flat), target)
        sq = ((drift(t0, flat) - target) ** 2).mean(dim=-1)  # per-state squared residual
        with torch.no_grad():
            mag = target.norm(dim=-1)
            w = (1.0 / (mag + self.norm_floor) ** 2 if self.norm_floor is not None
                 else torch.ones_like(mag))
            if self.mask_above is not None:
                w = w * (mag <= self.mask_above).to(w.dtype)
            if self._support is not None and self.support_bandwidth:
                d2 = torch.cdist(flat, self._support).pow(2)
                rho = torch.exp(-0.5 * d2 / self.support_bandwidth**2).mean(dim=-1)
                w = w / (rho / rho.max().clamp_min(1e-12) + 0.05)
        denom = w.sum()
        if float(denom) == 0.0:
            return sq.sum() * 0.0
        return (w * sq).sum() / denom

    def __call__(
        self,
        drift: Callable[[Tensor, Tensor], Tensor],
        pred_states: Tensor,
        true_states: Tensor,
        extra_states: Tensor | None = None,
    ) -> Tensor:
        """Args.

        drift: the learned field, ``(t, z) -> (B, D)`` -- e.g. ``model.drift``.
        pred_states: ``(..., D)`` states from the model's rollout; any leading shape, they
            are flattened into a point cloud.  Must carry grad for the term to train.
        true_states: ``(..., D)`` states from the reference trajectory.

        extra_states: optional ``(..., D)`` third collocation set (the extrapolation arm's
            uniform box states); when given the residual is the mean of the three sets.

        Returns a 0-d tensor: the symmetric average of the two residuals (or of three).
        """
        if self.support_bandwidth:
            flat_true = true_states.reshape(-1, true_states.shape[-1]).detach()
            keep = min(flat_true.shape[0], 2048)
            idx = torch.randperm(flat_true.shape[0], generator=self.generator)[:keep]
            self._support = flat_true[idx.to(flat_true.device)]
        r_pred = self._residual(drift, pred_states)
        r_true = self._residual(drift, true_states)
        self._terms = {"phys_pred": r_pred, "phys_true": r_true}
        if extra_states is None:
            return 0.5 * (r_pred + r_true)
        r_extra = self._residual(drift, extra_states)
        self._terms["phys_extra"] = r_extra
        return (r_pred + r_true + r_extra) / 3.0

    def terms(self) -> Mapping[str, Tensor]:
        if not self._terms:
            raise RuntimeError("terms() called before __call__")
        return self._terms


# ---------------------------------------------------------------------------
# F11 (ii) -- the drift-diffusion structural coupling (registered programme; no shipped arm).
# ---------------------------------------------------------------------------


class FluctuationDissipation:
    r"""``L = <D_LD(2 k_B T gamma^{-1} || g_phi g_phi^T)>`` -- F11 (ii), the FDT instance.

    **Which instance this is: fluctuation-dissipation / Einstein.**  For overdamped Langevin
    dynamics in a potential ``U`` at temperature ``T`` with friction tensor ``gamma``,

    .. math::

        dz = -\gamma^{-1} \nabla U(z)\, dt + g\, dW_t ,
        \qquad g g^\top = 2 k_B T \gamma^{-1} =: D_{\mathrm{ein}} .

    The relation is what makes the stationary density the Boltzmann weight
    ``rho_inf ∝ exp(-U / k_B T)``: substituting ``f = -gamma^{-1} grad U`` and
    ``g g^T = 2 k_B T gamma^{-1}`` into the stationary Fokker--Planck equation
    ``0 = -div(f rho) + 1/2 sum_ij d^2_ij ((g g^T)_ij rho)`` makes the probability current
    vanish identically.  Break it and the model still has *a* stationary measure -- just not
    the Boltzmann one, at any temperature.  That is why this residual is a physics
    constraint and not a preference: it is the condition for detailed balance at the stated
    temperature (§6 axis 3b).

    Knowing ``T`` and ``gamma`` therefore **fixes ``g`` outright**.  The residual is the
    log-determinant (Stein / Burg) divergence of the learned covariance rate from that
    constant,

    .. math::

        D_{\mathrm{LD}}(C^* \Vert C_\theta) =
            \operatorname{tr}(C_\theta^{-1} C^*) - \log\det(C_\theta^{-1} C^*) - D ,
        \qquad C^* = D_{\mathrm{ein}},\ C_\theta = g_\phi g_\phi^\top ,

    **not** the squared Frobenius distance.  The collocation states are still needed and
    still symmetric (see :class:`DriftResidual`) because ``g_phi`` is state-*dependent* by
    construction even when its target is not: the constraint is "constant everywhere", so it
    must be evaluated everywhere the model goes.

    ===========================================================================
    WHY LOG-DET AND NOT FROBENIUS.  THE FROBENIUS RESIDUAL IS BOUNDED, AND §4 F2
    IS EXACTLY THE PLACE A BOUNDED PENALTY FAILS.
    ===========================================================================

    Measured 2026-07-29 on §5 Tier 1 (``D = 2``, ``sigma = 0.5``, so ``k_B T = 0.125``,
    ``D_ein = 0.25 I``, ``||D_ein||_F^2 = 0.125``), a constant isotropic ``g``, float64:

    ==========  ========================  =================
    ``g/sigma``  ``||C - C*||_F^2``        ``D_LD(C*||C)``
    ==========  ========================  =================
    1.0         0.000000e+00              0.000000e+00
    0.9         4.512500e-03              4.769374e-02
    0.5         7.031250e-02              3.227411e+00
    0.1         1.225125e-01              1.887897e+02
    0.01        1.249750e-01              1.997958e+04
    0.001       1.249998e-01              1.999970e+06
    ==========  ========================  =================

    **The Frobenius column saturates at ``||C*||_F^2 = 0.125``.**  Total variance collapse
    costs a *bounded* 0.125, which any competing term with enough weight outbids -- and §4 F2
    is precisely the claim that ``L_data`` and ``L_cont`` supply exactly such a term.  An
    earlier version of this docstring argued the opposite ("``g_phi -> 0`` sits at squared
    distance ``||D_ein||_F^2`` from feasible ... there is no contest"); a bounded penalty
    **is** a contest, and the argument was backwards.  ``D_LD`` diverges like ``1/C`` as
    ``C -> 0``, so collapse is an infinite-barrier violation rather than a priced one.

    Three further properties, each of which the Frobenius form lacks and each of which was
    checked rather than assumed:

    * **Exactly zero at the truth**, and only there: ``D_LD`` is strictly convex in
      ``C_theta^{-1}`` with its unique minimum at ``C_theta = C*``.
    * **Affine-invariant.** ``D_LD(A C* A^T || A C_theta A^T) = D_LD(C* || C_theta)`` for
      every invertible ``A`` (SymPy-exact for general ``2 x 2``).  A squared Frobenius
      residual scales by ``k^4`` under ``z -> k z`` while a *drift* residual scales by
      ``k^2``, so a fixed ``lambda_phys`` on the Frobenius form encodes a **unit choice**:
      the same testbed in mM rather than M reweights this term against the drift residual by
      ``10^6``.  Relative Frobenius fixes only the isotropic case -- under
      ``A = diag(1, 10)``, ``C* = I``, ``C_theta = diag(1/2, 1)`` it shifts by ``-9999/80008``
      -- so it is unit-free only if every state component carries the same unit, which is
      false for two chemical species and for a position/velocity pair.
    * **In nats, hence commensurable with the headline data loss.**  At a drift-correct
      model the excess Euler-Maruyama pseudo-NLL over its own optimum is exactly
      ``1/2 D_LD(C*||C_theta)``.  Measured against the shipped
      :func:`~mpinde.sde.losses.data_.gaussian_nll`, ``N = 2e6`` draws, random SPD ``C*``::

          D=2  C_theta=0.5 C*  excess 0.305731 +/- 0.000707  1/2 D_LD 0.306853  z=-1.59
          D=2  C_theta=2.0 C*  excess 0.193708 +/- 0.000353  1/2 D_LD 0.193147  z=+1.59
          D=3  C_theta=0.5 C*  excess 0.460382 +/- 0.000866  1/2 D_LD 0.460279  z=+0.12
          D=3  C_theta=0.1 C*  excess 10.047048 +/- 0.007796 1/2 D_LD 10.046122 z=+0.12

      (One common standardised deviation per ``D``: the per-sample excess is a fixed scalar
      multiple of the same quadratic form, so the four estimates are not independent.)

    Compare the CLE numbers in :class:`CLEConsistency`: there, shrinking to 0.5 of the truth
    is at machine zero, and no reformulation fixes that because the CLE target is a *cone*
    with an empty interior, not a single positive-definite matrix -- there is no ``log det``
    to take.  The choice is per-instance, not a style.  If the ablation grid (§6) finds the
    coupling head carrying the result, it matters *which* coupling -- these two are not
    interchangeable evidence.

    **The degeneracy this instance has instead: misspecification.**  ``D_LD = 0`` iff
    ``C_phi == 2 k_B T gamma^{-1}`` pointwise, so unlike :class:`CLEConsistency` there is no
    slack family of collapsed models at zero residual.  The price is that a wrong ``T`` is a
    wrong answer *with a maximally confident zero residual*: with ``T`` off by ``kappa``, the
    residual is exactly ``0.000e+00`` at ``g = 0.25`` (``kappa = 1/4``) and at ``g = 1.00``
    (``kappa = 4``) against a truth of ``sigma = 0.5`` -- i.e. ``sigma`` recovered 2x low or
    2x high, with nothing in the residual to notice.  The sharper the constraint, the worse a
    misspecified version; §7 Limitations, with these two numbers.

    **Scope, stated so nobody over-claims it.**  The target is a *constant*, so this anchor
    is exact for additive-noise Langevin systems (§5 Tier 0's reversible OU, Tier 1's
    gradient double well) and is **wrong** for multiplicative noise (Tier 2, Tier 3): there
    ``g g^T`` is genuinely state-dependent and no constant target exists.  Use
    :class:`CLEConsistency` on Tier 3.  Applying this one to Tier 2 would not be a weak
    prior, it would be a false one -- the sharper the constraint the worse a misspecified
    version is, which is the general price of F11 (ii) and belongs in §7 Limitations.

    Units: ``k_B`` defaults to ``1``, i.e. temperature is measured in energy units, which is
    the convention every testbed in §5 is written in.  For a §5 Tier 1 double well with
    isotropic ``sigma`` and unit friction the equivalent temperature is
    ``k_B T = sigma^2 / 2``, so ``FluctuationDissipation(temperature=sigma**2 / 2,
    friction=1.0, state_dim=2)`` has target ``sigma^2 I``.

    Args:
        temperature: ``T``.  With ``k_b=1`` this is ``k_B T``, an energy.
        friction: ``gamma``.  A positive scalar (isotropic), or a ``(D, D)`` symmetric
            positive-definite tensor, whose inverse is formed once here.
        state_dim: ``D``.  Required when ``friction`` is a scalar, since nothing else in the
            constructor knows the dimension; ignored (but cross-checked) otherwise.
        k_b: Boltzmann constant in the caller's unit system.  ``1.0`` unless the testbed is
            in physical units, in which case say so in the run notes -- a wrong ``k_b`` is a
            wrong target, and this residual has no way to notice.
        n_sample, generator: as :class:`DriftResidual`.
    """

    name = "phys_fdt_coupling"

    def __init__(
        self,
        temperature: float,
        friction: Tensor | float,
        *,
        state_dim: int | None = None,
        k_b: float = 1.0,
        n_sample: int | None = _DEFAULT_N_SAMPLE,
        generator: torch.Generator | None = None,
    ) -> None:
        if n_sample is not None and n_sample < 1:
            raise ValueError(f"n_sample must be >= 1 or None, got {n_sample}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if k_b <= 0.0:
            raise ValueError(f"k_b must be > 0, got {k_b}")

        if isinstance(friction, Tensor) and friction.ndim == 2:
            if friction.shape[0] != friction.shape[1]:
                raise ValueError(f"friction must be square, got {tuple(friction.shape)}")
            if state_dim is not None and state_dim != friction.shape[0]:
                raise ValueError(
                    f"state_dim={state_dim} contradicts friction {tuple(friction.shape)}"
                )
            mobility = torch.linalg.inv(friction.to(torch.get_default_dtype()))
        else:
            gamma = float(friction)
            if gamma <= 0.0:
                raise ValueError(f"scalar friction must be > 0, got {gamma}")
            if state_dim is None:
                raise ValueError("state_dim is required when friction is a scalar")
            mobility = torch.eye(state_dim, dtype=torch.get_default_dtype()) / gamma

        self.n_sample = n_sample
        self.generator = generator
        self._terms: dict[str, Tensor] = {}
        self._set_target(2.0 * k_b * temperature * mobility)

    def _set_target(self, target: Tensor) -> None:
        """Install ``C* = 2 k_B T gamma^{-1}`` and cache its ``log det``.

        Separated from ``__init__`` so :meth:`from_covariance` can install the target it was
        *given* instead of routing it through ``inv`` twice -- see that method.
        """
        #: The exact target for ``g_phi g_phi^T``.  A buffer-free plain tensor: this object is
        #: not an ``nn.Module`` (it holds no parameters), so it is moved to the states' device
        #: lazily on first use instead.
        self.target = target
        # D_LD needs a positive-definite target; checked once, here, rather than as a
        # RuntimeError out of torch.linalg.cholesky on the first training step.
        try:
            chol = torch.linalg.cholesky(target)
        except RuntimeError as exc:
            raise ValueError(
                f"the FDT target 2 k_B T gamma^-1 = {target!r} is not positive "
                "definite, so the log-determinant divergence is undefined; check `friction`"
            ) from exc
        #: ``log det`` of the target, constant, so the residual costs one Cholesky of the
        #: *model's* covariance and nothing more.
        self._log_det_target = float(2.0 * torch.log(torch.diagonal(chol)).sum())

    @classmethod
    def from_covariance(
        cls,
        cov: Tensor,
        *,
        n_sample: int | None = _DEFAULT_N_SAMPLE,
        generator: torch.Generator | None = None,
    ) -> FluctuationDissipation:
        """Build from the target ``2 k_B T gamma^{-1}`` directly, as a ``(D, D)`` matrix.

        The constructor takes ``(T, gamma)`` because those are the numbers a physicist has;
        this takes their product because that is what a *system* has.  Going the long way
        round -- ``friction=inv(cov)``, which the constructor then inverts again -- puts
        ``O(eps)`` into a target whose entire contract is that ``D_LD`` is **exactly** zero
        at the truth, and a perturbed target is not a rounding error in ``D_LD``, it is a
        bias with a sign.

        ``cov`` must be symmetric positive definite; :meth:`_set_target`'s Cholesky says so if
        it is not.

        Installs ``cov`` itself, un-inverted; pinned by ``tests/test_physics_anchors.py::
        test_from_covariance_installs_the_covariance_itself_and_not_its_inverse``, which
        asserts the *value* of the installed target.
        """
        d = cov.shape[-1]
        # A placeholder (T, gamma) whose only job is to get through __init__'s validation;
        # the real target is installed straight after, un-inverted.
        obj = cls(0.5, 2.0, state_dim=d, k_b=1.0, n_sample=n_sample, generator=generator)
        # No `.to(torch.get_default_dtype())`: the whole point of this classmethod is that the
        # target is installed unperturbed, and under `core.dtype="float64"` that cast is a
        # far larger perturbation than the double inversion it exists to avoid.  Measured
        # 2026-07-29: with the cast, D_LD at the exact truth is 1.28e-07 under the float32
        # default -- three orders above the O(eps) the method's own docstring promises.
        # `_build_coupling` reads the target off a system already moved to `core.dtype`, so
        # the caller's dtype is the correct one by construction.
        obj._set_target(cov)
        return obj

    def _residual(self, diffusion: Callable[[Tensor, Tensor], Tensor], states: Tensor) -> Tensor:
        flat = _subsample(states, self.n_sample, self.generator)
        t0 = torch.zeros((), dtype=flat.dtype, device=flat.device)
        cov = covariance_rate(diffusion(t0, flat))
        if cov.shape[-1] != self.target.shape[-1]:
            raise ValueError(
                f"g_phi g_phi^T is {tuple(cov.shape[-2:])} but the FDT target is "
                f"{tuple(self.target.shape)}"
            )
        target = self.target.to(device=cov.device, dtype=cov.dtype)
        # D_LD(target || cov) = tr(cov^-1 target) - log det(cov^-1 target) - D, per state,
        # averaged over collocation points.  Computed through one Cholesky of cov rather
        # than an explicit inverse: cholesky_solve is backward-stable and the log-determinant
        # comes free off the diagonal, exactly as gaussian_nll does it.  log det target is a
        # constant, cached in __init__.
        #
        # cholesky() raises on a singular cov -- which is the intended behaviour and is the
        # R4 barrier itself: a collapsed or rank-deficient g_phi has *infinite* residual, and
        # a loud failure beats a silent inf forty epochs in (same contract as gaussian_nll).
        chol = torch.linalg.cholesky(cov)
        sol = torch.cholesky_solve(target.expand_as(cov), chol)
        trace = torch.diagonal(sol, dim1=-2, dim2=-1).sum(-1)
        log_det_cov = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
        d = cov.shape[-1]
        return (trace + log_det_cov - self._log_det_target - d).mean()

    def __call__(
        self,
        diffusion: Callable[[Tensor, Tensor], Tensor],
        pred_states: Tensor,
        true_states: Tensor,
    ) -> Tensor:
        """Symmetric FDT residual over the predicted and true collocation sets.

        Args:
            diffusion: the learned ``g_phi``, ``(t, z) -> (B, D)`` or ``(B, D, M)`` -- e.g.
                ``model.diffusion``.  Must carry grad for the term to train.
            pred_states: ``(..., D)`` states from the model's rollout.
            true_states: ``(..., D)`` states from the reference trajectory.

        Returns a 0-d tensor: the symmetric average of the two residuals.

        Note the signature takes **no drift**.  That is the mathematics, not an omission:
        the Einstein relation fixes ``g`` from ``T`` and ``gamma`` alone.  The drift enters
        only through where the rollout goes, i.e. through ``pred_states``.
        """
        r_pred = self._residual(diffusion, pred_states)
        r_true = self._residual(diffusion, true_states)
        self._terms = {"fdt_pred": r_pred, "fdt_true": r_true}
        return 0.5 * (r_pred + r_true)

    def terms(self) -> Mapping[str, Tensor]:
        if not self._terms:
            raise RuntimeError("terms() called before __call__")
        return self._terms


class CLEConsistency:
    r"""``L = <rho^2(f_theta, g_phi g_phi^T)>`` -- F11 (ii), the Chemical Langevin instance.

    **Which instance this is: the CLE drift--diffusion structural coupling.**  For a reaction
    network with stoichiometry ``S`` (``D x R``), propensities ``h(x) >= 0`` and system size
    ``Omega``, the diffusion approximation to the chemical master equation is

    .. math::

        dX = S h(X)\, dt + \sqrt{\Omega^{-1} S \operatorname{diag}\{h(X)\} S^\top}\, dW ,

    so drift and diffusion are two images of the **same** propensity vector.  Nothing is free
    to be fitted independently.  The residual is the feasibility distance of the learned pair
    from that structure,

    .. math::

        \rho^2(f, C) = \min_{h \ge 0}
            \|S h - f\|_2^2 + \|S \operatorname{diag}(h) S^\top - \Omega C\|_F^2 ,
        \qquad C = g_\phi g_\phi^\top ,

    evaluated by :func:`~mpinde.systems.sde.chemical_langevin.cle_residual` and
    differentiated exactly (envelope theorem; see that function).  It is **zero iff** the
    pair is realisable by some non-negative propensity vector and strictly positive
    otherwise -- so it is a constraint, not a bias, which is the property a physics anchor
    has to have and a collapse penalty does not.

    **A feasibility residual, not a function evaluation.**  §3 says "the diffusion is
    determined by the drift"; that is exact only when ``S`` has full column rank, and neither
    §5 Tier 3 preset does (Schlogl ``1 x 4``, Brusselator ``2 x 4``).  For Schlogl, ``h`` and
    ``h + c(1,1,0,0)`` give the same drift and different diffusions for every ``c >= 0``.
    The honest and implementable statement is the one above: ``(f, C)`` is constrained to the
    image of the propensity cone.  See
    :func:`~mpinde.systems.sde.chemical_langevin.diffusion_from_drift` for the full
    derivation and the measured non-uniqueness.

    **What this anchor does and does not see -- measured 2026-07-27, float64, and it is
    weaker than §3's phrasing suggests.**  Achievable covariances span the cone
    ``{sum_j h_j s_j s_j^T : h >= 0}``.  Decompose the constraint into direction and
    magnitude, because they behave completely differently:

    * *Direction / shape* -- pinned hard, everywhere, with no dead zone at the truth.
      Brusselator ``Omega = 200`` at ``z = (1, 1.7)``: shrinking ``C_12`` by a relative
      ``eps`` gives ``rho^2`` = 7.67e-8 / 7.67e-6 / 7.67e-4 / 7.67e-2 for ``eps`` = 1e-4 /
      1e-3 / 1e-2 / 1e-1 (exactly quadratic).  Gross violations: ``C_12 -> 0`` gives
      ``rho^2 = 7.668``, ``C_22 x 4`` gives ``70.47``, isotropic ``I / Omega`` gives
      ``0.6667``, against ``9.2e-30`` at the truth.
    * *Magnitude* -- bounded from **below only**, and loosely.  Isotropic shrinkage of ``C``
      away from the truth leaves ``rho^2`` at machine zero until ``C`` reaches 2.5e-3 of the
      truth at Brusselator ``z = (1, 1.7)`` (a factor of 399), 0.33 at ``(0.5, 2.5)``, 0.20
      at ``(1.5, 1.0)``.  Inflation is not bounded at all.  Scaling the *drift* by 1.5 with
      ``C`` held at the truth also leaves ``rho^2`` at 9.7e-30.

    The reason is structural, not numerical.  For the Brusselator ``s_3 = -s_2`` and
    ``s_4 = -s_1``, so with ``a = h_1 + h_4``, ``b = h_2 + h_3``, ``u = h_1 - h_4``,
    ``v = h_2 - h_3``, the covariance sees only ``(a, b)`` and the drift only ``(u, v)``;
    feasibility is exactly ``|u| <= a`` and ``|v| <= b``.  Those are *inequalities*, and at
    ``Omega = 200`` the true ``|v| / b`` is 0.0025 -- two and a half thousandths of the way
    to the constraint boundary.  **So the CLE anchor is a guard against the wrong noise
    geometry and against total collapse; it is not a guard against a model running at a
    fifth of the true noise amplitude.**  §6 axis 5 must be reported on its own evidence, and
    a near-zero coupling residual is *not* a recovery claim (§9, metric gaming).

    **Schlogl is much the weaker of the two Tier-3 presets for this head, and that is a
    testbed-design consequence, not a caveat.**  With ``D = 1`` the covariance is a scalar,
    so there is **no shape to constrain**: the entire residual reduces to the one inequality
    ``Omega C >= |f|``.  Measured slack before ``rho^2`` leaves zero: 121x at the high state
    ``x = 3.7473`` (``C_true = 4.172``, threshold ``0.0345 = |f| / Omega``), 117x at the
    barrier, 43x at the low state.  Schlogl still gives the coupling *something* to do -- an
    exactly-zero ``g_phi`` is infeasible wherever ``f != 0`` -- but a Tier-3 experiment whose
    point is the drift--diffusion coupling should run the **Brusselator**, where ``D = 2``
    makes the cone 2-dimensional inside the 3-dimensional symmetric space and the shape
    constraint exists at all.

    **§4 F2.**  Structural rather than punitive, with the measured qualification above:
    ``g_phi -> 0`` forces ``C -> 0``, which is feasible only where ``h = 0``, i.e. where the
    drift also vanishes, so an exactly collapsed model sits at a residual the drift pins away
    from zero (Schlogl ``x = 3.7473``: ``rho^2 = 0.2384``; ``x = 0.2141``: ``4.10e-4``;
    Brusselator ``z = (1, 1.7)``: ``9.03e-5``).  No weight decides that.  But the *approach*
    to collapse is unpenalised over the factors quoted above -- for a hard anti-shrinkage
    constraint use :class:`FluctuationDissipation`, whose residual is an infinite barrier at
    ``C -> 0`` (``D_LD`` = 4.77e-2 / 3.23 / 1.89e2 / 2.00e6 at ``g/sigma`` = 0.9 / 0.5 / 0.1 /
    0.001).  **Do not attempt the same repair here.**  The CLE target is a *cone* whose
    extreme rays ``s_j s_j^T`` are rank-1 and whose interior is empty when ``rank S < D``
    (at Brusselator ``(0, 0)``, ``C = diag(1/Omega, 0)`` -- ``cholesky`` raises and float32
    ``eigh`` returns ``lambda_min = -2.19e-5``), so there is no ``log det`` to take.  Nor
    should ``rho^2`` be normalised by ``||f_theta||^2 + ||Omega C_phi||_F^2`` to make it
    scale-free: that denominator is a function of the model's own output, ``rho^2`` grows
    quadratically in the covariance scale for an infeasible shape, and the ratio therefore
    tends to a *constant* under inflation instead of to zero -- a second escape route bought
    for nothing.  ``rho^2`` is already in drift-residual units (both blocks are
    concentration/time; ``_cle_design`` documents why), so it is left unnormalised.

    ===========================================================================
    THE EXACT DEGENERATE MODEL.  ``rho^2 ~= 0`` IS NOT A NOISE-RECOVERY CLAIM.
    ===========================================================================

    The slack above is not anecdotal, it is a named closed-form family: **the propensity-cone
    slack family**, generated by ``h -> h + c (1, 1, 0, 0)`` for Schlogl (drift-invariant,
    covariance-changing, for every ``c >= 0``).  Its lower edge is a fully specified model
    the *model's own drift* defines, needing no knowledge of the truth: for ``D = 1``,
    ``C_deg(x) := |f_theta(x)| / Omega``.  Measured 2026-07-29 over the registered Tier-3 IC
    box ``[0.05, 5.0]``, 65 states, float64::

        rho^2 of the degenerate model over the box   = 2.68e-29     (machine zero)
        C_deg / C_true : min 1.99e-03  median 5.77e-02  max 5.44e-01
        E||g_deg||_F / E||g_true||_F                 = 0.2091
        diffusion_from_drift(cov=None) / C_true, median = 5.77e-02   (the same object)
        rho^2 at 1e6 x C_true                        = 3.21e-15     (machine zero)

    **A model at 21% of the true noise amplitude -- pointwise down to 1/500 of the true
    variance rate -- sits at exactly zero residual with exactly zero gradient**, and
    inflation is unconstrained in the other direction.  So a near-zero coupling residual is a
    *feasibility* statement and must never be reported as recovered noise (§9, metric
    gaming); §6 axis 5 is scored on evidence this anchor never sees.

    ===========================================================================
    SCORED ON ``g g^T``, NEVER ON ``g``; AND SYMMETRIC FOR A STRONGER REASON THAN
    THE DRIFT RESIDUAL'S.
    ===========================================================================

    ``rho^2`` reads only :func:`covariance_rate`'s output, so it is invariant under ``g -> g Q``
    for every orthogonal ``Q`` -- measured ``max|rho^2(g) - rho^2(gQ)| = 2.42e-27`` (float64,
    Schlogl, random ``Q in O(4)``) while the *entrywise* ``||g - gQ||_F^2`` over the same five
    states is ``[0.15, 0.33, 5.14, 0.11, 12.06]``.  That gap is the size of the error a
    factor-scoring residual would invent.  For the Tier-3 rectangular head (``D = 1``,
    ``M = 4``) the gauge group ``O(4)`` is 6-dimensional against 4 head outputs realising a
    1-dimensional identifiable object: **three of the four outputs at every state are pure
    gauge**, constrained by nothing.  ``E||g_phi||_F`` (the mandatory F2 diagnostic) survives
    that only because ``||g||_F^2 = tr(g g^T) = tr C`` is itself gauge-invariant.

    Symmetric evaluation over predicted *and* true collocation states is inherited from
    :class:`DriftResidual`, but here it closes a sharper hole.  At ``f = 0`` the feasibility
    condition is ``0 <= sum_j h_j``: **every** noise scale is feasible.  Measured isotropic
    shrink thresholds -- the factor at which ``rho^2`` leaves zero -- on the Brusselator:
    0.3684 median over a 7x7 IC box, but 4.8e-15 (i.e. no constraint at all, to machine
    precision) at the deterministic fixed point.  A *pred-only* coupling residual therefore
    has a global minimiser that is not a fit: steer the rollout onto the fixed point and the
    anchor stops constraining the noise entirely -- a gradient direction an optimiser will
    find.  The true collocation states come from the reference and the model cannot move
    them, which is what shuts that route.

    ===========================================================================
    WHAT THIS ANCHOR KNOWS (§9 CIRCULARITY), AND WHAT MISSPECIFYING IT COSTS.
    ===========================================================================

    The constructor takes exactly ``S`` and ``Omega`` -- reaction **topology** and system
    size.  It does **not** take ``h``: not the rate constants ``k_1..k_4``, not the rate laws
    (mass-action vs Hill), not the chemostat concentrations.  Contrast the drift residual as
    actually wired: ``sde/train.py`` uses ``f_phys = system`` when none is passed, i.e. the
    **exact generating law**.  On Tier 3 the drift-only arm is circular by construction and
    this one is not, which is the strongest available argument for §3 -- and it is currently a
    *confound rather than a claim*, because pilot rule P3 compares the two.  A meaningful P3
    needs the drift arm on an approximate ``f_phys``, at parity with what this knows.

    Misspecification is **asymmetric**, measured at the truth: adding a spurious ``(+2)``
    column to Schlogl's ``S`` leaves ``rho^2 in [6.2e-32, 1.3e-29]`` (still zero -- the cone
    enlarges, the anchor loses power and never lies), whereas *dropping* a true Brusselator
    column makes the truth infeasible (``rho^2`` up to 1.200 / 15.09 / 19.61 / 2.700 by
    column) and the anchor then pushes *away* from it.  Same for ``Omega``: over-stating it
    by 2x or 10x keeps ``rho^2`` at machine zero (the feasible set is a cone, so only the
    magnitude lower bound moves, by ``1/kappa``), under-stating it by 10x breaks feasibility
    at 2 of 3 states.  **Over-specify freely; never under-specify.**

    **What still has to be learned**, so §3 is not over-read: ``h(x)`` implicitly, through
    ``f_theta = S h`` and ``C_phi = Omega^-1 S diag(h) S^T`` *jointly*; the noise magnitude
    anywhere above the cone's lower edge (43x-121x of freedom on Schlogl, 1.8x-399x on the
    Brusselator by state, unbounded above); and everything at a deterministic fixed point.

    **SPINODE differentiation (family-B watch item).**  The distinction that survives a
    reviewer is not "we also have a diffusion term".  It is that (a) a drift residual is
    ``f``-only and silent on ``g`` by construction -- :class:`DriftResidual`'s own docstring
    records that a ``g_phi = 0`` model scores identically on it; (b) this is a *feasibility
    constraint jointly on* ``(f_theta, C_phi)`` whose zero set is a cone, with ``S`` --
    topology, not rate law -- as its only physics input; (c) it knows strictly less than
    ``f_phys`` does.  And the honest limit, which belongs in the paper before a reviewer finds
    it: the constraint is a set of *inequalities*, the truth is in their interior, and the
    interior is 1.8x-399x wide.

    **Cost, measured 2026-07-27 (1 torch thread, this machine).**  The inner NNLS is a
    per-sample SciPy call: 3.9 us/sample on Schlogl and 4.1 us/sample on the Brusselator, so
    **0.50 / 0.52 ms** for the default ``2 x 64`` collocation points -- about 0.6% of a
    ~92 ms epoch.  It runs on CPU regardless of the model's device (one host round-trip per
    call), so the fraction is worse on an accelerator; raise ``n_sample`` knowingly.

    Args:
        stoichiometry: ``S``, ``(D, R)``.  From a system: ``system.stoichiometry``.
        omega: system size ``Omega``.  From a system: ``float(system.omega)``.
        n_sample, generator: as :class:`DriftResidual`.  Pass the *same* generator as the
            drift residual in an ablation so both anchors score the same points.
    """

    name = "phys_cle_coupling"

    def __init__(
        self,
        stoichiometry: Tensor,
        omega: float,
        *,
        n_sample: int | None = _DEFAULT_N_SAMPLE,
        generator: torch.Generator | None = None,
    ) -> None:
        if n_sample is not None and n_sample < 1:
            raise ValueError(f"n_sample must be >= 1 or None, got {n_sample}")
        if stoichiometry.ndim != 2:
            raise ValueError(f"stoichiometry must be (D, R), got {tuple(stoichiometry.shape)}")
        if omega <= 0.0:
            raise ValueError(f"omega must be > 0, got {omega}")
        self.stoichiometry = stoichiometry
        self.omega = float(omega)
        self.n_sample = n_sample
        self.generator = generator
        self._terms: dict[str, Tensor] = {}

    def _residual(
        self,
        drift: Callable[[Tensor, Tensor], Tensor],
        diffusion: Callable[[Tensor, Tensor], Tensor],
        states: Tensor,
    ) -> Tensor:
        flat = _subsample(states, self.n_sample, self.generator)
        t0 = torch.zeros((), dtype=flat.dtype, device=flat.device)
        cov = covariance_rate(diffusion(t0, flat))
        return cle_residual(self.stoichiometry, drift(t0, flat), cov, self.omega).mean()

    def __call__(
        self,
        drift: Callable[[Tensor, Tensor], Tensor],
        diffusion: Callable[[Tensor, Tensor], Tensor],
        pred_states: Tensor,
        true_states: Tensor,
    ) -> Tensor:
        """Symmetric CLE-consistency residual over the predicted and true collocation sets.

        Args:
            drift: the learned ``f_theta``, ``(t, z) -> (B, D)``.
            diffusion: the learned ``g_phi``, ``(t, z) -> (B, D)`` or ``(B, D, M)``.  ``M``
                need not equal ``D`` and for Tier 3 it should not
                (:class:`~mpinde.core.nets.RectangularDiffusion`); only ``g g^T`` is scored,
                so the shape is absorbed by :func:`covariance_rate`.
            pred_states, true_states: ``(..., D)`` collocation sets, as
                :class:`DriftResidual`.

        Returns a 0-d tensor: the symmetric average of the two residuals.

        Unlike :class:`FluctuationDissipation` this takes **both** fields, because the
        constraint couples them: it is the one physics channel in this repository with no
        deterministic analogue whatsoever.
        """
        r_pred = self._residual(drift, diffusion, pred_states)
        r_true = self._residual(drift, diffusion, true_states)
        self._terms = {"cle_pred": r_pred, "cle_true": r_true}
        return 0.5 * (r_pred + r_true)

    def terms(self) -> Mapping[str, Tensor]:
        if not self._terms:
            raise RuntimeError("terms() called before __call__")
        return self._terms
