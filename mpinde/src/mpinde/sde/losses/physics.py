r"""Physics anchors: form (i) of five, and both instances of form (ii) -- the §3 novelty.

Paper section: §3 (the target object and where the actual novelty lives), §4 F11 (the
physics anchor has at least five distinct forms), §4 F2 (variance collapse), §2 (the
published symmetric residual).

F11 lists (i) drift residual; (ii) drift-diffusion structural coupling (FDT / CLE);
(iii) Fokker-Planck / generator residual; (iv) martingale residual; (v) stationary-measure
matching.  They are *different methods with different blind spots* and are compared, not
collapsed.  This module implements (i) -- :class:`DriftResidual`, which is the term the
``sigma -> 0`` gate needs because it is the published ODE term verbatim -- and both named
instances of (ii): :class:`FluctuationDissipation` and :class:`CLEConsistency`.

===============================================================================
WHY (ii) IS THE CONTRIBUTION AND (i) CANNOT BE (§3)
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
matrix; the residual is a one-line Frobenius distance.  Applies to §5 Tier 1 (the primary
testbed *is* a gradient system, ``dz = -grad V dt + sigma dW``, i.e. this relation with
``gamma = 1`` and ``k_B T = sigma^2 / 2``) and to Tier 0's reversible OU.

**Chemical Langevin equation** (:class:`CLEConsistency`).  For a reaction network with
stoichiometry ``S`` and propensities ``h(x) >= 0``,

    ``dX = S h(X) dt + sqrt(Omega^{-1} S diag(h(X)) S^T) dW`` ,

so the diffusion is a deterministic function of the propensities that also generate the
drift.  A **hard structural constraint, not a soft prior**, and *state-dependent* -- unlike
FDT it constrains the shape of ``g g^T`` at every point of state space.  §5 Tier 3.

===============================================================================
THE STRUCTURAL ANSWER TO §4 F2 -- THE ARGUMENT THE PAPER TURNS ON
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
  FDT, ``g g^T`` is pinned to ``2 k_B T gamma^{-1}``, a constant the physics supplies:
  ``g_phi -> 0`` is not a low-loss solution to be out-competed, it is at squared distance
  ``||2 k_B T gamma^{-1}||_F^2`` from feasible, and there is no weight whose value decides
  the outcome because there is no contest.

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

That is still the right shape of argument for the headline -- the anchor changes what the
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

__all__ = ["CLEConsistency", "DriftResidual", "FluctuationDissipation"]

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


def _covariance(g: Tensor) -> Tensor:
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
    """

    name = "phys_drift_residual"

    def __init__(
        self,
        f_phys: Callable[[Tensor, Tensor], Tensor],
        *,
        n_sample: int | None = _DEFAULT_N_SAMPLE,
        generator: torch.Generator | None = None,
    ) -> None:
        if n_sample is not None and n_sample < 1:
            raise ValueError(f"n_sample must be >= 1 or None, got {n_sample}")
        self.f_phys = f_phys
        self.n_sample = n_sample
        self.generator = generator
        self._terms: dict[str, Tensor] = {}

    def _residual(self, drift: Callable[[Tensor, Tensor], Tensor], states: Tensor) -> Tensor:
        flat = _subsample(states, self.n_sample, self.generator)
        t0 = torch.zeros((), dtype=flat.dtype, device=flat.device)
        with torch.no_grad():
            target = self.f_phys(t0, flat)
        return F.mse_loss(drift(t0, flat), target)

    def __call__(
        self,
        drift: Callable[[Tensor, Tensor], Tensor],
        pred_states: Tensor,
        true_states: Tensor,
    ) -> Tensor:
        """Args.

        drift: the learned field, ``(t, z) -> (B, D)`` -- e.g. ``model.drift``.
        pred_states: ``(..., D)`` states from the model's rollout; any leading shape, they
            are flattened into a point cloud.  Must carry grad for the term to train.
        true_states: ``(..., D)`` states from the reference trajectory.

        Returns a 0-d tensor: the symmetric average of the two residuals.
        """
        r_pred = self._residual(drift, pred_states)
        r_true = self._residual(drift, true_states)
        self._terms = {"phys_pred": r_pred, "phys_true": r_true}
        return 0.5 * (r_pred + r_true)

    def terms(self) -> Mapping[str, Tensor]:
        if not self._terms:
            raise RuntimeError("terms() called before __call__")
        return self._terms


# ---------------------------------------------------------------------------
# F11 (ii) -- the drift-diffusion structural coupling.  The §3 novelty.
# ---------------------------------------------------------------------------


class FluctuationDissipation:
    r"""``L = <|| g_phi g_phi^T - 2 k_B T gamma^{-1} ||_F^2>`` -- F11 (ii), the FDT instance.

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

    Knowing ``T`` and ``gamma`` therefore **fixes ``g`` outright**, and the residual is the
    squared Frobenius distance of the learned covariance rate from that constant.  The
    collocation states are still needed and still symmetric (see :class:`DriftResidual`)
    because ``g_phi`` is state-*dependent* by construction even when its target is not: the
    constraint is "constant everywhere", so it must be evaluated everywhere the model goes.

    **§4 F2 -- this is the strong instance, and the measurement says so.**  ``g_phi -> 0`` is
    not merely penalised: it sits at squared distance ``||D_ein||_F^2`` from feasible, a
    number the physics supplies, with no weight to tune and no floor to invent.  Unlike
    :class:`CLEConsistency` the penalty is quadratic in the shrinkage from the *first
    percent*, so there is no slack region in which the noise can quietly shrink.  Measured
    2026-07-27 on §5 Tier 1 (``D = 2``, ``sigma = 0.5``, so ``k_B T = 0.125``,
    ``D_ein = 0.25 I``, ``||D_ein||_F^2 = 0.125``), with a diagonal head driven to a constant
    ``g``::

        g = sigma        residual 0.0        (exactly, in float64)
        g = 0.9 sigma    residual 4.5125e-3
        g = 0.5 sigma    residual 7.0313e-2
        g = 0.1 sigma    residual 1.2251e-1
        g = g_min        residual 1.2500e-1  == ||D_ein||_F^2, the maximum

    Compare the CLE numbers in :class:`CLEConsistency`: there, shrinking to 0.5 of the truth
    is at machine zero.  If the ablation grid (§6) finds the coupling head carrying the
    result, it matters *which* coupling -- these two are not interchangeable evidence.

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

        #: ``2 k_B T gamma^{-1}``, the exact target for ``g_phi g_phi^T``.  A buffer-free
        #: plain tensor: this object is not an ``nn.Module`` (it holds no parameters), so it
        #: is moved to the states' device lazily on first use instead.
        self.target = 2.0 * k_b * temperature * mobility
        self.n_sample = n_sample
        self.generator = generator
        self._terms: dict[str, Tensor] = {}

    def _residual(self, diffusion: Callable[[Tensor, Tensor], Tensor], states: Tensor) -> Tensor:
        flat = _subsample(states, self.n_sample, self.generator)
        t0 = torch.zeros((), dtype=flat.dtype, device=flat.device)
        cov = _covariance(diffusion(t0, flat))
        if cov.shape[-1] != self.target.shape[-1]:
            raise ValueError(
                f"g_phi g_phi^T is {tuple(cov.shape[-2:])} but the FDT target is "
                f"{tuple(self.target.shape)}"
            )
        target = self.target.to(device=cov.device, dtype=cov.dtype)
        # mean over the batch of the *summed* squared entries: a Frobenius norm per state,
        # averaged over collocation points.  Not F.mse_loss, which would additionally divide
        # by D^2 and make the residual's scale depend on the state dimension.
        return (cov - target).pow(2).flatten(start_dim=1).sum(dim=-1).mean()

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
    constraint use :class:`FluctuationDissipation`, whose residual is quadratic in the
    shrinkage from the first percent (measured: ``g = 0.9 sigma`` -> 4.51e-3 against
    ``||target||_F^2 = 0.125``).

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
        cov = _covariance(diffusion(t0, flat))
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
                so the shape is absorbed by :func:`_covariance`.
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
