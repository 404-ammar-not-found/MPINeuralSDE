r"""Loss-term weighting: how the composite objective's ``lambda`` are set and reported.

Spec section: §7 (``core/weighting.py``), §4 F7 (the published weights do not transfer).

===============================================================================
WHY ``lambda_phys = 10`` IS MEANINGLESS IN THE STOCHASTIC STACK
===============================================================================

The published ODE objective (§2) is

.. math::  L = L_{\text{data}} + 10\,L_{\text{phys}} + 1\,L_{\text{cont}} + 10^{-5}\|\theta\|_1

where :math:`L_{\text{data}}` and :math:`L_{\text{phys}}` are **both mean squared errors**,
in units of (state/time)^2 and state^2 respectively.  Their ratio is a pure number, so a
tuned constant transfers between runs of that objective.

In the SDE stack :math:`L_{\text{data}}` is a transition pseudo-negative-log-likelihood
(``SDEConfig.data_loss = "em_nll"``), i.e. **nats** -- and one that contains a
:math:`\log\det(g g^\top \Delta t)` term, so it moves with ``dt_obs`` and with the scale of
``g_phi`` and can be *negative*.  A kernel score has yet other units.  Multiplying a
squared-error residual by 10 and adding it to a log-likelihood is a units error, not a
hyperparameter choice: rescaling the state by a factor ``c`` multiplies
:math:`L_{\text{phys}}` by ``c^2`` while shifting the NLL by ``D log c``, so no fixed
constant is even scale-covariant.  Whatever balance ``10`` encoded for the ODE, its
numerical value carries none of it across.

Consequence for the paper: **the effective weights are a reported quantity, not a
hyperparameter table entry.**  Every strategy here exposes :meth:`Weighting.effective`, and
§4 F7 asks for those trajectories to be logged and shown -- an adaptive scheme that silently
drives :math:`\lambda_{\text{phys}} \to 0` has turned MPINeuralSDE back into a plain Neural
SDE while still reporting a physics term.

===============================================================================
CONVENTIONS
===============================================================================

* ``terms`` maps a name to the **unweighted, graph-attached** value of that loss term --
  exactly what :meth:`~mpinde.core.protocols.Loss.terms` returns.  The graph attachment is
  load-bearing: :class:`GradNormBalancer` and :class:`NTKBalancer` differentiate each term
  separately, which detached floats cannot support.
* Every strategy is an :class:`~torch.nn.Module`, including the ones with no parameters, so
  the training loop can write ``Adam([*model.parameters(), *weighting.parameters()])``
  unconditionally.  Only :class:`UncertaintyWeights` contributes parameters.
* Gradient-based strategies return ``lambda`` **detached**.  Wang et al. treat the weights
  as constants of the gradient flow; letting the optimiser differentiate through a
  normalising factor would minimise the loss by shrinking the weight rather than the
  residual.  :class:`UncertaintyWeights` is the deliberate exception -- there the weight
  *is* a parameter, and the ``+ log sigma`` term is what stops it collapsing.
* All strategies return a scalar total that is directly ``.backward()``-able.

References:
    Wang, Teng & Perdikaris (2021), *Understanding and mitigating gradient pathologies in
    physics-informed neural networks*, SIAM J. Sci. Comput. 43(5) -- :class:`GradNormBalancer`.
    Wang, Yu & Perdikaris (2022), *When and why PINNs fail to train: a neural tangent kernel
    perspective*, J. Comput. Phys. 449 -- :class:`NTKBalancer`.
    Kendall, Gal & Cipolla (2018), *Multi-task learning using uncertainty to weigh losses*,
    CVPR -- :class:`UncertaintyWeights`.
    Chen et al. (2018), *GradNorm*, ICML -- the task-balancing idea; not implemented here,
    since its target rate ``(L_i / L_i(0))^alpha`` assumes comparable, positive, decreasing
    losses, which a log-likelihood that can go negative is not.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence

import torch
from torch import Tensor, nn

__all__ = [
    "LAMBDA_CEILING",
    "FixedWeights",
    "GradNormBalancer",
    "NTKBalancer",
    "PinnedTerms",
    "UncertaintyWeights",
    "Weighting",
]

# Denominator floor for every ratio below.  A term whose gradient is exactly zero (a
# physics residual already satisfied, an L1 term at theta = 0) would otherwise produce an
# infinite weight and NaN the next step.  1e-12 is ~float32 eps squared: small enough never
# to bind on a real gradient norm, large enough to keep the ratio finite.
_EPS = 1e-12


def _grad_norm_stats(term: Tensor, params: Sequence[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """``(max|g|, mean|g|, sum g^2)`` of ``d term / d params``, flattened over all params.

    ``allow_unused=True`` and the zero fill are required, not defensive: the drift physics
    residual does not touch the diffusion head's parameters, so its gradient w.r.t. them is
    ``None``.  Treating those as zeros is the correct reading -- that term exerts no force
    on those parameters -- whereas letting torch raise would make the balancer unusable on
    the very two-headed model this repository exists to train.
    """
    grads = torch.autograd.grad(
        term, list(params), retain_graph=True, create_graph=False, allow_unused=True
    )
    flat = torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params, strict=True)
        ]
    )
    absolute = flat.abs()
    return absolute.max(), absolute.mean(), flat.pow(2).sum()


class Weighting(nn.Module, ABC):
    """Base class: combine unweighted loss terms into one scalar and report the weights.

    Subclasses implement :meth:`lambdas`.  :meth:`forward` applies them and caches the
    result for :meth:`effective`.
    """

    #: Display name for repr/logging only; the run config records the strategy separately
    #: (``cfg.sde.weighting``).
    name: str = "weighting"

    def __init__(self, names: Sequence[str]) -> None:
        super().__init__()
        if not names:
            raise ValueError("names must be non-empty")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate term names: {names}")
        self.names: tuple[str, ...] = tuple(names)
        self._effective: dict[str, float] = dict.fromkeys(self.names, float("nan"))

    def _check(self, terms: Mapping[str, Tensor]) -> None:
        missing = set(self.names) - set(terms)
        if missing:
            raise KeyError(
                f"{type(self).__name__} expects terms {self.names}, missing {sorted(missing)}"
            )

    @abstractmethod
    def lambdas(self, terms: Mapping[str, Tensor], params: Sequence[Tensor]) -> dict[str, Tensor]:
        """Current weight per term.  Detached unless the weight is itself a parameter."""

    def forward(
        self,
        terms: Mapping[str, Tensor],
        *,
        params: Iterable[Tensor] = (),
    ) -> Tensor:
        """Weighted total ``sum_i lambda_i L_i``, ready to ``.backward()``.

        Args:
            terms: unweighted, graph-attached loss terms (see the module conventions).
            params: model parameters, needed only by the gradient-based strategies.  Those
                raise if it is empty rather than silently degrading to fixed weights.
        """
        self._check(terms)
        trainable = [p for p in params if p.requires_grad]
        lam = self.lambdas(terms, trainable)
        self._effective = {k: float(v.detach()) for k, v in lam.items()}
        return torch.stack([lam[k] * terms[k] for k in self.names]).sum()

    def effective(self) -> dict[str, float]:
        """Weights actually applied at the last :meth:`forward`, for logging (§4 F7).

        NaN before the first call: "not yet measured" must not be reportable as a number.
        """
        return dict(self._effective)


class FixedWeights(Weighting):
    r"""Constant, hand-set weights: :math:`L = \sum_i \lambda_i L_i`.

    The control condition for every adaptive strategy, and the only honest way to run the
    published ODE recipe (:math:`\lambda_{\text{phys}} = 10, \lambda_{\text{cont}} = 1,
    \lambda_{\text{reg}} = 10^{-5}`) in the ODE stack where those numbers were tuned.  Do
    not carry them into the SDE stack -- see the module docstring for why the constant is
    not merely mistuned there but dimensionally meaningless.
    """

    name = "fixed"

    # Class-level annotation, no assignment: this is how a registered buffer is declared to
    # a type checker (nn.Module.__getattr__ is typed as returning Tensor | Module).
    weight: Tensor

    def __init__(self, weights: Mapping[str, float]) -> None:
        super().__init__(tuple(weights))
        self.register_buffer(
            "weight", torch.tensor([float(weights[k]) for k in self.names], dtype=torch.float32)
        )

    def lambdas(self, terms: Mapping[str, Tensor], params: Sequence[Tensor]) -> dict[str, Tensor]:
        del terms, params
        return {name: self.weight[i] for i, name in enumerate(self.names)}


#: Upper bound on any adaptively-computed ``lambda``.  **Not a tuning knob -- a guard against
#: a divergence that is structural in every ratio-based scheme here.**
#:
#: Both gradient strategies put the term being weighted in the *denominator*
#: (:math:`\lambda_i = \max|\nabla L_{\text{ref}}| / \overline{|\nabla L_i|}` for GradNorm,
#: :math:`\operatorname{tr}K / \operatorname{tr}K_i` for NTK), so a term the model is fitting
#: **well** drives its own weight toward infinity.  The physics residual is exactly such a
#: term: it is a squared residual against a known field, so a model that learns the drift
#: sends it to zero, and the balancer responds by amplifying it without limit.
#:
#: Measured on ``extrap.NeuralSDE+phys`` (Tier 1, seed 0, 300 epochs, 2026-08-19), immediately
#: after the L1 penalty stopped being balanced (see :class:`PinnedTerms`):
#:
#: ======  ===========  ===========  ==========
#: epoch   lambda_phys  data loss    val MSE
#: ======  ===========  ===========  ==========
#: 50      83.9         -1.137       0.0375
#: 150     596.4        -0.946       0.0370
#: 200     **8,717**    **+7.51**    0.0517
#: 299     **53,146**   **+26.66**   0.0561
#: ======  ===========  ===========  ==========
#:
#: The data likelihood is *destroyed* -- it crosses from -1.14 to +26.7 -- while the reported
#: ``best_val_mse`` stays at the value captured near epoch 150, before the blow-up.  A shorter
#: run therefore looks healthy and a longer one is worse, which is the most dangerous shape a
#: defect can take.
#:
#: **This was previously masked.** With ``reg`` in the balancer the L1 collapse kept the
#: weights small enough that the physics residual never became small enough to uncork
#: ``lambda_phys``; the first fix removed that accidental damping and exposed this.  The same
#: degeneracy is already on record for the coupling term at ``lambda_coupling = 1.6e7``,
#: so it is a property of the scheme, not of one term.
#:
#: ``1e3`` is the bound, not an optimum: a term weighted a thousand times the reference is
#: already saturated, and beyond that the balancer is amplifying the noise of a satisfied
#: residual.  :meth:`_GradBasedWeighting.at_ceiling` reports when it binds, because a silent
#: clamp would replace one hidden failure with another.
LAMBDA_CEILING = 1e3


class _GradBasedWeighting(Weighting):
    """Shared machinery for the two strategies that inspect per-term gradients.

    Both recompute ``lambda`` from a backward pass per term, both smooth it with an
    exponential moving average, and both amortise the cost over ``update_every`` steps.
    The EMA is not cosmetic: a per-batch weight ratio is as noisy as the minibatch
    gradients themselves, and feeding that noise straight into the objective makes the
    effective loss surface change every step.
    """

    lam: Tensor  # registered buffer; see FixedWeights.weight for why this annotation exists
    steps: Tensor

    def __init__(
        self,
        names: Sequence[str],
        *,
        alpha: float = 0.1,
        update_every: int = 1,
        init: float = 1.0,
        lam_max: float = LAMBDA_CEILING,
    ) -> None:
        super().__init__(names)
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0,1], got {alpha}")
        if update_every < 1:
            raise ValueError(f"update_every must be >= 1, got {update_every}")
        if lam_max <= 0.0:
            raise ValueError(f"lam_max must be > 0, got {lam_max}")
        self.alpha = alpha
        self.update_every = update_every
        self.lam_max = float(lam_max)
        # Buffers, not plain attributes: they must survive a checkpoint round trip and move
        # with .to(device), or a resumed run silently restarts the weight schedule.
        self.register_buffer("lam", torch.full((len(self.names),), float(init)))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    @abstractmethod
    def _lambda_hat(self, terms: Mapping[str, Tensor], params: Sequence[Tensor]) -> Tensor:
        """Instantaneous weight estimate, shape ``(n_terms,)``, detached."""

    def lambdas(self, terms: Mapping[str, Tensor], params: Sequence[Tensor]) -> dict[str, Tensor]:
        if not params:
            raise ValueError(
                f"{type(self).__name__} needs the model parameters: call it as "
                "weighting(terms, params=model.parameters())"
            )
        if int(self.steps) % self.update_every == 0:
            hat = self._lambda_hat(terms, params)
            # Detached by construction: the weights are constants of the gradient flow, not
            # quantities the optimiser is allowed to minimise the loss by shrinking.
            self.lam.mul_(1.0 - self.alpha).add_(self.alpha * hat.detach())
            # CEILING.  Every ratio here has the *satisfied* term in its denominator, so a
            # term the model is fitting well drives its own weight to infinity: GradNorm's
            # lambda_i = max|grad L_ref| / mean|grad L_i| diverges as mean|grad L_i| -> 0.
            # That is not a hypothetical -- see LAMBDA_CEILING for the measured blow-up.
            self.lam.clamp_(max=self.lam_max)
        self.steps += 1
        return {name: self.lam[i] for i, name in enumerate(self.names)}

    def at_ceiling(self) -> dict[str, bool]:
        """Which weights are sitting on :attr:`lam_max`, for logging.

        A clamp that is never reported is a second silent failure mode replacing the first:
        a term pinned at the ceiling is one the balancer has stopped balancing, and §4 F7
        asks for the *measured* weights precisely so that is visible.
        """
        return {n: bool(self.lam[i] >= self.lam_max) for i, n in enumerate(self.names)}


class GradNormBalancer(_GradBasedWeighting):
    r"""Gradient-norm balancing (Wang, Teng & Perdikaris 2021).

    .. math::

        \hat\lambda_i = \frac{\max_\theta |\nabla_\theta L_{\text{ref}}|}
                             {\overline{|\nabla_\theta L_i|}},
        \qquad
        \lambda_i \leftarrow (1-\alpha)\lambda_i + \alpha\hat\lambda_i,

    with :math:`\lambda_{\text{ref}} \equiv 1`.  The numerator is the **max** and the
    denominator the **mean** of the per-parameter gradient magnitudes, exactly as published:
    the max of the reference term is a proxy for the largest force any parameter feels from
    it, and equalising that against term ``i``'s typical force is what stops a stiff residual
    from dominating every coordinate.  Both are norms of the *unweighted* term gradients.

    This addresses the §4 F7 pathology directly -- gradient imbalance across terms -- and
    nothing else.  It is scale-adaptive but unit-blind: it does not know that one term is a
    log-likelihood, it only equalises the forces.  That is the right kind of blindness here.

    **Cost.**  One extra backward pass per term per update.  ``update_every > 1`` amortises
    it; the EMA already smooths across steps so a stale weight is not a correctness problem.

    Args:
        names: term names; ``names[0]`` is the reference unless ``ref`` says otherwise.
        ref: name of the reference term (weight pinned to 1).
        alpha: EMA rate.  ``1.0`` disables smoothing (used in tests for a closed form).
        update_every: recompute every ``k`` steps.
    """

    name = "gradnorm"

    def __init__(
        self,
        names: Sequence[str],
        *,
        ref: str | None = None,
        alpha: float = 0.1,
        update_every: int = 1,
    ) -> None:
        super().__init__(names, alpha=alpha, update_every=update_every)
        self.ref = ref if ref is not None else self.names[0]
        if self.ref not in self.names:
            raise ValueError(f"ref={self.ref!r} is not among names {self.names}")

    def _lambda_hat(self, terms: Mapping[str, Tensor], params: Sequence[Tensor]) -> Tensor:
        ref_max, _, _ = _grad_norm_stats(terms[self.ref], params)
        out = []
        for name in self.names:
            if name == self.ref:
                out.append(torch.ones_like(ref_max))
                continue
            _, mean_abs, _ = _grad_norm_stats(terms[name], params)
            out.append(ref_max / mean_abs.clamp_min(_EPS))
        return torch.stack(out)


class NTKBalancer(_GradBasedWeighting):
    r"""NTK-trace balancing (Wang, Yu & Perdikaris 2022).

    .. math::  \lambda_i = \frac{\operatorname{tr} K}{\operatorname{tr} K_i},
               \qquad \operatorname{tr} K = \sum_j \operatorname{tr} K_j,

    where :math:`K_i = J_i J_i^\top` is the neural tangent kernel of term ``i``.  The
    published motivation is convergence-rate equalisation rather than force equalisation:
    under gradient flow in the NTK regime each term's residual decays at a rate set by the
    eigenvalues of its own :math:`K_i`, so terms with a small trace are learned last no
    matter how their gradient magnitudes compare.  This is a genuinely different criterion
    from :class:`GradNormBalancer` -- the two are expected to disagree, and comparing them is
    part of the §4 F7 measurement, not redundancy.

    **APPROXIMATION -- read before quoting a number from this.**  The exact
    :math:`\operatorname{tr} K_i = \sum_k \|\nabla_\theta r_i(x_k)\|^2` needs the gradient of
    each *individual* residual :math:`r_i(x_k)`.  The :class:`~mpinde.core.protocols.Loss`
    contract exposes reduced scalars only, so what is computed here is
    :math:`\|\nabla_\theta L_i\|^2` -- the squared norm of the *aggregated* gradient, i.e.
    the trace of the rank-one kernel of the mean residual.  The two agree up to the
    cross-sample interference term :math:`\sum_{k \neq l}\langle \nabla r_i(x_k), \nabla
    r_i(x_l)\rangle`, which is exactly zero only for mutually orthogonal per-sample
    gradients.  Treat this as an NTK-*flavoured* second-moment balancer.

    Args:
        names: term names.
        alpha: EMA rate.  ``1.0`` disables smoothing.
        update_every: recompute every ``k`` steps.
    """

    name = "ntk"

    def _lambda_hat(self, terms: Mapping[str, Tensor], params: Sequence[Tensor]) -> Tensor:
        # NOTE: aggregated-gradient trace, O(n_terms) backward passes. Exact per-sample
        # tr(K_i) needs torch.func.vmap(grad(...)) over unreduced residuals plus a Loss API
        # that exposes them; upgrade there if the two estimates are measured to disagree.
        traces = torch.stack([_grad_norm_stats(terms[n], params)[2] for n in self.names])
        return traces.sum() / traces.clamp_min(_EPS)


class UncertaintyWeights(Weighting):
    r"""Learned homoscedastic-uncertainty weighting (Kendall, Gal & Cipolla 2018).

    With :math:`s_i = \log \sigma_i^2` a free parameter,

    .. math::  L = \sum_i \Big[ \tfrac12 e^{-s_i} L_i + \tfrac12 s_i \Big],
               \qquad \lambda_i = \tfrac12 e^{-s_i}.

    This is the Gaussian likelihood of a multi-task model with per-task observation noise:
    the first term downweights a noisy task, the second is the :math:`\log\sigma` normaliser
    that stops the model from setting every weight to zero.  Unlike the gradient-based
    strategies, the weights are learned jointly by the same optimiser, at the cost of one
    parameter per term and no extra backward pass.

    **Convention note -- when this is the wrong prior.**  The derivation assumes each
    :math:`L_i` is (proportional to) a squared error under Gaussian noise of variance
    :math:`\sigma_i^2`.  For ``SDEConfig.data_loss = "em_nll"`` that assumption is already
    used up: the pseudo-NLL *contains* its own :math:`\log\det g g^\top` normaliser, so
    wrapping it here estimates the noise scale twice, once in :math:`g_\phi` and once in
    :math:`s_{\text{data}}`, and the two are not separately identifiable.  It is the natural
    strategy for MSE-shaped terms (physics residual, continuity) and a modelling error on a
    likelihood term.  Stated because it is exactly the kind of silent double-counting §4 F7
    warns about.

    **Collapse guard.**  A term that can go negative (a log-likelihood can) makes
    :math:`e^{-s}L + s` unbounded below as :math:`s \to -\infty`, so the optimiser can drive
    the objective to :math:`-\infty` without improving anything.  ``s`` is therefore clamped
    to ``[log_var_min, log_var_max]``; the defaults span a :math:`e^{10} \approx 2\times10^4`
    range of weights either side of 1, far wider than any sane balance, so the clamp binds
    only in the pathological regime it exists to catch.  Watch for
    :meth:`Weighting.effective` sitting exactly on a bound -- that is the diagnostic.

    Args:
        names: term names.
        init_log_var: initial ``s_i``.  ``0.0`` starts every weight at ``1/2``.
        log_var_min, log_var_max: clamp bounds (see above).
    """

    name = "uncertainty"

    def __init__(
        self,
        names: Sequence[str],
        *,
        init_log_var: float = 0.0,
        log_var_min: float = -10.0,
        log_var_max: float = 10.0,
    ) -> None:
        super().__init__(names)
        if log_var_min >= log_var_max:
            raise ValueError(f"log_var_min={log_var_min} must be < log_var_max={log_var_max}")
        if not log_var_min <= init_log_var <= log_var_max:
            raise ValueError(f"init_log_var={init_log_var} must lie in the clamp range")
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max
        self.log_var = nn.Parameter(torch.full((len(self.names),), float(init_log_var)))

    def _clamped(self) -> Tensor:
        return self.log_var.clamp(self.log_var_min, self.log_var_max)

    def lambdas(self, terms: Mapping[str, Tensor], params: Sequence[Tensor]) -> dict[str, Tensor]:
        del terms, params
        # NOT detached: unlike the gradient-based strategies, here the weight IS a parameter
        # and must receive gradient -- the log-sigma term below is what keeps it honest.
        half_precision = 0.5 * torch.exp(-self._clamped())
        return {name: half_precision[i] for i, name in enumerate(self.names)}

    def forward(
        self,
        terms: Mapping[str, Tensor],
        *,
        params: Iterable[Tensor] = (),
    ) -> Tensor:
        """``sum_i [ 1/2 e^{-s_i} L_i + 1/2 s_i ]`` -- the weighted sum plus the normaliser."""
        weighted = super().forward(terms, params=params)
        return weighted + 0.5 * self._clamped().sum()


class PinnedTerms(Weighting):
    r"""Wrap an adaptive weighting, holding named terms at **fixed** ``lambda``.

    WHY THIS EXISTS (2026-08-19, measured).  Every adaptive strategy here answers §4 F7: a
    likelihood in nats and a squared residual in state^2 have no scale-free ratio, so a
    hand-set :math:`\lambda_{\text{phys}}` cannot transfer.  **That argument does not apply to
    the L1 penalty.**  ``lambda_reg`` is not a competing objective whose scale must be
    discovered; it is a deliberately tiny coefficient (:math:`10^{-5}`, inherited from the
    published ODE recipe) whose entire purpose is to be negligible against the data term.
    Gradient-balancing it against the data loss *asks the optimiser to make the penalty
    matter as much as the fit*, which is a category error, and it is not a small one.

    Measured on the plain-NeuralSDE baseline (Tier 1, seed 0, 300 epochs, identical
    otherwise):

    ============  ==============  ===================  ==========================
    weighting     best val MSE    ``||theta||_1``      ``lambda_reg``
    ============  ==============  ===================  ==========================
    ``gradnorm``  0.6855          2787 -> 178          0.903 -> 0.090
    **pinned**    **0.0397**      2787 -> 2224         :math:`10^{-5}` throughout
    ============  ==============  ===================  ==========================

    A **17x** difference in the reported metric, and the mechanism is visible in the terms:
    under ``gradnorm`` the data loss *stagnates* (-1.073 -> -1.048 over 300 epochs) while
    :math:`\|\theta\|_1` is driven down -- the network is regularised toward zero and never
    fits.  Pinned, the data loss improves (-1.073 -> -1.200) and the weights survive.

    **THE PRESSURE IS COMMON-MODE, NOT SPECIFIC TO THE CONTROL.**  An earlier version of this
    docstring said the baseline "was not a weaker method, it was a crippled control", implying
    the treatments were unaffected.  That is **wrong**, and the arithmetic says so:
    :math:`\partial\|\theta\|_1/\partial\theta = \operatorname{sign}\theta`, so
    :math:`\overline{|\nabla L_{\text{reg}}|} \equiv 1` *exactly*, independent of
    :math:`\|\theta\|_1` and of which other terms exist.  Hence
    :math:`\lambda_{\text{reg}} = \max|\nabla L_{\text{data}}|` is **bit-identical in every
    cell**.  Measured over the real 1000-epoch runs:

    ==================  ==================  ====================
    cell                ``reg`` 0 -> end    data 0 -> end
    ==================  ==================  ====================
    ``NeuralSDE``       2786.6 -> **0.87**  -1.073 -> -1.052 (flat)
    ``NeuralSDE+MIC``   2786.6 -> 158.5     -1.084 -> -1.194
    ``NeuralSDE+phys``  2786.6 -> 166.8     -1.073 -> -1.111
    ``MPINeuralSDE``    2786.6 -> 170.5     -1.084 -> -1.159
    ==================  ==================  ====================

    Every arm lost ~17x of its weight norm; the baseline's 3100x is the extreme, not the
    exception.  Only the *outcome* differed, because the treatments had other gradients
    holding the weights up.  **No pre-2026-08-19 gradnorm number in any arm survives**, and a
    re-run must cover all four cells rather than only the control.

    The wrapper is deliberately general rather than an ``if name == "reg"`` branch inside
    :func:`~mpinde.sde.train._build_weighting`: which terms are regularisers and which are
    objectives is a property of the *objective*, not of the balancer, and a future penalty
    term (a spectral norm, a monotonicity barrier) belongs on the same footing.

    Args:
        inner: the adaptive weighting, constructed over the terms that *should* be balanced.
        pinned: ``term -> lambda``, held constant.  Must be disjoint from ``inner.names``.

    Raises:
        ValueError: if ``pinned`` overlaps ``inner.names``, or is empty.
    """

    name = "pinned"

    def __init__(self, inner: Weighting, pinned: Mapping[str, float]) -> None:
        if not pinned:
            raise ValueError("pinned must be non-empty; use the inner weighting directly")
        overlap = set(pinned) & set(inner.names)
        if overlap:
            raise ValueError(
                f"terms {sorted(overlap)} are both pinned and adaptively balanced; a term "
                "has one weight or the other, never both"
            )
        super().__init__(tuple(inner.names) + tuple(pinned))
        self.inner = inner
        self._pinned = dict(pinned)

    def lambdas(self, terms: Mapping[str, Tensor], params: Sequence[Tensor]) -> dict[str, Tensor]:
        # The inner balancer sees ONLY its own terms: handing it the pinned ones would put
        # them back into the normalisation it is being kept out of.
        ref = next(iter(terms.values()))
        out: dict[str, Tensor] = dict(
            self.inner.lambdas({k: terms[k] for k in self.inner.names}, params)
        )
        for key, value in self._pinned.items():
            out[key] = torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
        return out

    def forward(self, terms: Mapping[str, Tensor], *, params: Iterable[Tensor] = ()) -> Tensor:
        """Delegate to ``inner.forward``, then add the pinned terms.

        **Not** the inherited ``sum_i lambda_i L_i``.  :class:`UncertaintyWeights` *overrides*
        ``forward`` to add its ``+ 1/2 sum_i s_i`` log-variance normaliser -- the term its own
        docstring identifies as what stops ``s -> -inf`` when a loss term can go negative, and
        ``em_nll`` is routinely negative.  Reconstructing the total from :meth:`lambdas` here
        would silently drop that normaliser and re-introduce the exact unbounded-below
        pathology the class exists to prevent.  Measured on ``L_data=12, L_phys=2, L_reg=4``
        at ``s=2``: reconstructing gives 0.9474 where delegation gives 2.9474.

        So the rule is: a wrapper composes *objectives*, and only the class that owns an
        objective knows how to total it.
        """
        self._check(terms)
        total = self.inner({k: terms[k] for k in self.inner.names}, params=params)
        for key, value in self._pinned.items():
            total = total + value * terms[key]
        self._effective = {**self.inner.effective(), **self._pinned}
        return total
