r"""Training loop for the four neural SDE methods, and the §4 F2 collapse instrument.

Paper section: §3 (the contribution), §4 F2 (variance collapse -- *"the most likely single
point of failure"*), §4 F3 (quadratic-variation initialisation), §4 F6 (gradient SNR),
§4 F7 (the ODE-tuned lambdas do not transfer), §4 F10 (IC sampling), §8.1 (every number
traces to a run directory).

Mirrors :mod:`mpinde.ode.train` structure for structure -- same five-argument entry point,
same per-epoch fresh-ground-truth curriculum, same MIC rollout shape, same cosine schedule,
same non-finite policy.  That symmetry is what Gate 2 protects: the ``sigma -> 0`` limit is
only a differential test if the two stacks differ in the diffusion and in nothing else.

The four methods are two booleans (the ``Structured`` oracle of §2 is ODE-side and has no
SDE analogue -- there is no known-form diffusion to give it)::

    method            use_phys   use_mic
    NeuralSDE           no         no
    NeuralSDE+phys      yes        no
    NeuralSDE+MIC       no         yes
    MPINeuralSDE        yes        yes      <- the proposal

===============================================================================
THE F2 DIAGNOSTIC IS STRUCTURAL HERE, NOT A CALLER'S RESPONSIBILITY.
===============================================================================

§4 F2: *"Mandatory diagnostic in every run: log ``E||g_phi||`` per epoch.  Monotone decay
toward zero is F2."*  ``RESULTS_LEDGER.md`` calls ``g_norm_trajectory`` mandatory in every
run.  Three things here make that impossible to forget rather than merely documented:

1. :attr:`SDETrainResult.g_norm_trajectory` is a **required** field with no default, so no
   result object exists without one.
2. The append is the **first statement of the epoch body**, ahead of every ``continue``, so
   an epoch cannot be skipped past it; :func:`train` then refuses to return unless the trace
   has exactly one entry per attempted epoch.
3. :func:`train` requires an open :class:`~mpinde.core.ledger.Run` and writes the trace to
   the run directory in a ``finally``, so even a crashed or interrupted run leaves the curve
   on disk (§8.1).

:func:`collapse_verdict` then turns the curve into a verdict, with both of its thresholds
derived rather than tuned -- see its docstring.

===============================================================================
CONVENTION -- ITO, AND WHY THE DATA LOSS IS PATHWISE HERE (§4 F1).
===============================================================================

Everything is Itô (``core.protocols`` Convention 2).  The Wave-0 data loss is
:class:`~mpinde.sde.losses.data_.PathwiseMSE`, which F1 declares inadmissible **except**
under common random numbers.  This loop supplies exactly that: one
:class:`~mpinde.sde.brownian.BrownianSpec` per epoch builds one ``BrownianInterval``, and
the *same object* drives the ground-truth rollout and the model rollout, so the map
``W -> z`` is deterministic on both sides and the comparison is a strong-error criterion
(Kloeden & Platen 1992, §10.2).  ``cfg.sde.crn = False`` therefore does not silently degrade
anything -- ``PathwiseMSE`` raises, which is its designed guard and is not weakened here.

The validation stream is ``cfg.eval.brownian_stream`` and the training stream is
``cfg.sde.brownian_stream``; they are disjoint by construction, so model selection can never
score a path the model trained on (§9 "CRN leakage").

===============================================================================
CONVENTION -- WHAT IS *NOT* IMPLEMENTED, STATED RATHER THAN DEFAULTED.
===============================================================================

``SDEConfig`` defaults to ``data_loss="em_nll"``, ``continuity_loss="lna"``: the §4 F1/F2
repairs, which are Wave 1.  Only the Wave-0 anchors exist (``"pathwise_mse"``,
``"pointwise"``, ``physics_anchor="drift"``), so this module raises
:class:`NotImplementedError` naming the missing module rather than substituting a loss the
config did not ask for.  A silent substitution here would make every ledger row a lie about
which objective produced it.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import torch
from torch import Tensor, nn

from mpinde.core.config import RunConfig
from mpinde.core.ic_samplers import ICSampler, UniformSampler
from mpinde.core.ledger import Run
from mpinde.core.protocols import BaseSystem, DynamicalSystem
from mpinde.core.seeding import SeedContext, seed_everything
from mpinde.core.weighting import (
    FixedWeights,
    GradNormBalancer,
    NTKBalancer,
    UncertaintyWeights,
    Weighting,
)
from mpinde.ode.losses import l1_penalty
from mpinde.sde.brownian import BrownianSpec, noise_id
from mpinde.sde.losses.continuity import PointwiseContinuity
from mpinde.sde.losses.data_ import PathwiseMSE
from mpinde.sde.losses.physics import DriftResidual
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver, gradient_snr

__all__ = [
    "METHODS",
    "CollapseVerdict",
    "SDETrainResult",
    "collapse_verdict",
    "train",
]

#: The four neural methods (``RESULTS_LEDGER.md`` Table-1 ``method`` vocabulary).
#: ``Structured`` is deliberately absent: it is the §2 ODE oracle, and there is no
#: known-functional-form diffusion to give it an SDE counterpart.
METHODS: tuple[str, ...] = ("NeuralSDE", "NeuralSDE+phys", "NeuralSDE+MIC", "MPINeuralSDE")

_USE_PHYS = frozenset({"NeuralSDE+phys", "MPINeuralSDE"})
_USE_MIC = frozenset({"NeuralSDE+MIC", "MPINeuralSDE"})

#: Two-sided 95% normal quantile.  Used as the significance level of both collapse tests;
#: it is a distributional constant, not a tuned threshold.
_Z95 = 1.959963984540054

#: float32 machine epsilon.  Floors the standard error in :func:`collapse_verdict` so that a
#: *numerically constant* trace (a ``zero_diffusion`` Gate-2 run, or a head pinned at its
#: floor) cannot report an arbitrarily significant fall from round-off alone.
_EPS32 = float(torch.finfo(torch.float32).eps)

#: Collocation points the physics residual draws per set per step (its own default).
_PHYS_N_SAMPLE = 64


# ---------------------------------------------------------------------------
# §4 F2 -- the collapse detector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CollapseVerdict:
    r"""Verdict of :func:`collapse_verdict` on one ``E||g_phi||`` curve (§4 F2).

    Attributes:
        collapsed: both tests below fired.
        head, tail: mean of the first / last :attr:`window` epochs.
        window: ``w``, the number of epochs averaged at each end.
        fall: ``head - tail``.
        fall_stderr: standard error of ``fall`` (see :func:`collapse_verdict`).
        rho: Spearman rank correlation of the curve against epoch index.
        rho_stderr: ``1/sqrt(n-1)``, the null standard deviation of ``rho``.
        floor: ``sqrt(D) * g_min``, the value a fully collapsed head reports.
        tail_over_floor: ``tail / floor``.  **1.0 means the head is sitting on its floor.**
        half_lives: :math:`\log_2\frac{H - \varphi}{T - \varphi}` -- how many halvings of
            the excess over the floor the run got through.  ``>= 1`` is the magnitude test.
    """

    collapsed: bool
    head: float
    tail: float
    window: int
    fall: float
    fall_stderr: float
    rho: float
    rho_stderr: float
    floor: float
    tail_over_floor: float
    half_lives: float

    def as_metrics(self) -> dict[str, float | int]:
        """Flat, ledger-loggable form (``Run.log(**verdict.as_metrics())``)."""
        return {
            "f2_collapsed": int(self.collapsed),
            "g_norm_head": self.head,
            "g_norm_tail": self.tail,
            "g_norm_floor": self.floor,
            "g_norm_tail_over_floor": self.tail_over_floor,
            "f2_fall": self.fall,
            "f2_fall_stderr": self.fall_stderr,
            "f2_rho": self.rho,
            "f2_rho_stderr": self.rho_stderr,
            "f2_half_lives": self.half_lives,
        }


def _spearman_rho(x: Tensor) -> float:
    r"""Spearman rank correlation of ``x`` against its own index, ``0.0`` if ``x`` is constant.

    ``rho = corr(rank(x_e), e)``; the index is already its own rank, so only ``x`` needs
    ranking.  Ranks are ``argsort(argsort(.))``, i.e. **ties are broken arbitrarily rather
    than averaged** -- immaterial for a float trace, and the one case where it would matter
    (an exactly constant trace, e.g. a ``zero_diffusion`` Gate-2 run) is short-circuited to
    ``0.0``: a flat curve has no monotone trend by definition, and the naive ranking would
    otherwise return ``+1``.
    """
    if float(x.std(unbiased=True)) == 0.0:
        return 0.0
    n = x.numel()
    idx = torch.arange(n, dtype=torch.float64)
    rank = torch.argsort(torch.argsort(x)).to(torch.float64)
    rank = rank - rank.mean()
    centred_idx = idx - idx.mean()
    return float((rank @ centred_idx) / (rank.norm() * centred_idx.norm()))


def collapse_verdict(
    trace: Sequence[float],
    *,
    floor: float,
    window: int | None = None,
    z: float = _Z95,
) -> CollapseVerdict:
    r"""Decide whether an ``E||g_phi||`` curve shows §4 F2 variance collapse.

    **The criterion.**  Let :math:`a_0,\dots,a_{n-1}` be the per-epoch curve, :math:`w` the
    window, :math:`H` the mean of the first :math:`w` entries, :math:`T` the mean of the last
    :math:`w`, and :math:`\varphi = \sqrt{D}\,g_{\min}` the floor.  The verdict is
    ``collapsed`` iff *all three* of

    .. math::

        \text{(i)}\;\; H - T > z\sqrt{\tfrac{s_H^2 + s_T^2}{w}},
        \qquad
        \text{(ii)}\;\; \rho < -\frac{z}{\sqrt{n-1}},
        \qquad
        \text{(iii)}\;\; T - \varphi \;<\; \tfrac12\,(H - \varphi),

    with :math:`s_H, s_T` the within-window sample standard deviations and :math:`\rho` the
    Spearman rank correlation of the curve against epoch index.  In words: the fall is real
    (i), it is *monotone* rather than one late dip (ii), and it is a fall **toward the
    floor** of at least one half-life (iii).

    **Every threshold is derived, none is tuned.**

    * (i) is a two-sample Welch test at level ``z``.  The curve is evaluated on a *fixed*
      state set (see :func:`train`), so its epoch-to-epoch scatter is the estimator's own
      noise and :math:`\sqrt{s^2/w}` is exactly the standard error of each end's mean.
      ``s`` is floored at one float32 ULP of the curve's scale (``eps32 * H``) so that a
      numerically constant curve cannot manufacture significance out of round-off.
    * (ii) uses the null distribution of Spearman's :math:`\rho` under exchangeability,
      which has mean 0 and variance :math:`1/(n-1)`; :math:`z/\sqrt{n-1}` is the same 95%
      level applied to monotonicity.
    * (iii) is a **half-life**, i.e. the definition of an exponential decay's own timescale
      measured against the run's own length -- not a magnitude picked to match an observed
      number.  It is what separates *collapse* from *drift*: (i) and (ii) alone fire on any
      consistent decline, including a 1% wobble on an almost noiseless curve, and reporting
      that as F2 would be a false positive on nearly every healthy run.  A decay whose
      half-life is longer than the entire run is a trend this run cannot call a collapse;
      :attr:`CollapseVerdict.half_lives` is reported so the reader sees how far it got.

    The distance is measured **from the floor, never from zero**: a collapsed diagonal head
    rests at :math:`\varphi`, so "it stopped at 4.5e-3" with :math:`D=2, g_{\min}=10^{-3}` is
    a fully collapsed model, not a small residual noise level.

    Args:
        trace: the per-epoch curve, ``>= 6`` entries (``w >= 3`` at each end, so each
            window admits a sample variance).
        floor: ``sqrt(D) * g_min`` for the model that produced ``trace``.
        window: ``w``; default ``max(3, n // 10)``, i.e. a tenth of the run at each end.
        z: significance level for tests (i) and (ii), as a normal quantile.

    Returns:
        :class:`CollapseVerdict`.
    """
    if floor <= 0.0:
        raise ValueError(f"floor must be > 0 (it is sqrt(D)*g_min), got {floor}")
    x = torch.as_tensor(list(trace), dtype=torch.float64)
    if x.ndim != 1:
        raise ValueError(f"trace must be 1-D, got shape {tuple(x.shape)}")
    n = int(x.numel())
    w = max(3, n // 10) if window is None else window
    if w < 3:
        raise ValueError(f"window must be >= 3 to estimate a variance, got {w}")
    if n < 2 * w:
        raise ValueError(f"trace of {n} epochs is too short for window={w} at each end")

    head, tail = x[:w], x[-w:]
    h, t = float(head.mean()), float(tail.mean())
    var = float(head.var(unbiased=True) + tail.var(unbiased=True)) / w
    stderr = max(math.sqrt(max(var, 0.0)), _EPS32 * abs(h))
    rho = _spearman_rho(x)
    rho_stderr = 1.0 / math.sqrt(n - 1)

    # Excesses over the floor, each floored at one ULP of the floor: the head cannot go
    # below g_min, so an excess of exactly 0 means "already at the floor" and the ratio
    # below must stay finite rather than divide by zero.
    ulp = _EPS32 * floor
    half_lives = math.log2(max(h - floor, ulp) / max(t - floor, ulp))

    return CollapseVerdict(
        collapsed=bool(
            (h - t > z * stderr) and (rho < -z * rho_stderr) and (half_lives >= 1.0)
        ),
        head=h,
        tail=t,
        window=w,
        fall=h - t,
        fall_stderr=stderr,
        rho=rho,
        rho_stderr=rho_stderr,
        floor=floor,
        tail_over_floor=t / floor,
        half_lives=half_lives,
    )


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class SDETrainResult:
    """Everything a run directory needs from one training run.

    ``g_norm_trajectory`` has **no default**: a result object cannot be constructed without
    the §4 F2 curve, which is the first of the three structural guarantees in the module
    docstring.

    Attributes:
        model: the trained :class:`~mpinde.sde.model.MPINeuralSDE` (final, not best).
        best_state: state dict at the best validation MSE.
        best_val_mse: that MSE.
        g_norm_trajectory: ``E||g_phi||`` entering each epoch, one entry per attempted
            epoch, measured on a **fixed** state set (see :func:`train`).
        g_norm_floor: ``sqrt(D) * g_min`` -- the value a fully collapsed head reports.
        history: per-epoch loss terms, effective lambdas (§4 F7), validation MSE, lr.
        n_nonfinite_skipped: epochs rolled back for a non-finite loss or gradient.
        qv_baseline: the ``g_phi`` baseline installed from realised quadratic variation
            (§4 F3), per component; empty when ``qv_init=False``.
        grad_snr: ``(epoch, snr, signal_norm, noise_norm)`` per measurement (§4 F6).
    """

    model: MPINeuralSDE
    best_state: dict[str, Tensor]
    best_val_mse: float
    g_norm_trajectory: list[float]
    g_norm_floor: float
    history: list[dict[str, float]] = field(default_factory=list)
    n_nonfinite_skipped: int = 0
    qv_baseline: list[float] = field(default_factory=list)
    grad_snr: list[dict[str, float]] = field(default_factory=list)

    def load_best(self) -> MPINeuralSDE:
        """Restore the best-validation checkpoint into :attr:`model` and return it."""
        self.model.load_state_dict(self.best_state)
        return self.model

    def collapse(self, *, window: int | None = None, z: float = _Z95) -> CollapseVerdict:
        """§4 F2 verdict on :attr:`g_norm_trajectory`; see :func:`collapse_verdict`."""
        return collapse_verdict(
            self.g_norm_trajectory, floor=self.g_norm_floor, window=window, z=z
        )


# ---------------------------------------------------------------------------
# Objective assembly
# ---------------------------------------------------------------------------

#: ``cfg.sde.*`` strings this module implements, and the Wave-1 module each missing one
#: belongs in.  Raising with this map beats defaulting: a substituted loss would make the
#: ledger row describe an objective that was never run.
_NOT_IMPLEMENTED = {
    "data_loss": {
        "em_nll": "the Euler-Maruyama transition pseudo-likelihood (§4 F1) -- sde/losses/data_.py",
        "sig_kernel": "the signature-kernel scoring rule (§4 F1) -- sde/losses/data_.py",
        "mmd": "MMD on marginals (§4 F1) -- sde/losses/data_.py",
    },
    "continuity_loss": {
        "lna": "the LNA transition density (§4 F2) -- sde/losses/continuity.py",
        "w2": "distributional segment-end continuity (§4 F2) -- sde/losses/continuity.py",
        "mmd": "distributional segment-end continuity (§4 F2) -- sde/losses/continuity.py",
    },
    "physics_anchor": {
        "drift_diffusion": "the FDT/CLE coupling (§3, §4 F11 ii) -- sde/losses/physics.py",
        "fokker_planck": "the generator residual (§4 F11 iii) -- sde/losses/physics.py",
        "martingale": "the martingale residual (§4 F11 iv) -- sde/losses/physics.py",
        "stationary": "stationary-measure matching (§4 F11 v) -- sde/losses/physics.py",
    },
}

_IMPLEMENTED = {
    "data_loss": ("pathwise_mse",),
    "continuity_loss": ("pointwise",),
    "physics_anchor": ("drift",),
}


def _check_implemented(field_name: str, value: str) -> None:
    if value in _IMPLEMENTED[field_name]:
        return
    planned = _NOT_IMPLEMENTED[field_name].get(value)
    detail = (
        f"{value!r} is planned but not implemented: it is {planned}."
        if planned
        else f"{value!r} is not a known {field_name}."
    )
    raise NotImplementedError(
        f"cfg.sde.{field_name}={value!r}: {detail} Wave 0 implements only "
        f"{_IMPLEMENTED[field_name]}. Set the config field explicitly rather than expecting "
        "a substitute -- a silently swapped objective makes the ledger row wrong (§8.1)."
    )


def _build_weighting(cfg: RunConfig, names: tuple[str, ...]) -> Weighting:
    """The §4 F7 lambda strategy over the *active* terms only.

    ``FixedWeights`` reproduces the published composite ``L = L_data + lambda_phys L_phys +
    lambda_cont L_cont + lambda_reg ||theta||_1`` with ``SDEConfig``'s own lambdas -- **not**
    the ODE's ``lambda_phys = 10``, which F7 shows is not merely mistuned but dimensionally
    meaningless once one term is a likelihood.  The adaptive strategies exist because that
    argument applies to any fixed constant; whichever is used, ``Weighting.effective()`` is
    logged every epoch so the report is of measured weights, not of a config field.
    """
    name = cfg.sde.weighting
    if name == "fixed":
        weights = {
            "data": 1.0,
            "phys": cfg.sde.lambda_phys,
            "cont": cfg.sde.lambda_cont,
            "reg": cfg.sde.lambda_reg,
        }
        return FixedWeights({k: weights[k] for k in names})
    if name == "gradnorm":
        return GradNormBalancer(names, ref="data")
    if name == "ntk":
        return NTKBalancer(names)
    if name == "uncertainty":
        return UncertaintyWeights(names)
    raise ValueError(
        f"cfg.sde.weighting={name!r} must be one of ('fixed', 'gradnorm', 'ntk', "
        "'uncertainty') -- see core/weighting.py"
    )


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def _require_finite(paths: Tensor, what: str, *, solver: SDESolver, ts: Tensor) -> Tensor:
    """Reject a **reference** simulation that diverged, loudly and at the point of use.

    §4 F12: *"a testbed that goes extinct, explodes, or leaves its domain scores every
    method on garbage."*  Two setup rollouts here are one-off and unguarded by the epoch
    loop's rollback -- the validation ground truth and the §4 F3 quadratic-variation batch --
    and a non-finite entry in either poisons the whole run *silently*:

    * ``quadratic_variation_init`` returns ``nan``, and ``DiffusionHead.set_baseline_``
      accepts it, because ``(nan <= g_min)`` is ``False``.  ``g_phi`` is then ``nan`` from
      initialisation and every gradient after it is ``nan``.
    * the F2 measurement states become ``nan``, so ``g_phi_norm`` returns ``nan`` for every
      epoch and the mandatory collapse curve is a column of ``nan`` that no verdict can read.

    Measured: the 2-D double well from ICs on ``[-4, 4]^2`` under Euler-Maruyama at
    ``dt = 0.02`` does exactly this -- its drift is cubic, so a step from ``|x_1 + x_2| ~ 8``
    moves ``~10^4`` state units -- and before this guard the run completed "successfully"
    with a full-length ``nan`` trace and ``f2_collapsed = 0``.
    """
    bad = int((~torch.isfinite(paths)).sum())
    if bad:
        raise ValueError(
            f"{what} is non-finite in {bad}/{paths.numel()} entries: the *reference* "
            f"simulation diverged, before the model was involved at all (§4 F12). Solver "
            f"{solver.name} on t in [{float(ts[0]):g}, {float(ts[-1]):g}]. Either the "
            "solver step is above the system's explicit-scheme stability limit or the IC "
            "box (CoreConfig.ic_low/ic_high) reaches into a region the system leaves. "
            "Nothing downstream of this is meaningful, so it is a hard failure and not a "
            "skipped batch."
        )
    return paths


def _mic_rollout(
    model: MPINeuralSDE,
    solver: SDESolver,
    z0: Tensor,
    ts: Tensor,
    gt: Tensor,
    n_segments: int,
    bm: object,
) -> tuple[Tensor, Tensor, Tensor]:
    """Multiple-shooting rollout.  Returns ``(pred, seg_ends, true_starts)``.

    Identical in shape and in intent to :func:`mpinde.ode.train._mic_rollout` -- ``pred`` is
    reassembled to exactly ``(T, B, D)`` so ``L_data`` is the same expression as in the
    single-shot branch and a MIC run is comparable to a plain one point for point (§8.9).

    Two SDE-specific points:

    * The **same** ``bm`` drives every segment and the ground-truth rollout.  A
      ``BrownianInterval`` is additive over sub-intervals and consistent across query
      schedules within one object, so segment ``k`` sees precisely the increments the
      reference saw on ``[t_k, t_{k+1}]``.  That is what keeps the pathwise data loss
      admissible (§4 F1) and it is why a fresh interval per segment would be wrong.
    * ``seg[-1].detach()`` is *not* used as the next segment's start: segments start from
      the **true** boundary state.  Under noise the model's own endpoint is one draw from a
      distribution, so launching from it would compound sampling error along the chain; the
      true boundary is also what ``L_cont`` scores against, keeping the two consistent.
    """
    seg_len = (ts.numel() - 1) // n_segments
    segments: list[Tensor] = []
    for k in range(n_segments):
        lo = k * seg_len
        start = z0 if k == 0 else gt[lo].detach()
        segments.append(solver.integrate(model, start, ts[lo : lo + seg_len + 1], bm=bm))

    pred = torch.cat([segments[0]] + [s[1:] for s in segments[1:]], dim=0)
    # L_cont target: the TRUE state at the next interface. Never the next segment's start
    # when that start *is* a detached prediction -- mse(x, x.detach()) is identically zero
    # with identically zero gradient and the term vanishes silently (ode/losses.py warning).
    seg_ends = torch.stack([segments[k][-1] for k in range(n_segments - 1)])
    true_starts = torch.stack([gt[(k + 1) * seg_len] for k in range(n_segments - 1)])
    return pred, seg_ends, true_starts


def _terms(
    net: MPINeuralSDE,
    system: BaseSystem,
    solver: SDESolver,
    z0: Tensor,
    ts: Tensor,
    bm: object,
    *,
    use_mic: bool,
    n_segments: int,
    data_loss: PathwiseMSE,
    cont_loss: PointwiseContinuity | None,
    phys_loss: DriftResidual | None,
) -> dict[str, Tensor]:
    """One forward pass: ground truth, model rollout, and every active loss term.

    Shared by the optimiser step and the §4 F6 SNR probe so the two cannot drift apart --
    an SNR measured on a different objective than the one being descended would be a
    number about nothing.
    """
    with torch.no_grad():
        gt = solver.integrate(system, z0, ts, bm=bm)

    if use_mic:
        pred, seg_ends, true_starts = _mic_rollout(net, solver, z0, ts, gt, n_segments, bm)
        cont = None if cont_loss is None else cont_loss(seg_ends, true_starts)
    else:
        pred = solver.integrate(net, z0, ts, bm=bm)
        cont = None

    terms: dict[str, Tensor] = {"data": data_loss(pred, gt)}
    if phys_loss is not None:
        terms["phys"] = phys_loss(net.drift, pred, gt)
    if cont is not None:
        terms["cont"] = cont
    terms["reg"] = l1_penalty(net)
    return terms


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(
    method: str,
    system: BaseSystem,
    cfg: RunConfig,
    *,
    run: Run,
    f_phys: DynamicalSystem | None = None,
    ic_sampler: ICSampler | None = None,
    model: MPINeuralSDE | None = None,
    qv_init: bool = True,
    snr_every: int | None = None,
    snr_samples: int = 8,
    g_norm_points: int = 512,
) -> SDETrainResult:
    """Train one of :data:`METHODS` on a stochastic ``system``.

    Ground truth is simulated fresh every epoch under ``no_grad`` from newly sampled initial
    conditions -- there is no stored dataset.  The IC distribution, not a fixed training set,
    is what supplies state-space coverage (§2's MIC curriculum; §4 F10 for what changes
    about that once the dynamics are stochastic).

    **The run directory is required, not optional.**  ``run`` is a keyword with no default
    because the §4 F2 curve must land on disk in every run (module docstring) and because
    §8.1 makes an unrecorded number unusable.  Open one with
    ``mpinde.core.ledger.open_run(cfg)``; point it at a tmp dir in tests.

    Args:
        method: one of :data:`METHODS`.
        system: the ground-truth **stochastic** system.  A deterministic system is rejected:
            it would make ``L_data`` a pure ODE fit while the model still carried ``g_phi``,
            which is the §4 F1 failure with no way to see it.
        cfg: frozen run config.  ``cfg.core`` supplies architecture, time grid, optimiser
            and MIC settings; ``cfg.sde`` the solver, the objective and the lambdas;
            ``cfg.eval.n_ics`` the validation IC count.
        run: open ledger run; receives ``g_norm_trajectory.json``, ``history.json`` and the
            F2 scalars.
        f_phys: physics prior for ``L_phys``; defaults to ``system`` itself, i.e. the exact
            generating **drift** -- convenient, and the strongest form of the §9 circularity
            attack.  Pass an approximate or misspecified field for any claim that depends on
            the anchor doing real work.
        ic_sampler: any :class:`~mpinde.core.ic_samplers.ICSampler`; ``progress = epoch /
            epochs`` is passed on every draw, so :class:`~mpinde.core.ic_samplers.MICSampler`
            (mixed uniform / log-uniform) and
            :class:`~mpinde.core.ic_samplers.AnnealedSampler` work with no further wiring.
            Defaults to uniform on the config box when ``cfg.core.ic_sampler == "uniform"``;
            any other name must arrive as an object, exactly as in the ODE stack, because
            ``core.ic_samplers`` exposes no name -> sampler factory.
        model: pre-built model; default is ``MPINeuralSDE.from_config(cfg)``.
        qv_init: initialise ``g_phi`` from the realised quadratic variation of one batch of
            true paths (§4 F3).  On by default: it removes one of the two directions in
            which the drift/diffusion identifiability trade-off can fail, at the cost of one
            simulated batch.  The installed baseline is logged, since it differs from the raw
            estimate exactly when a component showed no noise.
        snr_every: measure the §4 F6 gradient SNR every ``k`` epochs; default
            ``max(1, epochs // 10)`` (11 measurements a run, each ``snr_samples`` extra
            rollouts).  ``0`` disables it and records that choice in the history.
        snr_samples: independent gradient draws per SNR measurement (>= 2).
        g_norm_points: size of the fixed state set the F2 curve is measured on.

    Returns:
        :class:`SDETrainResult`.

    Raises:
        RuntimeError: if the F2 curve does not have exactly one entry per attempted epoch.
            That is the structural check of the module docstring and it is deliberately a
            hard failure: a run whose collapse diagnostic is incomplete is not a run.
    """
    if method not in METHODS:
        raise ValueError(f"method={method!r} must be one of {METHODS}")
    if cfg.core.lr_schedule != "cosine":
        raise ValueError(
            f"lr_schedule={cfg.core.lr_schedule!r}: cosine is what the ODE stack uses and "
            "nothing else is implemented; a different schedule here would also break the "
            "matched-optimiser premise of Gate 2"
        )
    if not system.is_stochastic:
        raise ValueError(
            f"{type(system).__name__} is deterministic (diffusion is None). The SDE stack "
            "needs a stochastic reference: against ODE targets L_data is minimised at "
            "g_phi = 0 by construction (§4 F1) and the F2 diagnostic could not distinguish "
            "that from collapse. Use mpinde.ode.train for a deterministic system."
        )
    if snr_samples < 2:
        raise ValueError(f"snr_samples must be >= 2 to estimate a variance, got {snr_samples}")

    core, sde = cfg.core, cfg.sde
    _check_implemented("data_loss", sde.data_loss)
    _check_implemented("physics_anchor", sde.physics_anchor)
    use_phys = method in _USE_PHYS
    use_mic = method in _USE_MIC
    if use_mic:
        _check_implemented("continuity_loss", sde.continuity_loss)
        if not core.n_segments_ok:
            raise ValueError(
                f"MIC needs (n_obs - 1) = {core.n_obs - 1} divisible by "
                f"mic_num_segments = {core.mic_num_segments}; see CoreConfig.n_segments_ok"
            )

    ctx = seed_everything(core.seed, device=core.device)
    device = torch.device(core.device)
    dtype = getattr(torch, core.dtype)

    system = system.to(device=device, dtype=dtype)
    phys: DynamicalSystem = system if f_phys is None else f_phys
    net = MPINeuralSDE.from_config(cfg) if model is None else model
    net = net.to(device=device, dtype=dtype)
    if net.noise_dim != system.noise_dim:
        raise ValueError(
            f"model noise_dim={net.noise_dim} != system noise_dim={system.noise_dim}: one "
            "Brownian path drives both (CRN, §4 F1), so they must be driven by the same "
            "number of channels."
        )

    solver = SDESolver(
        method=sde.solver,
        dt=core.dt,
        adaptive=sde.adaptive,
        rtol=sde.rtol,
        atol=sde.atol,
        levy_area_approximation=sde.levy_area_approximation,
    )

    # linspace, not arange: arange accumulates float drift and can silently return
    # n_obs +/- 1 points, which would then not divide into K segments.
    ts = torch.linspace(core.t0, core.t1, core.n_obs, device=device, dtype=dtype)
    dt_grid = float(ts[1] - ts[0])  # the realised observation interval, for the QV estimator

    data_loss = PathwiseMSE(crn=sde.crn)  # raises unless CRN is declared; this loop supplies it
    cont_loss = PointwiseContinuity() if use_mic else None
    phys_loss = (
        DriftResidual(phys.drift, n_sample=_PHYS_N_SAMPLE, generator=ctx.fork("phys_colloc"))
        if use_phys
        else None
    )
    names = ("data", *(("phys",) if use_phys else ()), *(("cont",) if use_mic else ()), "reg")
    weighting = _build_weighting(cfg, names).to(device=device)

    # `params` is the *model*'s parameters and is what the gradient-based lambda strategies
    # and the F6 SNR probe measure -- deliberately not including the weighting's own
    # parameter, since balancing a term against the force it exerts on its own weight is
    # circular.  `opt_params` is what the optimiser steps, clips and checks for finiteness.
    params = list(net.parameters())
    opt_params = [*params, *weighting.parameters()]
    opt = torch.optim.Adam(opt_params, lr=core.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=core.epochs)

    if ic_sampler is None:
        if core.ic_sampler != "uniform":
            raise ValueError(
                f"ic_sampler={core.ic_sampler!r} cannot be resolved from its name: "
                "core.ic_samplers has no name -> sampler factory. Construct the sampler and "
                "pass ic_sampler=."
            )
        ic_sampler = UniformSampler(core.ic_low, core.ic_high)
    train_gen = ctx.fork("mic_ic")

    def _spec(n_batch: int, stream: str) -> BrownianSpec:
        return BrownianSpec(
            size=(n_batch, system.noise_dim),
            t0=float(ts[0]),
            t1=float(ts[-1]),
            stream=stream,
            dt=None if sde.adaptive else core.dt,
            levy_area_approximation=sde.levy_area_approximation,
            antithetic=sde.antithetic,
        )

    # -- validation set.  Its own forked IC stream and its own Brownian stream, both fixed
    # for the whole run: model selection must score every method and every epoch on the
    # identical realisation (§8.3), and cfg.eval.brownian_stream is disjoint from the
    # training stream so an evaluated path can never be one the model trained on (§9).
    val_ic = (
        UniformSampler(core.ic_low, core.ic_high)
        .sample(cfg.eval.n_ics, generator=ctx.fork("val_ic"))
        .to(device=device, dtype=dtype)
    )
    val_bm = _spec(cfg.eval.n_ics, cfg.eval.brownian_stream).build(ctx, device=device, dtype=dtype)
    with torch.no_grad():
        val_gt = _require_finite(
            solver.integrate(system, val_ic, ts, bm=val_bm),
            "validation ground truth",
            solver=solver,
            ts=ts,
        )

    # -- §4 F3: start g_phi at the data's own realised noise scale.
    qv_baseline: list[float] = []
    if qv_init and not net.zero_diffusion:
        qv_ic = ic_sampler.sample(core.mic_batch, generator=ctx.fork("qv_ic"), progress=0.0).to(
            device=device, dtype=dtype
        )
        qv_bm = _spec(core.mic_batch, f"{sde.brownian_stream}:qv").build(
            ctx, device=device, dtype=dtype
        )
        with torch.no_grad():
            qv_paths = _require_finite(
                solver.integrate(system, qv_ic, ts, bm=qv_bm),
                "quadratic-variation batch",
                solver=solver,
                ts=ts,
            )
        # dt_grid, not core.dt: the estimator wants the *observation* interval of `paths`,
        # and passing the finer solver step would inflate ghat by exactly their ratio.
        qv_baseline = [float(v) for v in net.init_diffusion_from_qv(qv_paths, dt_grid)]

    # -- the fixed state set the F2 curve is measured on.  Fixed, not resampled: g_phi_norm
    # on a fresh IC batch each epoch would fold the IC draw into the curve, and the collapse
    # detector's standard error is precisely the assumption that it does not.  Drawn from
    # the *true* process's own trajectories, i.e. its occupation measure (§4 F10) -- the
    # model's would itself be collapsing, which is the thing being measured.
    flat_states = val_gt.reshape(-1, val_gt.shape[-1])
    take = min(g_norm_points, flat_states.shape[0])
    pick = torch.randperm(flat_states.shape[0], generator=ctx.fork("g_norm_states"))[:take]
    g_norm_states = flat_states[pick.to(flat_states.device)]
    g_norm_floor = math.sqrt(net.state_dim) * net.diff_head.g_min

    result = SDETrainResult(
        model=net,
        best_state=copy.deepcopy(net.state_dict()),
        best_val_mse=math.inf,
        g_norm_trajectory=[],
        g_norm_floor=g_norm_floor,
        qv_baseline=qv_baseline,
    )
    last_good = (copy.deepcopy(net.state_dict()), copy.deepcopy(weighting.state_dict()))
    snr_period = max(1, core.epochs // 10) if snr_every is None else snr_every

    try:
        for epoch in range(core.epochs):
            # ===== §4 F2. FIRST STATEMENT OF THE EPOCH, AHEAD OF EVERY `continue`. =====
            # Entry e is E||g_phi|| of the parameters this epoch is about to update.
            result.g_norm_trajectory.append(net.g_phi_norm(g_norm_states))

            z0 = ic_sampler.sample(
                core.mic_batch, generator=train_gen, progress=epoch / core.epochs
            ).to(device=device, dtype=dtype)
            spec = _spec(core.mic_batch, f"{sde.brownian_stream}:{epoch}")
            bm = spec.build(ctx, device=device, dtype=dtype)

            terms = _terms(
                net,
                system,
                solver,
                z0,
                ts,
                bm,
                use_mic=use_mic,
                n_segments=core.mic_num_segments,
                data_loss=data_loss,
                cont_loss=cont_loss,
                phys_loss=phys_loss,
            )
            total = weighting(terms, params=params)

            finite = bool(torch.isfinite(total))
            if finite:
                opt.zero_grad(set_to_none=True)
                total.backward()
                finite = all(
                    p.grad is None or bool(torch.isfinite(p.grad).all()) for p in opt_params
                )

            if not finite:
                # Roll back rather than step: a single blown path must not destroy a long
                # run, and stepping on a non-finite gradient would poison Adam's moment
                # estimates permanently -- there is no recovery from that within the run.
                net.load_state_dict(last_good[0])
                weighting.load_state_dict(last_good[1])
                opt.zero_grad(set_to_none=True)
                result.n_nonfinite_skipped += 1
                # The schedule advances anyway, so the learning rate stays a function of the
                # epoch index rather than of how many epochs happened to succeed -- two runs
                # of the same config are then on the same lr trajectory even if one hit a
                # blown path. (torch warns when the very first epoch is rejected, because
                # sched.step() then precedes any opt.step(); that is this branch, and the
                # only consequence is that the schedule skips its first value.)
                sched.step()
                continue

            torch.nn.utils.clip_grad_norm_(opt_params, core.grad_clip)
            opt.step()
            sched.step()
            last_good = (copy.deepcopy(net.state_dict()), copy.deepcopy(weighting.state_dict()))

            with torch.no_grad():
                # Same val_bm as val_gt: a CRN strong-error criterion, not a comparison of
                # two independent noise realisations (which would score the noise, not the
                # model, and would make checkpoint selection a lottery).
                val_pred = solver.integrate(net, val_ic, ts, bm=val_bm)
                val_mse = float(torch.mean((val_pred - val_gt) ** 2))
            if val_mse < result.best_val_mse:
                result.best_val_mse = val_mse
                result.best_state = copy.deepcopy(net.state_dict())

            effective = weighting.effective()
            result.history.append(
                {
                    "epoch": float(epoch),
                    "total": float(total.detach()),
                    **{k: float(v.detach()) for k, v in terms.items()},
                    **{f"lambda_{k}": v for k, v in effective.items()},
                    "val_mse": val_mse,
                    "g_norm": result.g_norm_trajectory[-1],
                    "lr": float(sched.get_last_lr()[0]),
                }
            )

            if snr_period and epoch % snr_period == 0:
                result.grad_snr.append(
                    _measure_snr(
                        net=net,
                        system=system,
                        solver=solver,
                        ctx=ctx,
                        spec=spec,
                        z0=z0,
                        ts=ts,
                        epoch=epoch,
                        lambdas=effective,
                        n_samples=snr_samples,
                        params=params,
                        use_mic=use_mic,
                        n_segments=core.mic_num_segments,
                        data_loss=data_loss,
                        cont_loss=cont_loss,
                        phys_loss=phys_loss,
                        device=device,
                        dtype=dtype,
                    )
                )
    finally:
        # In a `finally` so a crashed, diverged or interrupted run still leaves the F2 curve
        # on disk. §8.7: a run that dies is a run that is recorded, not one that vanishes.
        run.save_json("g_norm_trajectory.json", result.g_norm_trajectory)
        run.save_json("history.json", result.history)
        if result.grad_snr:
            run.save_json("grad_snr.json", result.grad_snr)

    if len(result.g_norm_trajectory) != core.epochs:
        raise RuntimeError(
            f"F2 diagnostic incomplete: {len(result.g_norm_trajectory)} entries for "
            f"{core.epochs} epochs. E||g_phi|| is mandatory in every run (§4 F2) and a run "
            "missing it cannot be reported."
        )

    verdict = result.collapse()
    run.log(
        method=method,
        n_params=sum(p.numel() for p in params),
        best_val_mse=result.best_val_mse,
        n_nonfinite_skipped=result.n_nonfinite_skipped,
        g_norm_final=net.g_phi_norm(g_norm_states),
        brownian_stream=f"{sde.brownian_stream}:<epoch>",
        brownian_val=noise_id(val_bm),
        **verdict.as_metrics(),
        **{f"lambda_{k}": v for k, v in weighting.effective().items()},
    )
    return result


def _measure_snr(
    *,
    net: MPINeuralSDE,
    system: BaseSystem,
    solver: SDESolver,
    ctx: SeedContext,
    spec: BrownianSpec,
    z0: Tensor,
    ts: Tensor,
    epoch: int,
    lambdas: Mapping[str, float],
    n_samples: int,
    params: list[nn.Parameter],
    use_mic: bool,
    n_segments: int,
    data_loss: PathwiseMSE,
    cont_loss: PointwiseContinuity | None,
    phys_loss: DriftResidual | None,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float]:
    """§4 F6: gradient SNR of the objective currently being descended.

    The variance is taken over the **Brownian realisation at a fixed IC batch**: each draw
    ``k`` addresses stream ``"<train>:snr:<epoch>:<k>"``, so the samples are independent,
    reproducible and traceable to the exact realisation that produced them, while the ICs
    are held fixed.  Folding IC resampling in as well would measure two variance sources at
    once and F6's question ("does the noise realisation make the gradient useless?") would
    no longer be separable from it.

    ``lambdas`` are the weights actually applied at this epoch, held **frozen** during the
    probe: calling the :class:`~mpinde.core.weighting.Weighting` object here would advance
    its EMA and its step counter, i.e. the diagnostic would perturb the training it is
    measuring.
    """

    def loss_fn(k: int) -> Tensor:
        bm_k = replace(spec, stream=f"{spec.stream}:snr:{epoch}:{k}").build(
            ctx, device=device, dtype=dtype
        )
        terms = _terms(
            net,
            system,
            solver,
            z0,
            ts,
            bm_k,
            use_mic=use_mic,
            n_segments=n_segments,
            data_loss=data_loss,
            cont_loss=cont_loss,
            phys_loss=phys_loss,
        )
        return torch.stack([lambdas[k_] * terms[k_] for k_ in terms]).sum()

    snr = gradient_snr(loss_fn, params, n_samples=n_samples)
    return {
        "epoch": float(epoch),
        "snr": snr.snr,
        "signal_norm": snr.signal_norm,
        "noise_norm": snr.noise_norm,
        "n_samples": float(snr.n_samples),
    }


# ---------------------------------------------------------------------------
# Runnable check
# ---------------------------------------------------------------------------


def _selftest() -> None:  # pragma: no cover - runnable check, not part of the suite
    """Train both arms of the F2 question and show the instrument separating them.

    Arm A (``MPINeuralSDE`` on a *correct* config) must produce a complete curve on disk.
    Arm B feeds :func:`collapse_verdict` a synthetic exponential decay to the floor and a
    synthetic flat trace, and checks the verdict fires on exactly one of them -- the
    non-vacuity half, without which "no collapse detected" would be untestable.
    """
    import json
    import tempfile
    from dataclasses import replace as dc_replace
    from pathlib import Path

    from mpinde.core.config import CoreConfig, EvalConfig, SDEConfig
    from mpinde.core.ledger import open_run
    from mpinde.systems.sde.double_well_2d import DoubleWell2D

    cfg = RunConfig(
        name="sde-train-selftest",
        method="MPINeuralSDE",
        system="double_well_2d",
        core=dc_replace(
            CoreConfig(),
            seed=0,
            epochs=12,
            t1=0.8,  # n_obs = 9 => 8 intervals, divisible by K = 4
            dt=0.02,
            dt_obs=0.1,
            mic_batch=16,
            hidden=16,
            layers=2,
            lr=3e-3,
            # The double well's drift is cubic: from |x1 + x2| ~ 4 an Euler-Maruyama step of
            # 0.02 moves ~20 state units and the *reference* diverges. The box is the well
            # region, where the measured EM stability limit is dt ~ 0.04.
            ic_low=(-0.6, -0.6),
            ic_high=(0.6, 0.6),
        ),
        sde=dc_replace(
            SDEConfig(),
            data_loss="pathwise_mse",
            continuity_loss="pointwise",
            g_hidden=16,
            g_layers=2,
        ),
        eval=dc_replace(EvalConfig(), n_ics=8),
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with open_run(cfg, root=root / "runs", ledger=root / "ledger.md") as run:
            res = train("MPINeuralSDE", DoubleWell2D(0.5), cfg, run=run, snr_every=6)
        trace = json.loads((run.dir / "g_norm_trajectory.json").read_text())
        metrics = json.loads((run.dir / "metrics.json").read_text())

    assert len(trace) == cfg.core.epochs, (len(trace), cfg.core.epochs)
    assert trace == res.g_norm_trajectory
    assert all(v >= res.g_norm_floor for v in trace), "g_phi below its own floor"
    assert res.qv_baseline and all(v > 0 for v in res.qv_baseline), res.qv_baseline
    assert len(res.history) == cfg.core.epochs - res.n_nonfinite_skipped
    assert res.grad_snr and res.grad_snr[0]["snr"] > 0.0, res.grad_snr
    assert "lambda_cont" in res.history[0], res.history[0]
    assert "f2_collapsed" in metrics and "g_norm_floor" in metrics

    # 12 epochs at the QV-initialised noise level is a wobble, not a collapse: the
    # magnitude test (iii) is what stops (i)+(ii) reporting F2 on every healthy run.
    assert res.collapse().half_lives < 1.0, res.collapse()

    # Non-vacuity: the detector must fire on a decay and stay silent on a flat curve, and
    # on a *drift* that never approaches the floor.
    floor = res.g_norm_floor
    decay = [floor + 0.2 * math.exp(-0.15 * e) for e in range(60)]
    flat = [0.2 + 0.001 * math.sin(e) for e in range(60)]
    drift = [0.2 - 0.0002 * e for e in range(60)]  # monotone, significant, but 0.06 halvings
    v_decay = collapse_verdict(decay, floor=floor)
    v_flat = collapse_verdict(flat, floor=floor)
    v_drift = collapse_verdict(drift, floor=floor)
    assert v_decay.collapsed, v_decay
    assert not v_flat.collapsed and not v_drift.collapsed, (v_flat, v_drift)
    # Non-vacuity of the *silence*: the drift arm really does pass (i) and (ii), so it is
    # (iii) doing the work and not a vacuously unsatisfiable predicate.
    assert v_drift.fall > _Z95 * v_drift.fall_stderr > 0.0, v_drift
    assert v_drift.rho < -_Z95 * v_drift.rho_stderr, v_drift
    assert v_drift.half_lives < 1.0 <= v_decay.half_lives, (v_drift, v_decay)
    assert v_decay.fall > 1e-3, v_decay.fall  # the constrained gap is non-trivial
    assert v_decay.tail_over_floor < 2.0 < v_flat.tail_over_floor, (v_decay, v_flat)

    print(
        f"sde/train selftest OK: {len(trace)} epochs, "
        f"g_norm {trace[0]:.4f} -> {trace[-1]:.4f} (floor {floor:.4f}), "
        f"collapsed={res.collapse().collapsed}, snr={res.grad_snr[0]['snr']:.3f}"
    )


if __name__ == "__main__":  # pragma: no cover
    _selftest()
