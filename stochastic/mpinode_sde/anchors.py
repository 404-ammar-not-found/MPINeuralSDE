"""Physics anchors that constrain the DIFFUSION, not just the drift.

``losses.physics_residual`` is a plain MSE between ``f_theta`` and a known
``f_true`` over collocation states.  It is *flat in* ``g_theta``: the diffusion
head can be anything and the residual does not move.  This module adds the
anchors that do see ``g``.

Setting: Ito SDE ``dz = f(z) dt + g(z) dW`` with **diagonal** ``g``.  For a
smooth observable ``phi: R^d -> R`` the Ito generator is

    (L phi)(z) = grad(phi).f + 0.5 * tr(g g^T Hess(phi))
               = sum_i f_i d_i phi + 0.5 * sum_i g_i^2 d_ii phi      (diagonal g)

(the reduction of the trace to the Hessian *diagonal* is exact for diagonal
``g``; verified in ``tests/test_anchors.py::test_trace_reduces_to_hessian_diagonal``).
``g`` enters ONLY through ``d_ii phi``, so an observable with zero Hessian
(anything affine) carries zero diffusion information -- that is the blind spot
the drift residual has everywhere.

(ii) MARTINGALE / GENERATOR RESIDUAL  -- ``martingale_residual``
    Dynkin: ``M_t = phi(z_t) - phi(z_0) - int_0^t (L phi)(z_s) ds`` is a
    martingale, hence ``E[M_t] = 0`` for every ``t``.  Estimated from B observed
    paths on the observation grid ``ts`` as the per-unit-time rate

        R^(b)_phi = [ phi(z^b_T) - phi(z^b_0) - Q^(b)_phi ] / (t_T - t_0)

    with ``Q`` the trapezoid quadrature of ``L_theta phi`` on ``ts``, and the
    loss is ``sum_phi w_phi * (mean_b R^(b)_phi)^2``.  No density estimate is
    required: the derivatives sit on ``phi``, which we know in closed form.

    Bias.  Three separate errors, all quantified in the tests:
      * quadrature -- ``E[int_{t_k}^{t_k+D} h ds] = D h + D^2/2 Lh + D^3/6 L^2h
        + ...`` (Dynkin), so PER TRANSITION the LEFT-RECTANGLE rule is biased at
        ``O(D^2)`` (coefficient ``-D^2/2 * L^2 phi``) and the TRAPEZOID rule at
        ``O(D^3)`` (coefficient ``+D^3/12 * L^3 phi``).  ``R`` accumulates
        ``span/D`` of those and divides by ``span``, so in the RATE units this
        function returns, both orders drop by one: **left-rectangle O(D),
        trapezoid O(D^2)**.  We use the trapezoid.  Measured on LV, ``phi = x^2``,
        ``D`` =
        the observation step: left-rect halves per halving of ``D`` (2.0x),
        trapezoid quarters (3.9-4.6x); at the repo's ``D = 0.1`` the left-rect
        bias is 1.2e-3, i.e. 22% of LV's whole ``sigma^2`` signal, against 2.5e-5
        (0.45%) for the trapezoid.  The choice is not cosmetic.
      * Monte-Carlo -- ``Var(mean_b R) = E||grad(phi).g||^2 / (B * (t_T-t_0))``,
        so the residual's noise floor falls as ``1/(B * horizon)``.  A measured
        residual is only evidence of model error above ~2 standard errors;
        ``martingale_stats`` returns the mean AND the standard error so the two
        can be told apart.
      * SOLVER, and this one bites -- the anchor is only as good as the process
        that generated the data.  Euler-Maruyama has ``O(dt_solver)`` weak error
        and, on a conservative system, that error is a *systematic energy
        injection*: integrating deterministic LV with ``cfg.sde_solver="euler"``
        makes ``H`` grow at 8.95e-2 per unit time at ``dt=0.01`` and 1.66e-2 at
        ``dt=0.0025`` (first order, confirmed by halving), against a genuine
        ``sigma^2`` signal of only 5.6e-3 at ``sigma=0.05``.  The solver's own
        drift is then 3-16x the thing being measured and the anchor reports a
        diffusion ~2x too large.  Heun (the repo default) is order-2
        deterministic: -1.6e-6 at ``dt=0.01``, five orders below the signal.
        **Do not use this anchor with Euler-generated data.**  Heun also reads
        the noise as Stratonovich, which for ``g = sigma*z`` shifts the Ito drift
        by ``0.5*sigma^2*z``; ``H`` is immune to that (the correction
        ``grad(H).(sigma^2 z/2) = sigma^2(delta x + beta y - gamma - alpha)/2``
        vanishes at LV's orbit time-averages ``<x> = gamma/delta, <y> =
        alpha/beta``), but ``log x``/``log y`` pick up exactly ``sigma^2/2``
        (measured 1.25e-3 = sigma^2/2 to 4 s.f.).

    Special case worth knowing (proved symbolically, tested here): for
    Lotka-Volterra with multiplicative noise ``g = sigma * z``,
    ``grad(H).f == 0`` and ``0.5 sum (sigma z_i)^2 H_ii == sigma^2 (alpha+gamma)/2``
    is CONSTANT, so ``L H`` is state-independent, the quadrature is exact, and
    the anchor reduces to the exact identity ``E[H(z_t)] = H(z_0) + t *
    sigma^2 (alpha+gamma)/2``.  The Hamiltonian anchor therefore estimates
    sigma with **no** observation-dt bias -- unlike the Euler-Maruyama
    pseudo-NLL.  Measured side by side on the same Heun batch (z0 = (1,1),
    span 20, B 2048, sigma 0.05), minimising over a scalar multiplier ``c`` on
    ``g``: the H residual is minimised at ``c = 0.94`` at BOTH dt_obs = 0.1 and
    0.025, while ``em_nll_loss`` is minimised at ``c = 2.42`` at dt_obs = 0.1 and
    ``c = 1.04`` at 0.025.  (The repo's headline "+52% at dt=0.1" is for a
    medium orbit; the bias grows with orbit size -- +142% here.)

(iii) FOKKER-PLANCK residual -- BLOCKED.  See ``FOKKER_PLANCK_BLOCKED`` and
    ``fokker_planck_residual``.  (ii) is precisely its weak form: integrating
    ``phi * (L^* p) `` by parts gives ``int (L phi) p`` -- the identity
    ``phi L^*p - p L phi = div J`` is exact -- and replacing ``int . p`` by the
    empirical measure of the observed paths is what removes the density.

(iv) STATIONARY-MEASURE (Gibbs) matching -- ``gibbs_stationary_residual``.
    Exact and sample-free where a Gibbs invariant density is known, INAPPLICABLE
    to Lotka-Volterra (which has no stationary measure at all).  See its
    docstring.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch


# --------------------------------------------------------------------------
# observables
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Observable:
    """A test function ``phi`` plus (optionally) its closed-form derivatives.

    Shapes: ``phi(z): (..., d) -> (...)``, ``grad(z): (..., d) -> (..., d)``,
    ``hess_diag(z): (..., d) -> (..., d)`` holding ``d_ii phi`` only (the
    off-diagonal Hessian is never needed for diagonal ``g``).

    Leave ``grad``/``hess_diag`` as ``None`` to differentiate ``phi`` with
    autograd instead -- correct but ``d+1`` backward passes per call, so supply
    the closed form on the hot path.  ``phi`` must act pointwise over the
    leading (batch/time) axes; ``_autograd_derivs`` relies on that.
    """

    name: str
    phi: Callable[[torch.Tensor], torch.Tensor]
    grad: Callable[[torch.Tensor], torch.Tensor] | None = None
    hess_diag: Callable[[torch.Tensor], torch.Tensor] | None = None

    def derivs(self, z: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(phi, grad phi, diag Hess phi)`` at ``z``."""
        if self.grad is not None and self.hess_diag is not None:
            return self.phi(z), self.grad(z), self.hess_diag(z)
        return _autograd_derivs(self.phi, z)


def _autograd_derivs(phi: Callable[[torch.Tensor], torch.Tensor],
                     z: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(phi, grad, diag Hess)`` by double backward.

    Loops over the STATE dimension (2-3 here), never over batch or time: each
    pass is one full batched backward.  ``create_graph`` follows ``z`` so the
    result stays differentiable when the caller feeds a differentiable state.
    ``materialize_grads`` keeps AFFINE observables working -- their gradient is
    constant, so the second backward has no path to ``z`` and would otherwise
    raise instead of returning the correct zero Hessian.
    """
    create = z.requires_grad
    zz = z if create else z.detach().requires_grad_(True)
    val = phi(zz)
    (g1,) = torch.autograd.grad(val.sum(), zz, create_graph=True,
                                allow_unused=True, materialize_grads=True)
    cols = []
    for i in range(zz.shape[-1]):
        seed = torch.zeros_like(g1)
        seed[..., i] = 1.0
        (row,) = torch.autograd.grad(g1, zz, grad_outputs=seed,
                                     create_graph=create, retain_graph=True,
                                     allow_unused=True, materialize_grads=True)
        cols.append(row[..., i])
    hess_diag = torch.stack(cols, dim=-1)
    if not create:
        val, g1, hess_diag = val.detach(), g1.detach(), hess_diag.detach()
    return val, g1, hess_diag


def square_observables(state_dim: int) -> tuple[Observable, ...]:
    """``phi_i(z) = z_i^2`` for each coordinate -- the minimal g-identifying set.

    ``Hess(phi_i) = 2 e_i e_i^T`` is constant, so ``L phi_i = 2 z_i f_i + g_i^2``
    reads off ``g_i^2`` directly and the ``d`` observables together span the
    whole diagonal of ``g g^T``.  System-agnostic default.
    """
    def _mk(i: int) -> Observable:
        return Observable(
            name=f"z{i}^2",
            phi=lambda z, i=i: z[..., i] ** 2,
            grad=lambda z, i=i: 2.0 * z * _onehot(z, i),
            hess_diag=lambda z, i=i: 2.0 * _onehot(z, i),
        )
    return tuple(_mk(i) for i in range(state_dim))


def _onehot(z: torch.Tensor, i: int) -> torch.Tensor:
    e = torch.zeros_like(z)
    e[..., i] = 1.0
    return e


def lv_observables(system, *, eps: float = 1e-10) -> tuple[Observable, ...]:
    """Lotka-Volterra observable set: ``(H, log x, log y, x^2, y^2)``.

    Why a SET and not just ``H``:

    * **Rank -- ``H`` alone has an EXACT blind spot.**  ``g`` is seen only
      through ``sum_i g_i^2 d_ii phi``: one observable is ONE scalar equation and
      pins down at most one linear combination of ``(g_x^2, g_y^2)``.  With
      ``Hess(H) = diag(gamma/x^2, alpha/y^2)`` and ``g = (c_x sigma x, c_y sigma
      y)``, ``L H = sigma^2 (gamma c_x^2 + alpha c_y^2)/2`` -- state-independent,
      so *every* ``(c_x, c_y)`` on the ellipse ``gamma c_x^2 + alpha c_y^2 =
      gamma + alpha`` gives a bit-identical residual.  Measured: ``(1.21,
      0.268)`` (``g_y`` 73% too small) and the truth ``(1, 1)`` differ in ``L H``
      by 3.5e-18 pointwise and give the same H-only loss to every digit.  ``log
      x`` (``diag(-1/x^2, 0)``) and ``log y`` isolate one component each, and
      ``x^2``/``y^2`` do the same with constant, perfectly conditioned Hessians;
      any two independent Hessian diagonals close the d=2 problem.
    * **Complementary blind spots.**  ``grad(H).f == 0`` identically for LV, so
      the ``H`` anchor is *blind to drift error* and is a pure ``g`` probe --
      exactly what you want next to a drift residual, and it cannot be gamed by
      trading drift error against diffusion error.  The monomials are the
      opposite: strongly drift-sensitive.  An affine observable would have zero
      Hessian and carry no ``g`` information at all -- that is the drift
      residual's regime, and why it is flat in ``g``.
    * **Variance.**  The per-observable estimators are only partially
      correlated, so averaging several lowers the Monte-Carlo floor.
    * **Coverage.**  ``x^2, y^2`` weight the outer part of an orbit, ``log x,
      log y`` the near-axis part where LV spends most of its time.  A single
      ``phi`` can be flat exactly where the model is wrong.

    ``eps`` clamps the log/reciprocal arguments, matching
    ``LotkaVolterra.hamiltonian``'s own ``clamp(min=1e-10)``.
    ponytail: clamping biases the anchor for paths that actually reach x<=0
    (possible under ``sde_true_noise="additive"``); prefer the multiplicative
    mode, or drop the log observables, if that happens.
    """
    a, b, g, d = system.alpha, system.beta, system.gamma, system.delta

    def _xy(z):
        return z[..., 0].clamp(min=eps), z[..., 1].clamp(min=eps)

    def h_phi(z):
        x, y = _xy(z)
        return d * x - g * torch.log(x) + b * y - a * torch.log(y)

    def h_grad(z):
        x, y = _xy(z)
        return torch.stack([d - g / x, b - a / y], dim=-1)

    def h_hess(z):
        x, y = _xy(z)
        return torch.stack([g / x ** 2, a / y ** 2], dim=-1)

    def _log(i):
        def phi(z):
            return torch.log(_xy(z)[i])

        def grad(z):
            return _onehot(z, i) / _xy(z)[i].unsqueeze(-1)

        def hess(z):
            return -_onehot(z, i) / _xy(z)[i].unsqueeze(-1) ** 2
        return Observable(f"log_{'xy'[i]}", phi, grad, hess)

    sq = square_observables(2)
    return (Observable("H", h_phi, h_grad, h_hess), _log(0), _log(1),
            Observable("x^2", sq[0].phi, sq[0].grad, sq[0].hess_diag),
            Observable("y^2", sq[1].phi, sq[1].grad, sq[1].hess_diag))


def default_observables(system) -> tuple[Observable, ...]:
    """LV -> ``lv_observables``; anything else -> ``square_observables``."""
    if all(hasattr(system, n) for n in ("alpha", "beta", "gamma", "delta")):
        return lv_observables(system)
    dim = getattr(system, "state_dim", None)
    if dim is None:
        raise ValueError("cannot infer observables: pass observables= explicitly")
    return square_observables(int(dim))


# --------------------------------------------------------------------------
# (ii) generator / martingale residual
# --------------------------------------------------------------------------
def ito_generator(obs: Observable, field, z: torch.Tensor,
                  t: float | torch.Tensor = 0.0) -> torch.Tensor:
    """``(L phi)(z) = grad(phi).f + 0.5 * sum_i g_i^2 d_ii phi``.

    ``field`` supplies ``.f(t, z)`` and the diffusion DIAGONAL ``.g(t, z)``
    (``SDEField`` and ``TrueDiagonalSDE`` both do).  Fully batched: ``z`` may
    carry any number of leading axes and is passed through ``f``/``g`` once.
    """
    _, grad, hess_diag = obs.derivs(z)
    g = field.g(t, z)
    return ((grad * field.f(t, z)).sum(-1)
            + 0.5 * (g * g * hess_diag).sum(-1))


def martingale_rates(field, traj: torch.Tensor, ts: torch.Tensor,
                     observables: Sequence[Observable],
                     *, t: float | torch.Tensor = 0.0) -> torch.Tensor:
    """Per-path Dynkin residual RATE, shape ``(n_obs, B)``.

        R^(b)_phi = [ phi(z^b_T) - phi(z^b_0)
                      - trapz_{ts} (L_theta phi)(z^b_.) ] / (t_T - t_0)

    ``traj``: observed states ``(T, B, d)`` (a bare ``(T, d)`` path is accepted
    and treated as ``B=1``); ``ts``: ``(T,)``, need not be uniform.  At the true
    ``(f, g)`` each ``R`` has mean ``0`` up to the ``O(dt_obs^3)`` trapezoid bias
    and standard deviation ``sqrt(E||grad(phi).g||^2 / (t_T-t_0))``.

    ``f`` and ``g`` are evaluated ONCE on the whole ``(T, B, d)`` block; the only
    Python loop is over the (tiny, fixed) observable set.
    """
    if traj.ndim == 2:
        traj = traj.unsqueeze(1)
    f = field.f(t, traj)
    g = field.g(t, traj)
    g2 = g * g
    ts = ts.to(device=traj.device, dtype=traj.dtype)
    rows = []
    for obs in observables:
        val, grad, hess_diag = obs.derivs(traj)
        lphi = (grad * f).sum(-1) + 0.5 * (g2 * hess_diag).sum(-1)
        quad = torch.trapezoid(lphi, x=ts, dim=0)
        rows.append(val[-1] - val[0] - quad)
    return torch.stack(rows, dim=0) / (ts[-1] - ts[0])


def martingale_residual(field, system, traj: torch.Tensor, ts: torch.Tensor,
                        *, observables: Sequence[Observable] | None = None,
                        weights: torch.Tensor | Sequence[float] | str | None
                        = "inv_var",
                        t: float | torch.Tensor = 0.0) -> torch.Tensor:
    """Generator/martingale physics anchor -- a scalar, differentiable loss.

        L = sum_phi w_phi * ( mean_b R^(b)_phi )^2  /  sum_phi w_phi

    Zero (in expectation) at the true ``(f, g)``; strictly positive and
    increasing in ``|g_theta^2 - g_true^2|`` whenever some observable has a
    non-zero Hessian.  Unlike ``losses.physics_residual`` this is NOT flat in
    the diffusion, which is the entire point.

    ``weights``: ``"inv_var"`` (default) uses ``1 / Var_b(R_phi)``, detached --
    the GMM/inverse-variance weighting, and it is NOT optional in practice.  The
    observables differ in scale by more than an order of magnitude (measured
    per-path rate std on LV: ``H`` 2.8e-2, ``log x/y`` 1.2e-2, ``x^2`` 4.7e-1,
    ``y^2`` 1.8e-1), so an UNWEIGHTED sum of squares is dominated by the noisiest
    observable, ``x^2``.  On the B=2048 / span=20 reference batch that is fatal:
    unweighted puts its minimum at ``c = 0.75`` rather than 1 and scores the
    *wrong* diffusion ``(0.8, 1.31) sigma`` (a member of H's blind-spot family)
    at 2.7e-5 against the truth's 8.5e-5 -- it prefers the wrong model.  On a
    smaller batch it merely gets weak: B=384 / span=12 ranks the truth first by
    5% unweighted versus 5.2x with inverse-variance.  Inverse-variance puts the
    minimum at ``c = 0.95``.  Pass ``None`` for the raw unweighted form, or an
    explicit per-observable weight tensor.

    Call convention mirrors ``losses.physics_residual(field, f_true, ...)``:
    ``field`` first, the known ``system`` second (used only to choose default
    observables -- LV Hamiltonian + logs + squares, else coordinate squares).
    Two deliberate differences:

    * ``ts`` is required.  The residual is a time integral; there is no
      collocation-only form.
    * It takes the OBSERVED trajectory, not the ``(pred_states, true_states)``
      pair, and CANNOT be symmetrised the way the drift residual is.  On the
      model's own rollout ``E[M_t] = 0`` holds for any ``theta`` (up to solver
      error) -- it would only be testing solver/generator consistency and
      carries no gradient about correctness.  The martingale property is a
      statement about the process that produced the data.

    The square-of-a-mean (not mean-of-squares) is essential: per-transition
    ``M`` has variance ``O(dt)`` at the true model, so a mean of squares has an
    ``O(dt * ||grad(phi).g||^2)`` floor and would penalise the correct model.
    The batch mean has floor ``Var/B -> 0``.
    """
    obs = tuple(observables) if observables is not None \
        else default_observables(system)
    rates = martingale_rates(field, traj, ts, obs, t=t)
    mu = rates.mean(dim=-1)
    if isinstance(weights, str):
        if weights != "inv_var":
            raise ValueError(f"weights must be 'inv_var', a tensor or None; "
                             f"got {weights!r}")
        if rates.shape[-1] < 2:      # no batch -> no variance -> unweighted
            return (mu * mu).mean()
        var = rates.var(dim=-1, unbiased=True).detach()
        weights = 1.0 / var.clamp_min(torch.finfo(var.dtype).tiny)
    elif weights is None:
        return (mu * mu).mean()
    w = torch.as_tensor(weights, dtype=mu.dtype, device=mu.device)
    return (w * mu * mu).sum() / w.sum()


@torch.no_grad()
def martingale_stats(field, system, traj: torch.Tensor, ts: torch.Tensor,
                     *, observables: Sequence[Observable] | None = None,
                     t: float | torch.Tensor = 0.0
                     ) -> tuple[tuple[str, ...], torch.Tensor, torch.Tensor]:
    """Diagnostic: ``(names, rate_mean, rate_standard_error)``, each ``(n_obs,)``.

    The residual is only evidence of model error where ``|mean| >> se``; without
    the standard error a small non-zero loss cannot be told from Monte-Carlo
    noise.  ``se = std_b(R) / sqrt(B)``.
    """
    obs = tuple(observables) if observables is not None \
        else default_observables(system)
    rates = martingale_rates(field, traj, ts, obs, t=t)
    n = rates.shape[-1]
    se = rates.std(dim=-1, unbiased=True) / math.sqrt(n) if n > 1 \
        else torch.full_like(rates[..., 0], float("nan"))
    return tuple(o.name for o in obs), rates.mean(dim=-1), se


# --------------------------------------------------------------------------
# (iii) Fokker-Planck -- BLOCKED
# --------------------------------------------------------------------------
FOKKER_PLANCK_BLOCKED = (
    "Fokker-Planck residual: BLOCKED, not implementable here without a density "
    "estimator.\n"
    "The residual R[p] = d_t p + div(f p) - 0.5 sum_i d_ii (g_i^2 p) is a "
    "POINTWISE identity in the transition density p(z,t); evaluating it needs "
    "p, grad p, Hess p and d_t p at collocation points. This pipeline observes "
    "SAMPLES, never p. Every way to close that gap is at least as hard as the "
    "problem it is meant to solve:\n"
    "  (1) KDE from the sde_n_paths=32 Monte-Carlo ensemble -- the second "
    "derivative is the worst-conditioned functional of a density estimate "
    "(optimal-bandwidth MISE rate N^{-4/(d+8)} for Hess p_hat vs N^{-4/(d+4)} "
    "for p_hat); at N=32 in d=2 it is noise.\n"
    "  (2) A score network for grad log p -- score matching in R^d x [0,T] is "
    "itself the nonparametric estimation of the very transition law that "
    "(f_theta, g_theta) parametrise, so the anchor would be regressing the "
    "model onto another estimate of the same unknown, with its own error and "
    "no independent information.\n"
    "  (3) A learnable p_phi (normalising flow) -- then the residual is a "
    "SELF-CONSISTENCY condition between two free objects and is satisfied by "
    "degenerate pairs, e.g. g_theta -> 0 with p_phi the deterministic pushforward "
    "of the initial law. It only identifies anything once p_phi is separately "
    "anchored to the data, at which point that data anchor, not the "
    "Fokker-Planck residual, is doing the identification.\n"
    "Use the WEAK form instead: int phi (L^* p) = int (L phi) p (exact, the "
    "integrand difference is div J), and replace int . p by the empirical "
    "measure of the observed paths. That is exactly martingale_residual -- the "
    "derivatives move off the unknown p onto the known phi, and no density is "
    "ever needed."
)


def fokker_planck_residual(*args, **kwargs):
    """Not implemented -- see ``FOKKER_PLANCK_BLOCKED`` (raised verbatim).

    Registered as a deliberate stub, like ``baselines.MCDropout``, so the
    blocking statement is discoverable from the API rather than only in prose.
    """
    raise NotImplementedError(FOKKER_PLANCK_BLOCKED)


# --------------------------------------------------------------------------
# (iv) stationary-measure (Gibbs) matching
# --------------------------------------------------------------------------
def gibbs_stationary_residual(field, grad_V: Callable[[torch.Tensor], torch.Tensor],
                              states: torch.Tensor,
                              *, t: float | torch.Tensor = 0.0) -> torch.Tensor:
    """Anchor to a KNOWN Gibbs invariant density ``p_inf ~ exp(-V)``.

    For diagonal ``g``, ``L^* exp(-V) = 0`` holds identically if the drift is in
    the reversible (zero-probability-flux) form

        f_i = 0.5 * d_i (g_i^2) - 0.5 * g_i^2 * d_i V

    (verified symbolically in the tests).  The residual is the mean squared
    violation of that identity over collocation ``states`` -- pointwise,
    sample-free, no density estimate, and it couples ``f`` and ``g`` at ``O(1)``
    rather than at ``O(dt * g^2)`` like the martingale anchor.  That makes it by
    far the strongest diffusion constraint of the four *where it applies*.

    APPLICABILITY (read before using).  It requires (1) a stationary measure to
    exist and (2) the process to be reversible w.r.t. it with the given ``V``.
    **Lotka-Volterra satisfies neither.**  With multiplicative noise
    ``L H = sigma^2 (alpha+gamma)/2 > 0`` is a strictly positive constant, so
    ``E[H(z_t)]`` grows linearly forever: the noisy LV orbit is transient and has
    no invariant probability measure at all.  Zero-flux is also a strictly
    stronger requirement than stationarity (a divergence-free circulation, which
    is exactly what LV is, is stationary without being reversible), so even a
    system with an invariant density can make this anchor wrong.  It is exact for
    Langevin / Ornstein-Uhlenbeck-type dynamics; the OU case is the test.

    ``grad_V(z) -> (..., d)``.  Differentiable w.r.t. the field parameters
    (``d_i(g_i^2)`` is taken with ``create_graph=True``); ``materialize_grads``
    keeps STATE-INDEPENDENT diffusions (the additive case, where ``d_i(g_i^2)``
    is genuinely zero) from raising instead of returning that zero.
    """
    z = states.detach().requires_grad_(True)
    g = field.g(t, z)
    g2 = g * g
    cols = []
    for i in range(z.shape[-1]):
        seed = _onehot(g2, i)
        (row,) = torch.autograd.grad(g2, z, grad_outputs=seed,
                                     create_graph=True, retain_graph=True,
                                     allow_unused=True, materialize_grads=True)
        cols.append(row[..., i])
    dg2 = torch.stack(cols, dim=-1)
    target = 0.5 * dg2 - 0.5 * g2 * grad_V(z)
    return torch.mean((field.f(t, z) - target) ** 2)


__all__ = [
    "FOKKER_PLANCK_BLOCKED",
    "Observable",
    "default_observables",
    "fokker_planck_residual",
    "gibbs_stationary_residual",
    "ito_generator",
    "lv_observables",
    "martingale_rates",
    "martingale_residual",
    "martingale_stats",
    "square_observables",
]
