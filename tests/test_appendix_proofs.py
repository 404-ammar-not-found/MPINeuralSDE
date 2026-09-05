"""Numerical/symbolic checks of the derivations stated in the paper's Appendix A.

Repository rule: every derivation is numerically unit-tested or it does not appear in the
paper.  Each test names the appendix result it pins.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import sympy as sp
import torch

from mpinde.core.nets import DiagonalDiffusion, MLPField


def test_lemma_lip_bounds_hold_for_the_trained_architecture() -> None:
    """Lemma (Lipschitz/growth): product-of-norms bound on the drift, entry bound on g."""
    torch.manual_seed(0)
    drift = MLPField(state_dim=2, hidden=16, layers=3, wrapper="softclamp", wrapper_limit=20.0)
    head = DiagonalDiffusion(state_dim=2, hidden=16, layers=2, g_min=1e-3)
    for m in list(drift.modules()) + list(head.modules()):
        if isinstance(m, torch.nn.Linear):
            with torch.no_grad():
                m.weight.mul_(3.0)
                m.bias.normal_()
    lip_bound = 1.01 * math.prod(float(torch.linalg.matrix_norm(m.weight.detach(), 2))
                                 for m in drift.modules() if isinstance(m, torch.nn.Linear))
    z = torch.randn(4096, 2) * torch.tensor([1e-2, 1e3])[torch.randint(0, 2, (4096,))][:, None]
    z = z.requires_grad_(True)
    out = drift(torch.zeros(()), z)
    jac_norms = []
    for i in range(2):
        (gi,) = torch.autograd.grad(out[:, i].sum(), z, retain_graph=True)
        jac_norms.append(gi.norm(dim=1))
    assert float(torch.stack(jac_norms).detach().max()) <= lip_bound
    raw = head.head
    r = float((raw.weight.detach().abs().sum(dim=1) + raw.bias.detach().abs()).max())
    with torch.no_grad():
        g = head(torch.zeros(()), z.detach())
    assert float(g.min()) > 1e-3 and float(g.max()) <= 1e-3 + math.log1p(math.exp(r)) + 1e-6


def test_proposition_collapse_identity() -> None:
    """Proposition (collapse, general form): E|X-Xhat|^2 = V + Vhat + |mu-m|^2."""
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 2.0, size=(2_000_000, 2))
    xh = rng.normal(-0.5, 0.5, size=(2_000_000, 2))
    lhs = np.mean(np.sum((x - xh) ** 2, axis=1))
    rhs = 2 * 4.0 + 2 * 0.25 + 2 * 1.5**2
    assert abs(lhs - rhs) < 0.02 * rhs


def test_proposition_crn_ou_closed_form_and_variance_floor() -> None:
    """Proposition (CRN): OU collapsed model error sigma^2(1-e^{-2kt})/(2k); >= Var(X_t)."""
    kappa, sigma, dt, n, t1 = 1.0, 0.5, 1e-3, 100_000, 2.0
    rng = np.random.default_rng(1)
    x = np.zeros(n)
    xh = 0.0
    for _ in range(int(t1 / dt)):
        dw = rng.normal(0.0, math.sqrt(dt), size=n)
        x += -kappa * x * dt + sigma * dw
        xh += -kappa * xh * dt
    e2 = np.mean((x - xh) ** 2)
    exact = sigma**2 * (1 - math.exp(-2 * kappa * t1)) / (2 * kappa)
    assert abs(e2 - exact) < 0.03 * exact
    assert e2 >= 0.97 * np.var(x)


def test_theorem_em_bias_first_order_ou() -> None:
    """Theorem (EM bias): OU gives G(1-e^{-2kD})/(2kD) = G(1 - kD + ...) exactly; symbolic."""
    k, d, g2 = sp.symbols("kappa Delta sigma2", positive=True)
    exact = g2 * (1 - sp.exp(-2 * k * d)) / (2 * k * d)
    series = sp.series(exact, d, 0, 3).removeO()
    assert sp.simplify(series - (g2 - k * d * g2 + sp.Rational(2, 3) * k**2 * d**2 * g2)) == 0
    # first-order term equals (Delta/2)(J G + G J^T) with J = -kappa
    assert sp.simplify(sp.limit(sp.diff(exact, d), d, 0) - (-k * g2)) == 0


def test_proposition_exact_double_well_zero_current() -> None:
    """Proposition (exact references): rho ~ exp(-2V/s^2) has zero current; symmetric Hessian."""
    x1, x2, s = sp.symbols("x1 x2 sigma", real=True, positive=True)
    pot = ((4 * (x1 + x2) ** 2 - 1) ** 2 + 4 * (x1 - x2) ** 2) / 4
    rho = sp.exp(-2 * pot / s**2)
    grad_v = sp.Matrix([sp.diff(pot, x1), sp.diff(pot, x2)])
    grad_rho = sp.Matrix([sp.diff(rho, x1), sp.diff(rho, x2)])
    current = -grad_v * rho - (s**2 / 2) * grad_rho
    assert sp.simplify(current[0]) == 0 and sp.simplify(current[1]) == 0
    hess = sp.hessian(pot, (x1, x2))
    assert sp.simplify(hess - hess.T) == sp.zeros(2, 2)
    # well curvatures quoted in the appendix remark: eigenvalues 16 and 4 at (1/4, 1/4)
    at_well = hess.subs({x1: sp.Rational(1, 4), x2: sp.Rational(1, 4)})
    ev = sorted(float(e) for e in at_well.eigenvals())
    assert ev == [4.0, 16.0]


def test_lemma_additive_rule_fires_and_interaction_is_zero() -> None:
    """Lemma (additivity): min(|a|,|b|) > 0 and S = 0 under pure additivity."""
    a, b, mu = sp.symbols("a b mu")
    s = {(p, m): mu + a * p + b * m for p in (0, 1) for m in (0, 1)}
    inter = (s[1, 0] + s[0, 1]) - (s[1, 1] + s[0, 0])
    assert sp.simplify(inter) == 0
    for av, bv in ((-3, -1), (-1, -3), (-2, -2), (-0.5, -7)):
        vals = {k: float(v.subs({a: av, b: bv, mu: 1})) for k, v in s.items()}
        assert min(vals[1, 0], vals[0, 1]) - vals[1, 1] == min(abs(av), abs(bv)) > 0


def _signflip_p(d: np.ndarray) -> float:
    n = len(d)
    obs = abs(d.sum())
    hits = sum(1 for eps in itertools.product((-1, 1), repeat=n)
               if abs(np.dot(eps, d)) >= obs - 1e-12)
    return hits / 2**n


def test_lemma_attainable_p_equality_condition() -> None:
    """Lemma (attainable p): p = 2^{1-n} iff all d_i non-zero of one sign; else p >= 2^{2-n}."""
    for d in ([1.0, 2.0, 3.0], [0.5] * 5, [-1.0, -4.0, -2.0, -0.1]):
        assert _signflip_p(np.array(d)) == 2.0 ** (1 - len(d))
    mixed = ([3.0, -1.0], [1.0, -1.0], [2.0, -1.0, -1.0], [1.0, 2.0, 3.0, -0.5, -0.5],
             [1.0, 1.0, 0.0])
    for d in mixed:
        assert _signflip_p(np.array(d)) >= 2.0 ** (2 - len(d))
    assert abs(27 * 2.0**-9 - 0.0527) < 5e-4 and abs(42 * 2.0**-9 - 0.082) < 5e-4
