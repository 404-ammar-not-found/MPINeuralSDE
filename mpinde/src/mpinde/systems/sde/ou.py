r"""Tier-0 multivariate Ornstein-Uhlenbeck: the correctness rig, not a result (§5 Tier 0).

Paper section: §5 Tier 0; this module is the analytic ground truth behind §2 **Gate 1**
("every quantity has a closed form ... every metric in ``metrics/`` must return its known
exact value").  Nothing reported in the paper comes from this system; it exists so that a
metric, an estimator or a solver can be checked against an *exact* number rather than
against another piece of this repository.

The process
-----------

.. math::

    dz_t = A (z_t - \mu)\, dt + \Sigma\, dW_t ,
    \qquad A \in \mathbb{R}^{D\times D},\ \Sigma \in \mathbb{R}^{D\times M},

Ito, with :math:`A` Hurwitz (all eigenvalues strictly in the left half plane) so that a
stationary distribution exists.

**Numerical-convention note (Ito vs Stratonovich).**  :math:`\Sigma` is *constant*, so the
Ito-Stratonovich correction :math:`\tfrac12 \sum_{j,k} g_{kj}\,\partial g_{ij}/\partial z_k`
vanishes identically and the two conventions describe the same law.  Tier 0 is therefore the
one place in this repository where "the drift is identified exactly" is a statement about the
data and not about a convention choice (``core.protocols`` Convention 2).  We nonetheless
declare ``sde_type="ito"``: the closed forms below are the Ito ones and the repo default must
not be silently special-cased.

**Why ``noise_type = "additive"`` and not ``"diagonal"``.**  torchsde's ``additive`` contract
is exactly "``g`` has shape ``(B, D, M)`` and does not depend on ``z``", which is true here
and false for every other stochastic testbed in this repository.  Declaring it buys the two
strong-order-> 1 solvers: with ``sde_type="ito"``, ``milstein`` (strong 1.0) and ``srk``
(strong 1.5) accept ``additive`` and ``diagonal`` but **reject** ``general``.  §4 F5 requires
the empirical strong/weak order to be measured before anything downstream is trusted, and
Tier 0 is where that measurement happens, so the rig must not be pinned to Euler-Maruyama.
For :math:`\Sigma = \sigma I` the additive and diagonal formulations consume the same
``(B, M)`` Brownian increments and produce bit-identical Euler steps, so a CRN comparison
against a ``diagonal`` diffusion head (``core.nets.DiagonalDiffusion``) remains valid.

Closed forms implemented here
-----------------------------

* transition mean   :math:`m(z_0,\Delta t) = \mu + e^{A\Delta t}(z_0-\mu)`;
* transition covariance :math:`Q(\Delta t) = \int_0^{\Delta t} e^{As}\Sigma\Sigma^\top
  e^{A^\top s}\,ds`, in closed form as :math:`P - e^{A\Delta t}Pe^{A^\top\Delta t}`
  (no quadrature; see :meth:`OrnsteinUhlenbeck.transition_cov` for why not Van Loan);
* stationary covariance :math:`P` solving the Lyapunov equation
  :math:`AP + PA^\top + \Sigma\Sigma^\top = 0`;
* exact Gaussian transition and stationary log-densities (fully normalised);
* the stationary entropy production rate, in closed form -- the §6 axis-3b target.

Detailed balance
----------------

The stationary law is :math:`\mathcal N(\mu, P)`.  The process is reversible (detailed
balance) **iff** :math:`AP = PA^\top`, equivalently (for invertible :math:`A`) iff
:math:`A^{-1}\Sigma\Sigma^\top` is symmetric [Risken, *The Fokker-Planck Equation*, 2nd ed.,
§6.4; Godreche & Luck, J. Stat. Mech. 2018].

**Correction to the specification.**  §5 says "multivariate OU with non-normal drift matrix gives a
controlled non-detailed-balance case".  Non-normality is *sufficient* but not *necessary*:
with :math:`\Sigma \propto I`, reversibility requires :math:`A^{-1}` symmetric, hence
:math:`A` symmetric, so any non-symmetric :math:`A` -- including a **normal** one such as the
rotation generator :math:`\begin{psmallmatrix}-1&\omega\\-\omega&-1\end{psmallmatrix}` -- is
already irreversible.  :meth:`OrnsteinUhlenbeck.non_normal` honours the specification's literal
wording (its preset is genuinely non-normal), and :meth:`detailed_balance_residual` exposes
the sharp condition so no caller has to rely on the loose one.

Precision note (applies to every system in ``systems/sde``)
-----------------------------------------------------------

Scalar parameters are stored in ``register_buffer`` tensors created at
``torch.get_default_dtype()`` **at construction time**.  Calling ``.double()`` afterwards
widens the already-rounded float32 value -- e.g. ``sigma=0.3`` becomes
``0.30000001192092896``, an 8e-8 relative error that is invisible in training and fatal for a
Gate-1 exactness assertion against an external reference.  Construct under
``torch.set_default_dtype(torch.float64)`` whenever the closed forms are being used as
*reference* values, which is what ``tests/test_systems_symbolic.py`` does.

References
----------
Risken, *The Fokker-Planck Equation*, 2nd ed., Springer 1989, §6.4 -- reversibility of a
linear diffusion.
Seifert, *Stochastic thermodynamics, fluctuation theorems and molecular machines*,
Rep. Prog. Phys. 75:126001, 2012 -- the entropy-production definition used below.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.linalg import expm, solve_continuous_lyapunov
from torch import Tensor

from mpinde.core.protocols import BaseSystem

__all__ = ["OrnsteinUhlenbeck"]

# Closed forms are evaluated in float64 regardless of the module dtype: the Lyapunov solve
# and the 2D-by-2D matrix exponential are the *reference* values Gate 1 compares against, so
# they must not inherit float32 error from a training configuration.
_REF = np.float64


class OrnsteinUhlenbeck(BaseSystem):
    r"""``dz = A(z - mu) dt + Sigma dW``, Ito, with every moment in closed form.

    Args:
        drift_matrix: :math:`A`, ``(D, D)``.  Must be Hurwitz for the stationary quantities
            to exist; this is checked at construction because a non-Hurwitz Tier-0 rig would
            make every Gate-1 assertion silently meaningless rather than loudly wrong.
        sigma: :math:`\Sigma`, ``(D, M)`` constant diffusion factor.  Note this is the
            *factor*, never the covariance: the instantaneous covariance rate is
            :math:`\Sigma\Sigma^\top` (``core.nets`` module convention).
        mean: :math:`\mu`, ``(D,)``.  Defaults to the origin.
    """

    noise_type = "additive"
    sde_type = "ito"

    def __init__(
        self,
        drift_matrix: Tensor | NDArray[np.float64],
        sigma: Tensor | NDArray[np.float64],
        mean: Tensor | NDArray[np.float64] | None = None,
    ) -> None:
        super().__init__()
        a_drift = torch.as_tensor(drift_matrix, dtype=torch.get_default_dtype())
        sig = torch.as_tensor(sigma, dtype=torch.get_default_dtype())
        if a_drift.ndim != 2 or a_drift.shape[0] != a_drift.shape[1]:
            raise ValueError(f"drift_matrix must be square (D, D), got {tuple(a_drift.shape)}")
        if sig.ndim != 2 or sig.shape[0] != a_drift.shape[0]:
            raise ValueError(
                f"sigma must be (D, M) with D={a_drift.shape[0]}, got {tuple(sig.shape)}"
            )
        mu = (
            torch.zeros(a_drift.shape[0], dtype=a_drift.dtype)
            if mean is None
            else torch.as_tensor(mean, dtype=a_drift.dtype).reshape(-1)
        )
        if mu.shape[0] != a_drift.shape[0]:
            raise ValueError(f"mean must have length D={a_drift.shape[0]}, got {mu.shape[0]}")

        eig_max = float(np.linalg.eigvals(a_drift.numpy().astype(_REF)).real.max())
        if eig_max >= 0.0:
            raise ValueError(
                f"drift_matrix must be Hurwitz (max Re lambda < 0) for a stationary "
                f"distribution to exist; got max Re lambda = {eig_max:.6g}"
            )

        # register_buffer, not attributes: ``.to(device)`` must move these or the drift
        # silently pins the whole rig to CPU (``core.protocols.BaseSystem`` docstring).
        self.register_buffer("a_drift", a_drift)
        self.register_buffer("sigma", sig)
        self.register_buffer("mu", mu)
        self.a_drift: Tensor
        self.sigma: Tensor
        self.mu: Tensor

    # -- presets ---------------------------------------------------------
    # Both are 2-D so the phase-portrait panels of §5 Tier 1 apply unchanged, and both use
    # isotropic Sigma so that reversibility is decided by ``A`` alone.

    @classmethod
    def reversible(
        cls,
        stiffness: tuple[float, float, float] = (2.0, 0.5, 1.0),
        noise: float = 0.5,
    ) -> OrnsteinUhlenbeck:
        r"""Detailed-balance preset: :math:`A = -S` with :math:`S = S^\top \succ 0`.

        ``stiffness = (s11, s12, s22)``.  With :math:`\Sigma = \sigma I` and symmetric
        :math:`A`, :math:`A^{-1}\Sigma\Sigma^\top = \sigma^2 A^{-1}` is symmetric, so the
        process is reversible and its stationary entropy production rate is **exactly zero**
        -- the calibration zero of §6 axis 3b.
        """
        s11, s12, s22 = stiffness
        if s11 <= 0.0 or s11 * s22 - s12 * s12 <= 0.0:
            raise ValueError(f"stiffness {stiffness} is not positive definite (Sylvester)")
        a_drift = -np.array([[s11, s12], [s12, s22]], dtype=_REF)
        return cls(a_drift, noise * np.eye(2, dtype=_REF))

    @classmethod
    def non_normal(
        cls,
        decay: tuple[float, float] = (1.0, 3.0),
        shear: float = 2.0,
        noise: float = 0.5,
    ) -> OrnsteinUhlenbeck:
        r"""Controlled non-detailed-balance preset (§5 Tier 0, brief's explicit request).

        :math:`A = \begin{psmallmatrix}-a_1 & \gamma\\ 0 & -a_2\end{psmallmatrix}` with
        :math:`\gamma \ne 0` and :math:`a_1 \ne a_2` is triangular and non-normal
        (:math:`AA^\top \ne A^\top A`), hence non-symmetric, hence -- with
        :math:`\Sigma = \sigma I` -- irreversible.  The entropy production rate returned by
        :meth:`entropy_production_rate` is exact and non-zero, which is what turns axis 3b
        into a two-point calibration curve rather than a single "is it zero?" check.

        ``shear=0`` degenerates to a reversible diagonal system; that is allowed (it is a
        useful limit) but then :meth:`entropy_production_rate` returns 0.
        """
        a1, a2 = decay
        if a1 <= 0.0 or a2 <= 0.0:
            raise ValueError(f"decay rates must be > 0, got {decay}")
        a_drift = np.array([[-a1, shear], [0.0, -a2]], dtype=_REF)
        return cls(a_drift, noise * np.eye(2, dtype=_REF))

    # -- DynamicalSystem -------------------------------------------------

    @property
    def state_dim(self) -> int:
        return int(self.a_drift.shape[0])

    @property
    def noise_dim(self) -> int:
        """``M``, the number of driving Brownian motions == ``Sigma.shape[1]``."""
        return int(self.sigma.shape[1])

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`f(z) = A(z-\mu)`.  ``(B, D) -> (B, D)``; autonomous, ``t`` ignored."""
        del t
        return (z - self.mu) @ self.a_drift.transpose(0, 1)

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        r""":math:`g \equiv \Sigma`, broadcast to ``(B, D, M)`` (``additive`` contract)."""
        del t
        return self.sigma.expand(z.shape[0], *self.sigma.shape)

    # -- exact moments ---------------------------------------------------

    def _np(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``(A, Sigma, mu)`` in float64 numpy; see ``_REF``."""
        return (
            self.a_drift.detach().cpu().numpy().astype(_REF),
            self.sigma.detach().cpu().numpy().astype(_REF),
            self.mu.detach().cpu().numpy().astype(_REF),
        )

    def _as_tensor(self, arr: NDArray[np.float64]) -> Tensor:
        return torch.as_tensor(arr, dtype=self.a_drift.dtype, device=self.a_drift.device)

    def transition_mean(self, z0: Tensor, dt: float) -> Tensor:
        r""":math:`\mathbb E[z_{t+\Delta t}\mid z_t = z_0] = \mu + e^{A\Delta t}(z_0-\mu)`.

        Solves :math:`\dot m = A(m-\mu)`, i.e. the noise contributes nothing to the mean --
        true for *any* Ito SDE, since the stochastic integral is a martingale.  ``(B, D) ->
        ``(B, D)``.
        """
        a_drift, _, _ = self._np()
        exp_at = self._as_tensor(expm(a_drift * float(dt)))
        return self.mu + (z0 - self.mu) @ exp_at.transpose(0, 1)

    def transition_cov(self, dt: float) -> Tensor:
        r""":math:`Q(\Delta t) = \int_0^{\Delta t} e^{As}\Sigma\Sigma^\top e^{A^\top s}ds`.

        Evaluated in closed form (no quadrature) as

        .. math::  Q(\Delta t) = P - e^{A\Delta t}\,P\,e^{A^\top\Delta t},

        which is the unique solution of the differential Lyapunov equation
        :math:`\dot Q = AQ + QA^\top + \Sigma\Sigma^\top`, :math:`Q(0)=0`: substituting and
        using :math:`AP + PA^\top = -\Sigma\Sigma^\top` reproduces it exactly.  The test
        module verifies this by central differences rather than trusting the algebra.

        **Why not Van Loan's block-exponential identity** (IEEE TAC 23(3):395-404, 1978),
        the textbook route: its block matrix contains :math:`-A`, whose eigenvalues are
        *positive* precisely because :math:`A` is Hurwitz, so it overflows for large lags.
        Measured on the :meth:`non_normal` preset in float64: agreement with the form above
        to 5e-15 at :math:`\Delta t = 1`, 2e-9 at :math:`\Delta t = 10`, garbage
        (:math:`-2\times10^{69}`) at :math:`\Delta t = 100`, ``nan`` at
        :math:`\Delta t = 1000`.  The form used here is bounded for every lag and returns
        :math:`P` exactly in the limit.

        **Small-lag note.**  The subtraction cancels when :math:`Q \ll P`.  Measured relative
        error against Van Loan (accurate there): <1e-10 for :math:`\Delta t \ge 10^{-6}`,
        ~1.4e-7 at :math:`\Delta t = 10^{-9}`.  Every lag this repository uses (``dt_eval``
        1e-3, ``dt`` 1e-2, ``dt_obs`` 1e-1) is far inside the safe range; a solver-order sweep
        below 1e-6 should switch to the :math:`\Sigma\Sigma^\top\Delta t + O(\Delta t^2)`
        expansion instead.

        Independent of :math:`z_0` (the noise is additive) and of :math:`\mu`, hence the
        signature takes only ``dt``.
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt}")
        a_drift, _, _ = self._np()
        p_inf = self.stationary_cov().detach().cpu().numpy().astype(_REF)
        exp_at = expm(a_drift * float(dt))
        q_dt = p_inf - exp_at @ p_inf @ exp_at.T
        # Symmetrise: Q is a covariance by construction and the product leaves an O(eps)
        # asymmetry that would otherwise fail a Cholesky in float32.
        return self._as_tensor(0.5 * (q_dt + q_dt.T))

    def stationary_mean(self) -> Tensor:
        r""":math:`\mathbb E_{\rho_\infty}[z] = \mu`.  ``(D,)``."""
        return self.mu.clone()

    def stationary_cov(self) -> Tensor:
        r""":math:`P` solving the Lyapunov equation :math:`AP + PA^\top + \Sigma\Sigma^\top = 0`.

        Unique and positive semi-definite because :math:`A` is Hurwitz (checked in
        ``__init__``).  ``scipy.linalg.solve_continuous_lyapunov(A, -Sigma Sigma^T)`` solves
        :math:`AX + XA^\top = -\Sigma\Sigma^\top` -- note the sign convention.
        """
        a_drift, sig, _ = self._np()
        p_inf = solve_continuous_lyapunov(a_drift, -(sig @ sig.T))
        return self._as_tensor(0.5 * (p_inf + p_inf.T))

    # -- exact densities -------------------------------------------------

    @staticmethod
    def _gauss_logpdf(x: Tensor, mean: Tensor, cov: Tensor) -> Tensor:
        r""":math:`\log \mathcal N(x;\ m, C)`, fully normalised.  ``(..., D) -> (...)``.

        Via Cholesky rather than ``inverse()``: ``logdet`` comes free from the diagonal and
        the solve is backward-stable, which matters because Gate 1 compares this against an
        independently computed reference at ~1e-12.
        """
        chol = torch.linalg.cholesky(cov)
        delta = (x - mean).unsqueeze(-1)
        sol = torch.linalg.solve_triangular(chol, delta, upper=False).squeeze(-1)
        log_det = 2.0 * torch.log(torch.diagonal(chol)).sum()
        d = x.shape[-1]
        return -0.5 * ((sol * sol).sum(-1) + log_det + d * math.log(2.0 * math.pi))

    def transition_log_density(self, z0: Tensor, z1: Tensor, dt: float) -> Tensor:
        r""":math:`\log p(z_1,\Delta t\mid z_0)
        = \log\mathcal N\big(z_1;\ m(z_0,\Delta t),\ Q(\Delta t)\big)`.

        Exact for the OU process -- **not** the Euler-Maruyama approximation
        :math:`\mathcal N(z_0 + f(z_0)\Delta t,\ \Sigma\Sigma^\top\Delta t)`.  The gap between
        the two is precisely the :math:`O(\Delta t)` bias of the §4 F1 pseudo-likelihood, so
        this method is the reference that quantifies it rather than a drop-in for it.
        """
        return self._gauss_logpdf(z1, self.transition_mean(z0, dt), self.transition_cov(dt))

    def stationary_log_density(self, z: Tensor) -> Tensor:
        r""":math:`\log\rho_\infty(z) = \log\mathcal N(z;\ \mu, P)`.

        Satisfies :class:`~mpinde.core.protocols.HasStationaryLogDensity`.  That protocol
        only promises "up to an additive constant"; here the constant is known, so the return
        value is **exactly** normalised and may be exponentiated directly.
        """
        return self._gauss_logpdf(z, self.mu, self.stationary_cov())

    # -- time-reversal structure (§6 axis 3b) ----------------------------

    def detailed_balance_residual(self) -> float:
        r""":math:`\lVert AP - PA^\top\rVert_F`; zero **iff** the process is reversible.

        The sharp criterion (Risken §6.4).  Equivalent to ":math:`A^{-1}\Sigma\Sigma^\top`
        symmetric" but stated without an inverse, so it stays well conditioned as :math:`A`
        approaches singularity.
        """
        a_drift, _, _ = self._np()
        p_inf = self.stationary_cov().detach().cpu().numpy().astype(_REF)
        return float(np.linalg.norm(a_drift @ p_inf - p_inf @ a_drift.T, ord="fro"))

    def entropy_production_rate(self) -> float:
        r"""Stationary entropy production rate :math:`e_p`, in closed form.  Units: nats/time.

        With :math:`D = \tfrac12\Sigma\Sigma^\top` the Fokker-Planck diffusion matrix, the
        stationary probability current of a Gaussian :math:`\rho_\infty = \mathcal N(\mu,P)`
        is :math:`J = (A + DP^{-1})(z-\mu)\rho_\infty`, since
        :math:`\nabla\rho_\infty = -P^{-1}(z-\mu)\rho_\infty`.  Writing
        :math:`B = A + DP^{-1}` for the irreversible part,

        .. math::
            e_p \;=\; \int \frac{J^\top D^{-1} J}{\rho_\infty}\,dz
                \;=\; \mathbb E\big[(z-\mu)^\top B^\top D^{-1} B (z-\mu)\big]
                \;=\; \operatorname{tr}\!\big(B^\top D^{-1} B P\big).

        (Seifert 2012, eq. 20, specialised to a linear diffusion.)  Reversibility gives
        :math:`AP = -D`, hence :math:`B = 0` and :math:`e_p = 0` exactly -- so the two
        presets bracket axis 3b with a known zero and a known non-zero.

        Requires :math:`\Sigma` full row rank (uniform ellipticity); a degenerate
        :math:`\Sigma` makes :math:`e_p` infinite whenever the current has a component in the
        noiseless directions, which is a different (hypoelliptic) calculation and is not
        implemented.
        """
        a_drift, sig, _ = self._np()
        diff_mat = 0.5 * (sig @ sig.T)
        if np.linalg.matrix_rank(diff_mat) < diff_mat.shape[0]:
            raise ValueError(
                "entropy_production_rate requires a full-rank Sigma Sigma^T (uniform "
                "ellipticity); the degenerate/hypoelliptic case is not implemented."
            )
        p_inf = self.stationary_cov().detach().cpu().numpy().astype(_REF)
        b_irrev = a_drift + diff_mat @ np.linalg.inv(p_inf)
        return float(np.trace(b_irrev.T @ np.linalg.solve(diff_mat, b_irrev) @ p_inf))

    def extra_repr(self) -> str:
        return (
            f"D={self.state_dim}, M={self.noise_dim}, "
            f"reversible={self.detailed_balance_residual() < 1e-10}"
        )
