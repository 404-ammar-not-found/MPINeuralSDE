"""Exactly-checkable stochastic testbeds for the Neural-SDE pipeline.

Every system here exposes the ``TrueDiagonalSDE`` interface -- ``state_dim``,
``f(t, z)``, ``g(t, z)``, bare call == drift -- so it drops into
``mpinode_sde.integrate.integrate_sde`` and ``integrate_ode`` unchanged, and
subclasses ``mpinode_core.systems.DynamicalSystem`` so parameters ride on
buffers (``.to(device)`` moves them) and ``hamiltonian`` defaults to NaN where
none exists.

Three rigs, in increasing order of how much they can hide:

``OrnsteinUhlenbeck``
    dz = theta*(mu - z) dt + sigma dW, diagonal, d-dimensional.  Additive
    noise => Ito == Stratonovich, so *both* repo solvers target the same law
    and the closed forms below are unambiguous ground truth::

        m(z0, t)  = mu + (z0 - mu) e^{-theta t}
        v(t)      = sigma^2/(2 theta) (1 - e^{-2 theta t})
        p(z1|z0)  = N(z1; m(z0,t), v(t))        (exact, not a discretisation)

    verified against the Fokker-Planck operator symbolically.  This is the rig
    where "the estimator is wrong" and "the solver is wrong" are separable.

``DoubleWellLangevin``
    dz = -grad U(z) dt + sigma dW with U(z) = sum_i (z_i^2 - a^2)^2 / 4.
    Gradient (gradient-flow) drift => the stationary law is Gibbs,
    p_inf(z) proportional to exp(-2 U(z) / sigma^2) -- metastability with an
    exactly known invariant measure.  ``log_stationary_density`` returns the
    UNNORMALISED log density (-2U/sigma^2); the partition function is left to
    the caller (quadrature in low d), so only *differences* of the returned
    values are meaningful.

``MultiplicativeNoiseLV`` / ``ConservativeNoiseLV``
    Lotka-Volterra with two structurally different noises, both with an exact
    law for the Hamiltonian H = delta*x - gamma*ln x + beta*y - alpha*ln y.
    See the class docstrings -- the Ito/Stratonovich distinction is *not*
    cosmetic here, it changes the answer.

PRECISION.  Parameters are stored as float32 buffers, matching
``mpinode_core.systems`` (a float64-buffer module would silently upcast the
pipeline's float32 states).  So a sigma passed as ``0.15`` is stored as
``0.15000000596``, and ``.to(torch.float64)`` preserves that rounding: the
closed forms are exact w.r.t. the STORED value, with a ~1e-7 relative floor
w.r.t. the decimal you typed.  When checking to better than 1e-7, read the
constant back off the module (``float(sys.sigma[0])``) instead of re-typing it.

Not re-exported from ``mpinode_sde/__init__.py``: import explicitly, e.g.
``from mpinode_sde.testbeds import OrnsteinUhlenbeck``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from mpinode_core.systems import DynamicalSystem, LotkaVolterra


def _param(value: float | Sequence[float] | torch.Tensor, dim: int,
           name: str) -> torch.Tensor:
    """Broadcast a scalar-or-sequence hyperparameter to a (dim,) float tensor."""
    t = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    if t.numel() == 1:
        t = t.expand(dim).clone()
    if t.numel() != dim:
        raise ValueError(f"{name} must be a scalar or length-{dim}, got {tuple(t.shape)}")
    return t


class OrnsteinUhlenbeck(DynamicalSystem):
    """d-dimensional diagonal OU process, dz = theta*(mu - z) dt + sigma dW.

    Linear drift + additive noise, so the transition law is Gaussian in closed
    form and Ito == Stratonovich (the Stratonovich->Ito correction
    ``0.5 * g * dg/dz`` vanishes for constant ``g``).  Components are
    independent, hence the joint density factorises over the last axis.

    ``theta``/``mu``/``sigma`` are scalars or length-``dim`` sequences and are
    stored as buffers, so ``.to(device)`` moves them.  ``theta > 0`` is
    required (the closed forms divide by it; theta = 0 is Brownian motion, a
    different process).
    """

    def __init__(self, dim: int = 2, theta: float = 1.0, mu: float = 0.0,
                 sigma: float = 0.1):
        super().__init__()
        self._dim = int(dim)
        theta_t = _param(theta, self._dim, "theta")
        sigma_t = _param(sigma, self._dim, "sigma")
        if bool((theta_t <= 0).any()):
            raise ValueError("theta must be strictly positive")
        if bool((sigma_t < 0).any()):
            raise ValueError("sigma must be non-negative")
        self.register_buffer("theta", theta_t)
        self.register_buffer("mu", _param(mu, self._dim, "mu"))
        self.register_buffer("sigma", sigma_t)

    @property
    def state_dim(self) -> int:
        return self._dim

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.theta * (self.mu - z)

    def f(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.forward(t, z)

    def g(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.sigma.expand_as(z)

    def transition_mean(self, z0: torch.Tensor,
                        dt: float | torch.Tensor) -> torch.Tensor:
        """E[z(t+dt) | z(t)=z0] = mu + (z0 - mu) exp(-theta*dt).  Shape of z0."""
        dt_t = torch.as_tensor(dt, dtype=z0.dtype, device=z0.device)
        return self.mu + (z0 - self.mu) * torch.exp(-self.theta * dt_t)

    def transition_var(self, dt: float | torch.Tensor) -> torch.Tensor:
        """Var[z(t+dt) | z(t)] = sigma^2/(2 theta) * (1 - exp(-2 theta dt)).

        Independent of ``z0`` (additive noise); shape ``(dim,)`` broadcast with
        ``dt``.  Diagonal covariance -- components are independent.
        """
        dt_t = torch.as_tensor(dt, dtype=self.sigma.dtype, device=self.sigma.device)
        return self.stationary_var() * (-torch.expm1(-2.0 * self.theta * dt_t))

    def stationary_mean(self) -> torch.Tensor:
        """mu -- the dt -> inf limit of ``transition_mean``."""
        return self.mu

    def stationary_var(self) -> torch.Tensor:
        """sigma^2/(2 theta) -- the dt -> inf limit of ``transition_var``."""
        return self.sigma ** 2 / (2.0 * self.theta)

    def log_transition_density(self, z0: torch.Tensor, z1: torch.Tensor,
                               dt: float | torch.Tensor) -> torch.Tensor:
        """log p(z1 | z0, dt), summed over the ``dim`` axis (joint, normalised).

        Exact -- the Gaussian transition kernel of the OU process, *not* an
        Euler-Maruyama approximation, so it is a valid reference for the
        EM pseudo-NLL's O(dt) discretisation bias.
        """
        mean = self.transition_mean(z0, dt)
        var = self.transition_var(dt).to(z1.dtype)
        elem = -0.5 * ((z1 - mean) ** 2 / var + torch.log(2.0 * math.pi * var))
        return elem.sum(dim=-1)


class DoubleWellLangevin(DynamicalSystem):
    """Overdamped Langevin in a separable double well, dz = -grad U dt + sigma dW.

    ``U(z) = sum_i (z_i^2 - a^2)^2 / 4`` so ``-grad U`` is
    ``z_i * (a^2 - z_i^2)``: minima at ``z_i = +-a``, barrier height
    ``a^4 / 4`` at the origin.  Constant ``sigma`` (additive noise, so again
    Ito == Stratonovich).

    The drift is a gradient flow, so the stationary Fokker-Planck equation has
    the zero-flux Gibbs solution ``p_inf(z) ~ exp(-2 U(z) / sigma^2)``
    (verified symbolically: the stationary FP residual is exactly 0).  The
    effective inverse temperature is ``2/sigma^2``; metastability sets in once
    ``2 * a^4 / (4 sigma^2)`` is large.
    """

    def __init__(self, dim: int = 1, well: float = 1.0, sigma: float = 1.0):
        super().__init__()
        self._dim = int(dim)
        sigma_t = _param(sigma, self._dim, "sigma")
        if bool((sigma_t <= 0).any()):
            raise ValueError("sigma must be strictly positive (it sets the temperature)")
        if not bool((sigma_t == sigma_t[0]).all()):
            raise ValueError("sigma must be isotropic; a per-dim sigma breaks the "
                             "Gibbs form exp(-2U/sigma^2)")
        self.register_buffer("well", _param(well, self._dim, "well"))
        self.register_buffer("sigma", sigma_t)

    @property
    def state_dim(self) -> int:
        return self._dim

    def potential(self, z: torch.Tensor) -> torch.Tensor:
        """U(z) = sum_i (z_i^2 - a^2)^2 / 4, summed over the ``dim`` axis."""
        return (((z ** 2 - self.well ** 2) ** 2) / 4.0).sum(dim=-1)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return z * (self.well ** 2 - z ** 2)

    def f(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.forward(t, z)

    def g(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.sigma.expand_as(z)

    def log_stationary_density(self, z: torch.Tensor) -> torch.Tensor:
        """UNNORMALISED log Gibbs density, ``-2 U(z) / sigma^2``.

        The normalising constant (partition function) is NOT included -- only
        differences of the returned values, or values exponentiated and
        normalised by quadrature, are meaningful.
        """
        return -2.0 * self.potential(z) / self.sigma[0] ** 2


class MultiplicativeNoiseLV(DynamicalSystem):
    """Lotka-Volterra with diagonal multiplicative noise g = diag(s1*x, s2*y).

    Generalises ``TrueDiagonalSDE(mode="multiplicative")`` to a *per-dimension*
    sigma, which is what makes the Hamiltonian law's structure identifiable
    (``gamma`` pairs with ``s1``, ``alpha`` with ``s2``; a scalar sigma cannot
    tell those apart).  Noise vanishes at z=0, so the positive quadrant is
    invariant.

    Exact laws for ``H = delta*x - gamma*ln x + beta*y - alpha*ln y``
    (all verified symbolically; ``grad H . f = 0`` and
    ``Hess H = diag(gamma/x^2, alpha/y^2)`` exactly):

    ITO reading (``solver="euler"``)::

        dH = 0.5*tr(g g^T Hess H) dt + grad H^T g dW
           = 0.5*(gamma*s1^2 + alpha*s2^2) dt + grad H^T g dW
        => d E[H]/dt = 0.5*(gamma*s1^2 + alpha*s2^2)          (a CONSTANT)

    STRATONOVICH reading (``solver="heun"``, the repo default) -- the extra
    Ito drift ``0.5*g*dg/dz = (s1^2 x/2, s2^2 y/2)`` contributes
    ``grad H . c = 0.5*(s1^2 (delta x - gamma) + s2^2 (beta y - alpha))``,
    and the -gamma/-alpha terms cancel the constant above::

        d E[H]/dt = 0.5*(s1^2*delta*E[x] + s2^2*beta*E[y])    (STATE-DEPENDENT)

    The two agree only where ``delta*x + beta*y == gamma + alpha`` (for
    s1 == s2), which the deterministic orbit satisfies *on time average*
    (<x> = gamma/delta, <y> = alpha/beta) but not pointwise.  Use
    ``ham_rate_ito`` / ``ham_rate_stratonovich`` rather than assuming.
    """

    def __init__(self, system: LotkaVolterra | None = None,
                 sigma: float | tuple[float, float] = (0.05, 0.05)):
        super().__init__()
        self.system = LotkaVolterra() if system is None else system
        sigma_t = _param(sigma, 2, "sigma")
        if bool((sigma_t < 0).any()):
            raise ValueError("sigma must be non-negative")
        self.register_buffer("sigma", sigma_t)

    @property
    def state_dim(self) -> int:
        return 2

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.system(t, z)

    def f(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.system(t, z)

    def g(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.sigma * z.abs()

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        return self.system.hamiltonian(z)

    def ham_rate_ito(self) -> torch.Tensor:
        """d E[H]/dt under the Ito reading: 0.5*(gamma*s1^2 + alpha*s2^2), scalar."""
        s = self.sigma
        return 0.5 * (self.system.gamma * s[0] ** 2 + self.system.alpha * s[1] ** 2)

    def ham_rate_stratonovich(self, z: torch.Tensor) -> torch.Tensor:
        """d E[H]/dt integrand under the Stratonovich reading, per state.

        ``0.5*(s1^2*delta*x + s2^2*beta*y)`` -- take the ensemble mean over the
        batch axis to get d E[H]/dt at that time.  Shape ``z.shape[:-1]``.
        """
        s = self.sigma
        return 0.5 * (s[0] ** 2 * self.system.delta * z[..., 0]
                      + s[1] ** 2 * self.system.beta * z[..., 1])


class ConservativeNoiseLV(DynamicalSystem):
    """Lotka-Volterra with noise tangent to the level sets of H (Stratonovich).

    dz = J(z) grad H dt + sigma * J(z) grad H o dW, i.e. drift and diffusion
    are *parallel*: the SDE is a random time change of the LV flow,
    ``dz = f(z) (dt + sigma o dW)``.  Because the Stratonovich chain rule is
    the ordinary one,

        dH = grad H^T o dz = (grad H^T J grad H)(dt + sigma o dW) = 0

    exactly and PATHWISE, for any sigma (even state-dependent), since J is
    antisymmetric.  Under Ito (``solver="euler"``) the chain rule gains
    ``0.5 * tr(g g^T Hess H) dt >= 0`` and H drifts up -- the distinction is
    the whole point of this rig.

    Coordinates: this implementation works in the repo's ``(x, y)``, because
    that is what ``integrate_sde``, ``hamiltonian`` and ``evaluate_sde``
    consume.  LV is *not* canonically Hamiltonian there -- it is Poisson with
    the state-dependent structure matrix

        J(x, y) = x*y * [[0, -1], [1, 0]]        (``poisson_matrix``)

    and ``f_LV == J grad H`` exactly.  The Darboux chart is the log map
    ``u = ln x, v = ln y``, in which ``J`` becomes the constant canonical
    ``[[0,-1],[1,0]]`` (both identities checked symbolically).  Conservation
    needs only antisymmetry of ``J``, so it holds in either chart; ``(x, y)``
    is chosen so no coordinate change is needed at the call site.

    CAVEAT -- one Brownian motion, not d of them.  ``integrate_sde`` multiplies
    ``g`` elementwise by INDEPENDENT per-component increments.  With
    independent increments the two columns ``(g1, 0)`` and ``(0, g2)`` are not
    individually tangent to a level set and H is *not* conserved.  Pass a
    rank-1 noise block from ``common_brownian`` (identical across the ``d``
    axis) to realise the single-driver SDE above.
    """

    def __init__(self, system: LotkaVolterra | None = None, sigma: float = 0.1):
        super().__init__()
        self.system = LotkaVolterra() if system is None else system
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        self.sigma = float(sigma)

    @property
    def state_dim(self) -> int:
        return 2

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.system(t, z)

    def f(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.system(t, z)

    def g(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """sigma * J grad H == sigma * f -- tangent to the level set of H."""
        return self.sigma * self.system(t, z)

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        return self.system.hamiltonian(z)

    def grad_hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        """grad H = (delta - gamma/x, beta - alpha/y).  Shape of ``z``."""
        s = self.system
        return torch.stack([s.delta - s.gamma / z[..., 0],
                            s.beta - s.alpha / z[..., 1]], dim=-1)

    def poisson_matrix(self, z: torch.Tensor) -> torch.Tensor:
        """J(z) = x*y * [[0, -1], [1, 0]], shape ``z.shape[:-1] + (2, 2)``.

        Antisymmetric, and ``J grad H == f_LV`` exactly -- the two facts that
        make the tangent noise conservative.
        """
        xy = z[..., 0] * z[..., 1]
        base = torch.tensor([[0.0, -1.0], [1.0, 0.0]],
                            dtype=z.dtype, device=z.device)
        return xy[..., None, None] * base


def common_brownian(n_steps: int, batch: int, dim: int, *,
                    generator: torch.Generator | None = None,
                    dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Rank-1 noise block for ``integrate_sde(noise=...)``: (n_steps, batch, dim).

    One scalar Brownian increment per (step, batch row), broadcast across the
    ``dim`` axis, so ``g * dW`` drives the state along the single vector
    ``g(z)`` instead of ``d`` independent directions.  Required by
    ``ConservativeNoiseLV``; drawn on CPU via ``generator`` for cross-device
    reproducibility, exactly as ``integrate_sde`` does.
    """
    single = torch.randn((n_steps, batch, 1), generator=generator, dtype=dtype)
    return single.expand(n_steps, batch, dim).contiguous()


__all__ = [
    "ConservativeNoiseLV",
    "DoubleWellLangevin",
    "MultiplicativeNoiseLV",
    "OrnsteinUhlenbeck",
    "common_brownian",
]
