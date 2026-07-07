"""diffrax integration wrappers: Dopri5 for ODE truth, Euler–Maruyama for the SDE.

Both return trajectories shaped (T, batch, d), matching the torch pipeline's
odeint convention.
"""
from __future__ import annotations

import diffrax
import jax
import jax.numpy as jnp
import lineax


def integrate_ode(f, z0, ts, *, rtol: float = 1e-8, atol: float = 1e-8,
                  max_steps: int = 16 ** 5):
    """Batched Dopri5 rollout of dz = f(t, z) dt.  z0: (B, d), ts: (T,)."""
    term = diffrax.ODETerm(lambda t, y, args: f(t, y))
    solver = diffrax.Dopri5()
    ctrl = diffrax.PIDController(rtol=rtol, atol=atol)
    saveat = diffrax.SaveAt(ts=ts)

    def one(y0):
        sol = diffrax.diffeqsolve(
            term, solver, t0=ts[0], t1=ts[-1], dt0=None, y0=y0,
            stepsize_controller=ctrl, saveat=saveat, max_steps=max_steps,
        )
        return sol.ys

    return jnp.swapaxes(jax.vmap(one)(z0), 0, 1)


_SDE_SOLVERS = {
    "euler": diffrax.Euler,    # Ito, order 1 deterministic
    "heun":  diffrax.Heun,     # Stratonovich, order 2 deterministic
}


def integrate_sde(field, z0, ts, *, dt: float, key: jax.Array,
                  solver: str = "heun",
                  span: tuple[float, float] | None = None,
                  max_steps: int | None = None):
    """Batched SDE rollout of dz = f dt + g dW (diagonal noise).

    field must expose .f(t, y) and .g(t, y) (g returns the diagonal, shape (d,)).
    One independent Brownian path per batch element. "heun" reads the noise
    as Stratonovich — for the near-zero / weakly state-dependent diffusions
    used here the Ito correction 0.5*g*dg/dy is negligible, and its order-2
    drift accuracy is what lets the g->0 limit reproduce dopri5 numbers.

    span: concrete Python floats (t_lo, t_hi) covering [ts[0], ts[-1]] — the
    Brownian tree needs static bounds, and ts is traced under jit, so callers
    inside jit must pass it explicitly.
    """
    d = z0.shape[-1]
    if span is None:
        span = (float(ts[0]), float(ts[-1]))  # only valid on concrete ts
    if max_steps is None:
        max_steps = int((span[1] - span[0]) / dt) + 16
    drift = diffrax.ODETerm(lambda t, y, args: field.f(t, y))
    solver = _SDE_SOLVERS[solver]()
    saveat = diffrax.SaveAt(ts=ts)

    def diffusion_vf(t, y, args):
        return lineax.DiagonalLinearOperator(field.g(t, y))

    def one(y0, k):
        bm = diffrax.VirtualBrownianTree(
            t0=span[0] - dt, t1=span[1] + dt, tol=dt / 2,
            shape=(d,), key=k)
        terms = diffrax.MultiTerm(drift, diffrax.ControlTerm(diffusion_vf, bm))
        sol = diffrax.diffeqsolve(
            terms, solver, t0=ts[0], t1=ts[-1], dt0=dt, y0=y0,
            saveat=saveat, max_steps=max_steps,
        )
        return sol.ys

    keys = jax.random.split(key, z0.shape[0])
    return jnp.swapaxes(jax.vmap(one)(z0, keys), 0, 1)
