"""SDE-mode losses (pure PyTorch).

``em_nll_loss`` is the stage-1 replacement for pathwise trajectory MSE: the
Euler–Maruyama transition pseudo-likelihood, which identifies drift AND
diffusion from the transition statistics of the observed trajectory —
no model rollout is needed for the data term.

The physics residual, continuity, and L1 terms mirror
``mpinode.losses`` and apply to the drift unchanged.
"""
from __future__ import annotations

import math

import torch


def data_mse(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - true) ** 2)


def em_nll_loss(field, traj: torch.Tensor, ts: torch.Tensor,
                *, var_eps: float = 1e-10) -> torch.Tensor:
    """Mean per-transition Gaussian NLL under the Euler–Maruyama scheme.

    traj: observed states, shape (T, ..., d); ts: (T,).
    Transition model: z_{k+1} | z_k ~ N(z_k + f(z_k) dt_k, diag(g(z_k)^2 dt_k)).
    """
    dt = (ts[1:] - ts[:-1]).reshape((-1,) + (1,) * (traj.ndim - 1))
    z, z_next = traj[:-1], traj[1:]
    f = field.f(ts[0], z)   # fields are autonomous; broadcasts over (T-1, ..., d)
    g = field.g(ts[0], z)
    mean = z + f * dt
    var = g ** 2 * dt + var_eps
    nll = 0.5 * ((z_next - mean) ** 2 / var + torch.log(2.0 * math.pi * var))
    return torch.mean(nll)


def physics_residual(field, f_true, pred_states: torch.Tensor,
                     true_states: torch.Tensor,
                     *, n_sample: int,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """Symmetric drift residual: MSE(f_theta, f_true) sampled over both the
    predicted and the ground-truth collocation states (mirrors the torch loss).

    ``field(t0, pts)`` is the drift. Sampling indices are drawn on CPU via the
    passed generator (reproducible, MPS/CUDA-safe) then moved to the states'
    device for indexing.
    """
    device = pred_states.device
    t0 = torch.zeros((), device=device)
    loss = torch.zeros((), device=device)
    for states in (pred_states, true_states):
        flat = states.reshape(-1, states.shape[-1])
        n_total = flat.shape[0]
        if n_total == 0:  # skip empty set (mirrors torch)
            continue
        n = min(n_sample, n_total)
        idx = torch.randperm(n_total, generator=generator)[:n].to(device)
        pts = flat[idx]
        loss = loss + torch.mean((field(t0, pts) - f_true(t0, pts)) ** 2)
    return loss * 0.5


def continuity_loss(seg_endpoints, seg_true_starts, *,
                    device: torch.device | str | None = None) -> torch.Tensor:
    """Ties each segment's predicted endpoint to the true state at the next
    boundary. Both args: lists of (B, d) tensors, aligned so that
    seg_endpoints[k] should equal seg_true_starts[k].

    ``device`` places the empty-list zero on the caller's device — without it a
    CPU scalar would be added to a CUDA loss total and error."""
    if not seg_endpoints:
        return torch.zeros((), device=device)
    terms = [torch.mean((e - s) ** 2)
             for e, s in zip(seg_endpoints, seg_true_starts)]
    return sum(terms) / len(terms)


def l1_penalty(field) -> torch.Tensor:
    return sum(p.abs().sum() for p in field.parameters())
