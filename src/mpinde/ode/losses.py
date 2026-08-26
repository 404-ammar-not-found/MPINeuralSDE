"""The four terms of the published MPINeuralODE objective (§2).

Spec section: §2, "Objective".  Implements

.. math::

    L = L_\\text{data}
      + \\lambda_\\text{phys} L_\\text{phys}
      + \\lambda_\\text{cont} L_\\text{cont}
      + \\lambda_\\text{reg} \\lVert \\theta \\rVert_1

with the published weights ``lambda_phys = 10``, ``lambda_cont = 1``,
``lambda_reg = 1e-5``.  These weights are **not** inherited by the SDE stack: §4 F7 says a
log-likelihood, a kernel score and an MSE do not share units, so a weight tuned against
two MSEs carries no information once one term is a likelihood.

Reference: Yang, Malpica-Morales, Papadakis Wood & Kalliadasis, *MPINeuralODE*,
AI4Physics @ ICML 2026.  This is settled work reimplemented as a §6 baseline and as the
``sigma -> 0`` limiting case of §2 Gate 2 -- not re-derived and not tuned.

Shapes follow ``core.protocols`` Convention 1: trajectories are ``(T, B, D)``, states are
``(B, D)``.

**Numerical-convention note.**  Every term here is a deterministic functional of a single
trajectory.  :func:`trajectory_mse` is pathwise MSE, which is the *correct* data loss for
an ODE and an *inadmissible* one for an SDE unless common random numbers are declared
(§4 F1): against a stochastic target it forces the drift to absorb noise and drives
``g_phi -> 0``.  Likewise :func:`continuity_residual` is a pointwise penalty against a
single true state; for an SDE the segment end is a *distribution* and this exact term
becomes the variance-collapse bias of §4 F2.  Both are reproduced faithfully here because
they define the deterministic predecessor; neither should be lifted into ``sde/losses/``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F  # noqa: N812  (torch's own conventional alias)
from torch import Tensor, nn

__all__ = [
    "MPINeuralODELoss",
    "continuity_residual",
    "l1_penalty",
    "physics_residual",
    "trajectory_mse",
]

#: A drift: ``(t, z) -> f(t, z)`` with ``t`` a scalar tensor and ``z`` of shape ``(B, D)``.
DriftFn = Callable[[Tensor, Tensor], Tensor]


def trajectory_mse(pred: Tensor, true: Tensor) -> Tensor:
    """``L_data``: mean-squared error of the integrated rollout.

    .. math:: L_\\text{data} = \\frac{1}{TBD} \\sum_{t,b,d}
              \\bigl( \\hat z_{tbd} - z^\\text{true}_{tbd} \\bigr)^2

    Both arguments are ``(T, B, D)``.  The mean is over *all* axes, so the value is
    independent of ``T`` and ``B`` and a MIC run with ``K`` segments is directly
    comparable to a single-shot rollout of the same horizon (§8.9, equal treatment).
    """
    if pred.shape != true.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs true {tuple(true.shape)}")
    return F.mse_loss(pred, true)


def physics_residual(
    field: DriftFn,
    f_phys: DriftFn,
    pred_states: Tensor,
    true_states: Tensor,
    t: Tensor | None = None,
) -> Tensor:
    """``L_phys``: the **symmetric** vector-field residual (§2).

    .. math:: L_\\text{phys} = \\tfrac{1}{2} \\Bigl(
              \\mathbb{E}_{z \\in \\hat Z} \\lVert f_\\theta(z) - f_\\text{phys}(z) \\rVert^2
              + \\mathbb{E}_{z \\in Z^\\text{true}} \\lVert f_\\theta(z) - f_\\text{phys}(z)
              \\rVert^2 \\Bigr)

    "Symmetric" means the residual is evaluated over the union of the **predicted** and the
    **true** collocation sets, each weighted ``1/2``.  Neither half alone is sufficient:
    scored only on ``Z^true`` the residual never sees the states the model actually visits
    when it is wrong, so it cannot correct an excursion; scored only on ``\\hat Z`` the
    model can wander somewhere the residual happens to be small and stay there.

    Gradients flow into ``pred_states`` as well as into ``theta`` -- the predicted
    collocation points are an output of the solver, and letting the residual pull on them
    is what couples this term to the rollout rather than leaving it a free-floating
    regulariser.  ``f_phys`` is evaluated under ``no_grad``: it is data, not a model.

    Args:
        field: the learned ``f_theta``.
        f_phys: the approximate physics ``f_phys``.  §9 "circularity": if this is the
            *exact* generating law the comparison is void, so the honest experiments run
            it approximate, misspecified and absent.
        pred_states, true_states: ``(T, B, D)`` (or any shape whose last axis is ``D``);
            flattened to collocation sets internally.
        t: evaluation time, default ``0``.  Every system in the §5 ladder is autonomous,
            so this is a formality that keeps the ``DynamicalSystem.drift`` signature.

    Note:
        The published implementation subsampled 64 random points from each set per step.
        This version uses the **full** collocation sets: it removes an unjustified magic
        number and an RNG dependency from the loss, is deterministic, and costs one MLP
        forward pass on a few thousand points.
    """
    if pred_states.shape[-1] != true_states.shape[-1]:
        raise ValueError(
            f"state dim mismatch: {pred_states.shape[-1]} vs {true_states.shape[-1]}"
        )
    t_eval = torch.zeros((), device=pred_states.device, dtype=pred_states.dtype) if t is None else t

    total = torch.zeros((), device=pred_states.device, dtype=pred_states.dtype)
    for states in (pred_states, true_states):
        pts = states.reshape(-1, states.shape[-1])
        with torch.no_grad():
            target = f_phys(t_eval, pts)
        total = total + F.mse_loss(field(t_eval, pts), target)
    return 0.5 * total


def continuity_residual(seg_ends: Tensor, true_starts: Tensor) -> Tensor:
    """``L_cont``: the multiple-shooting interface penalty (§2).

    .. math:: L_\\text{cont} = \\frac{1}{K-1} \\sum_{k=1}^{K-1}
              \\bigl\\lVert \\hat z_{k-1}(t_k) - z^\\text{true}(t_k) \\bigr\\rVert^2

    Args:
        seg_ends: ``(K-1, B, D)``, the *predicted* endpoint of segments ``0 .. K-2``.
        true_starts: ``(K-1, B, D)``, the **ground-truth** state at the corresponding
            interface times ``t_1 .. t_{K-1}``.

    Warning:
        ``true_starts`` must be the **true trajectory state at the next interface**, never
        the detached shooting initial condition of the next segment.  In the standard
        multiple-shooting arrangement the next segment is launched from
        ``seg_ends[k].detach()``, so passing *that* as the target computes
        ``mse(x, x.detach())``, which is **identically zero with identically zero
        gradient**: the term silently disappears and ``MIC`` degenerates into ``K``
        independent short rollouts.  This is the single easiest thing to get wrong in the
        whole method and it fails silently -- the loss curve looks fine.
    """
    if seg_ends.shape != true_starts.shape:
        raise ValueError(
            f"shape mismatch: seg_ends {tuple(seg_ends.shape)} vs "
            f"true_starts {tuple(true_starts.shape)}"
        )
    return F.mse_loss(seg_ends, true_starts)


def l1_penalty(model: nn.Module) -> Tensor:
    """``||theta||_1``: sum of absolute values of every trainable parameter.

    A *sum*, not a mean, matching the published objective -- so the effective strength of
    ``lambda_reg`` scales with parameter count and cannot be compared across
    architectures without rescaling.  Stated because §2 fixes the architecture, which is
    the only reason that is harmless here.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return torch.zeros(())
    return torch.stack([p.abs().sum() for p in params]).sum()


class MPINeuralODELoss:
    """Weighted composite of the four terms; satisfies ``core.protocols.Loss``.

    Takes the already-computed *unweighted* terms rather than computing the rollout
    itself: the rollout differs between the single-shot and the MIC branch (that is the
    entire difference between the methods), and duplicating the training loop inside the
    loss object is how the two branches drift apart.

    :meth:`terms` returns the unweighted terms as **live graph-attached tensors**, which
    is what §4 F7 needs to take per-term gradient norms
    (``torch.autograd.grad(term, params, retain_graph=True)``) when diagnosing gradient
    imbalance.  Detaching them here would delete the diagnostic.
    """

    name = "mpineuralode"

    def __init__(
        self,
        lambda_phys: float = 10.0,
        lambda_cont: float = 1.0,
        lambda_reg: float = 1e-5,
    ) -> None:
        self.lambda_phys = lambda_phys
        self.lambda_cont = lambda_cont
        self.lambda_reg = lambda_reg
        self._terms: dict[str, Tensor] = {}

    def __call__(
        self,
        data: Tensor,
        phys: Tensor | None = None,
        cont: Tensor | None = None,
        reg: Tensor | None = None,
    ) -> Tensor:
        """Return ``L``.  A ``None`` term is OFF: it contributes exactly zero to the sum and
        is **absent** from :meth:`terms`, never recorded as a term that is present and 0.0.

        WHY ABSENT RATHER THAN ZERO.  ``train`` logs :meth:`terms` verbatim into
        ``TrainResult.history``, and §6's ablation grid is read back out of that history.  While
        an unused term was recorded as ``0.0``, an NN row ("physics off") and a PINN row whose
        physics term had silently died were the *same bytes* -- so no ablation cell built on
        this ledger was falsifiable.  That is the OFF-vs-SILENTLY-ZERO half of the loss-term
        class guard in ``tests/test_integration.py``, and the SDE stack already gets it right
        by omitting the key (``sde/train.py::_terms``).  The two stacks now agree.
        """
        supplied = {"data": data, "phys": phys, "cont": cont, "reg": reg}
        self._terms = {k: v for k, v in supplied.items() if v is not None}
        zero = torch.zeros((), device=data.device, dtype=data.dtype)
        phys = zero if phys is None else phys
        cont = zero if cont is None else cont
        reg = zero if reg is None else reg
        return data + self.lambda_phys * phys + self.lambda_cont * cont + self.lambda_reg * reg

    def terms(self) -> Mapping[str, Tensor]:
        """Unweighted per-term values from the last :meth:`__call__`, still differentiable.

        Contains a key **only** for a term the caller actually supplied; see :meth:`__call__`.
        """
        return dict(self._terms)

    def weights(self) -> Mapping[str, float]:
        """The effective ``lambda`` per term -- §4 F7 requires reporting them."""
        return {
            "data": 1.0,
            "phys": self.lambda_phys,
            "cont": self.lambda_cont,
            "reg": self.lambda_reg,
        }
