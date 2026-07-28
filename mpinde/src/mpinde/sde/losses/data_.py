"""Data-fit objectives.  Wave-0 content: the ``sigma -> 0`` anchor only.

Paper section: §4 F1 (pathwise MSE is the wrong data loss), §2 Gate 2.

This module currently holds **one** loss, :class:`PathwiseMSE`, and it is here as the
deterministic-limit anchor and as the negative control -- not as a recommended objective.
The admissible replacements F1 names (Euler / Ozaki / Ait-Sahalia transition-density
pseudo-likelihood, signature-kernel scoring rule, MMD, Sinkhorn on marginals, latent-SDE
ELBO, SDE-GAN) are Wave 1 and land beside it.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch.nn.functional as F  # noqa: N812  (torch's own conventional alias)
from torch import Tensor

__all__ = ["PathwiseMSE"]


class PathwiseMSE:
    """``L_data = mean_{t,b,d} (z_pred - z_true)^2`` -- the published ODE data loss (§2).

    ================================================================
    READ THIS BEFORE USING IT.  §4 F1: this loss is wrong for an SDE.
    ================================================================

    Trajectories of an SDE are **random**.  Against a single realisation ``z_true``, the
    minimiser of a per-timestep squared error is the conditional *mean* path, and the only
    way a model with a stochastic term can reduce the variance of its own predictions
    around that mean is to shrink the term producing it.  So this objective pushes
    ``g_phi -> 0`` and simultaneously forces ``f_theta`` to absorb the realised noise as if
    it were signal: the fitted drift bends toward whatever excursion this particular
    Brownian path happened to take.  The model that wins is a Neural ODE.  The failure is
    silent -- the loss goes down the whole time -- and the diagnostic that catches it is
    ``MPINeuralSDE.g_phi_norm()`` logged per epoch (§4 F2).

    **Admissible only under common random numbers.**  If the *same* Brownian path drives
    the reference and the model, the map ``W -> z`` is deterministic and pathwise
    comparison is a legitimate strong-error criterion (this is exactly the strong-
    convergence setting of §4 F5, and it is what makes the ``sigma -> 0`` gate meaningful,
    where the noise is zero and CRN is vacuous).  CRN requires synthetic data -- there is
    no Brownian path to share with a real measurement -- and F1 requires that it be
    *declared*.  Hence the mandatory keyword: ``PathwiseMSE(crn=True)`` is a statement, on
    the record and greppable, that the caller has arranged a shared
    :class:`torchsde.BrownianInterval`.  ``crn=False`` raises rather than warns, because a
    warning in a training loop is a line of scrollback nobody reads.

    Passing ``crn=True`` without actually sharing the path is the §9 "CRN leakage" attack
    and cannot be checked from inside this object -- see ``core.seeding`` for the
    ``halfway_tree`` hazard that makes a shared ``BrownianInterval`` stop being shared when
    two runs query it on different time grids.

    Weighting: single-term loss, so ``__call__`` and :meth:`terms` return the same number;
    the composite objective applies ``lambda`` from :class:`~mpinde.core.config.SDEConfig`.
    Applying a weight here as well would double-count it.
    """

    name = "data_pathwise_mse"

    def __init__(self, *, crn: bool) -> None:
        if not crn:
            raise ValueError(
                "PathwiseMSE requires common random numbers (§4 F1): against an "
                "independent noise realisation it drives g_phi -> 0 and makes the drift "
                "absorb the noise. Share one BrownianInterval between reference and model "
                "and pass crn=True, or use a distributional data loss "
                "(pseudo-likelihood / sig-kernel score / MMD / Sinkhorn)."
            )
        self.crn = crn
        self._last: Tensor | None = None

    def __call__(self, pred: Tensor, true: Tensor) -> Tensor:
        """Args: ``pred``, ``true`` both ``(T, B, D)`` (Convention 1).  Returns a 0-d tensor."""
        if pred.shape != true.shape:
            raise ValueError(
                f"shape mismatch: pred {tuple(pred.shape)} vs true {tuple(true.shape)}"
            )
        loss = F.mse_loss(pred, true)
        self._last = loss
        return loss

    def terms(self) -> Mapping[str, Tensor]:
        if self._last is None:
            raise RuntimeError("terms() called before __call__")
        return {"data": self._last}
