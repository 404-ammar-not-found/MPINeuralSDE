"""Multiple-shooting continuity terms.  Wave-0 content: the naive port, as a control.

Paper section: §4 F2 (variance collapse through the continuity penalty), §2 Gate 2.

The correct stochastic forms -- LNA transition density (the established MSS approach),
distributional continuity via W2/MMD between segment-end ensembles, diffusion-bridge /
pinned formulations, and seeded-CRN pathwise matching -- are Wave 1 and land beside
:class:`PointwiseContinuity`, which stays as the thing they are measured against.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch.nn.functional as F  # noqa: N812  (torch's own conventional alias)
from torch import Tensor

__all__ = ["PointwiseContinuity"]


class PointwiseContinuity:
    """``L_cont = mean_k ||zhat_{k-1}(end) - z_true(t_k)||^2`` -- the published ODE term (§2).

    ==================================================================
    THIS CLASS IS THE §4 F2 FAILURE MODE IN CODE FORM.  Not a default.
    ==================================================================

    Deterministically this is exactly right: the segment end is a point, truth is a point,
    and penalising their distance stitches the shooting segments together.  Stochastically
    the segment end is a **distribution** -- ``zhat_{k-1}(end)`` given the segment's initial
    condition is spread with covariance ``~ int g g^T dt`` -- and the target ``z_true(t_k)``
    is one draw from (approximately) that distribution.  The expected penalty therefore
    decomposes into a mean-mismatch part *plus* the variance of the model's own segment end,

        E||zhat - z_true||^2 = ||E zhat - E z_true||^2 + tr Cov(zhat) + tr Cov(z_true),

    and only the last term is beyond the model's reach.  Minimising over ``phi`` drives
    ``tr Cov(zhat) -> 0``, i.e. ``g_phi -> 0``: a bias term with no noise level at which it
    is satisfied.  F2 flags this as the most likely single point of failure of the whole
    method, precisely because ``L_cont`` is the ingredient the method is named after.

    It is kept for two jobs, both of which need the *naive* version and not a fixed one:

    1. the ``sigma -> 0`` anchor (§2 Gate 2) -- at zero noise the segment end is a point
       again and this term must coincide with the ODE stack's, term for term;
    2. the negative control Wave 1's distributional continuity terms are compared against.
       Reporting "our continuity term does not collapse ``g_phi``" is only a claim if the
       one that does collapse it was run under the same conditions.

    **Whenever this loss is active, ``MPINeuralSDE.g_phi_norm()`` must be logged per
    epoch** and checked against the collapse floor ``sqrt(D) * g_min``.

    Implementation note: the published ODE loss averages a per-interface ``mse_loss`` over
    the interfaces; with equal-shaped interfaces that is identical to one ``mse_loss`` over
    the stacked tensor, so this is the same number, computed once.

    Weighting: single-term loss, so ``__call__`` and :meth:`terms` agree; the composite
    objective applies ``lambda_cont`` from :class:`~mpinde.core.config.SDEConfig`.
    """

    name = "cont_pointwise"

    def __init__(self) -> None:
        self._last: Tensor | None = None

    def __call__(self, seg_end: Tensor, z_true: Tensor) -> Tensor:
        """Args.

        seg_end: ``(K-1, B, D)`` -- the predicted terminal state of each segment that has a
            successor, stacked over interfaces.
        z_true: ``(K-1, B, D)`` -- the **true** state at the corresponding interface time.
            Against truth, not against the next segment's detached initial condition: the
            published ODE definition (§2) is explicit about this, and the detached-IC
            variant supplies no gradient toward the data at all.

        Returns a 0-d tensor.
        """
        if seg_end.shape != z_true.shape:
            raise ValueError(
                f"shape mismatch: seg_end {tuple(seg_end.shape)} vs z_true {tuple(z_true.shape)}"
            )
        loss = F.mse_loss(seg_end, z_true)
        self._last = loss
        return loss

    def terms(self) -> Mapping[str, Tensor]:
        if self._last is None:
            raise RuntimeError("terms() called before __call__")
        return {"cont": self._last}
