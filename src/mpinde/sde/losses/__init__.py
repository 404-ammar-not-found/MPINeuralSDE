"""SDE objectives (§4 F1/F2/F11).

``data_.py`` data losses, ``physics.py`` the anchors (drift residual, drift-diffusion
coupling, Fokker-Planck, martingale), ``continuity.py`` the stochastic analogues of the
MIC shooting penalty.  All implement ``mpinde.core.protocols.Loss``.

Two of the losses here are objectives the failure registry says are *wrong* for an SDE:
:class:`PathwiseMSE` is §4 F1 and :class:`PointwiseContinuity` is §4 F2.  They are here
because §2 Gate 2 needs the ODE stack's exact terms to compare against, and because the
replacements are only a claim if the things they replace were run under identical
conditions.  Read each class docstring before using one as a default.

The repairs now ship beside them -- the two family-A levels :class:`EulerMaruyamaNLL`
(route A1) and :class:`LocalLinearizationNLL` (route A2, the same score with the drift
linearised *inside* the interval instead of frozen at its left endpoint), and the two
family-C levels :class:`LNAContinuity` (interval-wise, the Zimmer & Sahle form) and
:class:`LNABoundaryContinuity` (segment-boundary; the one under which the MIC axis is not
inert, and whose bias is set entirely by the segment length -- read its table).  **All four
are Gaussian log scores and are measured in nats per transition**, while the two MSE anchors
are means over scalars.  That difference is intrinsic (see ``data_.py``'s reduction-convention
section) and is exactly why §4 F7 says the ODE-tuned lambdas do not transfer: a fixed
``lambda`` calibrated against a squared error means nothing against a log-likelihood.

Weighting convention, repo-wide: these losses return their **unweighted** value;
``lambda_phys`` / ``lambda_cont`` / ``lambda_reg`` are applied once, by the composite
objective, from :class:`~mpinde.core.config.SDEConfig`.  ``Loss.__call__`` is documented as
returning the weighted objective, which for a single-term loss is the same number -- taking
a weight here as well is how a lambda gets applied twice.
"""

import torch
from torch import Tensor, nn

from mpinde.sde.losses.continuity import (
    LNABoundaryContinuity,
    LNAContinuity,
    PointwiseContinuity,
    lna_moments,
)
from mpinde.sde.losses.data_ import (
    EulerMaruyamaNLL,
    LocalLinearizationNLL,
    PathwiseMSE,
    gaussian_nll,
)
from mpinde.sde.losses.physics import (
    CLEConsistency,
    DriftResidual,
    FluctuationDissipation,
    covariance_rate,
)

__all__ = [
    "CLEConsistency",
    "DriftResidual",
    "EulerMaruyamaNLL",
    "FluctuationDissipation",
    "LNABoundaryContinuity",
    "LNAContinuity",
    "LocalLinearizationNLL",
    "PathwiseMSE",
    "PointwiseContinuity",
    "covariance_rate",
    "gaussian_nll",
    "l1_penalty",
    "lna_moments",
]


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
