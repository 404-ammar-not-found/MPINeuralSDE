"""SDE objectives (§4 F1/F2/F11).

``data_.py`` data losses, ``physics.py`` the anchors (drift residual, drift-diffusion
coupling, Fokker-Planck, martingale), ``continuity.py`` the stochastic analogues of the
MIC shooting penalty.  All implement ``mpinde.core.protocols.Loss``.

**Wave 0 ships only the ``sigma -> 0`` anchors**, and two of the three are objectives the
failure registry says are *wrong* for an SDE: :class:`PathwiseMSE` is §4 F1 and
:class:`PointwiseContinuity` is §4 F2.  They are here because §2 Gate 2 needs the ODE
stack's exact terms to compare against, and because Wave 1's replacements are only a claim
if the things they replace were run under identical conditions.  Read each class docstring
before using one as a default.

Weighting convention, repo-wide: these losses return their **unweighted** value;
``lambda_phys`` / ``lambda_cont`` / ``lambda_reg`` are applied once, by the composite
objective, from :class:`~mpinde.core.config.SDEConfig`.  ``Loss.__call__`` is documented as
returning the weighted objective, which for a single-term loss is the same number -- taking
a weight here as well is how a lambda gets applied twice.
"""

from mpinde.sde.losses.continuity import PointwiseContinuity
from mpinde.sde.losses.data_ import PathwiseMSE
from mpinde.sde.losses.physics import DriftResidual

__all__ = ["DriftResidual", "PathwiseMSE", "PointwiseContinuity"]
