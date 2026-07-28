"""MPINDE -- MPINeuralODE (baseline, settled) and MPINeuralSDE (the contribution).

See ``RESEARCH_BRIEF.md`` for the full specification and ``mpinde.core.protocols`` for the
ODE<->SDE contract every module in this package is written against.

Nothing heavy is imported here: ``import mpinde`` must stay cheap and side-effect free, so
that ``python -c "import mpinde"`` is a real smoke test rather than a torch import.  Import
what you need from the submodule, e.g.
``from mpinde.core.config import RunConfig``.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
