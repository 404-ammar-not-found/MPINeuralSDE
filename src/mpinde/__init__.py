"""mpinde: MPINSDE, a neural Itô SDE with a physics residual on the drift and MIC
multiple shooting, scored as a 2x2 ablation (NeuralSDE / +phys / +MIC / MPINeuralSDE).
``mpinde.ode`` is the sigma -> 0 Gate-2 fixture, not a reported baseline.

Section references of the form ``§n`` in the source, together with the ``F<n>`` (failure
mode), ``Tier n``, ``axis n`` and ``P<n>`` labels, and the citations of the preregistration
record and the design record in docstrings, follow the internal specification and the
registered plan the programme was written against.  Neither document is part of this
release, and the workshop paper's sections are not numbered.  Read them as: §2 correctness
gates (tests/test_gate1_ou.py, tests/test_gate2_limit.py); §3 the contribution (paper,
Method); §4 F<n> a named failure mode of pathwise SDE training; §5 Tier n a testbed
(Tier 1 is the paper's double well); §6 the evaluation axes and the 2x2 grid; §7 the
repository layout (README); §8.n a reporting rule; §9 adversarial audits (baseline
sandbagging, metric gaming, oracle confusion), cited by name where they apply.

See the repository README for the method and the experimental design, and
``mpinde.core.protocols`` for the ODE<->SDE contract every module in this package is
written against.

Nothing heavy is imported here: ``import mpinde`` must stay cheap and side-effect free, so
that ``python -c "import mpinde"`` is a real smoke test rather than a torch import.  Import
what you need from the submodule, e.g.
``from mpinde.core.config import RunConfig``.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
