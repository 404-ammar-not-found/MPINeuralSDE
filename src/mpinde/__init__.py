"""mpinde: MPINSDE, a neural Itô SDE with a physics residual on the drift and MIC
multiple shooting, scored as a 2x2 ablation (NeuralSDE / +phys / +MIC / MPINeuralSDE).
``mpinde.ode`` is the sigma -> 0 Gate-2 fixture, not a reported baseline.

Section references of the form ``§n`` in the source, together with the ``F<n>`` (failure
mode), ``Tier n`` and ``axis n`` labels, follow the internal specification the programme
was written against.  That document is not part of this release, and the workshop paper's
sections are not numbered, so the references resolve as follows: §2 correctness gates ->
docs/preregistration.md section 7; §3 the contribution (paper, Method); §4 F<n> -> the
failure-mode table at the end of docs/design-decisions.md; §5 Tier n ->
docs/preregistration.md section 2 (testbeds); §6 -> docs/preregistration.md sections 3
(evaluation axes) and 4 (the ablation grid); §7 repository layout ->
docs/package_reference.md; §8.n reporting rules -> docs/preregistration.md section 6,
item n; §9 adversarial audits (baseline sandbagging, metric gaming, oracle confusion) are
cited by name where they apply.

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
