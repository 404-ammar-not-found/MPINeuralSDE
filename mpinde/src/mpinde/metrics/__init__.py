"""Evaluation axes (§6).  Every metric returns a ``MetricResult``; :data:`METRICS` names them.

The ``MetricResult`` carries a Monte-Carlo standard error because §8.5 makes MC error a
real error bar: a difference below it is a null result.  Each module derives that standard
error its own way -- closed form, bootstrap, binomial, censored MLE, delta method -- and
says which in the function docstring; that per-metric derivation is the point and is not
factored into a shared helper.

**The metrics are module-level functions and stay that way.**  Every one of them satisfies
:class:`~mpinde.core.protocols.Metric`, which pins the return type and nothing else --
signatures differ by family (pathwise, distributional, rare-event, thermodynamic,
calibration) and forcing them into one call signature would mean passing an ensemble to a
metric that wants a first-passage time.  A metric's *name* is the key it is registered
under here, which is also the key the ledger and the evaluation runner report it by; the
protocol deliberately does not carry a ``name`` attribute, because two copies of a name can
disagree and one cannot (see the :class:`~mpinde.core.protocols.Metric` docstring).

:data:`METRICS` is written out by hand rather than discovered by introspection: §8.1 makes
the set of reported metrics a committed decision, not an emergent property of which
functions happen to be annotated ``-> MetricResult``.  :func:`_selfcheck` asserts the hand
list equals the discovered set, so a new metric cannot be quietly left out of the ledger and
a deleted one cannot linger.

Not registered, and why:

* ``crps_ensemble`` / ``crps_gaussian`` / ``pit_values`` / ``rank_histogram`` return
  ``Tensor``: they are per-observation quantities that :func:`~mpinde.metrics.calibration.crps`
  and friends reduce, not scored numbers.
* ``coverage_null`` / ``reliability_index_null`` / ``null_floor`` /
  ``median_bandwidth`` / ``log_partition_grid`` / ``kramers_rate_1d`` /
  ``ito_hamiltonian_rate`` / ``ito_invariant_target`` / ``hamiltonian_curve`` /
  ``first_passage_times`` are *inputs to* or *reference values for* metrics, not metrics.
* ``signature_kernel_score`` raises: ``sigkernel`` has no PyPI release and is therefore not a
  dependency of this repository (see its docstring, and design decision D2).
"""

from __future__ import annotations

from mpinde.core.protocols import Metric, MetricResult
from mpinde.metrics import calibration, deterministic, distributional, rare_events, thermo

__all__ = ["METRICS", "Metric", "MetricResult"]

#: Name -> metric, the single typed entry point for the evaluation runner and the ledger.
#: Names are the reported names: they land verbatim in ``runs/<id>/metrics.json`` and in the
#: paper's tables, so renaming a key is a change to the ledger, not a refactor.
METRICS: dict[str, Metric] = {
    # -- deterministic / pathwise (§6 axis 1).  Admissible only under declared CRN (§9).
    "trajectory_mse": deterministic.trajectory_mse,
    "oos_mse": deterministic.oos_mse,
    "long_horizon_mse": deterministic.long_horizon_mse,
    "invariant_drift": deterministic.invariant_drift,
    # -- distributional (§6 axis 2).  Compare laws, so no CRN justification is needed.
    "w2": distributional.w2,
    "mmd2": distributional.mmd2,
    "energy_distance": distributional.energy_distance,
    "kl_to_log_density": distributional.kl_to_log_density,
    # -- rare events (§6 axis 3a).  In no training objective -- the §9 metric-gaming check.
    "mfpt": rare_events.mfpt,
    "escape_rate": rare_events.escape_rate,
    "committor": rare_events.committor,
    # -- thermodynamic (§6 axis 3b).  Also in no training objective.
    "entropy_production_score": thermo.entropy_production_score,
    "entropy_production_path": thermo.entropy_production_path,
    "detailed_balance_residual": thermo.detailed_balance_residual,
    "fdt_residual": thermo.fdt_residual,
    "effective_temperature": thermo.effective_temperature,
    # -- calibration.  Scores the predictive distribution, not its mean.
    "crps": calibration.crps,
    "rank_uniformity": calibration.rank_uniformity,
    "coverage": calibration.coverage,
}


def _discovered() -> dict[str, Metric]:
    """Every public function in the metric modules annotated ``-> MetricResult``.

    Introspective twin of :data:`METRICS`.  ``get_type_hints`` resolves the PEP-563 string
    annotations, so this compares the actual return *type*, not its spelling.
    """
    from typing import get_type_hints

    found: dict[str, Metric] = {}
    for mod in (calibration, deterministic, distributional, rare_events, thermo):
        for name, obj in vars(mod).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            if not callable(obj) or isinstance(obj, type):
                continue
            if get_type_hints(obj).get("return") is MetricResult:
                found[name] = obj
    return found


def _selfcheck() -> None:
    """Assert the registry is complete, non-empty and typed.  <1 s on CPU.

    Run with ``python -c "from mpinde.metrics import _selfcheck; _selfcheck()"`` -- not
    ``python -m``, which needs a ``__main__.py`` and this package has no reason for one.
    Three claims, each of which fails loudly on the mistake it guards:

    1. **Non-vacuity.**  The registry has the 19 entries the modules define, not zero -- an
       empty dict would satisfy every set comparison below.
    2. **Completeness.**  Hand list == discovered set.  Adding a ``-> MetricResult`` function
       without registering it fails here, which is the only thing keeping the two in step.
    3. **Conformance.**  Every value is a :class:`~mpinde.core.protocols.Metric`.  This is
       the F6 defect itself: before the protocol dropped its ``name: str`` member, all
       nineteen of these were ``isinstance(..., Metric) == False``.
    """
    n_expected = 19  # measured: len(_discovered()) at the time of writing
    assert len(METRICS) == n_expected, f"registry has {len(METRICS)}, expected {n_expected}"

    found = _discovered()
    assert set(METRICS) == set(found), (
        f"unregistered: {sorted(set(found) - set(METRICS))}; "
        f"stale: {sorted(set(METRICS) - set(found))}"
    )
    for name, fn in METRICS.items():
        assert METRICS[name] is found[name], f"{name} is registered to a different object"
        assert isinstance(fn, Metric), f"{name} does not satisfy protocols.Metric"
    print(f"OK -- {len(METRICS)} metrics registered and conforming")
