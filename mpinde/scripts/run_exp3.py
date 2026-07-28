#!/usr/bin/env python3
"""Experiment 3 -- launch (or dry-run) the full pre-registered §6 grid.

    # See exactly what would run, at what cost, and what cannot run yet. Launches nothing.
    python scripts/run_exp3.py --dry-run

    # Launch under a hard spend ceiling, resumable: rerun the same line after any interrupt.
    python scripts/run_exp3.py --budget-gbp 50 --gbp-per-hour 1.10 --device cuda

    # Same, with the ceiling expressed directly in wall-clock hours.
    python scripts/run_exp3.py --budget-hours 8 --device cuda

Ordering, resumability and the spend guard are documented in
``mpinde.experiments.exp3_full``; the enumeration and its implementation status in
``mpinde.experiments.grid``.  Two things worth knowing before typing a command:

* **No cost number is ever invented.**  Per-run time and the concurrency saturation point
  come from ``mpinde.experiments.costing`` (Experiment 1, measured on the target device).
  Without them ``--dry-run`` prints ``UNMEASURED`` and a launch refuses, unless you pass
  ``--seconds-per-run`` / ``--workers`` yourself -- in which case the report labels them
  ``operator-supplied``, not measured.
* **``--device`` is part of the config hash.**  Switching devices does not resume a sweep,
  it starts a new one.  Pick the graded device once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mpinde.core.ledger import LEDGER_PATH, RUNS_ROOT
from mpinde.experiments.exp3_full import dry_run_report, load_cost_model, plan, run
from mpinde.experiments.grid import SEEDS, TESTBEDS, enumerate_cells


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit; launch nothing")
    p.add_argument("--budget-hours", type=float, help="wall-clock ceiling for this process")
    p.add_argument("--budget-gbp", type=float, help="spend ceiling; needs --gbp-per-hour")
    p.add_argument("--gbp-per-hour", type=float, default=0.0, help="instance rate, GBP/hour")
    p.add_argument("--workers", type=int, help="override the measured saturation point")
    p.add_argument(
        "--seconds-per-run",
        type=float,
        help="operator-supplied per-run wall clock, from a measurement you made",
    )
    p.add_argument(
        "--cost-json",
        type=Path,
        help="exp1_summary.json from Experiment 1; its measured cost_model block is used, "
        "extrapolated by epoch count using exp 1's own stated rule",
    )
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    p.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    p.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    p.add_argument(
        "--testbeds",
        nargs="+",
        choices=[t.name for t in TESTBEDS],
        help="subset of the four §5 tiers; default all four",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help=f"default {list(SEEDS)}; fewer than 5 is not a reportable result (§8.4)",
    )
    p.add_argument("--limit", type=int, help="run at most N cells (smoke launch)")
    p.add_argument(
        "--smoke-epochs",
        type=int,
        help="shorten every run to N epochs to prove the pipeline works; lands in its own "
        "hash space and is marked SMOKE in config.json, so it is never a result",
    )
    p.add_argument("--retry-failed", action="store_true", help="re-run configs recorded raised:*")
    p.add_argument(
        "--include-unimplemented",
        action="store_true",
        help="queue blocked cells so each records a raised:NotImplementedError ledger row",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)

    testbeds = (
        tuple(t for t in TESTBEDS if t.name in args.testbeds) if args.testbeds else TESTBEDS
    )
    seeds = tuple(args.seeds) if args.seeds else SEEDS
    if len(seeds) < 5:
        print(
            f"WARNING: {len(seeds)} seeds. §8.4 requires >= 5 for anything reported; this run "
            "is a pilot and its cells must be flagged as such in the ledger.",
            file=sys.stderr,
        )

    cost = load_cost_model(
        seconds_per_run=args.seconds_per_run,
        workers=args.workers,
        exp1_summary=args.cost_json,
    )
    work = plan(
        enumerate_cells(testbeds, seeds),
        runs_root=args.runs_root,
        retry_failed=args.retry_failed,
        include_unimplemented=args.include_unimplemented,
        device=args.device,
        smoke_epochs=args.smoke_epochs,
    )
    if args.limit is not None:
        work.pending = work.pending[: args.limit]

    print(dry_run_report(work, cost, workers=args.workers, gbp_per_hour=args.gbp_per_hour))
    if args.dry_run:
        return 0

    if not work.pending:
        print("\nnothing to run: every cell is either already recorded or not implemented.")
        return 0

    budget_hours = args.budget_hours
    if budget_hours is None:
        if args.budget_gbp is None or args.gbp_per_hour <= 0:
            print(
                "\nrefusing to launch without a spend ceiling: pass --budget-hours, or "
                "--budget-gbp together with --gbp-per-hour.",
                file=sys.stderr,
            )
            return 2
        budget_hours = args.budget_gbp / args.gbp_per_hour
        print(f"\nspend ceiling £{args.budget_gbp:.2f} @ £{args.gbp_per_hour:.2f}/h "
              f"-> {budget_hours:.2f} wall-clock hours")

    summary = run(
        work,
        cost=cost,
        workers=args.workers,
        budget_hours=budget_hours,
        runs_root=args.runs_root,
        ledger=args.ledger,
        device=args.device,
        smoke_epochs=args.smoke_epochs,
    )
    print(json.dumps(summary, indent=2, default=str))
    if summary["stopped_early"]:
        print(
            f"\nSTOPPED ON BUDGET with {summary['n_remaining']} runs left. "
            "Rerun the identical command to resume; finished configs are skipped by hash.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
