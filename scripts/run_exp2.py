#!/usr/bin/env python3
"""Run Experiment 2 -- the go/no-go pilot -- and print its verdict.

    python scripts/run_exp2.py                       # default: 200 epochs, 3 seeds, CPU
    python scripts/run_exp2.py --epochs 50 --seeds 0 1 2 --device mps
    python scripts/run_exp2.py --dry-run             # cost projection only, trains nothing

The verdict, the summary and every training run land in ``runs/`` and one row per run is
appended to ``RESULTS_LEDGER.md`` (§8.7 -- a NO-GO is a result, not a failed attempt).
The process exit code is **0 for GO, 1 for CONDITIONAL, 2 for NO-GO**, so a shell can gate
the expensive Experiment 3 on it:

    python scripts/run_exp2.py && python scripts/run_exp3.py     # only runs on GO

See :mod:`mpinde.experiments.exp2_pilot` for what the verdict does and does not mean; the
short version is that it is a reliable kill-switch and a weak green light.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mpinde.core.config import CoreConfig
from mpinde.core.ledger import LEDGER_PATH, RUNS_ROOT
from mpinde.experiments.exp2_pilot import CELLS, PilotSpec, run_pilot

#: Exit code per verdict; the caller's gate.
EXIT_CODES = {"GO": 0, "CONDITIONAL": 1, "NO-GO": 2}


def _spec_from_args(args: argparse.Namespace) -> PilotSpec:
    return PilotSpec(
        epochs=args.epochs,
        full_epochs=args.full_epochs,
        seeds=tuple(args.seeds),
        sigma=args.sigma,
        mic_batch=args.mic_batch,
        n_ics=args.n_ics,
        n_paths=args.n_paths,
        device=args.device,
    )


def _dry_run(spec: PilotSpec, seconds_per_epoch: float) -> str:
    """Cost projection from a *supplied* per-epoch time.  Trains nothing, measures nothing.

    The number this prints is only as good as ``--seconds-per-epoch``, which is why the
    flag has no default: a cost model built on a guessed per-run time is worse than none,
    because it will be trusted (§8.1).  Take the value from a previous run's
    ``seconds_per_epoch`` in the ledger, or from Experiment 1.
    """
    n_runs = len(CELLS) * len(spec.seeds)
    pilot_s = n_runs * spec.epochs * seconds_per_epoch
    full_s = n_runs * spec.full_epochs * seconds_per_epoch
    return "\n".join(
        [
            "DRY RUN -- nothing trained, nothing measured here.",
            f"  basis: {seconds_per_epoch:.4f} s/epoch, supplied by --seconds-per-epoch",
            f"  pilot: {n_runs} runs x {spec.epochs} epochs = {pilot_s:.0f} s "
            f"({pilot_s / 60:.1f} min)",
            f"  the same {n_runs} cells at full length ({spec.full_epochs} epochs) would be "
            f"{full_s:.0f} s ({full_s / 3600:.2f} h)",
            f"  extrapolation factor {spec.reduction_factor:.0f}x, linear in epochs; "
            "excludes evaluation, the other three testbeds and any other device.",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the pilot, print the summary, return the verdict's exit code."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--epochs", type=int, default=200, help="reduced training length")
    p.add_argument(
        "--full-epochs", type=int, default=3000, help="length the real run would use"
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--sigma", type=float, default=0.5, help="Tier-1 noise amplitude")
    # Read from CoreConfig, never typed: exp2_pilot._GRID_LOCKED refuses to run a pilot
    # whose mic_batch differs from the Experiment-3 grid's, and a hardcoded 32 here made
    # `python scripts/run_exp2.py` -- the invocation this file's own docstring advertises --
    # die on that guard. Deriving it means the flag cannot drift from the grid again.
    p.add_argument("--mic-batch", type=int, default=CoreConfig().mic_batch)
    p.add_argument("--n-ics", type=int, default=16, help="validation ICs scored")
    p.add_argument("--n-paths", type=int, default=64, help="MC paths per validation IC")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    p.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    p.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    p.add_argument(
        "--skip-coupling",
        action="store_true",
        help="skip stage (c); a skipped stage (c) can never produce a GO",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print a cost projection and exit; requires --seconds-per-epoch",
    )
    p.add_argument(
        "--seconds-per-epoch",
        type=float,
        default=None,
        help="measured per-epoch cost for --dry-run. No default on purpose: a guessed "
        "number here becomes a fabricated cost model (§8.1).",
    )
    args = p.parse_args(argv)

    spec = _spec_from_args(args)
    if args.dry_run:
        if args.seconds_per_epoch is None:
            p.error("--dry-run needs a measured --seconds-per-epoch; see the flag's help")
        print(_dry_run(spec, args.seconds_per_epoch))
        return 0

    verdict = run_pilot(
        spec,
        root=args.runs_root,
        ledger=args.ledger,
        skip_coupling=args.skip_coupling,
    )
    print(verdict.summary())
    return EXIT_CODES[verdict.verdict]


if __name__ == "__main__":
    sys.exit(main())
