#!/usr/bin/env python
"""Run experiment 1 -- the sanity check and the cost measurement (§6, §8.1).

    python scripts/run_exp1.py                                  # the pre-registered grid
    python scripts/run_exp1.py --methods NeuralSDE MPINeuralSDE # a subset
    python scripts/run_exp1.py --device mps --epochs 20         # device / budget probe
    python scripts/run_exp1.py --root /tmp/exp1 --ledger /tmp/exp1/L.md   # scratch run

The grid, the seeds and every hyperparameter come from ``configs/exp1_sanity.py``; the flags
here override only what a *cost probe* legitimately varies (device, epoch budget, where the
outputs land).  Nothing that changes what is measured is settable from the command line --
§8.2 pre-registers the configuration, and a config that a shell flag can rewrite is not
pre-registered.

``configs/`` is not a package (no ``__init__.py``, and adding one would make ``pip install``
try to ship it), so it is put on ``sys.path`` here rather than imported through ``mpinde``.
That direction matters: ``src/mpinde/experiments/exp1_sanity.py`` takes the config factory as
an argument and never imports ``configs``, so the installed package has no dependency on the
repository layout.

Exit status is 1 if any cell failed, so a CI or a sweep driver notices.  A failed cell is
still recorded in the ledger (§8.7) -- the non-zero exit reports it, it does not hide it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from configs.exp1_sanity import METHODS_EXP1, SEEDS, build  # noqa: E402

from mpinde.experiments.exp1_sanity import main  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI.  Defaults reproduce the pre-registered exp-1 grid exactly."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=list(METHODS_EXP1),
                   choices=list(METHODS_EXP1), help="methods to run (default: all four)")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS),
                   help="seeds; >= 5 is required before any comparison is reportable (§8.4)")
    p.add_argument("--device", default="cpu", help="cpu | mps | cuda")
    p.add_argument("--epochs", type=int, default=60,
                   help="training budget; the knob that turns wall clock into epochs/second")
    p.add_argument("--root", default=str(_REPO_ROOT / "runs"), help="runs root")
    p.add_argument("--ledger", default=None,
                   help="markdown ledger to append to (default: RESULTS_LEDGER.md)")
    p.add_argument("--out", default=None, help="where to write exp1_summary.json")
    return p.parse_args(argv)


def cli(argv: list[str] | None = None) -> int:
    """Entry point.  Returns the process exit status."""
    args = parse_args(argv)
    summary = main(
        build,
        tuple(args.methods),
        tuple(args.seeds),
        device=args.device,
        epochs=args.epochs,
        root=args.root,
        ledger=args.ledger,
        out=args.out,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, default=str))
    for row in summary["rows"]:
        mark = "ok  " if row["status"] == "ok" else "FAIL"
        detail = row.get("error", row.get("run_dir", ""))
        print(f"  [{mark}] {row['method']:<16} seed={row['seed']}  {detail}")
    return 0 if summary["n_ok"] == summary["n_cells"] else 1


if __name__ == "__main__":
    raise SystemExit(cli())
