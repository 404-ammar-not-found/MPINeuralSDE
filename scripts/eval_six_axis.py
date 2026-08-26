#!/usr/bin/env python
"""Six-axis evaluation of shipped checkpoints -- eval-only, nothing is retrained.

The paper's runs were scored on axis 1 only (held-out-IC strong error by stratum).  This
script re-loads each run directory (``config.json`` + ``best.pt``) and grades it on all six
axes of :func:`mpinde.experiments.evaluation.six_axis_report` against the exact double well:

    1  held-out ICs:   CRN strong error, relative error, W2 / MMD of the terminal marginal
    2  invariant law:  KL to the exact rho_inf, W2 to stationary samples (long rollout)
    3a rare events:    mean first-passage time between the wells, model vs truth
    3b thermodynamics: entropy production rate (exact target 0 for a gradient system),
                       detailed-balance residual
    4  calibration:    CRPS, 50 % / 90 % coverage, rank-histogram uniformity (in-support ICs)
    5  noise recovery: per-state diffusion error, FDT residual, collapse verdict
    6  efficiency:     parameters, drift evaluations per rollout

Usage (from the repository root; ~3 min per checkpoint on two CPU threads):

    python scripts/eval_six_axis.py --runs-root results --out-dir runs/six_axis --workers 6

Every run directory under ``--runs-root`` matching ``extrap.*`` with ``status == ok`` and a
``best.pt`` is evaluated once; an existing output file is skipped, so the script resumes.
Output: one JSON per checkpoint, ``<cell>.lam<lambda>.s<seed>.json``, holding the run's
identifiers, the evaluation budget, and ``six_axis_report(...).as_json()``.

Budget: ``--n-paths`` must be >= 96 (axis 4 takes 64 model members and 32 disjoint truth
draws per IC from the axis-1 rollout); the default 128 keeps the axis-1 rollout at
32 x 128 = 4096 paths.  ``t_long`` and ``dt_eval`` are the run's own ``EvalConfig`` values
(30 and 1e-3 for every shipped run).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _evaluate(run_dir: str, out_path: str, n_ics: int, n_paths: int, threads: int) -> str:
    import torch

    torch.set_num_threads(threads)
    from mpinde.core.config import RunConfig
    from mpinde.experiments.evaluation import (
        AdmissibilityError,
        missing_capabilities,
        six_axis_report,
    )
    from mpinde.sde.model import MPINeuralSDE
    from mpinde.systems.sde.double_well_2d import DoubleWell2D

    run = Path(run_dir)
    cfg = RunConfig.from_dict(json.loads((run / "config.json").read_text()))
    cfg = replace(cfg, eval=replace(cfg.eval, n_ics=n_ics, n_paths=n_paths))
    history = json.loads((run / "history.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    # six_axis_report reads exactly two fields of the training result: the per-epoch
    # E||g_phi|| trace (collapse verdict) and the head's representable floor.
    train_result = SimpleNamespace(
        g_norm_trajectory=[float(h["g_norm"]) for h in history],
        g_norm_floor=float(metrics["g_norm_floor"]),
    )
    model = MPINeuralSDE.from_config(cfg)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    system = DoubleWell2D(sigma=0.5)
    lacking = missing_capabilities(system)
    if lacking:
        raise RuntimeError(f"system lacks {lacking}")

    payload: dict[str, Any] = {
        "cell": cfg.method, "seed": cfg.core.seed, "lambda_phys": cfg.sde.lambda_phys,
        "run_dir": run.name, "epochs": cfg.core.epochs,
        "budget": {"n_ics": n_ics, "n_paths": n_paths, "dt_eval": cfg.eval.dt_eval,
                   "t_long": cfg.eval.t_long, "solver": cfg.eval.solver},
    }
    t0 = time.perf_counter()
    try:
        report = six_axis_report(model, system, cfg, train_result, train_wall_clock_s=0.0)
        payload.update(report.as_json())
    except AdmissibilityError as exc:  # a diverged long rollout: keep the partial report
        if exc.report is not None:
            payload.update(exc.report.as_json())
        payload["incomplete"] = True
        payload["error"] = str(exc).splitlines()[0]
    payload["eval_wall_s"] = time.perf_counter() - t0
    tmp = Path(out_path + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_path)
    return f"{payload['cell']:16s} lam={payload['lambda_phys']:<5} s{payload['seed']} " \
           f"{payload['eval_wall_s']:.0f}s" + ("  INCOMPLETE" if "incomplete" in payload else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, default=Path("results"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/six_axis"))
    ap.add_argument("--n-ics", type=int, default=32)
    ap.add_argument("--n-paths", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    ap.add_argument("--only", nargs="*", default=None, help="run-dir names to evaluate")
    args = ap.parse_args(argv)
    if args.n_paths < 96:
        raise SystemExit("--n-paths must be >= 96 (64 calibration members + 32 truth draws)")

    jobs = []
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from shipped import subroot  # scripts/ is not a package; lazy, like torch above

    root = subroot(args.runs_root, "extrap")
    for d in sorted(root.glob("extrap.*")):
        if args.only and d.name not in args.only:
            continue
        if not (d / "best.pt").exists() or not (d / "meta.json").exists():
            continue
        if json.loads((d / "meta.json").read_text()).get("status") != "ok":
            continue
        cfg = json.loads((d / "config.json").read_text())
        name = f"{cfg['method']}.lam{cfg['sde']['lambda_phys']:g}.s{cfg['core']['seed']}.json"
        out = args.out_dir / name
        if out.exists():
            continue
        jobs.append((str(d), str(out)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} checkpoints to evaluate -> {args.out_dir}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_evaluate, d, o, args.n_ics, args.n_paths, args.threads): d
                for d, o in jobs}
        for fut in as_completed(futs):
            try:
                print(fut.result(), flush=True)
            except Exception as exc:
                print(f"FAILED {Path(futs[fut]).name}: {exc!r}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
