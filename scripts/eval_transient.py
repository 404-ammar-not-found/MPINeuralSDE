r"""Score the exterior stratum on the window where the path is ACTUALLY out of support.

Spec section: §6 axis 1, §8.1 (every number traces to a committed run directory).

    python scripts/eval_transient.py --tag conv3000 --lam-label 1.0

WHY THIS EXISTS
===============
`run_extrapolation.py` scores axis 1 over the whole `[t0, t1]` rollout.  Measured on the
reference system, an exterior initial condition (sup-norm in [1, 4]) spends only **1.87%** of
its (time x path) samples outside the training box, and the median path is outside for **1
observation step of 101**: the double-well drift is cubic, so it returns a distant IC to the
well within one observation interval.  The "exterior" number is therefore ~98% in-support
dynamics, and it is the reason the measured MPINeuralSDE advantage is *smallest* on the
stratum that was supposed to isolate extrapolation.

This re-scores the SAME trained checkpoints on the leading window only, so the metric is
dominated by the out-of-support part of the trajectory instead of by the recovery.  Nothing is
retrained; `best.pt` is loaded as-is.  The comparison stays paired and under common random
numbers -- one Brownian path drives model and truth together, exactly as in the full rollout.

WHAT IT CANNOT FIX
==================
The drift head is softclamped at `L = 20` while the true drift on the sup-norm shell reaches
120 at r=1 and 8160 at r=4.  Inside the transient window *no* cell can represent the dynamics,
so a small between-cell difference there means the cells fail similarly, not that they are
accurate.  The window metric measures which model fails *least*, and must be reported as that.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mpinde.core.config import RunConfig
from mpinde.core.seeding import SeedContext, split_context, split_stream
from mpinde.experiments.evaluation import _finite_paths, _stratified_ics
from mpinde.metrics import deterministic
from mpinde.sde.brownian import BrownianSpec
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shipped  # scripts/ is not a package
import sweep_report

#: Fractions of the full horizon to score, as leading windows.  0.02 is chosen to bracket the
#: measured 1.87% out-of-support occupancy; the larger ones show the metric converging back to
#: the full-rollout number as the in-support recovery is readmitted.
WINDOWS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.25, 1.00)

#: The only cells `--reuse-tag` may supply, and the restriction is load-bearing. Both carry
#: ``lambda_phys = 0`` by construction, so their checkpoints are identical at every lambda and
#: reusing them imports the SAME runs. Supplying the lambda-DEPENDENT cells from another tag
#: would silently score one lambda's physics cells against another lambda's -- the same
#: contamination that had to be fixed in ``sweep_report.py``.
REUSABLE_CELLS = sweep_report.REUSABLE_CELLS


def load_runs(runs_root: Path, tag: str) -> list[tuple[str, int, Path]]:
    out = []
    for meta_path in sorted(runs_root.glob("extrap.*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if tag not in " ".join(meta.get("argv", [])):
            continue
        # `status == "ok"` as well as the checkpoint, and the redundancy is deliberate.
        # A killed run leaves a directory whose `argv` still names the tag: when the stale
        # launcher was killed it left 7 such directories at lambda_phys=1.0 whose argv says
        # `lam0.01`. Those happened to carry no artefacts, so the checkpoint gate excluded
        # them -- but a run interrupted AFTER writing `best.pt` would pass that gate and be
        # scored under the wrong lambda. Only a completed run is admissible.
        if meta.get("status") != "ok":
            continue
        ckpt = meta_path.parent / "best.pt"
        if ckpt.exists():
            out.append((meta["method"], int(meta["seed"]), meta_path.parent))
    return out


def score(run_dir: Path, windows: tuple[float, ...]) -> dict[str, Any]:
    cfg = RunConfig.from_dict(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    device, dtype = torch.device("cpu"), getattr(torch, cfg.core.dtype)
    system = DoubleWell2D(sigma=0.5).to(device=device, dtype=dtype)
    model = MPINeuralSDE.from_config(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model = model.to(device=device, dtype=dtype).eval()

    ev = cfg.eval
    ics, labels = _stratified_ics(
        cfg, ev.n_ics, split_context("val").fork(split_stream("val", "held_out_ics")),
        device, dtype)
    z0 = ics.repeat_interleave(ev.n_paths, dim=0)
    path_strata = [s for s in labels for _ in range(ev.n_paths)]
    ts = torch.linspace(cfg.core.t0, cfg.core.t1, cfg.core.n_obs, device=device, dtype=dtype)
    spec = BrownianSpec(size=(int(z0.shape[0]), system.noise_dim), t0=cfg.core.t0,
                        t1=cfg.core.t1, stream="eval:extrap", dt=ev.dt_eval)
    bm = spec.build(SeedContext(cfg.core.seed),
                    device=device, dtype=dtype)
    solver = SDESolver(method=ev.solver, dt=ev.dt_eval)
    with torch.no_grad():
        pred = solver.integrate(model, z0, ts, bm=bm)
        true = solver.integrate(system, z0, ts, bm=bm)

    out: dict[str, Any] = {}
    for stratum in ("interior", "boundary", "exterior"):
        sel = torch.tensor([s == stratum for s in path_strata])
        p_all, t_all, _ = _finite_paths(pred[:, sel], true[:, sel])
        for w in windows:
            k = max(2, round(w * p_all.shape[0]))
            p, t = p_all[:k], t_all[:k]
            out[f"{stratum}@{w}"] = deterministic.oos_mse(p, t, comparison="crn").value
        # how much of THIS window is genuinely outside the training box
        edge = max(abs(v) for v in (*cfg.core.ic_low, *cfg.core.ic_high))
        sup = t_all.abs().amax(dim=-1)
        for w in windows:
            k = max(2, round(w * t_all.shape[0]))
            out[f"{stratum}@{w}:outfrac"] = float((sup[:k] > edge).float().mean())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("results"))
    ap.add_argument("--tag", default="conv3000")
    ap.add_argument("--lam-label", default="1.0")
    ap.add_argument("--reuse-tag", default=None,
                    help="tag supplying NeuralSDE / NeuralSDE+MIC checkpoints for an arm that "
                         "only trained the two physics cells. Restricted to those two cells: "
                         "they carry lambda_phys=0 so their checkpoints are the SAME runs.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    root = shipped.subroot(args.runs_root, "extrap")
    runs = load_runs(root, args.tag)
    if args.reuse_tag:
        have = {(c, s) for c, s, _ in runs}
        runs += [(c, s, d) for c, s, d in load_runs(root, args.reuse_tag)
                 if c in REUSABLE_CELLS and (c, s) not in have]
    if not runs:
        raise SystemExit(f"no checkpoints under {args.runs_root} for tag {args.tag!r}")
    print(f"{len(runs)} checkpoints, tag={args.tag}, lambda={args.lam_label}")

    rows: list[dict[str, Any]] = []
    for cell, seed, d in runs:
        r = score(d, WINDOWS)
        rows.append({"cell": cell, "seed": seed, **r})
        print(f"  {cell:16s} s{seed} done", flush=True)

    print(f"\n{'=' * 88}\n  EXTERIOR: MPINeuralSDE vs baseline, by leading window\n{'=' * 88}")
    print(f"  {'window':>7s} {'%out':>6s} {'base':>9s} {'MPINSDE':>9s} {'reduction':>10s}"
          f"   {'(interior reduction, for contrast)':>34s}")
    def m(cell: str, st: str, w: float) -> float:
        """Bound `w` explicitly: a closure over the loop variable would read the LAST
        window on every call if the call site were ever deferred (ruff B023)."""
        return float(np.mean([r[f"{st}@{w}"] for r in rows if r["cell"] == cell]))

    for w in WINDOWS:
        outf = float(np.mean([r[f"exterior@{w}:outfrac"] for r in rows]))
        b, mp = m("NeuralSDE", "exterior", w), m("MPINeuralSDE", "exterior", w)
        bi, mi = m("NeuralSDE", "interior", w), m("MPINeuralSDE", "interior", w)
        print(f"  {w:>7.2f} {outf:>6.1%} {b:>9.5f} {mp:>9.5f} {(b - mp) / b:>10.1%}"
              f"   {(bi - mi) / bi:>34.1%}")
    if args.out:
        # Atomic: write a sibling temp file and rename. A consumer polling this path while
        # a longer n=10 run rewrites it would otherwise catch a half-written file, which
        # fails to PARSE rather than merely lacking rows -- so a "skip files missing cell X"
        # guard on the reader side does not protect against it. os.replace is atomic within
        # a filesystem, so a reader sees either the old complete file or the new one.
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        os.replace(tmp, args.out)
        print(f"\nwrote {args.out} ({len(rows)} rows, atomically)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
