r"""Diffusion recovery: ``E||g_phi(z)||_F`` against the true value, per (cell, seed).

    python scripts/eval_gnorm.py --tag lam0.01 --reuse-tag conv3000 \
        --out runs/gnorm_lam0.01.json

WHY THIS EXISTS
===============
``oos_mse`` under common random numbers is a legitimate *strong* error, but it is minimised by
the conditional MEAN, not by the correct law: a model that cannot match the dynamics can lower
it by shrinking its diffusion toward zero -- wrong as an SDE, better on the metric.  Every
axis-1 number in this study is that metric.  This one is specific to the model being an SDE.

THE ESTIMATOR, STATED EXACTLY
=============================
``g_phi_norm(z) = E||g_phi(z)||_F`` over ``g_norm_states``: a **fixed** set of states drawn
once per run from ``val_gt``, the *true* system's validation trajectories (its occupation
measure, §4 F10), never from the model's own -- the model's would itself be collapsing, which
is the thing being measured.

Three properties make it comparable across cells, and all three were checked rather than
assumed:

1. **The state set is identical across cells at a given seed.**  ``val_ic`` is drawn from
   ``UniformSampler(core.ic_low, core.ic_high)`` -- *not* from the cell's ``ic_sampler`` -- and
   ``val_bm`` is keyed to the run seed, so ``val_gt`` and hence ``g_norm_states`` do not depend
   on whether the cell uses the MIC curriculum.  Without this the comparison would be biased
   by exactly the treatment under test.
2. **It is read at the BEST-VALIDATION epoch, not the final one.**  The evaluated model is
   ``best.pt``, and every other number in this study comes from that checkpoint, so the
   diffusion that belongs beside them is the one that checkpoint has.  ``metrics.json``'s
   ``g_norm_final`` is the end-of-training value and describes a model that was never
   evaluated; both are emitted here, and they differ (measured: 0.70282 vs 0.70643 on one run).
3. **The history is logged every epoch** (stride 1 over the 3000-epoch budget), so
   ``argmin(val_mse)`` is the exact epoch at which ``best.pt`` was written, not a nearby one.

LIMITATION
==========
``E||g||_F`` is a **scalar** summary.  ``double_well_2d`` has additive noise, so it pins the
magnitude -- but a diagonal head with the right Frobenius norm could still split it wrongly
across components, ``(0.707, 0)`` versus ``(0.5, 0.5)``.  Necessary, not sufficient; a
complete check needs the per-component diffusion (``sigma_rel`` in the six-axis report).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from mpinde.experiments.power import paired_gap

ORDER = ("NeuralSDE", "NeuralSDE+phys", "NeuralSDE+MIC", "MPINeuralSDE")

#: Cells whose config is lambda-independent, so their runs may be supplied by another tag.
REUSABLE_CELLS = ("NeuralSDE", "NeuralSDE+MIC")


def collect(runs_root: Path, tag: str) -> dict[str, dict[int, dict[str, float]]]:
    out: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for meta_path in sorted(runs_root.glob("extrap.*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if tag not in " ".join(meta.get("argv", [])) or meta.get("status") != "ok":
            continue
        hist_path = meta_path.parent / "history.json"
        if not hist_path.exists():
            continue
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        vals = [h["val_mse"] for h in hist if h.get("val_mse") is not None]
        if not vals or "g_norm" not in hist[0]:
            continue
        b = int(np.argmin(vals))
        row = {
            "g_norm_best": float(hist[b]["g_norm"]),
            "g_norm_final": float(hist[-1]["g_norm"]),
            "best_epoch": float(hist[b]["epoch"]),
            "best_val_mse": float(vals[b]),
            "n_logged": float(len(hist)),
        }
        out[meta["method"]].setdefault(int(meta["seed"]), row)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("results"))
    ap.add_argument("--tag", default="lam0.01")
    ap.add_argument("--reuse-tag", default=None,
                    help="tag supplying the lambda-independent cells; restricted to those two")
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--state-dim", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    true_norm = args.sigma * math.sqrt(args.state_dim)
    root = args.runs_root / "extrap" if (args.runs_root / "extrap").is_dir() else args.runs_root
    data = collect(root, args.tag)
    if args.reuse_tag:
        donor = collect(root, args.reuse_tag)
        for cell in REUSABLE_CELLS:
            for seed, row in donor.get(cell, {}).items():
                data[cell].setdefault(seed, row)

    common = sorted(set.intersection(*[set(data[c]) for c in ORDER if c in data]))
    print(f"true E||g||_F = sigma*sqrt(D) = {true_norm:.5f}   common seeds {common}\n")
    print(f"  {'cell':16s} {'n':>3s} {'g@best':>9s} {'g@final':>9s}"
          f" {'|err|@best':>11s} {'rel':>7s}")
    series: dict[str, np.ndarray] = {}
    for cell in ORDER:
        v = np.array([data[cell][s]["g_norm_best"] for s in common])
        f = np.array([data[cell][s]["g_norm_final"] for s in common])
        series[cell] = np.abs(v - true_norm)
        print(f"  {cell:16s} {len(v):>3d} {v.mean():9.5f} {f.mean():9.5f} "
              f"{series[cell].mean():11.5f} {series[cell].mean() / true_norm:6.1%}")

    print("\n  paired |err(baseline)| - |err(cell)|   positive = recovers sigma BETTER")
    rows: list[dict[str, Any]] = []
    base = series["NeuralSDE"]
    for cell in ORDER[1:]:
        d = base - series[cell]
        g = paired_gap(base, series[cell])
        se = d.std(ddof=1) / math.sqrt(d.size)
        t = float(d.mean() / se) if se > 0 else float("nan")
        p = float(2 * (1 - stats.t.cdf(abs(t), df=d.size - 1)))
        rows.append({"cell": cell, "gap": g.gap, "floor": g.noise_floor, "wins": g.wins,
                     "d_z": float(d.mean() / d.std(ddof=1)), "t": t, "p": p,
                     "favour": int((d > 0).sum()), "n": int(d.size)})
        print(f"  {cell:16s} gap {g.gap:+.5f} floor {g.noise_floor:.5f} "
              f"{'WINS' if g.wins else 'tie':>5s}  d_z {rows[-1]['d_z']:6.2f} "
              f"t {t:7.2f}  p {p:.2e}  {rows[-1]['favour']}/{d.size}")

    d = series["NeuralSDE+MIC"] - series["MPINeuralSDE"]
    g = paired_gap(series["NeuralSDE+MIC"], series["MPINeuralSDE"])
    se = d.std(ddof=1) / math.sqrt(d.size)
    t = float(d.mean() / se) if se > 0 else float("nan")
    p = float(2 * (1 - stats.t.cdf(abs(t), df=d.size - 1)))
    print(f"\n  head-to-head MPINeuralSDE vs +MIC: gap {g.gap:+.5f} floor {g.noise_floor:.5f} "
          f"{'WINS' if g.wins else 'tie'}  d_z {d.mean() / d.std(ddof=1):.2f} t {t:.2f} "
          f"p {p:.2e}  {int((d > 0).sum())}/{d.size}")

    if args.out:
        payload = {
            "what": "E||g_phi(z)||_F at the BEST-VALIDATION epoch, over the fixed g_norm_states "
                    "set drawn from the TRUE system's validation trajectories",
            "true_norm": true_norm, "sigma": args.sigma, "state_dim": args.state_dim,
            "tag": args.tag, "reuse_tag": args.reuse_tag, "common_seeds": common,
            "estimator_note": "g_norm_best is the evaluated checkpoint's value; g_norm_final "
                              "is end-of-training and describes a model never evaluated",
            "per_run": {c: {str(s): data[c][s] for s in common} for c in ORDER},
            "paired_vs_baseline": rows,
            "head_to_head_mpinsde_vs_mic": {
                "gap": g.gap, "floor": g.noise_floor, "wins": g.wins,
                "d_z": float(d.mean() / d.std(ddof=1)), "t": t, "p": p,
                "favour": int((d > 0).sum()), "n": int(d.size)},
        }
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, args.out)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
