#!/usr/bin/env python
r"""Read the extrapolation runner's artefacts and rule on the 2x2, per stratum.

Paper section: §6 axis 1, §6 closure, §8.1 (every number traces to a committed artefact),
§8.4 (>=5 seeds), §8.5 (MC error beside every distributional number), §8.7 (losing rows stay).

    python scripts/analyse_extrapolation.py runs/extrapolation_pinned.json
    python scripts/analyse_extrapolation.py runs/conv3000            # a directory of shards
    python scripts/analyse_extrapolation.py runs/conv3000 --baseline runs/extrapolation_pinned.json

WHY THIS EXISTS
===============
``run_extrapolation.py`` writes rows and rules on nothing, and once the run is sharded one
process per ``(cell, seed)`` the rows arrive in twenty files.  Reading a verdict off them by
hand is exactly the step where a result gets talked into existence, so the ruling is code:
the same :func:`~mpinde.experiments.power.closure_interaction` the registered pilot uses,
on the same scales, with the same floor.

WHAT IS RULED ON, AND WHAT IS ONLY REPORTED
===========================================
* **Ruled on** -- the four-cell interaction contrast at a **fixed stratum**, and the paired
  gap of each cell against the baseline at a fixed stratum.  The ground truth is identical
  across cells there, so the state scale divides out of the difference.
* **Reported, never ruled on** -- anything crossing strata.  Exterior ICs sit at several
  times the radius of interior ones, so their trajectories carry a larger second moment
  before any model error; the cross-stratum column is ``rel_mse`` and is labelled as
  descriptive.  ``run_extrapolation``'s docstring states the measured size of this: 15x raw
  against 3.5x scale-free.

CONVERGENCE (G27)
=================
The reason this run exists.  At 300 epochs the cells were compared at different points on
their training curves.  ``--convergence`` reads each run's ``history.json`` and reports the
best-validation epoch as a fraction of budget, per cell: a cell whose best epoch sits above
``LATE_FRACTION`` was still improving when the budget ran out, and its number is a lower
bound on what it would have scored, not an estimate of it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mpinde.experiments.power import closure_interaction, paired_gap

#: A best-validation epoch beyond this fraction of the budget means the cell had not
#: converged.  0.8 is the threshold the G27 finding was stated at, reused so the new numbers
#: are comparable with the recorded ones rather than to a freshly chosen bar.
LATE_FRACTION = 0.8

#: Cell labels, in the order the 2x2 is always printed.  ``baseline`` first so the gaps read
#: left to right as "what each ingredient buys".
ORDER = ("NeuralSDE", "NeuralSDE+phys", "NeuralSDE+MIC", "MPINeuralSDE")

#: Map from cell label to the keyword `closure_interaction` expects.
CLOSURE_KEY = {
    "NeuralSDE": "baseline", "NeuralSDE+phys": "phys_only",
    "NeuralSDE+MIC": "mic_only", "MPINeuralSDE": "both",
}


def load_rows(target: Path) -> list[dict[str, Any]]:
    """Rows from one artefact, or from every shard in a directory.

    A shard that is present but unreadable is an error, not a skip: silently dropping it
    would shrink the seed count without saying so, and §8.4's bar is on the count.
    """
    files = sorted(target.glob("*.json")) if target.is_dir() else [target]
    if not files:
        raise SystemExit(f"no artefacts under {target}")
    rows: list[dict[str, Any]] = []
    for f in files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        rows.extend(payload["rows"] if isinstance(payload, dict) else payload)
    return rows


def _series(rows: list[dict[str, Any]], cell: str, stratum: str, metric: str
            ) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """``(values, mc_stderrs, seeds)`` for one cell at one stratum, ordered by seed.

    Ordered by seed and not by file order, because the interaction contrast is **paired**:
    it differences cells within a seed, so two cells whose arrays are in different seed
    orders would be silently mismatched and the pairing -- the whole variance reduction --
    would be lost without any error.
    """
    hits = sorted(
        ((r["seed"], r) for r in rows if r["cell"] == cell and stratum in r["strata"]),
        key=lambda p: p[0],
    )
    vals, mcs, seeds = [], [], []
    for seed, r in hits:
        cellrow = r["strata"][stratum]
        if metric not in cellrow:  # every path censored: reported, never silently dropped
            continue
        vals.append(cellrow[metric])
        mcs.append(cellrow.get(f"{metric}_mc", 0.0))
        seeds.append(seed)
    return np.asarray(vals, dtype=float), np.asarray(mcs, dtype=float), seeds


def report_stratum(rows: list[dict[str, Any]], stratum: str, metric: str) -> dict[str, Any]:
    """Cell means, paired gaps against the baseline, and the closure verdict."""
    print(f"\n{'=' * 78}\n  {stratum.upper()}  --  {metric}\n{'=' * 78}")
    series = {c: _series(rows, c, stratum, metric) for c in ORDER}
    for cell in ORDER:
        v, mc, seeds = series[cell]
        if v.size == 0:
            print(f"  {cell:16s} NO DATA")
            continue
        nf = [r["strata"][stratum]["nonfinite_frac"]
              for r in rows if r["cell"] == cell and stratum in r["strata"]]
        sd = v.std(ddof=1) if v.size > 1 else float("nan")
        print(f"  {cell:16s} mean {v.mean():9.5f}  sd {sd:8.5f}  n={v.size} seeds={seeds}"
              f"  mc~{mc.mean():.5f}  nonfinite~{np.mean(nf):.1%}")

    base_v, base_mc, _ = series["NeuralSDE"]
    out: dict[str, Any] = {"stratum": stratum, "metric": metric, "gaps": {}}
    if base_v.size >= 2:
        print("\n  paired gap vs NeuralSDE (positive = the cell BEATS the baseline):")
        for cell in ORDER[1:]:
            v, mc, _ = series[cell]
            if v.size != base_v.size or v.size < 2:
                print(f"    {cell:16s} n mismatch ({v.size} vs {base_v.size}) -- skipped")
                continue
            g = paired_gap(base_v, v, float(base_mc.mean()), float(mc.mean()))
            verdict = "WINS" if g.wins else "inside noise floor"
            print(f"    {cell:16s} {g.gap:+9.5f}  floor {g.noise_floor:.5f}  {verdict}"
                  f"   ({base_v.mean() / v.mean() if v.mean() else math.nan:.2f}x)")
            out["gaps"][cell] = {"gap": g.gap, "noise_floor": g.noise_floor, "wins": g.wins}

    sizes = {c: series[c][0].size for c in ORDER}
    if len(set(sizes.values())) == 1 and min(sizes.values()) >= 2:
        # Named explicitly rather than splatted: `closure_interaction` also takes an
        # int `seed`, so a `**dict[str, ndarray]` splat is not type-safe and mypy is right
        # to reject it -- and a mis-keyed cell would silently transpose the 2x2.
        ci = closure_interaction(
            both=series["MPINeuralSDE"][0],
            phys_only=series["NeuralSDE+phys"][0],
            mic_only=series["NeuralSDE+MIC"][0],
            baseline=series["NeuralSDE"][0],
            mc_stderrs={CLOSURE_KEY[c]: series[c][1] for c in ORDER},
        )
        print(f"\n  CLOSURE: {ci.verdict}  --  {ci.verdict_reason}")
        for name, st in ci.by_scale.items():
            tag = " (primary)" if st is ci.primary else ""
            # `p_signflip` is printed beside `min_attainable_p` and read by nothing: at
            # n=5 the sign-flip floor is 2^(1-n) = 0.0625, so p < 0.05 is UNATTAINABLE and a
            # p-value gate would be a rule that can never fire. The decision is `wins`.
            print(f"    {name:6s} S={st.stat.gap:+.5f}  floor {st.stat.noise_floor:.5f}"
                  f"  wins={st.stat.wins}  CI{st.ci_level:.0%}={st.ci[0]:+.4f},{st.ci[1]:+.4f}"
                  f"  p={st.p_signflip:.4f} (min attainable {st.min_attainable_p:.4f})"
                  f"{'  FLOOR-LIMITED' if st.floor_limited else ''}{tag}")
        out["closure"] = {"verdict": ci.verdict, "reason": ci.verdict_reason}
    else:
        print(f"\n  CLOSURE: not computed -- unequal seed counts {sizes}")
    return out


def report_convergence(runs_root: Path, tag: str) -> None:
    """Best-validation epoch as a fraction of budget, per cell.  The G27 question."""
    print(f"\n{'=' * 78}\n  CONVERGENCE  --  best-val epoch / budget, from history.json"
          f"\n{'=' * 78}")
    per_cell: dict[str, list[float]] = {}
    for meta_path in sorted(runs_root.glob("extrap.*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if tag not in " ".join(meta.get("argv", [])):
            continue
        # A killed run keeps the tag in its `argv`. See eval_transient.load_runs: 7 such
        # directories exist at lambda_phys=1.0 with `lam0.01` in argv.
        if meta.get("status") != "ok":
            continue
        hist_path = meta_path.parent / "history.json"
        if not hist_path.exists():
            continue
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        vals = [h["val_mse"] for h in hist if h.get("val_mse") is not None]
        if not vals:
            continue
        best = int(np.argmin(vals))
        per_cell.setdefault(meta["method"], []).append(best / max(len(vals) - 1, 1))
    if not per_cell:
        print(f"  no history.json found under {runs_root} for tag {tag!r}")
        return
    for cell in ORDER:
        fr = per_cell.get(cell, [])
        if not fr:
            print(f"  {cell:16s} no runs")
            continue
        late = sum(f > LATE_FRACTION for f in fr)
        flag = "  <-- STILL IMPROVING AT BUDGET" if late else ""
        print(f"  {cell:16s} best epoch at {np.mean(fr):5.1%} of budget (median "
              f"{np.median(fr):5.1%}), {late}/{len(fr)} past {LATE_FRACTION:.0%}{flag}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", type=Path, help="artefact .json, or a directory of shards")
    ap.add_argument("--metric", default="oos_mse", choices=("oos_mse", "rel_mse"))
    ap.add_argument("--strata", nargs="+", default=None, help="default: all present")
    ap.add_argument("--convergence", action="store_true",
                    help="also read history.json per run and report best-epoch fractions")
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--tag", default=None, help="substring of argv identifying the run "
                                                "(default: the target's name)")
    args = ap.parse_args(argv)

    rows = load_rows(args.target)
    print(f"{len(rows)} rows from {args.target}")
    epochs = sorted({int(r["epochs"]) for r in rows if r.get("epochs") is not None})
    print(f"epochs: {epochs}   cells: {sorted({r['cell'] for r in rows})}   "
          f"seeds: {sorted({r['seed'] for r in rows})}")
    strata = args.strata or list(dict.fromkeys(s for r in rows for s in r["strata"]))
    for stratum in strata:
        report_stratum(rows, stratum, args.metric)
    if args.convergence:
        report_convergence(args.runs_root, args.tag or args.target.stem or args.target.name)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
