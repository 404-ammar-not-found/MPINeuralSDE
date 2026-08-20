#!/usr/bin/env python
"""Direct pairwise contrasts of MPINSDE against each other cell, per stratum and lambda arm.

"MPINSDE is the only cell clearing the floor vs. the baseline" is not the same claim as
"MPINSDE beats the other cells": it says nothing about the gap between MPINSDE and +MIC.
This report computes the direct contrasts from the CRN-paired per-seed shard rows:

    python scripts/pairwise_report.py --arm 0.01=results/lam0.01 --arm 1.0=results/conv3000 \
        --arm 0.1=results/lam0.1 --reuse results/conv3000 [--out paper/pairwise_table.tex]

For each (lambda, stratum, rival in {NeuralSDE, +phys, +MIC}): mean paired improvement of
MPINSDE over the rival (absolute, x1e-2 and relative), the preregistered floor
max(seed spread of the paired differences, MC error), whether the gap clears it (d_z > 1),
seeds in favour, and the exact sign-flip p.  Also: does MPINSDE have the best mean of the
four cells at every lambda and stratum?  Same load/merge rules as sweep_report.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from mpinde.experiments.power import exact_permutation_p, paired_gap

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sweep_report", _HERE / "sweep_report.py")
assert _spec is not None and _spec.loader is not None
sweep_report = importlib.util.module_from_spec(_spec)
sys.modules["sweep_report"] = sweep_report
_spec.loader.exec_module(sweep_report)

ORDER, DISPLAY, STRATA = sweep_report.ORDER, sweep_report.DISPLAY, sweep_report.STRATA
REUSABLE = sweep_report.REUSABLE_CELLS
TEX = {"NeuralSDE": r"\base", "NeuralSDE+phys": r"\phys", "NeuralSDE+MIC": r"\mic",
       "MPINeuralSDE": r"\mpinsde"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", required=True, help="LABEL=DIR")
    ap.add_argument("--reuse", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="write a LaTeX table (+ macros)")
    args = ap.parse_args(argv)

    reuse = sweep_report.load(args.reuse) if args.reuse else []
    arms: dict[str, list] = {}
    for spec in args.arm:
        label, _, path = spec.partition("=")
        rows = sweep_report.load(Path(path))
        if not any(r["cell"] not in REUSABLE for r in rows):
            arms[label] = []
            continue
        have = {(r["cell"], r["seed"]) for r in rows}
        rows += [r for r in reuse if r["cell"] in REUSABLE and (r["cell"], r["seed"]) not in have]
        arms[label] = rows

    out_rows = []
    best_everywhere = True
    best_table = []
    for lam, rows in arms.items():
        if not rows:
            continue
        for st in STRATA:
            mp_seeds = sweep_report.cell_seeds(rows, "MPINeuralSDE")
            means = {}
            for rival in ORDER:
                v, _ = sweep_report.series(rows, rival, st)
                means[rival] = float(v.mean()) if v.size else float("nan")
            best = min(means, key=means.get)
            best_table.append((lam, st, best, means))
            best_everywhere &= best == "MPINeuralSDE"
            for rival in ORDER[:-1]:
                common = mp_seeds & sweep_report.cell_seeds(rows, rival)
                if len(common) < 2:
                    out_rows.append({"lam": lam, "stratum": st, "rival": rival, "n": len(common)})
                    continue
                r, r_mc = sweep_report.series(rows, rival, st, seeds=common)
                m, m_mc = sweep_report.series(rows, "MPINeuralSDE", st, seeds=common)
                g = paired_gap(r, m, float(r_mc.mean()), float(m_mc.mean()))
                d = r - m
                p, _ = exact_permutation_p(r, m, paired=True)
                out_rows.append({
                    "lam": lam, "stratum": st, "rival": rival, "n": int(d.size),
                    "rival_mean": float(r.mean()), "mp_mean": float(m.mean()),
                    "gap": g.gap, "rel": g.gap / float(r.mean()),
                    "ratio": float(r.mean() / m.mean()),
                    "floor": g.noise_floor, "clears": bool(g.wins),
                    "dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0,
                    "wins": int((d > 0).sum()), "p": float(p)})

    # ---- stdout report
    print("Direct paired contrasts: MPINSDE vs rival (lower-is-better held-out MSE, x1e-2)")
    print(f"{'lam':>5} {'stratum':9} {'rival':16} {'n':>2} {'rival':>7} {'MPINSDE':>7} "
          f"{'gap':>6} {'rel':>6} {'ratio':>6} {'floor':>6} {'clears':>6} {'d_z':>5} "
          f"{'wins':>5} {'p':>6}")
    for o in out_rows:
        if "gap" not in o:
            print(f"{o['lam']:>5} {o['stratum']:9} {DISPLAY[o['rival']]:16} {o['n']:>2}  "
                  "-- too few common seeds --")
            continue
        print(f"{o['lam']:>5} {o['stratum']:9} {DISPLAY[o['rival']]:16} {o['n']:>2} "
              f"{100*o['rival_mean']:7.3f} {100*o['mp_mean']:7.3f} {100*o['gap']:+6.3f} "
              f"{100*o['rel']:+5.0f}% {o['ratio']:6.2f} {100*o['floor']:6.3f} "
              f"{'YES' if o['clears'] else 'no':>6} {o['dz']:5.2f} {o['wins']:>2}/{o['n']:<2} "
              f"{o['p']:6.3f}")
    print("\nBest mean of the four cells, per (lambda, stratum):")
    for lam, st, best, means in best_table:
        print(f"  {lam:>5} {st:9} best = {DISPLAY[best]:8}  "
              + "  ".join(f"{DISPLAY[c]} {100*means[c]:.3f}" for c in ORDER))
    print(f"\nMPINSDE has the best mean at EVERY (lambda, stratum): {best_everywhere}")

    if args.out:
        lines = [r"% generated by scripts/pairwise_report.py", r"\begin{table}[t]",
                 r"  \centering\small",
                 r"  \caption{Direct paired contrasts of \mpinsde{} against each other cell:"
                 r" held-out MSE ($\times 10^{-2}$), the paired gap (rival $-$ \mpinsde),"
                 r" relative improvement, the preregistered floor $\max$(seed spread, MC"
                 r" error), whether the gap clears it ($d_z>1$), seeds in favour, exact"
                 r" sign-flip $p$.}",
                 r"  \label{tab:pairwise}",
                 r"  \begin{tabular}{llrrrrrrrlr}", r"    \toprule",
                 r"    $\lambda$ & stratum & rival & rival & \mpinsde & gap & rel. & floor &"
                 r" $d_z$ & seeds & $p$ \\", r"    \midrule"]
        for o in out_rows:
            if "gap" not in o:
                continue
            clears = r"\textbf" if o["clears"] else ""
            lines.append(
                f"    {o['lam']} & {o['stratum']} & {TEX[o['rival']]} & "
                f"{100*o['rival_mean']:.3f} & {100*o['mp_mean']:.3f} & "
                f"{clears}{{{100*o['gap']:+.3f}}} & ${100*o['rel']:+.0f}\\%$ & "
                f"{100*o['floor']:.3f} & {o['dz']:.2f} & {o['wins']}/{o['n']} & "
                f"{o['p']:.3f} \\\\")
        lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
        args.out.write_text("\n".join(lines))
        macros = [rf"\newcommand{{\MpBestEverywhere}}{{{'yes' if best_everywhere else 'no'}}}"]
        for o in out_rows:
            if "gap" not in o:
                continue
            tag = {"NeuralSDE": "Base", "NeuralSDE+phys": "Phys",
                   "NeuralSDE+MIC": "Mic"}[o["rival"]]
            lam = o["lam"].replace(".", "p")
            stem = f"Pw{tag}{o['stratum'].capitalize()}Lam{lam}"
            for k, v in (("Rel", f"{100*o['rel']:+.0f}\\%"), ("Ratio", f"{o['ratio']:.2f}"),
                         ("Wins", f"{o['wins']}/{o['n']}"), ("Dz", f"{o['dz']:.2f}"),
                         ("P", f"{o['p']:.3f}"), ("Floor", f"{100*o['floor']:.3f}"),
                         ("Gap", f"{100*o['gap']:+.3f}"),
                         ("Clears", "clears" if o["clears"] else "within")):
                macros.append(rf"\newcommand{{\{stem}{k}}}{{{v}}}")
        args.out.with_name(args.out.stem + "_macros.tex").write_text("\n".join(macros) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
