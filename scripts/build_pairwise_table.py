#!/usr/bin/env python
"""Direct pairwise contrasts of MPINSDE against each other cell, per stratum and lambda arm.

"MPINSDE is the only cell clearing the floor vs. the baseline" is not the same claim as
"MPINSDE beats the other cells": it says nothing about the gap between MPINSDE and +MIC.
This report computes the direct contrasts from the CRN-paired per-seed shard rows:

    python scripts/build_pairwise_table.py --arm 0.01=results/arms/lam0.01 --arm 1.0=results/arms/conv3000 \
        --arm 0.1=results/arms/lam0.1 --reuse results/arms/conv3000 [--out paper/generated/pairwise_table.tex]

For each (lambda, stratum, rival in {NeuralSDE, +phys, +MIC}): mean paired improvement of
MPINSDE over the rival (absolute, x1e-2 and relative), the preregistered floor
max(seed spread of the paired differences, MC error), whether the gap clears it (d_z > 1),
seeds in favour, and the exact sign-flip p.  Also: does MPINSDE have the best mean of the
four cells at every lambda and stratum?  Same load/merge rules as sweep_report.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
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
    ap.add_argument("--reuse", type=Path, action="append", default=None)
    ap.add_argument("--out", type=Path, default=None, help="write a LaTeX table (+ macros)")
    ap.add_argument("--compact-out", type=Path, default=None,
                    help="main-body table: one row per (lambda, stratum), MPINSDE vs each rival")
    ap.add_argument("--compact-label", default="tab:pairwise-compact")
    ap.add_argument("--compact-caption", default=None,
                    help="override the compact table caption (LaTeX)")
    args = ap.parse_args(argv)

    reuse = [r for d in (args.reuse or []) for r in sweep_report.load(d)]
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
        lines = [r"% generated by scripts/build_pairwise_table.py", r"\begin{table}[t]",
                 r"  \centering\footnotesize",
                 r"  \setlength{\tabcolsep}{3pt}",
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
            # LaTeX command names are letters only: name the arms, not their values.
            lam = {"0.01": "Small", "0.1": "Mid", "1.0": "Reg", "10": "Large",
                   "fixed8": "FixedEight", "fixed32": "FixedThirtyTwo"}.get(
                o["lam"], re.sub(r"[^A-Za-z]", "", o["lam"]) or "X")
            stem = f"Pw{tag}{o['stratum'].capitalize()}Lam{lam}"
            for k, v in (("Rel", f"{100*o['rel']:+.0f}\\%"), ("Ratio", f"{o['ratio']:.2f}"),
                         ("Wins", f"{o['wins']}/{o['n']}"), ("Dz", f"{o['dz']:.2f}"),
                         ("P", f"{o['p']:.3f}"), ("Floor", f"{100*o['floor']:.3f}"),
                         ("Gap", f"{100*o['gap']:+.3f}"),
                         ("Clears", "clears" if o["clears"] else "within")):
                macros.append(rf"\newcommand{{\{stem}{k}}}{{{v}}}")
        args.out.with_name(args.out.stem + "_macros.tex").write_text("\n".join(macros) + "\n")
        print(f"wrote {args.out}")
    if args.compact_out:
        by = {(o["lam"], o["stratum"]): {} for o in out_rows}
        for o in out_rows:
            by[(o["lam"], o["stratum"])][o["rival"]] = o

        def block(o: dict | None) -> str:
            if not o or "gap" not in o:
                return "-- & --"
            rel = f"${100 * o['rel']:+.0f}\\%$"
            if o["clears"]:
                rel = rf"$\mathbf{{{100 * o['rel']:+.0f}\%}}^\dagger$"
            return f"{rel} & {o['wins']}/{o['n']}"

        caption = args.compact_caption or (
            r"\mpinsde{} against each other cell, paired by seed: relative"
            r" reduction of held-out MSE and seeds in favour; $\dagger$ = clears the"
            r" preregistered floor ($d_z>1$). Full numbers: Table~\ref{tab:pairwise}.")
        lines = [r"% generated by scripts/build_pairwise_table.py --compact-out",
                 r"\begin{table}[t]",
                 r"  \centering\small", r"  \setlength{\tabcolsep}{4pt}",
                 rf"  \caption{{{caption}}}",
                 rf"  \label{{{args.compact_label}}}",
                 r"  \begin{tabular}{llrrrrrrr}", r"    \toprule",
                 r"    & & \mpinsde & \multicolumn{2}{c}{vs \base} & \multicolumn{2}{c}{vs \phys}"
                 r" & \multicolumn{2}{c}{vs \mic} \\",
                 r"    \cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
                 r"    arm & stratum & MSE & $\Delta$ & seeds & $\Delta$ & seeds"
                 r" & $\Delta$ & seeds \\", r"    \midrule"]
        for lam in dict.fromkeys(o["lam"] for o in out_rows):
            added = False
            for st in STRATA:
                cells = by.get((lam, st), {})
                base = cells.get("NeuralSDE")
                if not base or "gap" not in base:
                    continue
                added = True
                lines.append(
                    f"    {lam} & {st} & {100 * base['mp_mean']:.3f} & "
                    f"{block(base)} & {block(cells.get('NeuralSDE+phys'))} & "
                    f"{block(cells.get('NeuralSDE+MIC'))} \\\\")
            if added:
                lines.append(r"    \midrule")
        lines[-1] = r"    \bottomrule"
        lines += [r"  \end{tabular}", r"\end{table}", ""]
        args.compact_out.write_text("\n".join(lines))
        print(f"wrote {args.compact_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
