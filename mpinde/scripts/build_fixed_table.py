#!/usr/bin/env python
"""Data-limited (fixed-dataset) arms: per-cell held-out MSE, each cell vs the baseline, and
MPINSDE vs +MIC, paired by seed, plus the 2x2 interaction verdict -- one table + macros.

    python scripts/build_fixed_table.py --arm Eight=results/fixed8 --arm ThirtyTwo=results/fixed32 \
        --out paper/fixed_table.tex

Arm labels must be letters (they become macro names: \\FixEightPhysIntRel etc.).
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

from mpinde.experiments.power import closure_interaction, exact_permutation_p, paired_gap

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sweep_report", _HERE / "sweep_report.py")
assert _spec is not None and _spec.loader is not None
sweep_report = importlib.util.module_from_spec(_spec)
sys.modules["sweep_report"] = sweep_report
_spec.loader.exec_module(sweep_report)
ORDER, STRATA, series, cell_seeds = (sweep_report.ORDER, sweep_report.STRATA,
                                     sweep_report.series, sweep_report.cell_seeds)
TEX = {"NeuralSDE": r"\base", "NeuralSDE+phys": r"\phys", "NeuralSDE+MIC": r"\mic",
       "MPINeuralSDE": r"\mpinsde"}
TAG = {"NeuralSDE": "Base", "NeuralSDE+phys": "Phys", "NeuralSDE+MIC": "Mic",
       "MPINeuralSDE": "Mpinsde"}
STAG = {"interior": "Int", "boundary": "Bnd", "exterior": "Ext"}


def contrast(rows: list, a: str, b: str, st: str) -> dict | None:
    """Paired contrast b-better-than-a (lower MSE): gap = a - b."""
    common = cell_seeds(rows, a) & cell_seeds(rows, b)
    if len(common) < 2:
        return None
    va, ma = series(rows, a, st, seeds=common)
    vb, mb = series(rows, b, st, seeds=common)
    g = paired_gap(va, vb, float(ma.mean()), float(mb.mean()))
    d = va - vb
    p, _ = exact_permutation_p(va, vb, paired=True)
    verdict = "ahead" if g.wins else ("behind" if g.loses else "within")
    return {"n": int(d.size), "gap": g.gap, "rel": g.gap / float(va.mean()),
            "floor": g.noise_floor, "clears": bool(g.wins), "verdict": verdict,
            "dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0,
            "wins": int((d > 0).sum()), "p": float(p)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", required=True, help="LABEL=DIR (letters label)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="tab:fixed")
    args = ap.parse_args(argv)
    macros: dict[str, str] = {}
    lines = []
    for spec in args.arm:
        label, _, path = spec.partition("=")
        if not re.fullmatch(r"[A-Za-z]+", label):
            raise SystemExit("arm labels must be letters only")
        rows = sweep_report.load(Path(path))
        n_by = {c: len(cell_seeds(rows, c)) for c in ORDER}
        macros[f"Fix{label}NSeeds"] = str(min(n_by.values()) if rows else 0)
        for st in STRATA:
            means = {c: series(rows, c, st)[0] for c in ORDER}
            cells = []
            for c in ORDER:
                v = means[c]
                m = float(v.mean()) if v.size else float("nan")
                macros[f"Fix{label}{TAG[c]}{STAG[st]}"] = f"{100*m:.2f}"
                cells.append(f"{100*m:.2f}")
            best = min((c for c in ORDER if means[c].size), key=lambda c: float(means[c].mean()))
            cells[ORDER.index(best)] = rf"\textbf{{{cells[ORDER.index(best)]}}}"
            blocks = []
            for c in ORDER[1:]:
                k = contrast(rows, "NeuralSDE", c, st)
                if k is None:
                    blocks.append("-- & --")
                    continue
                for key, val in (("Rel", f"{100*k['rel']:+.0f}\\%"), ("Dz", f"{k['dz']:.2f}"),
                                 ("Wins", f"{k['wins']}/{k['n']}"), ("P", f"{k['p']:.3f}"),
                                 ("Clears", k["verdict"])):
                    macros[f"Fix{label}{TAG[c]}{STAG[st]}{key}"] = val
                rel = f"${100*k['rel']:+.0f}\\%$"
                if k["verdict"] != "within":
                    rel = rf"$\mathbf{{{100*k['rel']:+.0f}\%}}^\dagger$"
                blocks.append(f"{rel} & {k['wins']}/{k['n']}")
            h = contrast(rows, "NeuralSDE+MIC", "MPINeuralSDE", st)
            if h:
                for key, val in (("Rel", f"{100*h['rel']:+.0f}\\%"), ("Dz", f"{h['dz']:.2f}"),
                                 ("Wins", f"{h['wins']}/{h['n']}"), ("P", f"{h['p']:.3f}"),
                                 ("Clears", h["verdict"])):
                    macros[f"Fix{label}HtoH{STAG[st]}{key}"] = val
                rel = f"${100*h['rel']:+.0f}\\%$"
                if h["verdict"] != "within":
                    rel = rf"$\mathbf{{{100*h['rel']:+.0f}\%}}^\dagger$"
                blocks.append(f"{rel} & {h['wins']}/{h['n']}")
            else:
                blocks.append("-- & --")
            # closure interaction
            common = set.intersection(*(cell_seeds(rows, c) for c in ORDER)) if rows else set()
            if len(common) >= 2:
                ci = closure_interaction(
                    both=series(rows, "MPINeuralSDE", st, seeds=common)[0],
                    phys_only=series(rows, "NeuralSDE+phys", st, seeds=common)[0],
                    mic_only=series(rows, "NeuralSDE+MIC", st, seeds=common)[0],
                    baseline=series(rows, "NeuralSDE", st, seeds=common)[0])
                verdict = ci.verdict.lower()
            else:
                verdict = "--"
            macros[f"Fix{label}{STAG[st]}Closure"] = verdict
            lines.append(f"    {label} & {st} & " + " & ".join(cells) + " & " + " & ".join(blocks)
                         + f" & {verdict} \\\\")
        lines.append(r"    \midrule")
    if lines:
        lines[-1] = r"    \bottomrule"
    tex = rf"""% generated by scripts/build_fixed_table.py
\begin{{table}}[t]
  \centering\scriptsize
  \setlength{{\tabcolsep}}{{2.5pt}}
  \caption{{The data-limited regime: one fixed dataset of $N$ trajectories reused every epoch
  ($\lambda_{{\mathrm{{phys}}}} = 0.01$; $n = \FixEightNSeeds$ seeds per cell). Held-out MSE
  ($\times 10^{{-2}}$) per stratum (bold: best), each treated cell against \base{{}} and
  \mpinsde{{}} against \mic{{}}, paired by seed (relative reduction, seeds in favour;
  $\dagger$ = the paired gap clears the preregistered floor, in either direction), and the
  registered interaction verdict.}}
  \label{{{args.label}}}
  \begin{{tabular}}{{llrrrrrrrrrrrl}}
    \toprule
    & & \multicolumn{{4}}{{c}}{{held-out MSE}} & \multicolumn{{2}}{{c}}{{\phys{{}} vs \base}}
    & \multicolumn{{2}}{{c}}{{\mic{{}} vs \base}} & \multicolumn{{2}}{{c}}{{\mpinsde{{}} vs \base}}
    & \multicolumn{{2}}{{c}}{{\mpinsde{{}} vs \mic}} & \\
    \cmidrule(lr){{3-6}}\cmidrule(lr){{7-8}}\cmidrule(lr){{9-10}}\cmidrule(lr){{11-12}}\cmidrule(lr){{13-14}}
    $N$ & stratum & \base & \phys & \mic & \mpinsde & $\Delta$ & seeds & $\Delta$ & seeds
    & $\Delta$ & seeds & $\Delta$ & seeds & closure \\
    \midrule
""" + "\n".join(lines) + r"""
  \end{tabular}
\end{table}
"""
    args.out.write_text(tex)
    args.out.with_name(args.out.stem + "_macros.tex").write_text(
        "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in macros.items()))
    print(f"wrote {args.out} (+ {len(macros)} macros)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
