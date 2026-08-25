#!/usr/bin/env python
"""Data-limited (fixed-dataset) arms: per-cell held-out MSE, each cell vs the baseline, and
MPINSDE vs +MIC, paired by seed, plus the 2x2 interaction verdict -- one table + macros.

    python scripts/build_fixed_table.py --arm Eight=results/arms/fixed8 --arm ThirtyTwo=results/arms/fixed32 \
        --out paper/generated/fixed_table.tex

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
    ap.add_argument("--arm", action="append", required=True,
                    help="LABEL=DIR[:DIR2...] (letters label; later dirs fill missing cells)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="tab:fixed")
    ap.add_argument("--prefix", default="Fix", help="macro prefix (letters)")
    ap.add_argument("--caption", default=None, help="override the table caption")
    args = ap.parse_args(argv)
    macros: dict[str, str] = {}
    lines = []
    for spec in args.arm:
        label, _, path = spec.partition("=")
        if not re.fullmatch(r"[A-Za-z]+", label):
            raise SystemExit("arm labels must be letters only")
        rows = []
        for d in path.split(":"):  # later dirs only fill (cell, seed) pairs the earlier lack
            have = {(r["cell"], r["seed"]) for r in rows}
            rows += [r for r in sweep_report.load(Path(d)) if (r["cell"], r["seed"]) not in have]
        n_by = {c: len(cell_seeds(rows, c)) for c in ORDER}
        macros[f"{args.prefix}{label}NSeeds"] = str(min(n_by.values()) if rows else 0)
        for st in STRATA:
            means = {c: series(rows, c, st)[0] for c in ORDER}
            mean_of = {c: float(v.mean()) if v.size else float("nan") for c, v in means.items()}
            for c in ORDER:
                macros[f"{args.prefix}{label}{TAG[c]}{STAG[st]}"] = f"{100*mean_of[c]:.2f}"
            best = min((c for c in ORDER if means[c].size), key=lambda c: mean_of[c])
            cells = [f"{100*mean_of['NeuralSDE']:.2f}"]
            if best == "NeuralSDE":
                cells[0] = rf"\textbf{{{cells[0]}}}"
            for c in ORDER[1:]:
                k = contrast(rows, "NeuralSDE", c, st)
                txt = f"{100*mean_of[c]:.2f}"
                if c == best:
                    txt = rf"\textbf{{{txt}}}"
                if k is None:
                    cells.append(txt)
                    continue
                for key, val in (("Rel", f"{100*k['rel']:+.0f}\\%"), ("Dz", f"{k['dz']:.2f}"),
                                 ("Wins", f"{k['wins']}/{k['n']}"), ("P", f"{k['p']:.3f}"),
                                 ("Clears", k["verdict"])):
                    macros[f"{args.prefix}{label}{TAG[c]}{STAG[st]}{key}"] = val
                dag = r"$^\dagger$" if k["verdict"] != "within" else ""
                cells.append(f"{txt} ({100*k['rel']:+.0f}\\%{dag}, {k['wins']}/{k['n']})")
            h = contrast(rows, "NeuralSDE+MIC", "MPINeuralSDE", st)
            if h:
                for key, val in (("Rel", f"{100*h['rel']:+.0f}\\%"), ("Dz", f"{h['dz']:.2f}"),
                                 ("Wins", f"{h['wins']}/{h['n']}"), ("P", f"{h['p']:.3f}"),
                                 ("Clears", h["verdict"])):
                    macros[f"{args.prefix}{label}HtoH{STAG[st]}{key}"] = val
                dag = r"$^\dagger$" if h["verdict"] != "within" else ""
                cells.append(f"{100*h['rel']:+.0f}\\%{dag} ({h['wins']}/{h['n']})")
            else:
                cells.append("--")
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
            macros[f"{args.prefix}{label}{STAG[st]}Closure"] = verdict
            shown = {"Eight": "8", "ThirtyTwo": "32", "Small": "0.01", "SmallLamOne": "1 (v2)"}.get(
                label, label)
            lines.append(f"    {shown} & {st} & " + " & ".join(cells) + f" & {verdict} \\\\")
        lines.append(r"    \midrule")
    if lines:
        lines[-1] = r"    \bottomrule"
    caption = args.caption or r"""The data-limited regime: one fixed dataset of $N$ trajectories
  reused every epoch
  ($\lambda_{\mathrm{phys}} = 0.01$; $n = \FixEightNSeeds$ seeds per cell). Held-out MSE
  ($\times 10^{-2}$) per stratum (bold: best) with, for each treated cell, its relative
  reduction against \base{} and seeds in favour, paired by seed; the \mpinsde-vs-\mic{}
  contrast; $\dagger$ = the paired gap clears the preregistered floor, in either direction;
  and the registered interaction verdict."""
    tex = rf"""% generated by scripts/build_fixed_table.py
\begin{{table}}[t]
  \centering\scriptsize
  \setlength{{\tabcolsep}}{{3pt}}
  \caption{{{caption}}}
  \label{{{args.label}}}
  \begin{{tabular}}{{llrrrrrl}}
    \toprule
    & & \multicolumn{{4}}{{c}}{{held-out MSE ($\Delta$ vs \base, seeds in favour)}}
    & \mpinsde{{}} vs \mic & \\
    \cmidrule(lr){{3-6}}\cmidrule(lr){{7-7}}
    $N$ & stratum & \base & \phys & \mic & \mpinsde & $\Delta$ (seeds) & closure \\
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
