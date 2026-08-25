#!/usr/bin/env python
"""Per-shell extrapolation table + macros from scripts/eval_extrap_shells.py output.

    python scripts/build_extrap_shell_table.py --in results/derived/extrap_shells_box0.5.json \
        --lam 1.0 --prefix ShellS --out paper/generated/extrap_shell_table.tex

Rows: shells; columns: the four cells' mean (over seeds) of the chosen metric, plus the
paired MPINSDE-vs-baseline and MPINSDE-vs-+MIC contrasts (relative reduction, seeds in favour,
dagger when the paired gap clears the preregistered floor).  Physics cells are taken at
``--lam``; the lambda-independent cells at lambda 0.  Macros: \\<prefix><Metric><Shell><Cell>
and \\<prefix><Metric><Shell>HtoH{Rel,Wins,Dz,Clears} / ...VsBase{...}.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from mpinde.experiments.power import exact_permutation_p, paired_gap

ORDER = ("NeuralSDE", "NeuralSDE+phys", "NeuralSDE+MIC", "MPINeuralSDE")
TEX = {"NeuralSDE": r"\base", "NeuralSDE+phys": r"\phys", "NeuralSDE+MIC": r"\mic",
       "MPINeuralSDE": r"\mpinsde"}
TAG = {"NeuralSDE": "Base", "NeuralSDE+phys": "Phys", "NeuralSDE+MIC": "Mic",
       "MPINeuralSDE": "Mpinsde"}
METRICS = {"mse_oos": ("out-of-support MSE", 100.0, "{:.2f}"),
           "mse_step1": ("one-step MSE", 1000.0, "{:.2f}"),
           "drift_err": ("drift error", 1.0, "{:.2f}"),
           "sigma_err": (r"$\sigma$ error", 1.0, "{:.2f}")}
WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
         "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def shell_tag(name: str) -> str:
    digits = re.sub(r"[^0-9]", "", name.split(",")[1])
    return "S" + "".join(WORDS[c] for c in digits)


def contrast(a: np.ndarray, b: np.ndarray) -> dict | None:
    if a.size < 2 or a.size != b.size:
        return None
    g = paired_gap(a, b, 0.0, 0.0)
    d = a - b
    p, _ = exact_permutation_p(a, b, paired=True)
    return {"rel": g.gap / float(a.mean()) if a.mean() else float("nan"),
            "wins": int((d > 0).sum()), "n": int(d.size),
            "dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0,
            "clears": bool(g.wins or g.loses), "p": float(p)}


def fmt(k: dict | None) -> str:
    if k is None:
        return "--"
    dag = r"$^\dagger$" if k["clears"] else ""
    return f"{100*k['rel']:+.0f}\\%{dag} ({k['wins']}/{k['n']})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--metric", default="mse_oos", choices=sorted(METRICS))
    ap.add_argument("--prefix", default="Shell")
    ap.add_argument("--label", default="tab:extrap-shells")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", action="append", default=[],
                    help="TAG=JSON: a second shell file whose MPINeuralSDE rows (at --lam) are "
                         "contrasted against this file's +MIC and MPINSDE cells; emits macros "
                         "<prefix><shell><TAG>{VsMic,VsMpinsde}{Rel,Wins,Dz,P,Clears} and "
                         "<prefix><shell><TAG> (its mean)")
    args = ap.parse_args(argv)
    variants = {}
    for spec in args.variant:
        tag, _, path = spec.partition("=")
        variants[tag] = [r for r in json.loads(Path(path).read_text())["rows"]
                         if r["cell"] == "MPINeuralSDE"
                         and abs(r["lambda_phys"] - args.lam) < 1e-12]
    d = json.loads(args.inp.read_text())
    rows = d["rows"]
    shells = list(rows[0]["shells"]) if rows else []
    macros: dict[str, str] = {}
    lines = []
    label, scale, f = METRICS[args.metric]
    for sh in shells:
        per_cell: dict[str, dict[int, float]] = {}
        for c in ORDER:
            want = 0.0 if c in ("NeuralSDE", "NeuralSDE+MIC") else args.lam
            sel = [r for r in rows if r["cell"] == c and abs(r["lambda_phys"] - want) < 1e-12]
            per_cell[c] = {r["seed"]: r["shells"][sh][args.metric] for r in sel}
        stag = shell_tag(sh)
        cells = []
        for c in ORDER:
            v = np.array([x for x in per_cell[c].values() if np.isfinite(x)])
            m = float(v.mean() * scale) if v.size else float("nan")
            macros[f"{args.prefix}{stag}{TAG[c]}"] = f.format(m) if v.size else "--"
            macros[f"{args.prefix}{stag}{TAG[c]}N"] = str(v.size)
            cells.append(f.format(m) if v.size else "--")
        for rival, rtag in (("NeuralSDE", "VsBase"), ("NeuralSDE+MIC", "HtoH")):
            common = sorted(set(per_cell[rival]) & set(per_cell["MPINeuralSDE"]))
            a = np.array([per_cell[rival][s] for s in common])
            b = np.array([per_cell["MPINeuralSDE"][s] for s in common])
            ok = np.isfinite(a) & np.isfinite(b)
            k = contrast(a[ok], b[ok])
            if k:
                macros[f"{args.prefix}{stag}{rtag}Rel"] = f"{100*k['rel']:+.0f}\\%"
                macros[f"{args.prefix}{stag}{rtag}Wins"] = f"{k['wins']}/{k['n']}"
                macros[f"{args.prefix}{stag}{rtag}Dz"] = f"{k['dz']:.2f}"
                macros[f"{args.prefix}{stag}{rtag}P"] = f"{k['p']:.3f}"
                macros[f"{args.prefix}{stag}{rtag}Clears"] = "yes" if k["clears"] else "no"
            cells.append(fmt(k))
        for tag, vrows in variants.items():
            v = {r["seed"]: r["shells"][sh][args.metric] for r in vrows}
            vals = np.array([x for x in v.values() if np.isfinite(x)])
            macros[f"{args.prefix}{stag}{tag}"] = (f.format(float(vals.mean()) * scale)
                                                   if vals.size else "--")
            for rival, rtag in (("NeuralSDE+MIC", "VsMic"), ("MPINeuralSDE", "VsMpinsde")):
                common = sorted(set(per_cell[rival]) & set(v))
                a = np.array([per_cell[rival][s_] for s_ in common])
                b = np.array([v[s_] for s_ in common])
                ok = np.isfinite(a) & np.isfinite(b)
                k = contrast(a[ok], b[ok])
                if k:
                    macros[f"{args.prefix}{stag}{tag}{rtag}Rel"] = f"{100*k['rel']:+.0f}\\%"
                    macros[f"{args.prefix}{stag}{tag}{rtag}Wins"] = f"{k['wins']}/{k['n']}"
                    macros[f"{args.prefix}{stag}{tag}{rtag}Dz"] = f"{k['dz']:.2f}"
                    macros[f"{args.prefix}{stag}{tag}{rtag}P"] = f"{k['p']:.3f}"
                    macros[f"{args.prefix}{stag}{tag}{rtag}Clears"] = "yes" if k["clears"] else "no"
        f_over_l = np.mean([r["shells"][sh]["f_over_L"] for r in rows])
        frac = np.mean([r["shells"][sh]["frac_oos"] for r in rows])
        macros[f"{args.prefix}{stag}FoverL"] = f"{f_over_l:.1f}"
        macros[f"{args.prefix}{stag}FracOos"] = f"{100*frac:.0f}\\%"
        lines.append(f"    ${sh}$ & {f_over_l:.1f} & {100*frac:.0f}\\% & " + " & ".join(cells)
                     + r" \\")
    for box, occ in d.get("train_occupancy", {}).items():
        for edge, frac in occ.items():
            tag = "S" + "".join(WORDS[c] for c in re.sub(r"[^0-9]", "", edge))
            macros[f"{args.prefix}TrainOccPast{tag}"] = (
                f"{100*frac:.2f}\\%" if 0 < frac < 0.01 else f"{100*frac:.1f}\\%")
            macros[f"{args.prefix}TrainBox"] = box
    unit = {"mse_oos": r"$\times 10^{-2}$", "mse_step1": r"$\times 10^{-3}$"}.get(args.metric, "")
    tex = rf"""% generated by scripts/build_extrap_shell_table.py from {args.inp}
% metric {args.metric}
\begin{{table}}[t]
  \centering\scriptsize
  \setlength{{\tabcolsep}}{{3pt}}
  \caption{{Extrapolation by shell (sup-norm radius, absolute units): {label} {unit}, mean over
  seeds, with the paired \mpinsde{{}} contrasts (relative reduction, seeds in favour,
  $\dagger$ = clears the preregistered floor). $\lVert f\rVert/L$: the true drift's sup-norm
  on the shell over the clamp (representability); out: share of (time $\times$ path) samples
  whose true state is outside the training box. Physics cells at
  $\lambda_{{\mathrm{{phys}}}} = {args.lam:g}$.}}
  \label{{{args.label}}}
  \begin{{tabular}}{{lrrrrrrrr}}
    \toprule
    shell & $\lVert f\rVert/L$ & out & \base & \phys & \mic & \mpinsde & \mpinsde{{}} vs \base
    & \mpinsde{{}} vs \mic \\
    \midrule
""" + "\n".join(lines) + r"""
    \bottomrule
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
