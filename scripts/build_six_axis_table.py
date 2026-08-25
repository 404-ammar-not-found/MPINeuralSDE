#!/usr/bin/env python
r"""Six-axis comparison table + macros for the paper, from ``scripts/eval_six_axis.py`` output.

    python scripts/build_six_axis_table.py --in-dir results/derived/six_axis --lam 0.01 \
        --out paper/generated/six_axis_table.tex

Writes ``six_axis_table.tex`` and, beside it, ``six_axis_macros.tex``.  One arm: the
lambda-dependent cells (+phys, MPINSDE) at ``--lam``; the lambda-independent cells
(NeuralSDE, +MIC) carry lambda_phys = 0 by construction and are the same runs at every arm.
Every contrast is paired by seed against the plain baseline (common random numbers), with
the per-seed gap's d_z, an exact sign-flip p, and Holm correction over the whole table's
family (every (cell, measurement) test in it) -- declared here, once.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from mpinde.experiments.evaluation import N_CALIB_MEMBERS
from mpinde.experiments.power import closure_interaction, exact_permutation_p
from mpinde.metrics.calibration import coverage_null, reliability_index_null

#: Finite-ensemble nulls: with 64 members a perfectly calibrated model covers
#: level * 63/65, not level; the rank index has a sampling floor set by the number of
#: observations (filled in at run time from the artefacts).
COV_NULL = {0.5: coverage_null(0.5, N_CALIB_MEMBERS), 0.9: coverage_null(0.9, N_CALIB_MEMBERS)}

ORDER = ("NeuralSDE", "NeuralSDE+phys", "NeuralSDE+MIC", "MPINeuralSDE")
DISPLAY = {"NeuralSDE": r"\base", "NeuralSDE+phys": r"\phys",
           "NeuralSDE+MIC": r"\mic", "MPINeuralSDE": r"\mpinsde"}
TAG = {"NeuralSDE": "Base", "NeuralSDE+phys": "Phys", "NeuralSDE+MIC": "Mic",
       "MPINeuralSDE": "Mpinsde"}
LAM_INDEPENDENT = ("NeuralSDE", "NeuralSDE+MIC")

#: (key in results, macro stem, row label, axis, transform to an error, format)
#: Every row is "lower is better" after the transform; coverage is scored as the distance
#: to its nominal level so that over- and under-dispersion are both errors.
ROWS: tuple[tuple[str, str, str, str, Any, str], ...] = (
    ("w2", "WTwo", r"$W_2$, terminal, in-support", "1", None, "{:.3f}"),
    ("mmd2", "Mmd", r"MMD$^2$, terminal, in-support", "1", None, "{:.4f}"),
    ("w2_exterior", "WTwoExt", r"$W_2$, terminal, exterior", "1", None, "{:.3f}"),
    ("kl_rho_inf", "Kl", r"KL$(\hat\rho_\infty\,\|\,\rho_\infty)$", "2", None, "{:.3f}"),
    ("w2_rho_inf", "WTwoInf", r"$W_2(\hat\rho_\infty, \rho_\infty)$", "2", None, "{:.3f}"),
    ("mfpt_rel_err", "Mfpt", r"MFPT relative error", "3a", None, "{:.3f}"),
    ("entropy_production_abs_err", "Ep", r"entropy production rate", "3b", None,
     "{:.4f}"),
    ("detailed_balance_residual", "Db", r"detailed-balance residual", "3b", None, "{:.2f}"),
    ("crps", "Crps", r"CRPS", "4", None, "{:.4f}"),
    ("coverage_50", "CovFifty", r"$|$cov$_{50}-$null$|$", "4",
     lambda v: abs(v - COV_NULL[0.5]), "{:.3f}"),
    ("coverage_90", "CovNinety", r"$|$cov$_{90}-$null$|$", "4",
     lambda v: abs(v - COV_NULL[0.9]), "{:.3f}"),
    ("rank_uniformity", "Rank", r"rank non-uniformity", "4", None, "{:.3f}"),
    ("g_err", "Gerr", r"diffusion error", "5", None,
     "{:.4f}"),
    ("fdt_residual", "Fdt", r"FDT residual", "5", None, "{:.4f}"),
)


def load(in_dir: Path, lam: float) -> dict[str, dict[int, dict[str, Any]]]:
    by: dict[str, dict[int, dict[str, Any]]] = {c: {} for c in ORDER}
    for f in sorted(in_dir.glob("*.json")):
        d = json.loads(f.read_text())
        cell, lp = d["cell"], float(d["lambda_phys"])
        want = 0.0 if cell in LAM_INDEPENDENT else lam
        if abs(lp - want) > 1e-12 or cell not in by:
            continue
        by[cell][int(d["seed"])] = d
    return by


def value(d: dict[str, Any], key: str, transform: Any) -> float:
    v = float(d["results"][key]["value"])
    return float(transform(v)) if transform else v


def mc(d: dict[str, Any], key: str) -> float:
    return float(d["results"][key]["mc_stderr"])


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * pvals[i])
        out[i] = min(1.0, running)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=Path, default=Path("results/derived/six_axis"))
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="tab:sixaxis")
    ap.add_argument("--macro-prefix", default="Six",
                    help="letters only; a second arm needs its own prefix")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z]+", args.macro_prefix):
        raise SystemExit("--macro-prefix must be letters only")

    prefix = args.macro_prefix
    by = load(args.in_dir, args.lam)
    n_incomplete = sum(1 for c in by.values() for d in c.values() if d.get("incomplete"))
    base = by["NeuralSDE"]
    macros: dict[str, str] = {}
    tests: list[dict[str, Any]] = []
    cells_present = [c for c in ORDER if by[c]]
    lines: list[str] = []
    for key, stem, label, axis, tf, fmt in ROWS:
        row = [f"{axis}: {label}"]
        cell_txt: dict[str, str] = {}
        means: dict[str, float] = {}
        mp_block = "-- & --"
        for cell in ORDER:
            runs = by[cell]
            seeds = sorted(s for s in runs if key in runs[s]["results"])
            if not seeds:
                cell_txt[cell] = "--"
                continue
            vals = np.array([value(runs[s], key, tf) for s in seeds])
            m_, sd = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            means[cell] = m_
            macros[f"{prefix}{stem}{TAG[cell]}"] = fmt.format(m_)
            macros[f"{prefix}{stem}{TAG[cell]}Sd"] = fmt.format(sd)
            macros[f"{prefix}{stem}{TAG[cell]}N"] = str(len(seeds))
            cell_txt[cell] = f"{fmt.format(m_)} $\\pm$ {fmt.format(sd)}"
            if cell != "NeuralSDE":
                common = sorted(set(seeds) & set(base))
                if len(common) >= 2:
                    b = np.array([value(base[s], key, tf) for s in common])
                    v = np.array([value(runs[s], key, tf) for s in common])
                    d = b - v  # > 0: cell better (lower error)
                    sd_d = float(d.std(ddof=1))
                    dz = float(d.mean() / sd_d) if sd_d > 0 else 0.0
                    p, _pmin = exact_permutation_p(b, v, paired=True)
                    se = sd_d / np.sqrt(d.size) if sd_d > 0 else float("nan")
                    p_t = (float(2 * (1 - stats.t.cdf(abs(d.mean() / se), df=d.size - 1)))
                           if se > 0 else float("nan"))
                    red = float(d.mean() / b.mean()) if b.mean() != 0 else float("nan")
                    wins = int((d > 0).sum())
                    tests.append({"key": key, "stem": stem, "cell": cell, "n": len(common),
                                  "gap": float(d.mean()), "dz": dz, "p": float(p),
                                  "p_t": p_t, "red": red, "wins": wins,
                                  "base": float(b.mean()), "mean": float(v.mean())})
                    macros[f"{prefix}{stem}{TAG[cell]}Dz"] = f"{dz:.2f}"
                    macros[f"{prefix}{stem}{TAG[cell]}P"] = f"{p:.3f}"
                    macros[f"{prefix}{stem}{TAG[cell]}Pt"] = f"{p_t:.3f}"
                    macros[f"{prefix}{stem}{TAG[cell]}Red"] = f"{100 * red:+.0f}\\%"
                    macros[f"{prefix}{stem}{TAG[cell]}Wins"] = f"{wins}/{len(common)}"
                    if cell == "MPINeuralSDE":
                        rel = f"${100 * red:+.0f}\\%$"
                        if wins == len(common):
                            rel = rf"\textbf{{{rel}}}"
                        mp_block = (f"{rel} & {wins}/{len(common)} ({p:.3f})"
                                    .replace(" (0.", " (."))
                    if m_ > float(np.mean([value(base[s], key, tf) for s in sorted(base)])):
                        cell_txt[cell] = rf"\worse{{{cell_txt[cell]}}}"
        if means:
            best = min(means, key=means.get)
            cell_txt[best] = rf"\textbf{{{cell_txt[best]}}}"
        row += [cell_txt[c] for c in ORDER] + [mp_block]
        lines.append(" & ".join(row) + r" \\")
    # ---- exploratory: MPINSDE vs +MIC head-to-head, and the 2x2 interaction, per axis.
    # Not preregistered. Reported as macros for the text, labelled exploratory there.
    mic = by["NeuralSDE+MIC"]
    phys_c = by["NeuralSDE+phys"]
    mp = by["MPINeuralSDE"]
    htoh_rows = []
    for key, stem, _label, _axis, tf, _fmt in ROWS:
        common = sorted(set(mp) & set(mic))
        common = [s for s in common if key in mp[s]["results"] and key in mic[s]["results"]]
        if len(common) >= 2:
            a = np.array([value(mic[s], key, tf) for s in common])
            b = np.array([value(mp[s], key, tf) for s in common])
            d = a - b  # > 0: MPINSDE better than +MIC
            sd_d = float(d.std(ddof=1))
            dz = float(d.mean() / sd_d) if sd_d > 0 else 0.0
            p_, _ = exact_permutation_p(a, b, paired=True)
            rel = float(d.mean() / a.mean()) if a.mean() != 0 else float("nan")
            wins = int((d > 0).sum())
            macros[f"{prefix}{stem}HtoHRel"] = f"{100 * rel:+.0f}\\%"
            macros[f"{prefix}{stem}HtoHDz"] = f"{dz:.2f}"
            macros[f"{prefix}{stem}HtoHP"] = f"{p_:.3f}"
            macros[f"{prefix}{stem}HtoHWins"] = f"{wins}/{len(common)}"
            htoh_rows.append((key, stem, len(common), rel, dz, float(p_), wins))
        common4 = sorted(set(mp) & set(mic) & set(phys_c) & set(base))
        common4 = [s for s in common4 if all(key in c[s]["results"]
                                            for c in (mp, mic, phys_c, base))]
        if len(common4) >= 2:
            try:
                ci = closure_interaction(
                    both=[value(mp[s], key, tf) for s in common4],
                    phys_only=[value(phys_c[s], key, tf) for s in common4],
                    mic_only=[value(mic[s], key, tf) for s in common4],
                    baseline=[value(base[s], key, tf) for s in common4])
                raw = ci.by_scale["raw"]
                macros[f"{prefix}{stem}ClosureVerdict"] = ci.verdict.lower()
                macros[f"{prefix}{stem}ClosureSRaw"] = f"{raw.stat.gap:+.3g}"
                macros[f"{prefix}{stem}ClosureFloor"] = f"{raw.stat.noise_floor:.3g}"
                macros[f"{prefix}{stem}ClosureP"] = f"{raw.p_signflip:.3f}"
                extra = (ci.verdict, raw.stat.gap, raw.stat.noise_floor, raw.p_signflip)
                if htoh_rows and htoh_rows[-1][0] == key:
                    htoh_rows[-1] = (*htoh_rows[-1], *extra)
                else:
                    htoh_rows.append((key, stem, 0, float("nan"), 0.0, 1.0, 0, *extra))
            except Exception as exc:
                macros[f"{prefix}{stem}ClosureVerdict"] = "n/a"
                print(f"closure {key}: {exc!r}")
    macros[f"{prefix}HtoHNBetter"] = str(sum(1 for r in htoh_rows if r[3] > 0))
    macros[f"{prefix}HtoHNClear"] = str(sum(1 for r in htoh_rows if r[4] > 1))
    macros[f"{prefix}HtoHNTests"] = str(len(htoh_rows))
    print("\nEXPLORATORY: MPINSDE vs +MIC (paired, CRN) and the 2x2 interaction, per axis")
    print(f"{'measure':28s} {'n':>2} {'rel':>6} {'dz':>6} {'p':>6} {'wins':>5}  "
          f"{'closure':>12} {'S_raw':>9} {'floor':>8} {'p_S':>6}")
    for r in htoh_rows:
        extra = (f"{r[7]:>12} {r[8]:+9.3g} {r[9]:8.3g} {r[10]:6.3f}" if len(r) > 7
                 else f"{'--':>12}")
        print(f"{r[0]:28s} {r[2]:>2} {100*r[3]:+5.0f}% {r[4]:+6.2f} {r[5]:6.3f} "
              f"{r[6]:>2}/{r[2]:<2} {extra}")

    # Holm over the whole table's family, once.
    if tests:
        adj = holm([t["p"] for t in tests])
        for t, a in zip(tests, adj, strict=True):
            t["holm"] = a
            macros[f"{prefix}{t['stem']}{TAG[t['cell']]}Holm"] = f"{a:.3f}"
    macros[f"{prefix}FamilySize"] = str(len(tests))
    n_min = min((t["n"] for t in tests), default=2)
    macros[f"{prefix}HolmMinAttainable"] = f"{min(1.0, len(tests) * 2.0 ** (1 - n_min)):.3f}"
    macros[f"{prefix}CovFiftyNull"] = f"{COV_NULL[0.5]:.3f}"
    macros[f"{prefix}CovNinetyNull"] = f"{COV_NULL[0.9]:.3f}"
    n_obs = [int(d["scalars"]["axis4_cases"]) for c in by.values() for d in c.values()
             if "axis4_cases" in d.get("scalars", {})]
    macros[f"{prefix}RankNull"] = (f"{reliability_index_null(16, int(np.median(n_obs))):.3f}"
                              if n_obs else "--")
    for cell in ORDER:  # raw coverage values, for the prose
        for key, stem in (("coverage_50", "CovFiftyRaw"), ("coverage_90", "CovNinetyRaw")):
            vals = [float(d["results"][key]["value"]) for d in by[cell].values()
                    if key in d["results"]]
            if vals:
                macros[f"{prefix}{stem}{TAG[cell]}"] = f"{np.mean(vals):.3f}"
    macros[f"{prefix}NIncomplete"] = str(n_incomplete)
    incomplete_note = (f" \\{prefix}NIncomplete{{}} evaluations incomplete."
                       if n_incomplete else "")
    macros[f"{prefix}Lam"] = f"{args.lam:g}"
    any_run = next(d for c in by.values() for d in c.values())
    macros[f"{prefix}NPaths"] = str(any_run["budget"]["n_paths"])
    macros[f"{prefix}NIcs"] = str(any_run["budget"]["n_ics"])
    macros[f"{prefix}TLong"] = f"{any_run['budget']['t_long']:g}"
    mf_true = [float(d["results"]["mfpt_true"]["value"]) for c in by.values() for d in c.values()
               if "mfpt_true" in d["results"]]
    macros[f"{prefix}MfptTrue"] = f"{np.mean(mf_true):.2f}" if mf_true else "--"
    for cell in ORDER:
        mf = [float(d["results"]["mfpt_model"]["value"]) for d in by[cell].values()
              if "mfpt_model" in d["results"]]
        macros[f"{prefix}MfptModel{TAG[cell]}"] = f"{np.mean(mf):.2f}" if mf else "--"
    n_by = {c: len(by[c]) for c in ORDER}
    macros[f"{prefix}NSeedsPhysics"] = str(n_by["MPINeuralSDE"])
    macros[f"{prefix}NSeedsBase"] = str(n_by["NeuralSDE"])
    surv = [t for t in tests if t.get("holm", 1.0) < 0.05]
    macros[f"{prefix}NSurvive"] = str(len(surv))
    macros[f"{prefix}NSurviveMpinsde"] = str(sum(1 for t in surv if t["cell"] == "MPINeuralSDE"))
    macros[f"{prefix}NSurviveMic"] = str(sum(1 for t in surv if t["cell"] == "NeuralSDE+MIC"))
    macros[f"{prefix}NSurvivePhys"] = str(sum(1 for t in surv if t["cell"] == "NeuralSDE+phys"))
    macros[f"{prefix}NTestsMpinsde"] = str(sum(1 for t in tests if t["cell"] == "MPINeuralSDE"))
    # per-cell: how many measurements the cell is worse than the baseline on (by mean)
    for cell in ORDER[1:]:
        worse = sum(1 for t in tests if t["cell"] == cell and t["gap"] < 0)
        macros[f"{prefix}WorseCount{TAG[cell]}"] = str(worse)
        macros[f"{prefix}WinCount{TAG[cell]}"] = str(sum(1 for t in tests if t["cell"] == cell
                                                   and t["gap"] > 0))

    stamp = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    head = f"% generated {stamp} by scripts/build_six_axis_table.py from {args.in_dir}\n"
    seeds_txt = ", ".join(f"{DISPLAY[c]}: $n={n_by[c]}$" for c in cells_present)
    table = head + rf"""\begin{{table}}[t]
  \centering\scriptsize
  \caption{{Six-axis re-evaluation of the same checkpoints (mean $\pm$ s.d.\ over seeds;
  {seeds_txt}; $\lambda_{{\mathrm{{phys}}}}=\{prefix}Lam$ for the physics cells).
  Every row is an error (lower is better; coverage is scored as distance to its
  finite-ensemble null, \{prefix}CovFiftyNull{{}}/\{prefix}CovNinetyNull{{}} for $64$ members;
  the rank index has a sampling floor of \{prefix}RankNull). \{prefix}NIcs{{}} held-out ICs
  $\times$ \{prefix}NPaths{{}} paths; $t_{{\mathrm{{long}}}} = \{prefix}TLong$ for axes 2--3;
  exact $\rho_\infty$, true MFPT \{prefix}MfptTrue. \textbf{{Bold}}: best in the row; red:
  worse than \base. Last columns: \mpinsde{{}} vs \base{{}} paired by seed: relative
  reduction (bold when every seed is in favour), seeds, exact sign-flip $p$; the
  \{prefix}FamilySize-test family cannot fall below Holm $p = \{prefix}HolmMinAttainable$ at
  this $n$, so the contrasts are uncorrected and confirmatory.
{incomplete_note}}}
  \label{{{args.label}}}
  \setlength{{\tabcolsep}}{{2pt}}
  \begin{{tabular}}{{l{'c' * len(ORDER)}rl}}
    \toprule
    & & & & & \multicolumn{{2}}{{c}}{{\mpinsde{{}} vs \base}} \\
    \cmidrule(lr){{6-7}}
    axis: measurement & {' & '.join(DISPLAY[c] for c in ORDER)} & $\Delta$ & seeds ($p$) \\
    \midrule
""" + "\n".join("    " + ln for ln in lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(table)
    macro_path = args.out.with_name(args.out.stem + "_macros.tex")
    body = head + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in macros.items())
    assert all(re.fullmatch(r"[A-Za-z]+", k) for k in macros), "macro names must be letters"
    macro_path.write_text(body)
    print(f"wrote {args.out} and {macro_path}: {len(tests)} paired tests, "
          f"{len(surv)} survive Holm; incomplete={n_incomplete}")
    for t in sorted(tests, key=lambda t: t["holm"]):
        print(f"  {t['cell']:16s} {t['key']:28s} n={t['n']:2d} red={100*t['red']:+6.1f}% "
              f"dz={t['dz']:+5.2f} p={t['p']:.3f} holm={t['holm']:.3f} wins={t['wins']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
