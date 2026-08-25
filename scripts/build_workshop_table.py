"""Generate the workshop paper's Table 1 and prose-number macros from run artefacts.

Paper: paper/main.tex.  Same data path as ``sweep_report.py`` (its ``load`` /
``series`` are imported, not reimplemented) and the same statistics module
(``mpinde.experiments.power``), so a number can appear in the PDF only if the ruling
scripts derive it from ``runs/``.  §8.1: the generated files carry their provenance in a
header comment.

Usage (from mpinde/):
    python scripts/build_workshop_table.py \
        --arm 0.01=runs/lam0.01 --arm 0.1=runs/lam0.1 --arm 1.0=runs/conv3000 \
        --arm 10=runs/lam10 --reuse runs/conv3000 --out paper/generated/generated

An --arm whose directory is missing or empty renders as a visible "not run" row rather
than disappearing (E39 caveat 2: a chosen-but-unrun arm must be reported as not run).
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sweep_report", _HERE / "sweep_report.py")
assert _spec is not None and _spec.loader is not None
sweep_report = importlib.util.module_from_spec(_spec)
sys.modules["sweep_report"] = sweep_report
_spec.loader.exec_module(sweep_report)

from mpinde.experiments.power import (  # noqa: E402
    closure_interaction,
    exact_permutation_p,
    paired_gap,
    required_seeds,
)

ORDER = sweep_report.ORDER
STRATA = sweep_report.STRATA
# LaTeX-safe display names, in ORDER.
DISPLAY = {"NeuralSDE": r"\base", "NeuralSDE+phys": r"\phys",
           "NeuralSDE+MIC": r"\mic", "MPINeuralSDE": r"\mpinsde"}


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_HERE,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=_HERE,
                               capture_output=True, text=True, check=True).stdout.strip()
        return out + ("*" if dirty else "")
    except Exception:
        return "unknown"


def _fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def collect(arms: dict[str, list], labels: list[str]) -> tuple[list[dict], list[dict]]:
    """One record per (lam, stratum): cell means/sds, the MPINSDE-vs-base gap, closure."""
    rows: list[dict] = []
    family: list[dict] = []  # every directional cell-vs-baseline test, for Holm
    for lab in labels:
        data = arms.get(lab, [])
        for st in STRATA:
            rec: dict = {"lam": lab, "stratum": st, "ok": False}
            # seed -> (value, mc) per cell, so every paired statistic aligns on the
            # SEED INTERSECTION with the baseline. Cells may carry different seed
            # counts mid-raise (the lambda-independent cells finish first); a paired
            # test on the common seeds is exact, and unequal counts are disclosed in
            # the caption note rather than silently blocking the arm.
            smap = {c: {r["seed"]: (r["strata"][st]["oos_mse"],
                                    r["strata"][st].get("oos_mse_mc", 0.0))
                        for r in data if r["cell"] == c and st in r["strata"]}
                    for c in ORDER}
            counts = {c: len(m) for c, m in smap.items()}
            pair_n = len(set(smap["NeuralSDE"]) & set(smap["MPINeuralSDE"]))
            if not data or min(counts.values()) < 2 or pair_n < 2:
                cts = ", ".join(f"{DISPLAY[c]}~{counts[c]}" for c in ORDER)
                rec["why"] = "not run" if not data else f"incomplete: seeds {cts}"
                rows.append(rec)
                continue
            rec["ok"] = True
            rec["n"] = pair_n
            rec["ns"] = counts
            rec["mean"] = {c: float(np.mean([v for v, _ in m.values()]))
                           for c, m in smap.items()}
            rec["sd"] = {c: float(np.std([v for v, _ in m.values()], ddof=1))
                         for c, m in smap.items()}
            for cell in ORDER[1:]:
                common = sorted(set(smap["NeuralSDE"]) & set(smap[cell]))
                if len(common) < 2:
                    continue
                base = np.array([smap["NeuralSDE"][s][0] for s in common])
                base_mc = np.array([smap["NeuralSDE"][s][1] for s in common])
                v = np.array([smap[cell][s][0] for s in common])
                mc = np.array([smap[cell][s][1] for s in common])
                g = paired_gap(base, v, float(base_mc.mean()), float(mc.mean()))
                d = base - v
                dz = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0
                pval, pmin = exact_permutation_p(base, v, paired=True)
                # Family identity: a lambda-DEPENDENT contrast is one hypothesis per
                # arm; the lambda-independent +MIC contrast is ONE hypothesis however
                # many arms display it (same runs by construction), represented at the
                # largest seed count. Keying on data alone broke when the seed raise
                # made one arm's array a strict superset of another's -- a subset and
                # its superset are the same hypothesis measured twice, not two tests.
                key = (st, cell) if cell == "NeuralSDE+MIC" else (lab, st, cell)
                family.append({"lam": lab, "stratum": st, "cell": cell,
                               "gap": g.gap, "floor": g.noise_floor, "wins": g.wins,
                               "p": float(pval), "pmin": float(pmin), "n": int(v.size),
                               "n_req": required_seeds(dz, paired=True),
                               "seeds_favour": int((d > 0).sum()),
                               "key": key})
                # A conventional paired t beside the registered rule (which is
                # gap > SD(d), i.e. d_z > 1 == t of sqrt(n): p ~ 0.089 at n=5,
                # 0.012 at n=10 -- it TIGHTENS as n grows). Reported so the two
                # rules' disagreement is our analysis, not a reviewer's.
                se = float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")
                t_stat = float(d.mean() / se) if se > 0 else float("nan")
                p_t = (float(2 * (1 - stats.t.cdf(abs(t_stat), df=d.size - 1)))
                       if se > 0 else float("nan"))
                if cell == "MPINeuralSDE":
                    rec["gap"] = g.gap
                    rec["floor"] = g.noise_floor
                    rec["wins"] = g.wins
                    rec["seeds_favour"] = int((d > 0).sum())
                    rec["n_req"] = required_seeds(dz, paired=True)
                    rec["p_t"] = p_t
                    rec["dz"] = dz
            all_common = sorted(set.intersection(*(set(m) for m in smap.values())))
            # The interaction is ruled on the seed INTERSECTION when it holds at least the
            # registered five seeds (a paired contrast needs common seeds, not equal counts);
            # fewer than five common seeds renders PENDING.
            if len(all_common) >= 5:
                arr = {c: np.array([smap[c][s][0] for s in all_common]) for c in ORDER}
                ci = closure_interaction(
                    both=arr["MPINeuralSDE"], phys_only=arr["NeuralSDE+phys"],
                    mic_only=arr["NeuralSDE+MIC"], baseline=arr["NeuralSDE"])
                rec["closure"] = ci.verdict
                rec["S_log"] = ci.primary.stat.gap
                rec["S_floor"] = ci.primary.stat.noise_floor
            else:
                rec["closure"] = "PENDING"
                rec["S_log"] = rec["S_floor"] = float("nan")
            rows.append(rec)
    # Holm runs over DISTINCT hypotheses; duplicates inherit their representative's p,
    # and the representative is the largest-n instance of the hypothesis.
    distinct: dict = {}
    for t in family:
        cur = distinct.get(t["key"])
        if cur is None or t["n"] > cur["n"]:
            distinct[t["key"]] = t
    reps = list(distinct.values())
    if reps:
        for t, adj in zip(reps, sweep_report.holm([t["p"] for t in reps]), strict=True):
            t["p_holm"] = adj
        for t in family:
            t["p_holm"] = distinct[t["key"]]["p_holm"]
    return rows, reps


def render_table(rows: list[dict], family: list[dict], provenance: str) -> str:
    holm_of = {(t["lam"], t["stratum"]): t.get("p_holm")
               for t in family if t["cell"] == "MPINeuralSDE"}
    lines = [
        "% AUTO-GENERATED by scripts/build_workshop_table.py -- DO NOT EDIT.",
        f"% {provenance}",
        r"\begin{table}[t]",
        r"  \caption{Held-out MSE (mean over seeds, $\times 10^{-2}$) by stratum and"
        r" $\lambda_{\mathrm{phys}}$; \textbf{bold}: best in the row. \mpinsde{} has the best"
        r" out-of-support mean at every $\lambda$ and is the best cell on every stratum at"
        r" $\lambda = 10$; \mic{} alone matches it in-support at small $\lambda$; \phys{} alone"
        r" degrades with $\lambda$. Last block: \mpinsde{} vs \base{} paired by seed: relative"
        r" reduction, seeds in favour, the verdict (\emph{win}: gap clears the floor, $d_z>1$)"
        r" with the paired-$t$ $p$, Holm-adjusted sign-flip $p$ over the \FamilySize-hypothesis"
        r" family ($\star$: survives). \emph{closure}: interaction verdict; \emph{synergy} at"
        r" $\lambda = 1, 10$ is the broken \phys{} arm entering $S$, not a gain of the combination"
        r" (Section~\ref{sec:results}). Non-physics cells are"
        r" $\lambda$-independent. Arms not completed, reported not omitted:" + " "
        + r"\SweepMissingNote}",
        r"  \label{tab:sweep}",
        r"  \centering",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{llrrrrrclrl}",
        r"    \toprule",
        r"    & & & & & & \multicolumn{4}{c}{\mpinsde{} vs \base} & \\",
        r"    \cmidrule(lr){7-10}",
        r"    stratum & $\lambda_{\mathrm{phys}}$ & \base & \phys & \mic & \mpinsde"
        r" & $\Delta$ & seeds & verdict ($p_t$) & Holm & closure \\",
    ]
    scale = 100.0  # report in units of 1e-2 so 3 decimals stay informative
    for st in STRATA:
        lines.append(r"    \midrule")
        st_rows = [r for r in rows if r["stratum"] == st]
        for i, r in enumerate(st_rows):
            name = st if i == 0 else ""
            if not r["ok"]:
                continue  # summarised in the caption via \SweepMissingNote
            best = min(ORDER, key=lambda c: r["mean"][c])
            cells = " & ".join(
                (rf"\textbf{{{_fmt(r['mean'][c] * scale)}}}" if c == best
                 else _fmt(r["mean"][c] * scale)) for c in ORDER)
            rel = 100.0 * r["gap"] / r["mean"]["NeuralSDE"]
            verdict = (rf"\textbf{{win}} ({r['p_t']:.3f})" if r["wins"]
                       else rf"in floor ({r['p_t']:.3f})")
            ph = holm_of.get((r["lam"], st))
            holm = "--" if ph is None else (rf"$\mathbf{{{ph:.3f}}}^\star$" if ph < 0.05
                                            else f"{ph:.3f}")
            lines.append(
                f"    {name} & {r['lam']} & {cells} & ${rel:+.0f}\\%$"
                f" & {r['seeds_favour']}/{r['n']} & {verdict} & {holm}"
                f" & {r['closure'].lower()} \\\\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def render_numbers(rows: list[dict], family: list[dict], provenance: str,
                   arms: dict[str, list] | None = None) -> str:
    """Prose-number macros.  Every number a sentence cites comes from here."""
    def rec(lam: str, st: str) -> dict | None:
        for r in rows:
            if r["lam"] == lam and r["stratum"] == st and r["ok"]:
                return r
        return None

    out = [
        "% AUTO-GENERATED by scripts/build_workshop_table.py -- DO NOT EDIT.",
        f"% {provenance}",
    ]

    # One caption note summarising every registered-but-unfinished arm (§8.7 / E39:
    # a chosen arm is reported, never omitted), plus any arm whose cells carry unequal
    # seed counts mid-raise (paired tests then run on the seed intersection).
    missing = {}
    for r in rows:
        if not r["ok"] and r["lam"] not in missing:
            missing[r["lam"]] = r.get("why", "not run")
        elif r["ok"] and r["lam"] not in missing and len(set(r["ns"].values())) > 1:
            cts = ", ".join(f"{DISPLAY[c]}~{r['ns'][c]}" for c in ORDER)
            missing[r["lam"]] = (f"unequal seed counts ({cts}); paired tests use the"
                                 " seed intersection")
    note = ("; ".join(rf"$\lambda={lam}$ {why}" for lam, why in missing.items()) + "."
            if missing else "none.")
    out.append(rf"\newcommand{{\SweepMissingNote}}{{{note}}}")

    def macro(name: str, value: str) -> None:
        out.append(rf"\newcommand{{\{name}}}{{{value}}}")

    # Measured training cost per shard (wall-clock seconds recorded in each shard row), as
    # medians per cell over the lambda=1.0 arm, which ran uncontended.
    if arms and "1.0" in arms:
        for c, tag in (("NeuralSDE", "Base"), ("NeuralSDE+phys", "Phys"),
                       ("NeuralSDE+MIC", "Mic"), ("MPINeuralSDE", "Mpinsde")):
            secs = [r["seconds"] for r in arms["1.0"] if r["cell"] == c and "seconds" in r]
            if secs:
                macro(f"Cost{tag}Min", f"{np.median(secs) / 60:.0f}")
    ext01 = rec("0.01", "exterior")
    if ext01:
        macro("NSeeds", str(ext01["n"]))
        macro("ExtGap", f"{ext01['gap']:.5f}")
        macro("ExtFloor", f"{ext01['floor']:.5f}")
        macro("ExtNReq", str(ext01["n_req"]))
        macro("ExtPT", f"{ext01['p_t']:.3f}")
    holm_of = {(t["lam"], t["stratum"]): t.get("p_holm")
               for t in family if t["cell"] == "MPINeuralSDE"}
    mic_holm = {(t["lam"], t["stratum"]): t.get("p_holm")
                for t in family if t["cell"] == "NeuralSDE+MIC"}
    for st, tag in (("interior", "Int"), ("boundary", "Bnd")):
        ph = mic_holm.get(("0.01", st))
        if ph is not None:
            macro(f"Mic{tag}Holm", f"{ph:.4f}".rstrip("0"))
    for st, tag in (("interior", "Int"), ("boundary", "Bnd"), ("exterior", "Ext")):
        r = rec("0.01", st)
        if r:
            macro(f"{tag}RelReduction",
                  f"{100 * r['gap'] / r['mean']['NeuralSDE']:.0f}\\%")
            macro(f"{tag}SeedsFavour", f"{r['seeds_favour']}/{r['n']}")
            macro(f"{tag}Dz", f"{r['dz']:.2f}")
            if tag != "Ext":
                macro(f"{tag}PT", f"{r['p_t']:.3f}")
            ph = holm_of.get(("0.01", st))
            if ph is not None:
                macro(f"{tag}Holm", f"{ph:.4f}".rstrip("0"))
    ext1 = rec("1.0", "exterior")
    if ext1:
        macro("PhysBrokenRatio",
              f"{ext1['mean']['NeuralSDE+phys'] / ext1['mean']['NeuralSDE']:.2f}")
        macro("SynergySlog", f"{ext1['S_log']:+.3f}")
        macro("SynergySfloor", f"{ext1['S_floor']:.3f}")
    if ext01:
        macro("PhysBrokenRatioLow",
              f"{ext01['mean']['NeuralSDE+phys'] / ext01['mean']['NeuralSDE']:.2f}")

    # The +phys cell's full-horizon summary is single-seed-leveraged (one heavy-tailed
    # failure in ten runs flips the mean's sign), so the text reports its MEDIAN paired
    # reduction and the outlier's size instead of a mean.
    data01 = (arms or {}).get("0.01", [])
    if data01:
        for st, tag in (("interior", "Int"), ("exterior", "Ext")):
            base = {r["seed"]: r["strata"][st]["oos_mse"] for r in data01
                    if r["cell"] == "NeuralSDE" and st in r["strata"]}
            phys = {r["seed"]: r["strata"][st]["oos_mse"] for r in data01
                    if r["cell"] == "NeuralSDE+phys" and st in r["strata"]}
            common = sorted(set(base) & set(phys))
            if len(common) >= 3:
                red = np.array([100 * (base[s] - phys[s]) / base[s] for s in common])
                macro(f"PhysMed{tag}Red", f"{np.median(red):+.1f}\\%")
                if st == "exterior":
                    vals = np.array([phys[s] for s in common])
                    macro("PhysOutlierFactor",
                          f"{vals.max() / np.median(vals):.1f}")
                    macro("PhysNRuns", str(len(common)))
    add01 = rec("0.01", "exterior")
    if add01 and np.isfinite(add01["S_log"]):
        macro("AdditiveSlog", f"{add01['S_log']:+.3f}")
        macro("AdditiveSfloor", f"{add01['S_floor']:.3f}")
        macro("AdditiveVerdict", add01["closure"].lower())
    if family:
        n_min = min(t["n"] for t in family)
        macro("FamilySize", str(len(family)))
        macro("PMinAttainable", f"{2.0 ** (1 - n_min):.4f}")
        holm_floor = min(t["p_holm"] for t in family) if n_min else 1.0
        # smallest attainable adjusted p given the family size and n_min
        macro("HolmMinAttainable", f"{min(1.0, len(family) * 2.0 ** (1 - n_min)):.3f}")
        macro("HolmMinAttainableAtTen", f"{min(1.0, len(family) * 2.0 ** -9):.3f}")
        macro("HolmMinObserved", f"{holm_floor:.3f}")

    # The E37 mechanism: epoch-0 drift-residual scale under the two IC samplers, read
    # from the lambda_phys = 1.0 / 3000-epoch run histories (uniform vs MIC collocation).
    mech = {}
    for tag, pattern in (("PhysOnly", "extrap.NeuralSDE+phys-*"),
                         ("Both", "extrap.MPINeuralSDE-*")):
        vals = []
        for d in sorted(EXTRAP.glob(pattern)):
            try:
                cfg = json.loads((d / "config.json").read_text())
                if cfg["core"]["epochs"] != 3000 or cfg["sde"]["lambda_phys"] != 1.0:
                    continue
                vals.append(json.loads((d / "history.json").read_text())[0]["phys"])
            except (FileNotFoundError, KeyError, IndexError):
                continue
        if vals:
            mech[tag] = float(np.mean(vals))
    if len(mech) == 2:
        macro("MechPhysOnly", f"{mech['PhysOnly']:.2e}".replace("e+06", r"\times 10^{6}"))
        macro("MechBoth", f"{mech['Both']:.0f}")
        macro("MechRatio", f"{mech['PhysOnly'] / mech['Both']:,.0f}")

    # Collapse guard, summarised over every 3000-epoch run directory that backs the table:
    # the F2 verdict flag and the final E||g_phi|| as a multiple of the head's floor.
    ratios, collapsed = [], 0
    for d in sorted(EXTRAP.glob("extrap.*")):
        try:
            cfg = json.loads((d / "config.json").read_text())
            if cfg["core"]["epochs"] != 3000:
                continue
            m = json.loads((d / "metrics.json").read_text())
            ratios.append(m["g_norm_tail_over_floor"])
            collapsed += int(m["f2_collapsed"])
        except (FileNotFoundError, KeyError):
            continue
    if ratios:
        macro("NCollapseRuns", str(len(ratios)))
        macro("NCollapsed", str(collapsed))
        macro("GNormMinRatio", f"{min(ratios):.0f}")

    # What the exterior stratum exercises, from scripts/probe_support_occupancy.py.
    occ_path = DERIVED / "support_occupancy.json"
    if occ_path.exists():
        occ = json.loads(occ_path.read_text())
        macro("ExtOccupancyPct", f"{100 * occ['frac_samples_out_of_support']:.1f}\\%")
        macro("ExtMedianStepsOut", f"{occ['median_obs_steps_out_per_path']:.0f}")
        macro("ExtNObs", str(occ["n_obs"]))
        shells = occ["true_drift_supnorm_on_shell"]
        lim = occ["drift_wrapper"]["limit"]
        macro("DriftAtBoxEdge", f"{shells['1.0']:.0f}")
        macro("DriftAtCeiling", f"{shells['4.0']:.0f}")
        macro("DriftClampLimit", f"{lim:.0f}")
        macro("DriftOverClampEdge", f"{shells['1.0'] / lim:.0f}")
        macro("DriftOverClampCeiling", f"{shells['4.0'] / lim:.0f}")

    # Relative reduction at the registered lambda, for the ordering argument.
    for st, tag in (("interior", "Int"), ("boundary", "Bnd"), ("exterior", "Ext")):
        r = rec("1.0", st)
        if r:
            macro(f"{tag}RelReductionRegistered",
                  f"{100 * r['gap'] / r['mean']['NeuralSDE']:.0f}\\%")
    out.append("")
    return "\n".join(out)


def render_perseed(arms: dict[str, list], labels: list[str], provenance: str) -> str:
    """Appendix table: per-seed exterior MSE, plus mean +/- sd per stratum."""
    usable = {}
    n_seed_cols = 0
    for lab in labels:
        data = arms.get(lab, [])
        series = {c: {st: sweep_report.series(data, c, st)[0] for st in STRATA}
                  for c in ORDER}
        if any(series[c]["exterior"].size < 2 for c in ORDER):
            continue
        usable[lab] = series
        n_seed_cols = max(n_seed_cols,
                          max(series[c]["exterior"].size for c in ORDER))
    lines = [
        "% AUTO-GENERATED by scripts/build_workshop_table.py -- DO NOT EDIT.",
        f"% {provenance}",
        r"\begin{table}[h]",
        r"  \caption{Per-seed held-out MSE ($\times 10^{-2}$). Left: the exterior stratum,"
        r" seed by seed (ascending seed id). Right: mean $\pm$ seed sd per stratum."
        r" Losing seeds are reported; no seed was excluded from any aggregate.}",
        r"  \label{tab:perseed}",
        r"  \centering",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{2pt}",
        r"  \resizebox{\linewidth}{!}{\begin{tabular}{ll" + "r" * n_seed_cols + "ccc}",
        r"    \toprule",
        rf"    $\lambda_{{\mathrm{{phys}}}}$ & cell & \multicolumn{{{n_seed_cols}}}{{c}}"
        r"{exterior, per seed} & interior & boundary & exterior \\",
    ]
    scale = 100.0
    for lab, series in usable.items():
        lines.append(r"    \midrule")
        for i, c in enumerate(ORDER):
            vals = series[c]["exterior"]
            per_seed = " & ".join(_fmt(v * scale, 2) for v in vals)
            per_seed += " & " * (n_seed_cols - vals.size)
            agg = " & ".join(
                f"{series[c][st].mean() * scale:.2f}$\\pm${series[c][st].std(ddof=1) * scale:.2f}"
                for st in STRATA)
            lam = lab if i == 0 else ""
            lines.append(f"    {lam} & {DISPLAY[c]} & {per_seed} & {agg} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def render_transient(provenance: str) -> tuple[str, str, dict[str, str]]:
    """Leading-window re-scoring table from ``runs/transient_*.json`` artefacts.

    Each artefact holds per-(cell, seed) MSE over the leading fraction w of the horizon
    (key ``stratum@w``) plus the fraction of that window's true samples genuinely out of
    support (``stratum@w:outfrac``).  Rendered as: window, out-of-support share of the
    exterior window, and the \\mpinsde-vs-\\base relative error reduction per stratum.
    """
    files = sorted(DERIVED.glob("transient_*.json"))
    if not files:
        return "", "", {}
    blocks: dict[str, list[str]] = {}
    macros: dict[str, str] = {}

    def pct(x: float) -> str:
        return f"{x:+.1f}\\%" if abs(x) < 20 else f"{x:+.0f}\\%"

    for f in files:
        try:
            rows = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue  # torn read from a non-atomic producer; skip, regenerate later
        label = f.stem.replace("transient_", "")
        lam = {"conv3000": "1.0", "lam0.01": "0.01", "lam0.1": "0.1", "lam10": "10"}.get(
            label, label)
        windows = sorted({k.split("@")[1] for k in rows[0]
                          if "@" in k and ":" not in k}, key=float)
        by = lambda c, _rows=rows: [r for r in _rows if r["cell"] == c]  # noqa: E731
        if any(len(by(c)) < 2 for c in ORDER):
            continue  # artefact still being written by the eval run; skip, never NaN
        lines = blocks.setdefault(lam, [])
        for i, wk in enumerate(windows):
            w = float(wk)
            # per-cell relative reduction vs baseline, and MPINSDE's interior reduction
            red = {}
            for st in STRATA:
                b = np.mean([r[f"{st}@{wk}"] for r in by("NeuralSDE")])
                for c in ORDER[1:]:
                    m = np.mean([r[f"{st}@{wk}"] for r in by(c)])
                    red[(st, c)] = 100 * (b - m) / b
            occ = 100 * float(np.mean([r[f"exterior@{wk}:outfrac"] for r in rows]))
            lines.append(
                f"    {lam if i == 0 else ''} & {100 * w:g}\\% & {occ:.1f}\\%"
                f" & {pct(red[('interior', 'MPINeuralSDE')])}"
                f" & {pct(red[('exterior', 'NeuralSDE+phys')])}"
                f" & {pct(red[('exterior', 'NeuralSDE+MIC')])}"
                f" & {pct(red[('exterior', 'MPINeuralSDE')])} \\\\")
            if lam == "0.01":
                # Registered interaction contrast on the windowed exterior score --
                # computed only when all four cells carry IDENTICAL seed sets. A
                # partial-intersection S mid-raise is not the quantity E45 projected,
                # so its macros simply vanish until the tail lands (prose marks the
                # verdict pending via a todo, not via a provisional number).
                seed_sets = [frozenset(r["seed"] for r in by(c)) for c in ORDER]
                ci = None
                if len(set(seed_sets)) == 1:
                    seeds = sorted(seed_sets[0])
                    arr = {c: np.array([next(r[f"exterior@{wk}"] for r in by(c)
                                             if r["seed"] == s) for s in seeds])
                           for c in ORDER}
                    ci = closure_interaction(
                        both=arr["MPINeuralSDE"], phys_only=arr["NeuralSDE+phys"],
                        mic_only=arr["NeuralSDE+MIC"], baseline=arr["NeuralSDE"])
                # Headline macros come from the 5% window (4 informative steps), not the
                # 2% one (a single informative step: index 0 is the shared IC and
                # contributes zero error to every cell -- it cancels in the ratio but is
                # thin evidence for a headline).
                if wk == "0.05":
                    macros["TransientShortWindow"] = f"{100 * w:g}\\%"
                    macros["TransientShortOcc"] = f"{occ:.0f}\\%"
                    macros["TransientShortInt"] = \
                        f"{red[('interior', 'MPINeuralSDE')]:.0f}\\%"
                    macros["TransientShortIntMic"] = \
                        f"{red[('interior', 'NeuralSDE+MIC')]:.0f}\\%"
                    macros["TransientShortIntPhys"] = \
                        f"{red[('interior', 'NeuralSDE+phys')]:.0f}\\%"
                    macros["TransientShortExt"] = \
                        f"{red[('exterior', 'MPINeuralSDE')]:+.1f}\\%"
                    macros["TransientShortExtMic"] = \
                        f"{red[('exterior', 'NeuralSDE+MIC')]:+.1f}\\%"
                    macros["TransientShortExtPhys"] = \
                        f"{red[('exterior', 'NeuralSDE+phys')]:+.1f}\\%"
                    if ci is not None:
                        macros["TransientClosureSlog"] = f"{ci.primary.stat.gap:+.2f}"
                        macros["TransientClosureFloor"] = \
                            f"{ci.primary.stat.noise_floor:.2f}"
                        macros["TransientClosureVerdict"] = ci.verdict.lower()
                if w == 1.0:
                    macros["TransientFullInt"] = \
                        f"{red[('interior', 'MPINeuralSDE')]:.0f}\\%"
                    macros["TransientFullExt"] = \
                        f"{red[('exterior', 'MPINeuralSDE')]:.0f}\\%"

    def wrap(lams: list[str], label: str, caption: str, placement: str) -> str:
        body = []
        for lam in lams:
            if lam in blocks:
                body += [r"    \midrule", *blocks[lam]]
        if not body:
            return ""
        return "\n".join([
            "% AUTO-GENERATED by scripts/build_workshop_table.py -- DO NOT EDIT.",
            f"% {provenance}",
            rf"\begin{{table}}[{placement}]",
            rf"  \caption{{{caption}}}",
            rf"  \label{{{label}}}",
            r"  \centering",
            r"  \small",
            r"  \begin{tabular}{llrrrrr}",
            r"    \toprule",
            r"    & & & interior & \multicolumn{3}{c}{exterior reduction, by cell} \\",
            r"    \cmidrule(lr){5-7}",
            r"    $\lambda_{\mathrm{phys}}$ & window & out & \mpinsde{} & \phys{} & \mic{}"
            r" & \mpinsde{} \\",
            *body, r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""])

    main_caption = (
        r"Re-scoring the same checkpoints over leading windows of the horizon (same"
        r" held-out ICs and common random numbers; nothing retrained). \emph{out}:"
        r" share of the exterior window's true samples outside the training box."
        r" \emph{reduction}: relative MSE reduction vs.\ \base{} (negative = worse)."
        r" The 2\% window holds a single informative step (the shared IC contributes"
        r" zero error to every cell and cancels in the ratio); the ordering is monotone"
        r" across all five windows. The \phys{} means carry a single-seed leverage,"
        r" one run in \PhysNRuns{} fails at \PhysOutlierFactor$\times$ the typical error"
        r" (Table~\ref{tab:perseed}): so the text summarises that cell by its median."
        r" Registered-$\lambda$ counterpart: Table~\ref{tab:transient-registered}.")
    reg_caption = (
        r"Leading-window re-scoring at the registered $\lambda_{\mathrm{phys}} = 1$"
        r" (companion to Table~\ref{tab:transient}): the \phys{} column shows the"
        r" broken cell of Section~\ref{sec:results}; \mic{} is $\lambda$-independent"
        r" and identical to Table~\ref{tab:transient}.")
    main_tex = wrap(["0.01"], "tab:transient", main_caption, "t")
    reg_tex = wrap([lam for lam in blocks if lam != "0.01"],
                   "tab:transient-registered", reg_caption, "h")
    return main_tex, reg_tex, macros


def render_gnorm(provenance: str) -> tuple[str, dict[str, str]]:
    """Diffusion-recovery table from ``runs/gnorm_lam0.01.json`` (E52).

    E||g_phi||_F at the best-validation epoch (the evaluated checkpoint), over a state
    set drawn from the TRUE system's validation trajectories -- identical across cells
    at a given seed, so the comparison cannot be biased by the MIC treatment.
    """
    path = DERIVED / "gnorm_lam0.01.json"
    if not path.exists():
        return "", {}
    d = json.loads(path.read_text())
    true = float(d["true_norm"])
    means = {c: float(np.mean([r["g_norm_best"] for r in per.values()]))
             for c, per in d["per_run"].items()}
    paired = {t["cell"]: t for t in d["paired_vs_baseline"]}
    h2h = d["head_to_head_mpinsde_vs_mic"]

    def fmt_p(p: float) -> str:
        if p >= 0.001:
            return f"{p:.3f}"
        m, e = f"{p:.1e}".split("e")
        return rf"{m}\times10^{{{int(e)}}}"

    lines = [
        "% AUTO-GENERATED by scripts/build_workshop_table.py -- DO NOT EDIT.",
        f"% {provenance}",
        r"\begin{table}[t]",
        r"  \caption{Diffusion recovery: $\mathbb{E}\lVert g_\phi\rVert_F$ at the"
        r" evaluated (best-validation) checkpoint, over a state set drawn from the true"
        r" system's validation trajectories: identical across cells at each seed."
        rf" True value $\sigma\sqrt{{D}} = {true:.4f}$ (additive noise). Paired stats"
        r" vs.\ \base{}, $n=10$. A necessary check, not a sufficient one: the Frobenius"
        r" norm pins the magnitude, not the per-component split. Head-to-head"
        r" \mpinsde{} vs.\ \mic{} is a tie"
        rf" ($d_z = {h2h['d_z']:.2f}$, $p = {fmt_p(h2h['p'])}$).}}",
        r"  \label{tab:gnorm}",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular}{lrrrrl}",
        r"    \toprule",
        r"    cell & $\mathbb{E}\lVert g_\phi\rVert_F$ & rel.\ err & $d_z$ & $p_t$"
        r" & verdict \\",
        r"    \midrule",
    ]
    for c in ORDER:
        rel = 100 * abs(means[c] - true) / true
        if c == "NeuralSDE":
            lines.append(rf"    {DISPLAY[c]} & {means[c]:.4f} & {rel:.1f}\% & --- &"
                         r", &, \\")
        else:
            t = paired[c]
            verdict = (rf"\textbf{{wins}} {t['favour']}/{t['n']}" if t["wins"]
                       else f"tie {t['favour']}/{t['n']}")
            lines.append(rf"    {DISPLAY[c]} & {means[c]:.4f} & {rel:.1f}\% &"
                         rf" {t['d_z']:.2f} & ${fmt_p(t['p'])}$ & {verdict} \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]

    macros = {
        "GnormTrue": f"{true:.3f}",
        "GnormBaseRelErr": f"{100 * abs(means['NeuralSDE'] - true) / true:.0f}\\%",
        "GnormMpinsdeRelErr":
            f"{100 * abs(means['MPINeuralSDE'] - true) / true:.1f}\\%",
        "GnormMicRelErr":
            f"{100 * abs(means['NeuralSDE+MIC'] - true) / true:.1f}\\%",
        "GnormMpinsdeDz": f"{paired['MPINeuralSDE']['d_z']:.1f}",
        "GnormMpinsdeP": fmt_p(paired["MPINeuralSDE"]["p"]),
        "GnormRatio": f"{means['MPINeuralSDE'] / means['NeuralSDE']:.2f}",
        "GnormHtoHDz": f"{h2h['d_z']:.2f}",
        "GnormHtoHP": fmt_p(h2h["p"]),
    }
    return "\n".join(lines), macros


#: Where the per-run directories and derived artefacts (transient_*.json, gnorm_*.json,
#: support_occupancy.json) are read from.  ``--runs-root`` overrides it; the arms are
#: separate because they are directories of shard files, not run directories.
RUNS = Path("runs")
EXTRAP = RUNS
DERIVED = RUNS


def main(argv: list[str] | None = None) -> int:
    global RUNS, EXTRAP, DERIVED
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", required=True, help="LABEL=DIR, repeatable")
    ap.add_argument("--reuse", type=Path, action="append", default=None)
    ap.add_argument("--out", type=Path, required=True, help="output directory (paper/generated)")
    ap.add_argument("--runs-root", type=Path, default=RUNS,
                    help="directory holding the extrap.* run dirs and derived json")
    args = ap.parse_args(argv)
    RUNS = args.runs_root
    EXTRAP = RUNS / "extrap" if (RUNS / "extrap").is_dir() else RUNS
    DERIVED = RUNS / "derived" if (RUNS / "derived").is_dir() else RUNS

    labels: list[str] = []
    arms: dict[str, list] = {}
    reuse = [r for d in (args.reuse or []) for r in sweep_report.load(d)]
    for spec in args.arm:
        label, _, path = spec.partition("=")
        labels.append(label)
        p = Path(path)
        own = sweep_report.load(p) if p.exists() else []
        # Reuse fills only the lambda-INDEPENDENT cells (they carry lambda_phys=0 by
        # construction, so they are the same runs at every arm). A physics cell must come
        # from the arm's own directory: filling it from another arm would silently mix two
        # lambdas inside one column. An arm with no physics-cell rows of its own did not
        # run, and reuse must not fabricate it.
        if not any(r["cell"] in ("NeuralSDE+phys", "MPINeuralSDE") for r in own):
            arms[label] = []
            continue
        have = {(r["cell"], r["seed"]) for r in own}
        arms[label] = own + [
            r for r in reuse
            if r["cell"] in ("NeuralSDE", "NeuralSDE+MIC")
            and (r["cell"], r["seed"]) not in have
        ]

    rows, family = collect(arms, labels)
    stamp = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance = (f"generated {stamp} at git {_git_sha()} from "
                  + ", ".join(f"{k}={v}" for k, v in (s.partition('=')[::2] for s in args.arm)))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "table1.tex").write_text(render_table(rows, family, provenance))
    (args.out / "table2.tex").write_text(render_perseed(arms, labels, provenance))
    transient_tex, transient_reg_tex, transient_macros = render_transient(provenance)
    (args.out / "transient_table.tex").write_text(transient_tex)
    (args.out / "transient_table_registered.tex").write_text(transient_reg_tex)
    gnorm_tex, gnorm_macros = render_gnorm(provenance)
    (args.out / "gnorm_table.tex").write_text(gnorm_tex)
    numbers = render_numbers(rows, family, provenance, arms)
    numbers += "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n"
                       for k, v in {**transient_macros, **gnorm_macros}.items())
    (args.out / "numbers.tex").write_text(numbers)
    done = [r for r in rows if r["ok"]]
    print(f"table1.tex: {len(done)}/{len(rows)} (lam, stratum) rows populated; "
          f"family = {len(family)} tests -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
