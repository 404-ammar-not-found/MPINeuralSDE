r"""The lambda_phys sweep as one table, with family-wise error control.

Paper section: §6 axis 1, §8.4 (>= 5 seeds), §8.5 (MC error beside every number), §8.7.

    python scripts/sweep_report.py --arm 1.0=runs/conv3000 --arm 0.01=runs/merged_lam0.01
    python scripts/sweep_report.py --arm ... --reuse runs/conv3000   # fill non-physics cells

WHY A SEPARATE REPORT
=====================
The single-arm report this replaced ruled on ONE arm.  Once `lambda_phys` is swept, three things a
reviewer asks are not answerable from single-arm output:

1. **Was the winning lambda chosen after seeing the result?**  Only a table with every arm
   in it answers that, so this refuses to print a single arm.
2. **How many tests produced the reported wins?**  The family here is
   (#arms x #strata x 3 cells-vs-baseline) and every one of them is a directional test.
   Reporting the best of them uncorrected is the standard way to manufacture a result.
3. **Is the effect monotone in lambda, or a knife-edge?**  A win at one lambda flanked by
   losses at 10x either side is a different claim from a plateau.

WHAT IS CORRECTED, AND WHAT IS NOT
==================================
`GapStat.wins` is a **noise-floor** rule, not a p-value: it asks whether the gap exceeds the
larger of the seed spread and the Monte-Carlo error.  It is reported first because it is
what the preregistration registered, and it is NOT multiplicity-corrected -- correcting a
non-p-value quantity would be a category error.

Beside it, the sign-flip permutation p is corrected by **Holm-Bonferroni** over the whole
family.  Holm rather than Bonferroni because it is uniformly more powerful and needs no
independence assumption, which matters here: the arms share their baseline cell outright, so
the tests are strongly positively dependent.  At n=5 the smallest attainable sign-flip p is
2^(1-n) = 0.0625, so **no corrected p can reach 0.05 and the corrected column is expected to
be empty of significances**.  That is a statement about the design, not about the effect, and
it is printed rather than hidden -- it is precisely why the seed count is being raised.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from mpinde.experiments.power import (
    closure_interaction,
    exact_permutation_p,
    paired_gap,
    required_seeds,
)

ORDER = ("NeuralSDE", "NeuralSDE+phys", "NeuralSDE+MIC", "MPINeuralSDE")
#: Storage key (as written in every config.json / shard ``cell`` field / run-dir name) ->
#: display name (as the paper spells it).  The keys are data and never change; every
#: table, figure and printout labels a cell through this map and nowhere else.
DISPLAY = {"NeuralSDE": "NeuralSDE", "NeuralSDE+phys": "+phys",
           "NeuralSDE+MIC": "+MIC", "MPINeuralSDE": "MPINSDE"}

REUSABLE_CELLS = ("NeuralSDE", "NeuralSDE+MIC")
#: The only cells `--reuse` may fill. Both carry ``lambda_phys = 0`` by construction, so
#: their config -- and their ``config_hash`` -- is identical at every lambda: reusing them
#: imports the SAME runs, not a proxy.
#:
#: ``NeuralSDE+phys`` and ``MPINeuralSDE`` are lambda-DEPENDENT and must never be filled.
#: Reuse restricted only by ``(cell, seed)`` absence silently imported the donor arm's
#: physics cells into a partial arm: with `runs/lam0.1` holding just `+phys` s0-s1, a
#: `--reuse runs/conv3000` rendered a full n=5 lambda=0.1 row whose MPINeuralSDE column was
#: byte-identical to lambda=1.0 (0.04088, same gap, same floor, same n_req) and whose
#: `+phys` column mixed two lambdas in one mean. It is invisible once an arm completes,
#: because own rows win -- so it corrupts exactly the tables built while a sweep is in
#: flight, and nothing raises.
STRATA = ("interior", "boundary", "exterior")


def load(target: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in sorted(target.glob("*.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        rows.extend(payload["rows"] if isinstance(payload, dict) else payload)
    return rows


def cell_seeds(rows: list[dict[str, Any]], cell: str) -> set[int]:
    """Seeds present for a cell.  Used to intersect two cells into a paired comparison."""
    return {int(r["seed"]) for r in rows if r["cell"] == cell}


def series(rows: list[dict[str, Any]], cell: str, stratum: str,
           seeds: set[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    hits = sorted((r for r in rows if r["cell"] == cell and stratum in r["strata"]
                   and (seeds is None or int(r["seed"]) in seeds)),
                  key=lambda r: r["seed"])
    v = np.array([r["strata"][stratum]["oos_mse"] for r in hits], dtype=float)
    mc = np.array([r["strata"][stratum].get("oos_mse_mc", 0.0) for r in hits], dtype=float)
    return v, mc


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved.

    Step-down: sort ascending, multiply the k-th smallest by (m - k), then enforce
    monotonicity by a running maximum, then clip at 1.  Uniformly more powerful than
    Bonferroni and valid under arbitrary positive dependence -- which is the situation here,
    since every arm is compared against the *same* baseline runs.
    """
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
    ap.add_argument("--arm", action="append", required=True,
                    help="LABEL=DIR, repeatable; LABEL is the lambda_phys value")
    ap.add_argument("--reuse", type=Path, action="append", default=None,
                    help="directory supplying NeuralSDE / NeuralSDE+MIC rows for arms that "
                         "only ran the two physics cells. Legitimate because those cells "
                         "carry lambda_phys=0 by construction, so their config_hash is "
                         "identical at every lambda -- they are the SAME runs, not a proxy.")
    args = ap.parse_args(argv)

    arms: dict[str, list[dict[str, Any]]] = {}
    reuse = [r for d in (args.reuse or []) for r in load(d)]
    for spec in args.arm:
        label, _, path = spec.partition("=")
        rows = load(Path(path))
        # Merge by (cell, seed), NOT by cell. The seed raise splits a cell across two
        # directories: at lambda_phys=0.01 the `NeuralSDE` and `NeuralSDE+MIC` cells carry
        # lambda_phys=0 by construction, so seeds 0-4 were run once under `conv3000` and
        # seeds 5-9 land under the arm's own directory. A cell-level "is it present?" test
        # sees the cell present with only seeds 5-9, adds nothing, and silently reports n=5
        # for it while the physics cells report n=10 -- after which every paired test is
        # dropped on the seed-count mismatch and the arm prints as "-- incomplete --".
        # Rows already present always win; reuse only fills genuinely absent (cell, seed).
        # An arm with no lambda-DEPENDENT rows of its own did not run. Reuse must not touch
        # it: filling its lambda-independent cells renders `NN~5, NN+MIC~5` for a directory
        # that may not even exist, which reads as partial progress rather than as absent.
        own_physics = any(r["cell"] not in REUSABLE_CELLS for r in rows)
        if not own_physics:
            arms[label] = rows          # left empty; reported as NOT RUN below
            continue
        have = {(r["cell"], r["seed"]) for r in rows}
        rows += [r for r in reuse
                 if r["cell"] in REUSABLE_CELLS and (r["cell"], r["seed"]) not in have]
        arms[label] = rows

    if len(arms) < 2:
        print("REFUSING: a sweep table needs >= 2 arms. Reporting one arm invites exactly "
              "the question the sweep exists to answer -- was this lambda chosen after "
              "seeing the result?")
        return 2

    # ---- the family, collected before anything is printed ----
    tests: list[dict[str, Any]] = []
    for lab, rows in arms.items():
        for st in STRATA:
            base_seeds = cell_seeds(rows, "NeuralSDE")
            for cell in ORDER[1:]:
                # Pair on the seed INTERSECTION rather than requiring equal lengths. The old
                # guard silently dropped any cell whose seed count differed from the
                # baseline's, which is exactly the mid-raise state: with `NeuralSDE+phys` at
                # 6/10 while the other cells were at 10, three tests vanished from the table
                # with no marker. A paired test needs common seeds, not equal counts.
                v, mc = series(rows, cell, st, seeds=base_seeds & cell_seeds(rows, cell))
                base, base_mc = series(rows, "NeuralSDE", st,
                                       seeds=base_seeds & cell_seeds(rows, cell))
                if v.size < 2 or v.size != base.size:
                    continue
                g = paired_gap(base, v, float(base_mc.mean()), float(mc.mean()))
                d = base - v
                dz = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0
                # Sign-flip permutation on the per-seed differences -- the correct
                # randomisation for a paired design, and the same one `power` uses. `pmin`
                # is 2^(1-n), the smallest p the design can produce; it is carried so the
                # multiplicity block can say whether a null result is an absence of effect
                # or an absence of resolution.
                pval, pmin = exact_permutation_p(base, v, paired=True)
                # The registered `wins` rule is `gap > SD(d)`, i.e. d_z > 1, which is
                # equivalent to a paired t of exactly sqrt(n). That threshold MOVES with n:
                # two-sided p 0.089 at n=5 (LENIENT vs 0.05) and 0.012 at n=10 (STRICTER).
                # Reported so a reader is never surprised by the two rules disagreeing, and
                # so the seed raise is visibly a tightening rather than a loosening.
                se = float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")
                tstat = float(d.mean() / se) if se > 0 else float("nan")
                p_t = (float(2 * (1 - stats.t.cdf(abs(tstat), df=d.size - 1)))
                       if se > 0 else float("nan"))
                half = float(stats.t.ppf(0.975, df=d.size - 1) * se) if se > 0 else float("nan")
                tests.append({"lam": lab, "stratum": st, "cell": cell, "n": int(v.size),
                              "base_key": tuple(np.round(base, 12)),
                              "v_key": tuple(np.round(v, 12)),
                              "mean": float(v.mean()), "base": float(base.mean()),
                              "gap": g.gap, "floor": g.noise_floor, "wins": g.wins,
                              "p": float(pval), "pmin": float(pmin),
                              "t": tstat, "p_t": p_t,
                              "ci_lo": float(d.mean() - half), "ci_hi": float(d.mean() + half),
                              "dz": dz, "n_req": required_seeds(dz, paired=True),
                              "seeds_favour": int((d > 0).sum())})
    # Holm's `m` must count DISTINCT hypotheses. Two tests built from byte-identical arrays
    # are one hypothesis displayed twice, and inflating `m` with duplicates makes every real
    # test's adjusted p more conservative for no statistical reason.
    #
    # This happens by construction here, not only on phantom arms: `NeuralSDE` and
    # `NeuralSDE+MIC` carry lambda_phys=0, so every arm reuses the SAME runs for them and the
    # +MIC-vs-baseline contrast is one hypothesis however many arms display it. Verified:
    # post-merge, conv3000 and lam0.01 hold identical arrays for both cells.
    #
    # Keyed on the data rather than on cell names, so it also absorbs any future
    # lambda-independent cell without a second list to keep in sync.
    # A lambda-INDEPENDENT cell is ONE hypothesis however many arms display it and at
    # whatever n. Keying it on the data made an n=5 instance and an n=10 instance of the
    # same contrast look distinct (different bytes, nested seeds, same hypothesis), which
    # inflates `m` during a seed raise. Key those on (stratum, cell) and let the largest-n
    # instance represent them; lambda-DEPENDENT cells stay keyed on the data.
    best_n: dict[tuple[str, str], int] = {}
    for t in tests:
        if t["cell"] in REUSABLE_CELLS:
            k = (t["stratum"], t["cell"])
            best_n[k] = max(best_n.get(k, 0), t["n"])
    # One key definition, stored on the test, used by both the dedup pass and the lookup
    # that propagates adjusted p back to duplicates. Two separate expressions drifted apart
    # and raised a KeyError.
    for t in tests:
        if t["cell"] in REUSABLE_CELLS:
            t["fam_key"] = (t["stratum"], t["cell"], "lambda-independent")
            t["is_rep"] = t["n"] == best_n[(t["stratum"], t["cell"])]
        else:
            t["fam_key"] = (t["stratum"], t["cell"], t["base_key"], t["v_key"])
            t["is_rep"] = True
    seen: set[Any] = set()
    for t in tests:
        dup = (not t["is_rep"]) or (t["fam_key"] in seen)
        t["is_dup"] = dup
        if not dup:
            seen.add(t["fam_key"])
    distinct = [t for t in tests if not t["is_dup"]]
    ps = [t["p"] for t in distinct]
    if all(np.isfinite(ps)) and ps:
        for t, adj in zip(distinct, holm(ps), strict=True):
            t["p_holm"] = adj
        by_key = {t["fam_key"]: t["p_holm"] for t in distinct}
        for t in tests:
            t["p_holm"] = by_key.get(t["fam_key"], 1.0)

    print("=" * 100)
    print("  LAMBDA_PHYS SWEEP -- axis 1 oos_mse, per stratum, all arms")
    n_dist = sum(1 for t in tests if not t.get("is_dup"))
    print(f"  {len(tests)} cell-vs-baseline tests displayed; Holm family = {n_dist} DISTINCT")
    if n_dist != len(tests):
        print(f"  ({len(tests) - n_dist} are duplicates: the lambda-independent cells carry "
              f"lambda_phys=0, so their contrast is one hypothesis shown in every arm)")
    print("=" * 100)
    for st in STRATA:
        print(f"\n  --- {st} ---")
        print(f"  {'lam':>6s} {'n':>2s} {DISPLAY['NeuralSDE']:>9s} {DISPLAY['NeuralSDE+phys']:>8s} "
              f"{DISPLAY['NeuralSDE+MIC']:>8s} {DISPLAY['MPINeuralSDE']:>8s}"
              f"  {'gap(MPI)':>9s} {'floor':>8s} {'verdict':>9s} {'seeds':>5s} {'n_req':>5s}")
        for lab in arms:
            r = arms[lab]
            vals = {c: series(r, c, st)[0] for c in ORDER}
            if not r:
                print(f"  {lab:>6s}  NOT RUN (no rows on disk) -- reported, never filled")
                continue
            hits = [x for x in tests if x["lam"] == lab and x["stratum"] == st
                    and x["cell"] == "MPINeuralSDE"]
            if not hits:
                counts = ", ".join(f"{DISPLAY[c]}~{vals[c].size}"
                                   for c in ORDER)
                print(f"  {lab:>6s}  INCOMPLETE (seeds: {counts}) -- no row; a partial arm "
                      f"is reported, never filled")
                continue
            t = hits[0]
            print(f"  {lab:>6s} {t['n']:>2d} {vals['NeuralSDE'].mean():8.5f} "
                  f"{vals['NeuralSDE+phys'].mean():8.5f} {vals['NeuralSDE+MIC'].mean():8.5f} "
                  f"{vals['MPINeuralSDE'].mean():8.5f}  {t['gap']:+9.5f} {t['floor']:8.5f} "
                  f"{'WINS' if t['wins'] else 'in floor':>9s} {t['seeds_favour']:>3d}/{t['n']:<2d}"
                  f" {t['n_req']!s:>5s}")

    print("\n" + "=" * 100)
    print("  CLOSURE INTERACTION, per arm and stratum")
    print("=" * 100)
    for lab, rows in arms.items():
        for st in STRATA:
            s = {c: series(rows, c, st)[0] for c in ORDER}
            if len({v.size for v in s.values()}) != 1 or min(v.size for v in s.values()) < 2:
                continue
            ci = closure_interaction(
                both=s["MPINeuralSDE"], phys_only=s["NeuralSDE+phys"],
                mic_only=s["NeuralSDE+MIC"], baseline=s["NeuralSDE"])
            print(f"  lam={lab:>5s} {st:9s} {ci.verdict:14s} "
                  f"S_log={ci.primary.stat.gap:+.4f} floor={ci.primary.stat.noise_floor:.4f}")

    print("\n" + "=" * 100)
    print("  REGISTERED RULE vs A CONVENTIONAL PAIRED t-TEST")
    print("  `wins` is `gap > SD(d)` i.e. d_z > 1, which is a paired t of exactly sqrt(n).")
    print("  That threshold MOVES with n: two-sided p = 0.089 at n=5 (LENIENT vs 0.05),")
    print("  0.012 at n=10 (STRICTER). Raising seeds therefore TIGHTENS the registered rule.")
    print("=" * 100)
    print(f"  {'lam':>6s} {'stratum':9s} {'cell':16s} {'gap':>9s} {'95% CI':>20s} "
          f"{'t':>6s} {'p_t':>7s} {'registered':>11s} {'agree':>6s}")
    for t in tests:
        if t["cell"] != "MPINeuralSDE":
            continue
        reg = "WINS" if t["wins"] else "tie"
        agree = "yes" if (t["wins"] == (t["p_t"] < 0.05)) else "NO"
        print(f"  {t['lam']:>6s} {t['stratum']:9s} {t['cell']:16s} {t['gap']:+9.5f} "
              f"({t['ci_lo']:+.5f},{t['ci_hi']:+.5f}) {t['t']:6.2f} {t['p_t']:7.4f} "
              f"{reg:>11s} {agree:>6s}")
    disagree = [t for t in tests if t["cell"] == "MPINeuralSDE"
                and t["wins"] != (t["p_t"] < 0.05)]
    if disagree:
        print(f"\n  {len(disagree)} headline result(s) where the two rules DISAGREE. The")
        print("  registered rule governs by preregistration, but a reviewer will apply the")
        print("  t-test, so both must appear in the paper.")

    if all(np.isfinite(ps)):
        print("\n" + "=" * 100)
        print("  MULTIPLICITY -- Holm-Bonferroni over the whole family")
        print("  The registered rule is the noise floor above and is NOT corrected (it is not")
        print("  a p-value). This is the secondary.")
        # `m` here is the DISTINCT family, the same count Holm was applied over. Quoting the
        # displayed count would overstate the correction and understate attainable power.
        dist = [t for t in tests if not t.get("is_dup")]
        m = len(dist)
        pmin = min(t["pmin"] for t in dist)
        nmin = min(t["n"] for t in dist)
        print(f"  Smallest ATTAINABLE sign-flip p at n={nmin} is 2^(1-n) = {pmin:.4f}; after Holm")
        print(f"  over {m} DISTINCT tests the smallest attainable ADJUSTED p is "
              f"{min(1.0, m * pmin):.4f}.")
        if m * pmin >= 0.05:
            print("  => No corrected p CAN reach 0.05 in this design. An empty column below is")
            print("     a statement about resolution, not about the effect.")
        print("=" * 100)
        surviving = [t for t in dist if t.get("p_holm", 1.0) < 0.05]
        for t in sorted(dist, key=lambda x: x["p_holm"])[:8]:
            print(f"  lam={t['lam']:>5s} {t['stratum']:9s} {t['cell']:16s} "
                  f"p={t['p']:.4f} -> Holm {t['p_holm']:.4f}"
                  f"{'  *' if t['p_holm'] < 0.05 else ''}")
        print(f"\n  surviving Holm at 0.05: {len(surviving)}/{m} distinct"
              f"{'  (expected 0 at n=5 -- see header)' if not surviving else ''}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
