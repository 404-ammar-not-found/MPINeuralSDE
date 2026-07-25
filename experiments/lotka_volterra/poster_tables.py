#!/usr/bin/env python3
"""Poster-ready markdown tables from a suite directory.

The figure script renders the panels; this prints the numbers that go beside
them (mean +- std over seeds), so the poster's tables and its figures come
from one source. Reuses the figure script's suite loader, so it sees exactly
the same runs and tolerates a partially-complete suite.

    python experiments/lotka_volterra/poster_tables.py runs/poster
    python experiments/lotka_volterra/poster_tables.py runs/poster --out tables.md
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from plot_experiment_figures import (
    HEADLINE_SIGMA,
    METHOD_ORDER,
    SIGMA_BIAS_REF,
    _stats,
    load_suite,
)


def _fmt(mu: float, sd: float, prec: int = 3) -> str:
    if mu is None or not math.isfinite(mu):
        return "n/a"
    s = f"{mu:.{prec}e}" if abs(mu) < 1e-2 or abs(mu) >= 1e3 else f"{mu:.{prec}f}"
    if sd is not None and math.isfinite(sd) and sd > 0:
        s += f" ± {sd:.1e}" if abs(sd) < 1e-2 else f" ± {sd:.3f}"
    return s


def _order(methods) -> list:
    return sorted(methods, key=lambda m: METHOD_ORDER.index(m)
                  if m in METHOD_ORDER else 99)


def _table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def sigma_split(suite, obs_dt: float) -> str:
    """The headline: sigma recovery per method at one observation dt."""
    runs = [r for r in suite.runs
            if r.status == "done" and r.framework == "sde"
            and r.noise == "multiplicative" and r.loss == "em_nll"
            and r.solver == "heun" and abs(r.obs_dt - obs_dt) < 1e-9
            and abs(r.sigma - HEADLINE_SIGMA) < 1e-12]
    if not runs:
        return f"_(no runs at obs dt={obs_dt:g})_"
    rows = []
    for m in _order({r.method for r in runs}):
        rr = [r for r in runs if r.method == m]
        cells = [m, str(len(rr))]
        for key, prec in (("sigma_rel", 3), ("oos_mse", 3),
                          ("long_mse", 3), ("ham_drift", 3)):
            mu, sd, _ = _stats(rr, key)
            cells.append(_fmt(mu, sd, prec))
        rows.append(cells)
    floor = SIGMA_BIAS_REF.get(obs_dt)
    note = (f"\n\nEM discretisation floor at this dt: **{floor:g}** "
            "— sigma_rel at or near it is the artefact, not model error."
            if floor is not None else "")
    return _table(rows, ["method", "n", "sigma_rel", "oos_mse",
                         "long_mse", "ham_drift"]) + note


def dt_curve(suite) -> str:
    """sigma_rel vs observation dt, per method — the de-confounding evidence."""
    runs = [r for r in suite.runs
            if r.status == "done" and r.framework == "sde"
            and r.noise == "multiplicative" and r.loss == "em_nll"
            and r.solver == "heun"
            and abs(r.sigma - HEADLINE_SIGMA) < 1e-12]
    if not runs:
        return "_(no runs)_"
    dts = sorted({r.obs_dt for r in runs})
    rows = []
    for m in _order({r.method for r in runs}):
        cells = [m]
        for d in dts:
            rr = [r for r in runs if r.method == m and abs(r.obs_dt - d) < 1e-9]
            mu, sd, _ = _stats(rr, "sigma_rel")
            cells.append(_fmt(mu, sd) if rr else "—")
        rows.append(cells)
    rows.append(["_verified EM floor_"]
                + [f"{SIGMA_BIAS_REF.get(d, float('nan')):g}" for d in dts])
    return _table(rows, ["method"] + [f"dt={d:g}" for d in dts])


def deterministic(suite) -> str:
    """The motivation panel: torch baselines on the clean benchmark."""
    runs = [r for r in suite.runs
            if r.status == "done" and r.framework == "torch"]
    if not runs:
        return "_(no torch runs)_"
    rows = []
    for m in _order({r.method for r in runs}):
        rr = [r for r in runs if r.method == m]
        cells = [m, str(len(rr))]
        for key in ("in_mse", "oos_mse", "long_mse", "ham_drift"):
            mu, sd, _ = _stats(rr, key)
            cells.append(_fmt(mu, sd))
        rows.append(cells)
    return _table(rows, ["method", "n", "in_mse", "oos_mse",
                         "long_mse", "ham_drift"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("suite_dir", type=Path)
    p.add_argument("--out", type=Path, default=None,
                   help="write markdown here (default: stdout)")
    args = p.parse_args()

    suite = load_suite(args.suite_dir)
    done = sum(r.status == "done" for r in suite.runs)
    parts = [
        f"# Poster tables — suite `{suite.budget}` ({done} runs complete)",
        "\n## 1. Headline: sigma recovery @ obs dt=0.1 (artefact-dominated)\n",
        sigma_split(suite, 0.1),
        "\n## 2. De-confounded: sigma recovery @ obs dt=0.025 "
        "(EM floor +1%)\n",
        sigma_split(suite, 0.025),
        "\n## 3. sigma_rel vs observation dt, per method\n",
        dt_curve(suite),
        "\n## 4. Deterministic baselines (motivation panel)\n",
        deterministic(suite),
    ]
    md = "\n".join(parts) + "\n"
    if args.out:
        args.out.write_text(md)
        print(f"wrote {args.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
