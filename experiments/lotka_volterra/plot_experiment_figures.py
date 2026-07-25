#!/usr/bin/env python3
"""Render the six-figure SDE suite set from a suite directory (ICML style).

Consumes ONLY the artefacts defined in the suite contract —
``manifest.json`` / ``aggregate.json`` / per-run ``metrics.json`` /
``history.csv`` / ``eval_arrays.npz`` — never checkpoints, never retraining,
and needs neither torch nor jax (numpy + matplotlib only).

Figures (PDF + 300 dpi PNG, double- and single-column variants where dense):

1. fig_sde_headline        grouped log-bars: torch three-axis vs SDE drift-only
                           (one panel) and SDE mean-path metrics (separate
                           panel, MC-noise-floor line).
2. fig_sde_sigma_recovery  g_model vs g_true; sigma-hat bias vs obs dt with the
                           verified EM-bias reference curve; sigma_rel bars.
3. fig_sde_fanchart        MC fan charts (true vs model 5-95% bands) for the
                           two representative OOS ICs, phase-portrait insets.
4. fig_sde_loss_ablation   em_nll vs mse training curves + final-metric bars.
5. fig_sde_solver_noise    heun vs euler; noise-mode comparison with the
                           additive blow-up annotation.
6. fig_sde_hamiltonian     relative Hamiltonian drift over time with the
                           O(sigma) stochastic floor line.

``--synthetic`` builds a schema-conformant fake suite (seeded, plausible
magnitudes from the verified facts) and renders every figure from it, so the
script can be developed and reviewed without any training run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import textwrap
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------
# Style: Okabe-Ito palette, fixed method -> colour assignment (never cycled).
# Torch (deterministic ODE) bars/lines carry a hatch / dashed style so the
# framework is never encoded by colour alone.
# --------------------------------------------------------------------------
OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9",
    "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
    "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}
METHOD_COLORS = {
    "NN": OKABE_ITO["blue"],
    "PINN": OKABE_ITO["orange"],
    "MIC": OKABE_ITO["green"],
    "MPINODE": OKABE_ITO["vermillion"],
    "Structured": OKABE_ITO["purple"],
}
METHOD_ORDER = ["NN", "PINN", "MIC", "MPINODE", "Structured"]
COL_TRUE = OKABE_ITO["skyblue"]   # true-SDE ensemble (bands / reference)
COL_ODE = OKABE_ITO["black"]      # noiseless ODE reference
COL_NEUTRAL = OKABE_ITO["grey"]
TORCH_HATCH = "///"

# Verified quantitative facts (2026-07 adversarial re-verification; see the
# suite contract).  These are ANNOTATIONS, not data.
SIGMA_BIAS_REF = {0.025: 0.01, 0.05: 0.08, 0.1: 0.53, 0.2: 2.50}
# Observation dt the per-method sigma_rel bar panel is drawn at; --head-dt
# overrides it. 0.1 tells the "bias floor is an artefact" story; 0.025 (bias
# +1%) tells the de-confounded one, where the spread is drift-error leakage.
HEAD_DT = 0.1
MC_FLOOR_MSE_32 = 0.225      # mean-path MC noise floor at 32 paths (scales 1/M)
HAM_FLOOR = 0.127            # O(sigma) ham_drift floor, sigma=0.05, IC (0.1,0.1)
ADDITIVE_BLOWUP_PCT = 5.25   # % of additive true paths blown up by t=30
MEAN_VS_ODE_GAP = 4.31       # ||E[SDE]-ODE||^2 at sigma=0.05 mult, H=30

# The full budget adds a sigma sweep (0.02/0.1) on the noise axis; every
# aggregation that is not explicitly a sigma sweep must filter to the
# headline sigma or it would pool runs whose reference gap differs ~25x.
HEADLINE_SIGMA = 0.05
X_NOTE = "grey 'x' = configuration not in this budget's grid"


def _sig_ok(r: "Run") -> bool:
    """True for runs at the headline sigma (noise='none' has sigma=0)."""
    return r.noise == "none" or abs(r.sigma - HEADLINE_SIGMA) < 1e-9

FIG_1COL = 3.4   # inches, ICML single column
FIG_2COL = 7.0   # inches, ICML double column


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 8,
        "font.family": "sans-serif",
        "mathtext.fontset": "dejavusans",
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        "hatch.linewidth": 0.5,
        "figure.constrained_layout.use": True,
    })


# --------------------------------------------------------------------------
# Data model + tolerant loading
# --------------------------------------------------------------------------
RUN_ID_RE = re.compile(
    r"^(?P<framework>sde|torch)-(?P<method>[A-Za-z]+)-(?P<noise>[a-z]+)-"
    r"(?P<loss>[a-z_]+)-(?P<solver>[a-z0-9]+)-dt(?P<obs_dt>[0-9.]+)-"
    r"sig(?P<sigma>[0-9.]+)-s(?P<seed>\d+)$"
)


@dataclass
class Run:
    run_id: str
    axis: str = ""
    framework: str = ""
    method: str = ""
    noise: str = "none"
    sigma: float = 0.0
    loss: str = "mse"
    solver: str = ""
    obs_dt: float = 0.1
    t_train: float = 30.0
    seed: int = 42
    status: str = "done"
    dir: Path | None = None
    metrics: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    _npz: Any = None

    @property
    def ok(self) -> bool:
        return self.status == "done" and bool(self.metrics)

    def metric(self, *path: str) -> float:
        """NaN-safe nested metric lookup (JSON null -> NaN)."""
        node: Any = self.metrics
        for key in path:
            if not isinstance(node, dict) or key not in node:
                return math.nan
            node = node[key]
        try:
            return math.nan if node is None else float(node)
        except (TypeError, ValueError):
            return math.nan

    def npz(self) -> dict[str, np.ndarray] | None:
        if self._npz is not None:
            return self._npz if self._npz != "missing" else None
        path = (self.dir / "eval_arrays.npz") if self.dir else None
        if path is None or not path.is_file():
            self._npz = "missing"
            return None
        try:
            with np.load(path) as z:
                self._npz = {k: np.asarray(z[k]) for k in z.files}
        except Exception as exc:  # corrupt file -> degrade gracefully
            print(f"[warn] unreadable npz for {self.run_id}: {exc}")
            self._npz = "missing"
            return None
        return self._npz

    def history(self) -> dict[str, np.ndarray] | None:
        path = (self.dir / "history.csv") if self.dir else None
        if path is None or not path.is_file():
            return None
        try:
            with open(path, newline="") as fh:
                rows = list(csv.DictReader(fh))
            if not rows:
                return None
            cols: dict[str, np.ndarray] = {}
            for key in rows[0]:
                vals = []
                for r in rows:
                    try:
                        vals.append(float(r.get(key, "nan") or "nan"))
                    except ValueError:
                        vals.append(math.nan)
                cols[key] = np.asarray(vals)
            return cols
        except Exception as exc:
            print(f"[warn] unreadable history for {self.run_id}: {exc}")
            return None

    def n_paths(self) -> int | None:
        v = self.config.get("sde_n_paths")
        return int(v) if isinstance(v, (int, float)) else None


@dataclass
class Suite:
    root: Path
    budget: str = "unknown"
    runs: list[Run] = field(default_factory=list)

    def where(self, *, status: str | None = "done", **eq: Any) -> list[Run]:
        out = []
        for r in self.runs:
            if status is not None and r.status != status:
                continue
            if all(getattr(r, k, None) == v for k, v in eq.items()):
                out.append(r)
        return out

    def seeds(self, runs: list[Run] | None = None) -> list[int]:
        rr = self.runs if runs is None else runs
        return sorted({r.seed for r in rr if r.status == "done"})


def _load_json(path: Path) -> dict | None:
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def _run_from_entry(root: Path, entry: dict) -> Run:
    run = Run(run_id=str(entry.get("run_id", "?")))
    for k in ("axis", "framework", "method", "noise", "loss", "solver",
              "status"):
        if entry.get(k) is not None:
            setattr(run, k, str(entry[k]))
    for k in ("sigma", "obs_dt", "t_train"):
        if entry.get(k) is not None:
            setattr(run, k, float(entry[k]))
    if entry.get("seed") is not None:
        run.seed = int(entry["seed"])
    log_dir = entry.get("log_dir")
    if log_dir:
        run.dir = root / str(log_dir)
    elif run.axis:
        run.dir = root / run.axis / run.run_id
    return run


def _run_from_dir(root: Path, run_dir: Path) -> Run:
    run = Run(run_id=run_dir.name, axis=run_dir.parent.name, dir=run_dir)
    m = RUN_ID_RE.match(run_dir.name)
    if m:
        g = m.groupdict()
        run.framework, run.method = g["framework"], g["method"]
        run.noise, run.loss, run.solver = g["noise"], g["loss"], g["solver"]
        run.obs_dt, run.sigma = float(g["obs_dt"]), float(g["sigma"])
        run.seed = int(g["seed"])
    return run


def load_suite(root: Path) -> Suite:
    suite = Suite(root=root)
    manifest = _load_json(root / "manifest.json")
    seen: set[Path] = set()
    if manifest:
        suite.budget = str(manifest.get("budget", "unknown"))
        for entry in manifest.get("experiments", []):
            run = _run_from_entry(root, entry)
            suite.runs.append(run)
            if run.dir is not None:
                seen.add(run.dir.resolve())
    else:
        print(f"[warn] no manifest.json in {root}; scanning directories")
    # Union the manifest with a directory scan. Runs launched with
    # --shard/--num-shards race on the root manifest: each process rewrites it
    # from its OWN slice of the grid, so the surviving file can list a handful
    # of runs while dozens sit completed on disk. Trusting the manifest alone
    # silently renders figures from a fraction of the suite, which looks like a
    # result rather than a bug. On-disk metrics.json is the ground truth.
    for mpath in sorted(root.glob("*/*/metrics.json")):
        if mpath.parent.resolve() not in seen:
            suite.runs.append(_run_from_dir(root, mpath.parent))
            seen.add(mpath.parent.resolve())
    aggregate = _load_json(root / "aggregate.json") or {}
    for run in suite.runs:
        metrics = None
        if run.dir is not None:
            metrics = _load_json(run.dir / "metrics.json")
            run.config = _load_json(run.dir / "config.json") or {}
        if metrics is None:
            metrics = aggregate.get(run.run_id)
        for key in ("t_train", "seed"):  # not encoded in the run_id
            if run.config.get(key) is not None:
                setattr(run, key, type(getattr(run, key))(run.config[key]))
        if metrics is not None:
            run.metrics = metrics
            if run.status in ("pending", "running"):
                run.status = "done"
        elif run.status == "done":
            print(f"[warn] {run.run_id}: status=done but metrics missing; "
                  "treating as failed")
            run.status = "failed"
    n_done = sum(r.status == "done" for r in suite.runs)
    n_fail = sum(r.status == "failed" for r in suite.runs)
    print(f"loaded suite '{suite.budget}' from {root}: "
          f"{n_done} done, {n_fail} failed/missing, {len(suite.runs)} total")
    return suite


def _stats(runs: list[Run], *path: str) -> tuple[float, float, int]:
    """(mean, std, n) of a metric across seeds, ignoring NaN."""
    vals = np.asarray([r.metric(*path) for r in runs], dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return math.nan, math.nan, 0
    return float(vals.mean()), float(vals.std()), int(vals.size)


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------
def _save(fig: plt.Figure, out_dir: Path, name: str,
          formats: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out_dir / f"{name}.{fmt}", bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print(f"  wrote {name}.{{{','.join(formats)}}}")


def _footnote(fig: plt.Figure, text: str, y: float = -0.012) -> None:
    # wrap to the figure width so the tight bbox is not stretched by the note
    width_in = float(fig.get_size_inches()[0])
    wrapped = textwrap.fill(text, max(40, int(width_in / 0.042)))
    fig.text(0.01, y, wrapped, ha="left", va="top", fontsize=5.5,
             color="#555555")


def _legend_footnote(fig: plt.Figure, footnote: str,
                     handles: list | None = None,
                     labels: list[str] | None = None,
                     ncol: int = 4, **legend_kw: Any) -> None:
    """Legend anchored below the figure, footnote below the legend.

    Explicit anchoring (instead of loc="outside ...") keeps the legend out
    of constrained-layout's hands: the "outside" locations shift into the
    footnote band when saving with bbox_inches="tight".
    """
    y = -0.005
    if handles:
        kw = dict(loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)
        kw.update(legend_kw)
        if labels is not None:
            leg = fig.legend(handles, labels, **kw)
        else:
            leg = fig.legend(handles=handles, **kw)
        fig.canvas.draw()  # run layout so the legend extent is measurable
        y = leg.get_window_extent().transformed(
            fig.transFigure.inverted()).y0
    _footnote(fig, footnote, y=y - 0.012)


def _ann(ax: plt.Axes, x: float, y: float, text: str,
         transform: Any = None) -> None:
    """Small grey annotation with a white backing box (stays legible)."""
    ax.text(x, y, text, fontsize=5.5, color="#444444",
            transform=transform or ax.transData,
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none",
                      pad=0.8))


def _no_data(ax: plt.Axes, note: str) -> None:
    ax.text(0.5, 0.5, note, ha="center", va="center",
            transform=ax.transAxes, fontsize=7, color=COL_NEUTRAL,
            style="italic", wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def _bars(ax: plt.Axes, groups: list[str], series: list[dict],
          log: bool = True, bar_frac: float = 0.82) -> None:
    """Grouped bars. Each series: {label,color,hatch,vals,errs}. NaN -> 'x'."""
    x = np.arange(len(groups), dtype=float)
    n = max(len(series), 1)
    w = bar_frac / n
    for i, s in enumerate(series):
        pos = x - bar_frac / 2 + (i + 0.5) * w
        vals = np.asarray(s["vals"], dtype=float)
        errs = np.asarray(s.get("errs", [0.0] * len(groups)), dtype=float)
        finite = np.isfinite(vals)
        if finite.any():
            err = np.where(np.isfinite(errs[finite]), errs[finite], 0.0)
            ax.bar(pos[finite], vals[finite], width=w, color=s["color"],
                   hatch=s.get("hatch"), edgecolor="black", linewidth=0.4,
                   yerr=err, error_kw={"elinewidth": 0.6, "capsize": 1.2},
                   label=s.get("label"))
        for p in pos[~finite]:
            ax.text(p, 0.02, "x", ha="center", va="bottom", fontsize=6,
                    color=COL_NEUTRAL, transform=ax.get_xaxis_transform())
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", linewidth=0.3, alpha=0.35)
    ax.set_axisbelow(True)


def _method_label(method: str, framework: str) -> str:
    return f"{method} ({'ODE' if framework == 'torch' else 'SDE'})"


def _fanchart_panel(ax: plt.Axes, ts: np.ndarray, arr: dict[str, np.ndarray],
                    prefix: str, dim: int, color: str) -> None:
    def get(name: str) -> np.ndarray | None:
        return arr.get(prefix + name)

    tq5, tq95 = get("true_q05"), get("true_q95")
    if tq5 is not None and tq95 is not None:
        ax.fill_between(ts, tq5[:, dim], tq95[:, dim], color=COL_TRUE,
                        alpha=0.30, linewidth=0, label="true SDE 5-95%")
    mq5, mq95 = get("model_q05"), get("model_q95")
    if mq5 is not None and mq95 is not None:
        ax.fill_between(ts, mq5[:, dim], mq95[:, dim], color=color,
                        alpha=0.22, linewidth=0, label="model 5-95%")
    paths = get("model_paths")
    if paths is not None:
        for p in paths[:4]:
            ax.plot(ts, p[:, dim], color=color, alpha=0.25, linewidth=0.4)
    ode = get("ode_ref")
    if ode is not None:
        ax.plot(ts, ode[:, dim], color=COL_ODE, linewidth=0.8,
                linestyle=":", label="noiseless ODE")
    ref = get("ref_mean")
    if ref is not None:
        ax.plot(ts, ref[:, dim], color=COL_ODE, linewidth=0.9,
                label="true MC mean")
    mm = get("model_mean")
    if mm is not None:
        ax.plot(ts, mm[:, dim], color=color, linewidth=1.1,
                linestyle="--", label="model MC mean")
    ax.margins(x=0)


# --------------------------------------------------------------------------
# Figure 1: headline grouped bars
# --------------------------------------------------------------------------
def fig_headline(suite: Suite, out: Path, formats: list[str],
                 variant: str) -> str | None:
    torch_runs = suite.where(axis="headline", framework="torch")
    sde_runs = suite.where(axis="headline", framework="sde")
    if not torch_runs and not sde_runs:
        print("[skip] fig_sde_headline: no headline runs")
        return None

    metrics_a = [("oos_mse", "OOS MSE"), ("long_mse", "Long MSE"),
                 ("ham_drift", "Ham. drift")]
    series_a: list[dict] = []
    for method in METHOD_ORDER:
        rr = [r for r in torch_runs if r.method == method]
        if rr:
            vals, errs = zip(*[_stats(rr, k)[:2] for k, _ in metrics_a])
            series_a.append(dict(label=_method_label(method, "torch"),
                                 color=METHOD_COLORS[method],
                                 hatch=TORCH_HATCH, vals=vals, errs=errs))
    for method in METHOD_ORDER:
        rr = [r for r in sde_runs if r.method == method]
        if rr:
            vals, errs = zip(*[_stats(rr, "drift_only", k)[:2]
                               for k, _ in metrics_a])
            series_a.append(dict(label=_method_label(method, "sde"),
                                 color=METHOD_COLORS[method],
                                 vals=vals, errs=errs))

    series_b: list[dict] = []
    for method in METHOD_ORDER:
        rr = [r for r in sde_runs if r.method == method]
        if rr:
            vals, errs = zip(*[_stats(rr, k)[:2] for k, _ in metrics_a])
            series_b.append(dict(label=_method_label(method, "sde"),
                                 color=METHOD_COLORS[method],
                                 vals=vals, errs=errs))

    if variant == "2col":
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(FIG_2COL, 2.9), width_ratios=[1.35, 1.0])
    else:
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(FIG_1COL, 5.0))
    glabels = [lbl for _, lbl in metrics_a]
    if series_a:
        _bars(ax_a, glabels, series_a)
        ax_a.axhline(MEAN_VS_ODE_GAP, color=COL_NEUTRAL, linewidth=0.7,
                     linestyle="--")
        _ann(ax_a, 0.60, MEAN_VS_ODE_GAP * 1.3,
             r"$\|\mathbb{E}[\mathrm{SDE}]-\mathrm{ODE}\|^2$"
             f" gap ({MEAN_VS_ODE_GAP}) vs panel (b) refs",
             transform=ax_a.get_yaxis_transform())
        ax_a.set_title("(a) deterministic rollouts", fontsize=7)
        ax_a.set_ylabel("metric value (log)")
    else:
        _no_data(ax_a, "no headline runs")
    if series_b:
        _bars(ax_b, glabels, series_b)
        n_paths = _headline_n_paths(sde_runs)
        if n_paths:  # never draw a floor for an unknown M
            floor = MC_FLOOR_MSE_32 * 32.0 / n_paths
            ax_b.axhline(floor, color=COL_NEUTRAL, linewidth=0.7,
                         linestyle="--")
            _ann(ax_b, 0.03, floor * 1.3,
                 f"MC mean floor ({floor:.3g} @ M={n_paths})",
                 transform=ax_b.get_yaxis_transform())
        ax_b.set_ylim(top=ax_b.get_ylim()[1] * 1.4)  # error-cap headroom
        ax_b.set_title("(b) SDE mean-path metrics", fontsize=7)
    else:
        _no_data(ax_b, "no SDE headline runs")

    handles = [Patch(facecolor=METHOD_COLORS[m], edgecolor="black",
                     linewidth=0.4, label=m) for m in METHOD_ORDER
               if any(s["label"].startswith(m + " ")
                      for s in series_a + series_b)]
    handles += [Patch(facecolor="white", edgecolor="black", linewidth=0.4,
                      hatch=TORCH_HATCH, label="torch ODE"),
                Patch(facecolor="white", edgecolor="black", linewidth=0.4,
                      label="neural SDE")]
    seeds = suite.seeds(torch_runs + sde_runs)
    n_paths = _headline_n_paths(sde_runs)
    _legend_footnote(
        fig, handles=handles, ncol=7 if variant == "2col" else 4,
        footnote=f"Headline axis; seeds={seeds}; eval MC paths "
                   f"M={n_paths or '?'}; sigma={_headline_sigma(sde_runs)}, "
                   "multiplicative noise, obs dt=0.1. (a) deterministic "
                   "rollouts: torch ODE bars and SDE drift-only "
                   "$f_\\theta$ rollouts BOTH score vs the noiseless ODE "
                   "(same reference); (b) model MC mean vs true-SDE MC "
                   "mean. Panels are not cross-comparable — the dashed "
                   "line marks the mean-vs-ODE reference gap between them.")
    name = "fig_sde_headline" + ("" if variant == "2col" else "_1col")
    _save(fig, out, name, formats)
    return ("Fig 1 (fig_sde_headline): three-axis metrics, torch ODE "
            "baselines (hatched) vs neural-SDE drift-only rollouts, both "
            "scored against the noiseless ODE, with SDE mean-path metrics "
            "in a separate panel above the "
            f"{MC_FLOOR_MSE_32}*(32/M) MC noise floor; log scale, seed "
            "error bars.")


def _headline_n_paths(sde_runs: list[Run]) -> int | None:
    for r in sde_runs:
        n = r.n_paths()
        if n:
            return n
    return None


def _headline_sigma(sde_runs: list[Run]) -> float | list[float] | None:
    """Single sigma when uniform; the sorted list otherwise (never silent)."""
    sigs = sorted({r.sigma for r in sde_runs})
    if not sigs:
        return None
    return sigs[0] if len(sigs) == 1 else sigs


# --------------------------------------------------------------------------
# Figure 2: sigma recovery
# --------------------------------------------------------------------------
def fig_sigma_recovery(suite: Suite, out: Path, formats: list[str],
                       variant: str) -> str | None:
    sde_runs = suite.where(framework="sde")
    noisy = [r for r in sde_runs if r.noise != "none"]
    if not noisy:
        print("[skip] fig_sde_sigma_recovery: no noisy SDE runs")
        return None

    if variant == "2col":
        fig, axes = plt.subplots(1, 3, figsize=(FIG_2COL, 2.3))
    else:
        fig, axes = plt.subplots(3, 1, figsize=(FIG_1COL, 6.4))
    ax_sc, ax_dt, ax_bar = axes

    # (a) g_model vs g_true along the reference mean path (headline MPINODE).
    ref = _pick_sigma_run(suite)
    arr = ref.npz() if ref is not None else None
    if arr is not None and "g_true" in arr and "g_model" in arr:
        gt, gm = arr["g_true"], arr["g_model"]
        lim = float(np.nanmax(gt)) * 1.6 + 1e-12
        ax_sc.plot([0, lim], [0, lim], color=COL_ODE, linewidth=0.7,
                   linestyle="--", label="$g_\\theta = g_{true}$")
        bias = SIGMA_BIAS_REF.get(ref.obs_dt)
        if bias is not None:
            ax_sc.plot([0, lim], [0, lim * (1 + bias)], color=COL_NEUTRAL,
                       linewidth=0.7, linestyle=":",
                       label=f"$\\times(1+{bias:g})$ EM bias @ dt="
                             f"{ref.obs_dt:g}")
        dim_cols = [OKABE_ITO["skyblue"], OKABE_ITO["purple"]]
        dim_mk = ["o", "^"]
        for d in range(min(gt.shape[1], 2)):
            ax_sc.scatter(gt[:, d], gm[:, d], s=6, color=dim_cols[d],
                          marker=dim_mk[d], linewidths=0, alpha=0.8,
                          label=f"dim {d + 1} ({['prey', 'pred.'][d]})")
        ax_sc.set_xlabel("$g_{true}(z)$ along mean path")
        ax_sc.set_ylabel("$g_\\theta(z)$")
        ax_sc.set_title(f"(a) diffusion recovery ({ref.method})", fontsize=7)
        ax_sc.legend(loc="upper left", handlelength=1.4)
    else:
        _no_data(ax_sc, "sigma arrays unavailable")
        ax_sc.set_title("(a) diffusion recovery", fontsize=7)

    # (b) sigma_rel vs observation dt (log-log) + verified EM-bias curve.
    # sigma is the swept quantity ONLY on the dt axis: filter to the
    # headline sigma so the full budget's sigma-sweep runs (0.02/0.1) never
    # pool into the dt curve.
    curve_runs = [r for r in noisy
                  if r.noise == "multiplicative" and r.solver == "heun"
                  and r.loss == "em_nll" and _sig_ok(r)]
    by_md: dict[tuple[str, float], list[Run]] = {}
    for r in curve_runs:
        by_md.setdefault((r.method, r.obs_dt), []).append(r)
    methods_dt = sorted({m for m, _ in by_md},
                        key=lambda m: METHOD_ORDER.index(m)
                        if m in METHOD_ORDER else 99)
    plotted_dt = False
    for method in methods_dt:
        dts = sorted({d for m, d in by_md if m == method})
        if len(dts) < 1:
            continue
        means, stds = [], []
        for d in dts:
            mu, sd, _ = _stats(by_md[(method, d)], "sigma_rel")
            means.append(mu)
            stds.append(sd)
        means_a = np.asarray(means)
        if not np.isfinite(means_a).any():
            continue
        ax_dt.errorbar(dts, means_a, yerr=stds, marker="o", markersize=3.2,
                       linewidth=1.0, capsize=1.5, elinewidth=0.6,
                       color=METHOD_COLORS.get(method, COL_NEUTRAL),
                       label=method)
        plotted_dt = True
    ref_x = sorted(SIGMA_BIAS_REF)
    ax_dt.plot(ref_x, [SIGMA_BIAS_REF[x] for x in ref_x], color=COL_ODE,
               linestyle="--", linewidth=0.9, marker="s", markersize=3,
               markerfacecolor="white",
               label="EM bias (verified)")
    ax_dt.set_xscale("log")
    ax_dt.set_yscale("log")
    ax_dt.set_xticks(ref_x)
    ax_dt.set_xticklabels([f"{x:g}" for x in ref_x])
    ax_dt.minorticks_off()
    ax_dt.set_xlabel("observation dt (train + eval)")
    ax_dt.set_ylabel(r"$\hat\sigma$ rel. error")
    ax_dt.set_title("(b) EM discretisation bias vs obs dt", fontsize=7)
    ax_dt.legend(loc="upper left", handlelength=1.6)
    if not plotted_dt:
        ax_dt.text(0.97, 0.05, "no suite data; reference only", fontsize=6,
                   color=COL_NEUTRAL, ha="right",
                   transform=ax_dt.transAxes)

    # (c) sigma_rel per method / noise mode at the headline dt and sigma.
    head_dt = HEAD_DT
    noisy = [r for r in noisy if r.loss == "em_nll" and r.solver == "heun"
             and _sig_ok(r)]
    noise_modes = sorted({r.noise for r in noisy})
    methods_bar = sorted({r.method for r in noisy},
                         key=lambda m: METHOD_ORDER.index(m)
                         if m in METHOD_ORDER else 99)
    noise_hatch = {"multiplicative": None, "additive": "..."}
    series = []
    for mode in noise_modes:
        vals, errs = [], []
        for method in methods_bar:
            rr = [r for r in noisy if r.method == method and r.noise == mode
                  and abs(r.obs_dt - head_dt) < 1e-9]
            mu, sd, _ = _stats(rr, "sigma_rel")
            vals.append(mu)
            errs.append(sd)
        series.append(dict(label=mode, color=None, vals=vals, errs=errs,
                           hatch=noise_hatch.get(mode)))
    # colour by method: draw per-method bars manually for colour fidelity
    x = np.arange(len(methods_bar), dtype=float)
    nser = max(len(series), 1)
    w = 0.8 / nser
    for i, s in enumerate(series):
        pos = x - 0.4 + (i + 0.5) * w
        for j, method in enumerate(methods_bar):
            v = s["vals"][j]
            if math.isfinite(v):
                ax_bar.bar(pos[j], v, width=w,
                           color=METHOD_COLORS.get(method, COL_NEUTRAL),
                           hatch=s["hatch"], edgecolor="black", linewidth=0.4,
                           yerr=(s["errs"][j]
                                 if math.isfinite(s["errs"][j]) else 0.0),
                           error_kw={"elinewidth": 0.6, "capsize": 1.2})
            else:
                ax_bar.text(pos[j], 0.02, "x", ha="center", va="bottom",
                            fontsize=6, color=COL_NEUTRAL,
                            transform=ax_bar.get_xaxis_transform())
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(methods_bar)
    ax_bar.axhline(SIGMA_BIAS_REF[head_dt], color=COL_ODE, linewidth=0.7,
                   linestyle="--")
    ax_bar.set_ylim(bottom=0)
    _ann(ax_bar, 0.03, SIGMA_BIAS_REF[head_dt] * 1.08,
         f"EM bias floor ({SIGMA_BIAS_REF[head_dt]:g}), not model failure",
         transform=ax_bar.get_yaxis_transform())
    ax_bar.set_ylabel(r"$\hat\sigma$ rel. error")
    ax_bar.set_title(f"(c) sigma_rel per method/noise @ dt={head_dt:g}",
                     fontsize=7)
    ax_bar.grid(axis="y", linewidth=0.3, alpha=0.35)
    ax_bar.set_axisbelow(True)
    ax_bar.set_ylim(top=ax_bar.get_ylim()[1] * 1.15)  # legend headroom
    if len(noise_modes) > 1:
        hs = [Patch(facecolor="white", edgecolor="black", linewidth=0.4,
                    hatch=noise_hatch.get(m), label=m) for m in noise_modes]
        ax_bar.legend(handles=hs, loc="upper right", handlelength=1.2)

    seeds = suite.seeds(noisy)
    _footnote(fig, f"sigma recovery at sigma={HEADLINE_SIGMA:g}; "
                   f"seeds={seeds}; verified EM bias refs "
                   "{dt: rel err} = "
                   + str({k: v for k, v in sorted(SIGMA_BIAS_REF.items())})
                   + f". panel (c) is at obs dt={head_dt:g} (EM bias floor "
                   f"{SIGMA_BIAS_REF[head_dt]:g}); at dt=0.1 sigma_rel is "
                   "dominated by discretisation bias, not model error, while "
                   "at dt=0.025 the floor is +1% and the spread is drift-error "
                   f"leakage. {X_NOTE}.")
    name = "fig_sde_sigma_recovery" + ("" if variant == "2col" else "_1col")
    _save(fig, out, name, formats)
    return ("Fig 2 (fig_sde_sigma_recovery): learned diffusion vs truth "
            "along the mean path, sigma-hat bias vs observation dt against "
            "the verified EM-bias curve, and per-method/noise sigma_rel with "
            "the dt=0.1 bias floor annotated.")


def _pick_sigma_run(suite: Suite) -> Run | None:
    cands = suite.where(framework="sde", noise="multiplicative")
    cands = [r for r in cands
             if abs(r.obs_dt - 0.1) < 1e-9 and _sig_ok(r)]
    for method in ("MPINODE", "MIC", "PINN", "NN"):
        for r in cands:
            if r.method == method and r.npz() is not None \
                    and "g_true" in (r.npz() or {}):
                print(f"  sigma-recovery panel (a) run: {r.run_id}")
                return r
    return None


# --------------------------------------------------------------------------
# Figure 3: fan charts
# --------------------------------------------------------------------------
def fig_fanchart(suite: Suite, out: Path, formats: list[str],
                 variant: str) -> str | None:
    run = _pick_fanchart_run(suite)
    if run is None:
        print("[skip] fig_sde_fanchart: no SDE run with trajectory arrays")
        return None
    arr = run.npz() or {}
    ts = arr.get("ts")
    if ts is None:
        print("[skip] fig_sde_fanchart: npz has no ts")
        return None
    # cap at the training horizon: ensembles fully decohere later, which
    # buries the bands; the long-horizon story lives in the metric figures.
    keep = ts <= run.t_train + 1e-9
    if keep.sum() >= 2:
        arr = {k: (v[keep] if v.shape[:1] == ts.shape else
                   v[:, keep] if v.ndim >= 2 and v.shape[1] == len(ts)
                   else v) for k, v in arr.items()}
        ts = ts[keep]
    color = METHOD_COLORS.get(run.method, COL_NEUTRAL)
    ic_info = [("ic0_", "IC (0.1, 0.1) - hard OOS"),
               ("ic1_", "IC (5.0, 2.0) - medium orbit")]
    dims = ["prey $x_1$", "predator $x_2$"]

    if variant == "2col":
        fig, axes = plt.subplots(2, 2, figsize=(FIG_2COL, 4.4), sharex=True)
        panels = [(axes[i][d], p, lab, d)
                  for i, (p, lab) in enumerate(ic_info) for d in (0, 1)]
    else:
        fig, axs = plt.subplots(2, 1, figsize=(FIG_1COL, 4.6), sharex=True)
        panels = [(axs[d], ic_info[0][0], ic_info[0][1], d) for d in (0, 1)]

    drew = False
    for ax, prefix, lab, dim in panels:
        if (prefix + "model_mean") not in arr and \
                (prefix + "ref_mean") not in arr:
            _no_data(ax, f"{lab}: arrays missing")
            continue
        _fanchart_panel(ax, ts, arr, prefix, dim, color)
        drew = True
        ax.set_ylabel(dims[dim])
        if dim == 0:
            ax.set_title(lab, fontsize=7)
        if variant == "2col":
            if ax is panels[-1][0] or ax is panels[-2][0]:
                ax.set_xlabel("time $t$")
        elif dim == 1:
            ax.set_xlabel("time $t$")
        # phase-portrait inset (predator panel only, needs both dims)
        if dim == 1 and (prefix + "ref_mean") in arr \
                and (prefix + "model_mean") in arr:
            ax.set_ylim(top=ax.get_ylim()[1] * 1.5)  # headroom for the inset
            ins = ax.inset_axes([0.62, 0.55, 0.36, 0.42])
            rm, mm = arr[prefix + "ref_mean"], arr[prefix + "model_mean"]
            ins.plot(rm[:, 0], rm[:, 1], color=COL_ODE, linewidth=0.6)
            ins.plot(mm[:, 0], mm[:, 1], color=color, linewidth=0.6,
                     linestyle="--")
            ins.set_xticks([])
            ins.set_yticks([])
            ins.set_title("phase", fontsize=5.5, pad=1)
            for sp in ins.spines.values():
                sp.set_linewidth(0.4)
    if not drew:
        plt.close(fig)
        print("[skip] fig_sde_fanchart: no panel had data")
        return None
    h, lbl = panels[0][0].get_legend_handles_labels()
    if not h:
        h, lbl = panels[-1][0].get_legend_handles_labels()
    n_paths = run.n_paths() or "?"
    floor = MC_FLOOR_MSE_32 * 32.0 / run.n_paths() if run.n_paths() else None
    floor_txt = (f"; MC noise floor on mean-path MSE ~ {floor:.3g} at M="
                 f"{n_paths} (0.225 @ 32 paths, scales 1/M)"
                 if floor is not None else "")
    _legend_footnote(
        fig, handles=h, labels=lbl, ncol=6 if variant == "2col" else 3,
        footnote=f"{run.run_id}; bands are 5-95% MC quantiles over M="
                 f"{n_paths} paths; thin lines are sample paths; shown to "
                 f"the training horizon t={run.t_train:g}" + floor_txt + ".")
    name = "fig_sde_fanchart" + ("" if variant == "2col" else "_1col")
    _save(fig, out, name, formats)
    return ("Fig 3 (fig_sde_fanchart): Monte-Carlo fan charts for the two "
            f"representative OOS ICs ({run.method}); true-SDE vs model 5-95% "
            "bands, MC means, the noiseless ODE, and phase-portrait insets; "
            "mean-path agreement is bounded by the 1/M MC noise floor.")


def _pick_fanchart_run(suite: Suite) -> Run | None:
    for method in ("MPINODE", "MIC", "PINN", "NN"):
        for r in suite.where(axis="headline", framework="sde",
                             method=method):
            a = r.npz()
            if a is not None and "ts" in a and "ic0_model_mean" in a:
                return r
    for r in suite.where(framework="sde"):
        a = r.npz()
        if a is not None and "ts" in a:
            return r
    return None


# --------------------------------------------------------------------------
# Figure 4: loss ablation (em_nll vs mse)
# --------------------------------------------------------------------------
def fig_loss_ablation(suite: Suite, out: Path, formats: list[str],
                      variant: str) -> str | None:
    runs = [r for r in suite.where(framework="sde")
            if r.axis in ("loss", "headline")]
    losses = sorted({r.loss for r in runs})
    if len(losses) < 2:
        print("[skip] fig_sde_loss_ablation: need both em_nll and mse runs")
        return None
    methods = sorted({r.method for r in runs if r.axis == "loss"},
                     key=lambda m: METHOD_ORDER.index(m)
                     if m in METHOD_ORDER else 99)
    if not methods:
        methods = ["MPINODE"]

    if variant == "2col":
        fig, (ax_c, ax_b) = plt.subplots(1, 2, figsize=(FIG_2COL, 2.4))
    else:
        fig, (ax_c, ax_b) = plt.subplots(2, 1, figsize=(FIG_1COL, 4.4))

    loss_style = {"em_nll": "-", "mse": "--"}
    drew_curves = False
    curve_seeds: set[int] = set()
    for method in methods:
        for loss in losses:
            rr = [r for r in runs if r.method == method and r.loss == loss]
            rr = [r for r in rr if r.noise == "multiplicative"]
            if not rr:
                continue
            hist = rr[0].history()
            if hist is None or "val_mse" not in hist:
                continue
            curve_seeds.add(rr[0].seed)
            ep = hist.get("epoch", hist.get("ep",
                          np.arange(len(hist["val_mse"]))))
            ax_c.plot(ep, hist["val_mse"],
                      color=METHOD_COLORS.get(method, COL_NEUTRAL),
                      linestyle=loss_style.get(loss, "-"), linewidth=1.0,
                      label=f"{method} / {loss}")
            drew_curves = True
    if drew_curves:
        ax_c.set_yscale("log")
        ax_c.set_xlabel("epoch")
        ax_c.set_ylabel("validation MSE (log)")
        ax_c.set_title("(a) training curves", fontsize=7)
        ax_c.legend(handlelength=1.8)
        ax_c.margins(x=0)
    else:
        _no_data(ax_c, "no history.csv available")
        ax_c.set_title("(a) training curves", fontsize=7)

    metric_defs = [("oos_mse", "OOS MSE\n(mean path)"),
                   ("ham_drift", "Ham. drift"),
                   ("sigma_rel", r"$\hat\sigma$ rel. err")]
    groups = [g for _, g in metric_defs]
    series = []
    loss_hatch = {"em_nll": None, "mse": "\\\\\\"}
    for method in methods:
        for loss in losses:
            rr = [r for r in runs if r.method == method and r.loss == loss
                  and r.noise == "multiplicative"]
            if not rr:
                continue
            vals, errs = zip(*[_stats(rr, k)[:2] for k, _ in metric_defs])
            series.append(dict(label=f"{method} / {loss}",
                               color=METHOD_COLORS.get(method, COL_NEUTRAL),
                               hatch=loss_hatch.get(loss),
                               vals=vals, errs=errs))
    if series:
        _bars(ax_b, groups, series)
        ax_b.set_title("(b) final metrics", fontsize=7)
        bar_methods = sorted({s["label"].split(" / ")[0] for s in series},
                             key=lambda m: METHOD_ORDER.index(m)
                             if m in METHOD_ORDER else 99)
        hs = [Patch(facecolor=METHOD_COLORS.get(m, COL_NEUTRAL),
                    edgecolor="black", linewidth=0.4, label=m)
              for m in bar_methods]
        hs += [Patch(facecolor="white", edgecolor="black", linewidth=0.4,
                     hatch=loss_hatch[loss], label=loss) for loss in losses]
        ax_b.legend(handles=hs, loc="upper left", handlelength=1.2,
                    bbox_to_anchor=(1.01, 1.0) if variant == "2col"
                    else None, borderaxespad=0)
    else:
        _no_data(ax_b, "no loss-axis metrics")
    seeds = suite.seeds(runs)
    n_paths = _headline_n_paths([r for r in runs if r.framework == "sde"])
    _footnote(fig, f"loss axis (em_nll vs pathwise MSE); seeds={seeds}; "
                   f"curves in (a): seeds={sorted(curve_seeds)} only; "
                   f"multiplicative noise, obs dt=0.1; mean-path MSE over "
                   f"M={n_paths or '?'} eval MC paths. mse identifies drift "
                   "only; em_nll also identifies the diffusion.")
    name = "fig_sde_loss_ablation" + ("" if variant == "2col" else "_1col")
    _save(fig, out, name, formats)
    return ("Fig 4 (fig_sde_loss_ablation): EM transition pseudo-NLL vs "
            "pathwise MSE - validation curves and final mean-path/"
            "Hamiltonian/sigma metrics; MSE cannot identify the diffusion.")


# --------------------------------------------------------------------------
# Figure 5: solver + noise-mode comparison
# --------------------------------------------------------------------------
def fig_solver_noise(suite: Suite, out: Path, formats: list[str],
                     variant: str) -> str | None:
    sde_runs = suite.where(framework="sde")
    solver_runs = [r for r in sde_runs
                   if r.axis in ("solver_dt", "headline")
                   and abs(r.obs_dt - 0.1) < 1e-9
                   and r.noise == "multiplicative" and r.loss == "em_nll"]
    # headline sigma only: the full budget's sigma sweep (0.02/0.1) lives on
    # the noise axis and must not pool into the noise-mode columns.
    noise_runs = [r for r in sde_runs
                  if r.axis in ("noise", "headline") and _sig_ok(r)]
    if not solver_runs and not noise_runs:
        print("[skip] fig_sde_solver_noise: no solver_dt or noise runs")
        return None

    if variant == "2col":
        fig, (ax_s, ax_n) = plt.subplots(1, 2, figsize=(FIG_2COL, 2.4))
    else:
        fig, (ax_s, ax_n) = plt.subplots(2, 1, figsize=(FIG_1COL, 4.4))

    # (a) heun vs euler
    solvers = sorted({r.solver for r in solver_runs})
    methods_s = sorted({r.method for r in solver_runs
                        if sum(s != r.solver for s in solvers) > 0},
                       key=lambda m: METHOD_ORDER.index(m)
                       if m in METHOD_ORDER else 99)
    methods_s = [m for m in methods_s
                 if len({r.solver for r in solver_runs
                         if r.method == m}) > 1] or \
        sorted({r.method for r in solver_runs})
    metric_defs = [("oos_mse", "OOS MSE\n(mean path)"),
                   ("sigma_rel", r"$\hat\sigma$ rel. err"),
                   ("ham_drift", "Ham. drift")]
    solver_hatch = {"heun": None, "euler": "xxx"}
    series = []
    for method in methods_s:
        for solver in solvers:
            rr = [r for r in solver_runs
                  if r.method == method and r.solver == solver]
            if not rr:
                continue
            vals, errs = zip(*[_stats(rr, k)[:2] for k, _ in metric_defs])
            series.append(dict(label=f"{method} / {solver}",
                               color=METHOD_COLORS.get(method, COL_NEUTRAL),
                               hatch=solver_hatch.get(solver),
                               vals=vals, errs=errs))
    if series and len(solvers) > 1:
        _bars(ax_s, [g for _, g in metric_defs], series)
        ax_s.set_title("(a) training solver: heun vs euler", fontsize=7)
        hs = [Patch(facecolor="white", edgecolor="black", linewidth=0.4,
                    hatch=solver_hatch.get(s), label=s) for s in solvers]
        ax_s.legend(handles=hs, loc="upper right", handlelength=1.2)
    else:
        _no_data(ax_s, "no euler-vs-heun pair in suite")
        ax_s.set_title("(a) training solver: heun vs euler", fontsize=7)

    # (b) noise modes, drift-only rollouts (comparable across modes).
    modes = [m for m in ("none", "multiplicative", "additive")
             if any(r.noise == m for r in noise_runs)]
    methods_n = sorted({r.method for r in noise_runs},
                       key=lambda m: METHOD_ORDER.index(m)
                       if m in METHOD_ORDER else 99)
    mode_hatch = {"none": None, "multiplicative": None, "additive": "..."}
    x = np.arange(len(modes), dtype=float)
    drew_n = False
    drawn_methods: list[str] = []
    nser = max(len(methods_n), 1)
    w = 0.8 / nser
    for i, method in enumerate(methods_n):
        pos = x - 0.4 + (i + 0.5) * w
        for j, mode in enumerate(modes):
            rr = [r for r in noise_runs
                  if r.method == method and r.noise == mode]
            mu, sd, n = _stats(rr, "drift_only", "oos_mse")
            if n == 0:
                mu, sd, n = _stats(rr, "oos_mse")
            if math.isfinite(mu):
                ax_n.bar(pos[j], mu, width=w,
                         color=METHOD_COLORS.get(method, COL_NEUTRAL),
                         hatch=mode_hatch.get(mode), edgecolor="black",
                         linewidth=0.4, yerr=sd if math.isfinite(sd) else 0.0,
                         error_kw={"elinewidth": 0.6, "capsize": 1.2})
                drew_n = True
                if method not in drawn_methods:
                    drawn_methods.append(method)
            else:
                ax_n.text(pos[j], 0.02, "x", ha="center", va="bottom",
                          fontsize=6, color=COL_NEUTRAL,
                          transform=ax_n.get_xaxis_transform())
    if drew_n:
        labels = []
        for mode in modes:
            hor = sorted({f"{r.t_train:g}" for r in noise_runs
                          if r.noise == mode})
            labels.append(f"{mode}\n(t={','.join(hor) or '?'})")
        ax_n.set_xticks(x)
        ax_n.set_xticklabels(labels, fontsize=6.5)
        ax_n.set_yscale("log")
        ax_n.grid(axis="y", linewidth=0.3, alpha=0.35)
        ax_n.set_axisbelow(True)
        ax_n.set_ylabel("drift-only OOS MSE (log)")
        ax_n.set_title("(b) true-noise mode", fontsize=7)
        ax_n.set_ylim(top=ax_n.get_ylim()[1] * 3.0)  # legend headroom
        # legend from the union of methods actually drawn (a per-column
        # label would drop methods missing from the first column)
        hs = [Patch(facecolor=METHOD_COLORS.get(m, COL_NEUTRAL),
                    edgecolor="black", linewidth=0.4, label=m)
              for m in sorted(drawn_methods,
                              key=lambda m: METHOD_ORDER.index(m)
                              if m in METHOD_ORDER else 99)]
        ax_n.legend(handles=hs, loc="upper left", handlelength=1.2, ncol=2)
        if "additive" in modes:
            j = modes.index("additive")
            ax_n.annotate(
                f"additive @ t=30: {ADDITIVE_BLOWUP_PCT:g}% of true\n"
                "paths blow up -> trained at t=5",
                xy=(x[j] + 0.42, 0.95), xycoords=("data", "axes fraction"),
                ha="right", va="top", fontsize=5.5, color="#444444",
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="none",
                          pad=0.8))
    else:
        _no_data(ax_n, "no noise-axis runs")
        ax_n.set_title("(b) true-noise mode", fontsize=7)

    seeds = suite.seeds(solver_runs + noise_runs)
    n_paths = _headline_n_paths(solver_runs + noise_runs)
    _footnote(fig, f"solver_dt + noise axes; seeds={seeds}; obs dt=0.1; "
                   f"sigma={HEADLINE_SIGMA:g} where noise is on. (a) "
                   f"mean-path MSE over M={n_paths or '?'} eval MC paths. "
                   "(b) drift-only rollouts, ALL scored vs the noiseless "
                   "ODE; columns still differ in training horizon (t shown "
                   "per tick) so read within, not across, columns. "
                   f"{X_NOTE}.")
    name = "fig_sde_solver_noise" + ("" if variant == "2col" else "_1col")
    _save(fig, out, name, formats)
    return ("Fig 5 (fig_sde_solver_noise): Heun vs Euler-Maruyama training "
            "solver and none/multiplicative/additive true-noise modes; "
            f"additive is restricted to t=5 ({ADDITIVE_BLOWUP_PCT}% path "
            "blow-up by t=30).")


# --------------------------------------------------------------------------
# Figure 6: Hamiltonian drift over time
# --------------------------------------------------------------------------
def fig_hamiltonian(suite: Suite, out: Path, formats: list[str],
                    variant: str) -> str | None:
    del variant  # single-column only
    runs = suite.where(axis="headline")
    curves: list[tuple[Run, np.ndarray, np.ndarray]] = []
    true_curve: tuple[np.ndarray, np.ndarray] | None = None
    for r in sorted(runs, key=lambda r: (r.framework != "sde",
                    METHOD_ORDER.index(r.method)
                    if r.method in METHOD_ORDER else 99, r.seed)):
        if any(c[0].method == r.method and c[0].framework == r.framework
               for c in curves):
            continue  # one seed per (framework, method) line
        a = r.npz()
        if a is None or "ts" not in a or "ic0_ham_rel_model" not in a:
            continue
        curves.append((r, a["ts"], a["ic0_ham_rel_model"]))
        if true_curve is None and "ic0_ham_rel_true" in a:
            true_curve = (a["ts"], a["ic0_ham_rel_true"])
    if not curves:
        print("[skip] fig_sde_hamiltonian: no ham_rel arrays in npz")
        return None

    fig, ax = plt.subplots(figsize=(FIG_1COL, 3.3))
    if true_curve is not None:
        ax.plot(true_curve[0], np.maximum(true_curve[1], 1e-12),
                color=COL_TRUE, linewidth=1.6, alpha=0.9,
                label="true SDE ensemble")
    for r, ts, ham in curves:
        style = "--" if r.framework == "torch" else "-"
        ax.plot(ts, np.maximum(ham, 1e-12),
                color=METHOD_COLORS.get(r.method, COL_NEUTRAL),
                linestyle=style, linewidth=0.9, alpha=0.9,
                label=_method_label(r.method, r.framework))
    ax.axhline(HAM_FLOOR, color=COL_ODE, linewidth=0.8, linestyle=":")
    _ann(ax, 0.03, HAM_FLOOR * 1.25,
         rf"$O(\sigma)$ stochastic floor ({HAM_FLOOR}, $\sigma$=0.05)",
         transform=ax.get_yaxis_transform())
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-4)
    ax.set_xlabel("time $t$")
    ax.set_ylabel(r"$|H(z_t)-H(z_0)|\,/\,|H(z_0)|$")
    ax.margins(x=0)
    sig = _headline_sigma([c[0] for c in curves
                           if c[0].framework == "sde"])
    sig_txt = f"{sig:g}" if isinstance(sig, float) else str(sig)
    curve_seeds = sorted({c[0].seed for c in curves})
    h, lbl = ax.get_legend_handles_labels()
    _legend_footnote(
        fig, handles=h, labels=lbl, ncol=3, fontsize=6, handlelength=1.5,
        columnspacing=0.9,
        footnote="Relative Hamiltonian drift, IC (0.1,0.1); one seed per "
                 f"curve (seeds={curve_seeds}); SDE curves = ensemble mean "
                 "over MC paths (solid), torch ODE dashed; "
                 f"sigma={sig_txt}. Curves at or below the plotted true-SDE "
                 "ensemble are indistinguishable from stochastic wander; "
                 "the dotted line is the scalar ham_drift metric floor "
                 f"({HAM_FLOOR} at sigma=0.05), not a pointwise bound.")
    _save(fig, out, "fig_sde_hamiltonian", formats)
    return ("Fig 6 (fig_sde_hamiltonian): relative Hamiltonian drift over "
            "time on the hard OOS IC with the verified O(sigma) stochastic "
            f"floor ({HAM_FLOOR}) - values at the floor are noise, not "
            "model error.")


FIGS: dict[str, Any] = {
    "1": ("fig_sde_headline", fig_headline, ("2col", "1col")),
    "2": ("fig_sde_sigma_recovery", fig_sigma_recovery, ("2col", "1col")),
    "3": ("fig_sde_fanchart", fig_fanchart, ("2col", "1col")),
    "4": ("fig_sde_loss_ablation", fig_loss_ablation, ("2col", "1col")),
    "5": ("fig_sde_solver_noise", fig_solver_noise, ("2col", "1col")),
    "6": ("fig_sde_hamiltonian", fig_hamiltonian, ("1col",)),
}


# --------------------------------------------------------------------------
# Synthetic suite generation (schema-conformant, seeded, no torch/jax)
# --------------------------------------------------------------------------
_LV = dict(alpha=1.5, beta=1.0, gamma=3.0, delta=1.0)


def _lv_f(z: np.ndarray, pert: np.ndarray | None = None) -> np.ndarray:
    a, b, g, d = _LV["alpha"], _LV["beta"], _LV["gamma"], _LV["delta"]
    if pert is not None:
        a, b, g, d = a * (1 + pert[0]), b * (1 + pert[1]), \
            g * (1 + pert[2]), d * (1 + pert[3])
    x, y = z[..., 0], z[..., 1]
    return np.stack([a * x - b * x * y, d * x * y - g * y], axis=-1)


def _lv_ham(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, 1e-6, None)
    x, y = zc[..., 0], zc[..., 1]
    return (_LV["delta"] * x - _LV["gamma"] * np.log(x)
            + _LV["beta"] * y - _LV["alpha"] * np.log(y))


def _rk4(z0: np.ndarray, ts: np.ndarray, pert: np.ndarray | None = None,
         substeps: int = 4) -> np.ndarray:
    out = np.empty((len(ts),) + z0.shape, dtype=np.float64)
    z = z0.astype(np.float64).copy()
    out[0] = z
    for i in range(1, len(ts)):
        h = (ts[i] - ts[i - 1]) / substeps
        for _ in range(substeps):
            k1 = _lv_f(z, pert)
            k2 = _lv_f(z + 0.5 * h * k1, pert)
            k3 = _lv_f(z + 0.5 * h * k2, pert)
            k4 = _lv_f(z + h * k3, pert)
            z = z + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            z = np.clip(z, 1e-8, None)
        out[i] = z
    return out


def _em_ensemble(z0: np.ndarray, ts: np.ndarray, sigma: float, mode: str,
                 n_paths: int, rng: np.random.Generator,
                 pert: np.ndarray | None = None,
                 substeps: int = 10) -> np.ndarray:
    """Euler-Maruyama ensemble, shape (n_paths, T, d)."""
    z = np.tile(z0.astype(np.float64), (n_paths, 1))
    out = np.empty((n_paths, len(ts), z0.shape[-1]))
    out[:, 0] = z
    for i in range(1, len(ts)):
        h = (ts[i] - ts[i - 1]) / substeps
        sqh = math.sqrt(h)
        for _ in range(substeps):
            g = sigma * np.abs(z) if mode == "multiplicative" \
                else sigma * np.ones_like(z)
            z = z + h * _lv_f(z, pert) + sqh * g * rng.standard_normal(
                z.shape)
            z = np.clip(z, 1e-8, None)
        out[:, i] = z
    return out


# method -> (drift error scale, extra sigma error) used for plausible fakes
_SYN_QUALITY = {
    "NN": (0.050, 0.30), "PINN": (0.022, 0.15), "MIC": (0.014, 0.10),
    "MPINODE": (0.006, 0.04), "Structured": (0.002, 0.0),
}
_SYN_ICS = {"ic0_": np.array([0.1, 0.1]), "ic1_": np.array([5.0, 2.0])}


def _synthetic_run(root: Path, *, axis: str, framework: str, method: str,
                   noise: str, sigma: float, loss: str, solver: str,
                   obs_dt: float, t_train: float, t_eval: float, seed: int,
                   n_paths: int, drop_npz: bool = False) -> dict:
    run_id = (f"{framework}-{method}-{noise}-{loss}-{solver}-dt{obs_dt:g}-"
              f"sig{sigma:g}-s{seed}")
    run_dir = root / axis / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(run_id.encode()))
    err, sig_err = _SYN_QUALITY.get(method, (0.05, 0.3))
    if framework == "sde" and loss == "mse":
        sig_err = 8.0        # pathwise MSE cannot identify the diffusion
    if solver == "euler":
        err, sig_err = err * 1.6, sig_err + 0.15
    pert = rng.normal(0.0, err, size=4)
    em_bias = np.interp(obs_dt, sorted(SIGMA_BIAS_REF),
                        [SIGMA_BIAS_REF[k] for k in sorted(SIGMA_BIAS_REF)])
    sigma_model = sigma * (1.0 + em_bias) * (1.0 + rng.normal(0, 0.02)) \
        * (1.0 + rng.uniform(0.5, 1.5) * sig_err)

    ts = np.arange(0.0, t_eval + obs_dt / 2, obs_dt, dtype=np.float64)
    train_mask = ts <= t_train + 1e-9
    arrays: dict[str, np.ndarray] = {"ts": ts.astype(np.float32)}
    stats: dict[str, list[float]] = {k: [] for k in
                                     ("oos", "long", "d_oos", "d_long",
                                      "pstd")}
    ham_scalar = ham_scalar_d = math.nan
    for prefix, z0 in _SYN_ICS.items():
        ode = _rk4(z0, ts)
        arrays[prefix + "ode_ref"] = ode.astype(np.float32)
        if noise != "none":
            true_ens = _em_ensemble(z0, ts, sigma, noise, n_paths, rng)
            ref = true_ens.mean(axis=0)
            arrays[prefix + "true_q05"] = np.quantile(
                true_ens, 0.05, axis=0).astype(np.float32)
            arrays[prefix + "true_q95"] = np.quantile(
                true_ens, 0.95, axis=0).astype(np.float32)
        else:
            true_ens = None
            ref = ode
        arrays[prefix + "ref_mean"] = ref.astype(np.float32)
        drift_traj = _rk4(z0, ts, pert)
        if framework == "sde":
            model_ens = _em_ensemble(z0, ts, sigma_model,
                                     noise if noise != "none"
                                     else "multiplicative",
                                     n_paths, rng, pert)
            mm = model_ens.mean(axis=0)
            arrays[prefix + "model_mean"] = mm.astype(np.float32)
            arrays[prefix + "model_q05"] = np.quantile(
                model_ens, 0.05, axis=0).astype(np.float32)
            arrays[prefix + "model_q95"] = np.quantile(
                model_ens, 0.95, axis=0).astype(np.float32)
            arrays[prefix + "model_paths"] = model_ens[
                :min(8, n_paths)].astype(np.float32)
            stats["pstd"].append(float(model_ens.std(axis=0).mean()))
            ham_paths = model_ens
        else:
            mm = drift_traj
            arrays[prefix + "model_mean"] = mm.astype(np.float32)
            ham_paths = drift_traj[None]
        h0 = _lv_ham(ref[0])
        ham_rel = (np.abs(_lv_ham(ham_paths) - h0)
                   / (abs(h0) + 1e-12)).mean(axis=0)
        arrays[prefix + "ham_rel_model"] = ham_rel.astype(np.float32)
        if true_ens is not None:
            arrays[prefix + "ham_rel_true"] = (
                np.abs(_lv_ham(true_ens) - h0) / (abs(h0) + 1e-12)
            ).mean(axis=0).astype(np.float32)
        stats["oos"].append(float(((mm - ref)[train_mask] ** 2).mean()))
        stats["long"].append(float(((mm - ref) ** 2).mean()))
        # drift-only metrics score vs the noiseless ODE (suite semantics:
        # run_full_experiment_grid evaluates drift_only with sde_true_noise="none")
        stats["d_oos"].append(
            float(((drift_traj - ode)[train_mask] ** 2).mean()))
        stats["d_long"].append(float(((drift_traj - ode) ** 2).mean()))
        if prefix == "ic0_":
            third = len(ts) // 3
            ham_scalar = float(ham_rel[-third:].mean())
            ham_rel_d = (np.abs(_lv_ham(drift_traj) - h0)
                         / (abs(h0) + 1e-12))
            ham_scalar_d = float(ham_rel_d[-third:].mean())
    if framework == "sde" and noise != "none":
        pts = arrays["ic1_ref_mean"][rng.choice(len(ts), size=64)]
        g_true = (sigma * np.abs(pts) if noise == "multiplicative"
                  else sigma * np.ones_like(pts))
        g_model = sigma_model / sigma * g_true \
            * (1.0 + rng.normal(0, 0.02, size=pts.shape))
        arrays["sigma_states"] = pts.astype(np.float32)
        arrays["g_true"] = g_true.astype(np.float32)
        arrays["g_model"] = g_model.astype(np.float32)
        sigma_rel = float((np.abs(g_model - g_true).sum(-1)
                           / (np.abs(g_true).sum(-1) + 1e-12)).mean())
        sigma_mae = float(np.abs(g_model - g_true).mean())
    else:
        sigma_rel = sigma_mae = None
    if not drop_npz:
        np.savez_compressed(run_dir / "eval_arrays.npz", **arrays)

    oos, long_ = float(np.mean(stats["oos"])), float(np.mean(stats["long"]))
    base = {"in_mse": oos * 0.4, "oos_mse": oos, "long_mse": long_,
            "ham_drift": ham_scalar, "sigma_rel": sigma_rel,
            "sigma_mae": sigma_mae,
            "path_std": (float(np.mean(stats["pstd"]))
                         if stats["pstd"] else 0.0)}
    n_epochs = 300
    metrics: dict[str, Any]
    if framework == "sde":
        d_oos = float(np.mean(stats["d_oos"]))
        metrics = dict(base)
        metrics["drift_only"] = {
            "in_mse": d_oos * 0.4, "oos_mse": d_oos,
            "long_mse": float(np.mean(stats["d_long"])),
            "ham_drift": ham_scalar_d, "sigma_rel": sigma_rel,
            "sigma_mae": sigma_mae, "path_std": 0.0}
    else:
        d_oos = float(np.mean(stats["d_oos"]))
        metrics = {"in_mse": base["in_mse"], "oos_mse": oos,
                   "long_mse": long_, "ham_drift": ham_scalar}
        if method != "Structured":
            metrics["sde_eval"] = {
                "in_mse": d_oos * 0.4, "oos_mse": d_oos,
                "long_mse": float(np.mean(stats["d_long"])),
                "ham_drift": ham_scalar_d, "sigma_rel": None,
                "sigma_mae": None, "path_std": 0.0}
    metrics.update(wall_time_s=float(rng.uniform(60, 900)),
                   n_epochs_run=n_epochs,
                   best_epoch=int(rng.integers(n_epochs // 2, n_epochs)),
                   best_val=oos * 0.9)
    with open(run_dir / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(run_dir / "config.json", "w") as fh:
        json.dump({"sde_n_paths": n_paths, "t_train": t_train,
                   "t_eval": t_eval, "dt": obs_dt, "seed": seed,
                   "sde_true_sigma": sigma, "framework": framework,
                   "method": method, "axis": axis,
                   "overrides": {"sde_true_noise": noise}}, fh, indent=2)
    ep = np.arange(n_epochs)
    start = oos * rng.uniform(150, 400)
    val = (oos * 0.95 + (start - oos) * np.exp(-ep / rng.uniform(30, 60))
           * (1 + 0.15 * rng.standard_normal(n_epochs) ** 2))
    total = val * rng.uniform(0.8, 1.2)
    if loss == "em_nll":
        total = total - 0.6 * total.min()  # NLL can go negative
    with open(run_dir / "history.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["epoch", "total", "data", "phys", "cont", "val_mse",
                     "lr"])
        for i in range(n_epochs):
            wr.writerow([i, f"{total[i]:.6g}", f"{val[i] * 0.7:.6g}",
                         f"{val[i] * 0.2:.6g}", f"{val[i] * 0.1:.6g}",
                         f"{val[i]:.6g}", f"{3e-3:.3g}"])
    return {"run_id": run_id, "axis": axis, "framework": framework,
            "method": method, "noise": noise, "sigma": sigma, "loss": loss,
            "solver": solver, "obs_dt": obs_dt, "t_train": t_train,
            "seed": seed, "status": "done",
            "wall_time_s": metrics["wall_time_s"],
            "log_dir": f"{axis}/{run_id}"}


def make_synthetic_suite(root: Path) -> None:
    print(f"generating synthetic suite under {root}")
    root.mkdir(parents=True, exist_ok=True)
    n_paths = 64
    entries: list[dict] = []
    aggregate: dict[str, dict] = {}

    def add(**kw: Any) -> None:
        kw.setdefault("n_paths", n_paths)
        entry = _synthetic_run(root, **kw)
        entries.append(entry)
        aggregate[entry["run_id"]] = _load_json(
            root / entry["log_dir"] / "metrics.json") or {}

    seeds = [42, 43, 44]
    sde_kw = dict(noise="multiplicative", sigma=0.05, loss="em_nll",
                  solver="heun", obs_dt=0.1, t_train=30.0, t_eval=60.0)
    for seed in seeds:
        for m in ("NN", "PINN", "MIC", "MPINODE"):
            add(axis="headline", framework="sde", method=m, seed=seed,
                **sde_kw)
        for m in METHOD_ORDER:
            add(axis="headline", framework="torch", method=m, noise="none",
                sigma=0.0, loss="mse", solver="dopri5", obs_dt=0.1,
                t_train=30.0, t_eval=60.0, seed=seed)
    for m in ("MPINODE", "NN"):
        add(axis="noise", framework="sde", method=m, noise="none", sigma=0.0,
            loss="em_nll", solver="heun", obs_dt=0.1, t_train=30.0,
            t_eval=60.0, seed=42)
        add(axis="noise", framework="sde", method=m, noise="additive",
            sigma=0.05, loss="em_nll", solver="heun", obs_dt=0.1,
            t_train=5.0, t_eval=5.0, seed=42)
        add(axis="loss", framework="sde", method=m, seed=42,
            **{**sde_kw, "loss": "mse"},
            drop_npz=(m == "NN"))  # exercise the missing-npz path
        add(axis="solver_dt", framework="sde", method=m, seed=42,
            **{**sde_kw, "solver": "euler"})
        for dt in (0.2, 0.05, 0.025):
            add(axis="solver_dt", framework="sde", method=m, seed=42,
                **{**sde_kw, "obs_dt": dt})
    add(axis="solver_dt", framework="sde", method="MPINODE", seed=42,
        **{**sde_kw, "solver": "euler", "loss": "mse"})
    # one failed run to exercise robustness
    entries.append({"run_id": "sde-PINN-additive-em_nll-heun-dt0.1-sig0.05-"
                              "s42", "axis": "noise", "framework": "sde",
                    "method": "PINN", "noise": "additive", "sigma": 0.05,
                    "loss": "em_nll", "solver": "heun", "obs_dt": 0.1,
                    "t_train": 5.0, "seed": 42, "status": "failed",
                    "wall_time_s": 12.0,
                    "log_dir": "noise/sde-PINN-additive-em_nll-heun-dt0.1-"
                               "sig0.05-s42"})
    manifest = {"suite": "sde_suite", "budget": "synthetic",
                "created": "1970-01-01T00:00:00Z", "git_sha": "synthetic",
                "contract_version": 1, "experiments": entries}
    with open(root / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    with open(root / "aggregate.json", "w") as fh:
        json.dump(aggregate, fh, indent=2)
    print(f"synthetic suite: {len(entries)} manifest entries")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _parse_figs(tokens: list[str]) -> list[str]:
    alias = {"headline": "1", "sigma": "2", "sigma_recovery": "2",
             "fanchart": "3", "loss": "4", "loss_ablation": "4",
             "solver": "5", "solver_noise": "5", "hamiltonian": "6",
             "ham": "6"}
    keys = []
    for tok in tokens:
        t = tok.lower().removeprefix("fig_sde_")
        key = alias.get(t, t)
        if key not in FIGS:
            raise SystemExit(f"unknown figure '{tok}' (use 1-6 or names "
                             f"like headline/fanchart)")
        keys.append(key)
    return keys


def main(argv: list[str] | None = None) -> int:
    global HEAD_DT
    default_syn = Path(
        "/private/tmp/claude-501/-Users-ammarnagri-Documents-GitHub-"
        "MPINeuralODE/50713acc-774c-4dc9-b241-2827694e7f7e/scratchpad/"
        "synthetic_suite")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("suite_dir", nargs="?", type=Path,
                   help="suite directory (e.g. runs/sde_suite_reduced); "
                        "optional with --synthetic")
    p.add_argument("--out", type=Path, default=None,
                   help="output dir (default plots/sde/<budget>)")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"],
                   choices=["pdf", "png", "svg"])
    p.add_argument("--synthetic", action="store_true",
                   help="generate a schema-conformant fake suite and render "
                        "all figures from it")
    p.add_argument("--figs", nargs="+", default=None,
                   help="subset of figures: 1-6 or names (headline, sigma, "
                        "fanchart, loss, solver, hamiltonian)")
    p.add_argument("--head-dt", type=float, default=HEAD_DT,
                   choices=sorted(SIGMA_BIAS_REF),
                   help="observation dt for the per-method sigma_rel bars "
                        "(default 0.1 = artefact story; 0.025 = bias +1%%, "
                        "the de-confounded drift-leakage split)")
    args = p.parse_args(argv)
    HEAD_DT = args.head_dt

    if args.synthetic:
        suite_dir = args.suite_dir or default_syn
        make_synthetic_suite(suite_dir)
    elif args.suite_dir is None:
        p.error("suite_dir is required unless --synthetic is given")
    else:
        suite_dir = args.suite_dir
    if not suite_dir.is_dir():
        raise SystemExit(f"suite dir not found: {suite_dir}")

    _setup_style()
    suite = load_suite(suite_dir)
    out = args.out or (_REPO_ROOT / "plots" / "sde" / suite.budget)
    out.mkdir(parents=True, exist_ok=True)
    keys = _parse_figs(args.figs) if args.figs else sorted(FIGS)

    captions: list[str] = []
    for key in keys:
        name, fn, variants = FIGS[key]
        caption = None
        for variant in variants:
            try:
                cap = fn(suite, out, args.formats, variant)
                caption = caption or cap
            except Exception as exc:  # one bad figure never kills the rest
                import traceback
                print(f"[error] {name} ({variant}): {exc}")
                traceback.print_exc()
        if caption:
            captions.append(caption)
            print(f"  caption: {caption}")

    if captions:
        cap_path = out / "captions.md"
        merged: dict[str, str] = {}
        if cap_path.is_file():  # keep captions of figures not re-rendered
            for line in cap_path.read_text().splitlines():
                m = re.match(r"- (Fig (\d+) .*)$", line)
                if m:
                    merged[m.group(2)] = m.group(1)
        for cap in captions:
            m = re.match(r"Fig (\d+) ", cap)
            merged[m.group(1) if m else cap[:12]] = cap
        with open(cap_path, "w") as fh:
            fh.write(f"# SDE suite figures ({suite.budget})\n\n")
            for key in sorted(merged):
                fh.write(f"- {merged[key]}\n")
        print(f"wrote {cap_path}")
    print(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
