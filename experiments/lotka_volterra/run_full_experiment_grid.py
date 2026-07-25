#!/usr/bin/env python3
"""Stochastic-vs-deterministic benchmark suite driver (suite contract v1).

Trains and evaluates the neural SDE methods (pure-torch pipeline in
``mpinode_sde``) side by side with the deterministic torch baselines
along four axes:

  headline   A: 4 SDE methods (multiplicative sigma=0.05, em_nll, heun,
                obs dt=0.1) + the 5 torch methods on the clean benchmark.
  noise      B: noise-mode ablation (none / multiplicative / additive with a
                short t_train=5 horizon — additive blows up positivity at 30).
  loss       C: em_nll vs pathwise mse.
  solver_dt  D: heun vs euler, plus the observation-dt sweep for sigma
                recovery (the EM pseudo-NLL sigma bias is a dt artefact:
                +250%/+52%/+8%/+1% at obs dt 0.2/0.1/0.05/0.025).

Three budgets (--budget smoke|reduced|full) control epochs, seeds, eval
Monte-Carlo paths, and the grid extent; see _BUDGETS/build_grid. Every run
writes config.json, metrics.json, history.csv, a checkpoint (best.pth) and
eval_arrays.npz under <logs-dir>/<axis>/<run_id>/; the suite maintains
manifest.json, aggregate.json, env.json and suite.log at the root.
Runs are try/except-guarded (failures are recorded and the suite continues)
and resumable via --skip-existing (default on).

Both the SDE and the deterministic baselines run on pure torch (base package),
so ``--device auto|cpu|cuda|mps`` is honoured by every run.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mpinode_core import Config, LotkaVolterra, resolve_device  # noqa: E402
from mpinode import evaluate, train  # noqa: E402
from mpinode.evaluation import _integrate as _torch_integrate  # noqa: E402

# The SDE pipeline is now pure torch (no jax extra); it is always importable
# alongside the base package.
from mpinode_sde.evaluation import _ROLE_STRIDE  # noqa: E402
from mpinode_sde.evaluation import _sde_ensemble as _lib_sde_ensemble  # noqa: E402
from mpinode_sde import (  # noqa: E402
    METHODS_SDE,
    DiffusionHead,
    LotkaVolterraJax,
    SDEField,
    drift_from_torch,
    evaluate_sde,
    integrate_ode,
    make_true_sde,
    train_sde,
)

CONTRACT_VERSION = 1
AXES = ("headline", "noise", "loss", "solver_dt")
METHODS_TORCH = ("NN", "PINN", "MIC", "MPINODE", "Structured")
_ALL_METHODS = tuple(dict.fromkeys(METHODS_TORCH + tuple(METHODS_SDE)))

# Two representative OOS ICs for eval_arrays.npz (contract): ic0 = hard OOS
# corner (matches the verified Hamiltonian-floor numbers), ic1 = medium orbit.
REPR_ICS = ((0.1, 0.1), (5.0, 2.0))

# Additive true noise blows up positivity over t_train=30 (5.25% of paths at
# t=30, 0% at t=5) — additive runs use a short horizon per the contract.
ADDITIVE_T_TRAIN = 5.0

HEADLINE_SIGMA = 0.05  # headline true diffusion magnitude (multiplicative)


# --------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------

def _fmt(x: float) -> str:
    """Float -> run_id token: 0.1 -> '0.1', 0.0 -> '0.0', 0.025 -> '0.025'."""
    return repr(float(x))


@dataclass(frozen=True)
class RunSpec:
    axis: str
    framework: str        # "sde" | "torch"
    method: str
    noise: str            # sde_true_noise for sde; "none" for torch
    sigma: float          # sde_true_sigma; 0.0 for torch / noise=none
    loss: str             # sde_loss for sde; "mse" tag for torch
    solver: str           # sde_solver for sde; "dopri5" tag for torch
    obs_dt: float         # observation grid step (cfg.dt)
    t_train: float
    seed: int

    @property
    def run_id(self) -> str:
        return (f"{self.framework}-{self.method}-{self.noise}-{self.loss}-"
                f"{self.solver}-dt{_fmt(self.obs_dt)}-sig{_fmt(self.sigma)}-"
                f"s{self.seed}")

    @property
    def log_dir(self) -> str:
        return f"{self.axis}/{self.run_id}"


@dataclass(frozen=True)
class Budget:
    name: str
    sde_epochs: int | None    # None = library default (cfg.n_epochs)
    torch_epochs: int | None
    seeds: tuple[int, ...]
    n_paths: int              # eval Monte-Carlo paths (cfg.sde_n_paths)


# Epoch choices:
#   smoke   — 3/3, plumbing only, must finish < 3 min end to end.
#   reduced — library default is 3000 epochs per method; the reduced grid is
#             10 SDE + 5 torch runs and must fit <= 45 min total on an
#             M-series laptop (all torch). Smoke-scale timings extrapolate a
#             full-size SDE epoch to ~0.2-0.5 s (MIC rollouts, t=30 at
#             sde_dt=0.01) and a torch epoch to ~0.3-0.5 s on MPS, so
#             300 SDE epochs (~1.5-2.5 min x 10 runs) + 500 torch epochs
#             (~2.5-4 min x 5 runs) lands inside the envelope. The cosine LR
#             schedule's decay_steps follows n_epochs, so shortened runs still
#             anneal fully.
#   full    — library defaults (do not override n_epochs).
_BUDGETS = {
    "smoke": Budget("smoke", 3, 3, (42,), 8),
    "reduced": Budget("reduced", 300, 500, (42,), 64),
    "full": Budget("full", None, None, (42, 43, 44), 256),
    # poster — full grid EXTENT (all four axes, 3 seeds, all-method dt sweep)
    # at a fixed, honest result-at-budget epoch count, sized so the slowest
    # single run (MPINODE at obs dt=0.025, measured 24.2 s/epoch on a server
    # CPU core) finishes inside a ~2 h wall-clock window when the whole grid
    # is sharded across cores. The cosine schedule's decay_steps follows
    # n_epochs, so shortened runs still anneal fully.
    "poster": Budget("poster", 250, 400, (42, 43, 44), 64),
    # poster1k — headline-axis rerun at 4x the poster budget. At 250 epochs the
    # sigma split reproduces in *order* (physics below drift-only) but not with
    # separation: MPINODE 0.884 +- 0.131 overlaps NN 0.976 +- 0.014 within 1
    # sigma, and the deterministic panel has not converged (the Structured
    # oracle comes last). Every reference number in this repo is at 3000
    # epochs; 1000 is the most that fits a ~4 h window on a 13.6-core box.
    "poster1k": Budget("poster1k", 1000, 1000, (42, 43, 44), 64),
}


def _sde_spec(axis: str, method: str, seed: int, *, noise: str = "multiplicative",
              sigma: float = HEADLINE_SIGMA, loss: str = "em_nll",
              solver: str = "heun", obs_dt: float = 0.1,
              t_train: float = 30.0) -> RunSpec:
    if noise == "none":
        sigma = 0.0
    return RunSpec(axis, "sde", method, noise, sigma, loss, solver,
                   obs_dt, t_train, seed)


def _torch_spec(axis: str, method: str, seed: int, *,
                t_train: float = 30.0) -> RunSpec:
    return RunSpec(axis, "torch", method, "none", 0.0, "mse", "dopri5",
                   0.1, t_train, seed)


def build_grid(budget: Budget) -> list[RunSpec]:
    """Deterministic experiment grid; duplicates (by run_id) keep the first
    occurrence, so e.g. the solver_dt sweep's dt=0.1 point is served by the
    headline run."""
    specs: list[RunSpec] = []
    if budget.name == "smoke":
        # One SDE method + one torch method on the headline axis, one run per
        # remaining axis; shrunken horizon (t=3) so the whole suite is fast.
        # The noise-axis pick is additive (not none) so the smoke cell exercises
        # a genuine true-SDE target path; the none cell is still covered by
        # reduced/full.
        t = 3.0
        for seed in budget.seeds:
            specs += [
                _sde_spec("headline", "MPINODE", seed, t_train=t),
                _torch_spec("headline", "NN", seed, t_train=t),
                _sde_spec("noise", "MPINODE", seed, noise="additive",
                          t_train=t),
                _sde_spec("loss", "MPINODE", seed, loss="mse", t_train=t),
                _sde_spec("solver_dt", "MPINODE", seed, solver="euler",
                          t_train=t),
            ]
    else:
        full = budget.name in ("full", "poster")
        control = ("MPINODE", "NN") if full else ("MPINODE",)
        dts = (0.2, 0.1, 0.05, 0.025) if full else (0.05, 0.025)
        # All four SDE methods on the full dt sweep: at obs dt=0.025 the shared
        # EM discretisation bias is +1% (vs +52% at dt=0.1), so the residual
        # sigma_rel spread is drift-error leakage (delta_f^2 * dt) rather than
        # the common floor — the de-confounded headline sigma split, per method.
        dt_methods = tuple(METHODS_SDE) if full else ("MPINODE",)
        for seed in budget.seeds:
            # A: headline
            for m in METHODS_SDE:
                specs.append(_sde_spec("headline", m, seed))
            for m in METHODS_TORCH:
                specs.append(_torch_spec("headline", m, seed))
            # B: noise-mode ablation (+ sigma sweep on full)
            for m in control:
                specs.append(_sde_spec("noise", m, seed, noise="none"))
                specs.append(_sde_spec("noise", m, seed, noise="additive",
                                       t_train=ADDITIVE_T_TRAIN))
            if full:
                for sig in (0.02, 0.05, 0.1):
                    specs.append(_sde_spec("noise", "MPINODE", seed,
                                           sigma=sig))
            # C: loss ablation
            for m in control:
                specs.append(_sde_spec("loss", m, seed, loss="mse"))
            # D: solver + obs-dt sweep
            for m in control:
                specs.append(_sde_spec("solver_dt", m, seed, solver="euler"))
            for m in dt_methods:
                for dt in dts:
                    specs.append(_sde_spec("solver_dt", m, seed, obs_dt=dt))
            if full:
                specs.append(_sde_spec("solver_dt", "MPINODE", seed,
                                       solver="euler", loss="mse"))
    seen: set[str] = set()
    out: list[RunSpec] = []
    for s in specs:
        if s.run_id not in seen:
            seen.add(s.run_id)
            out.append(s)
    return out


# --------------------------------------------------------------------------
# per-run config
# --------------------------------------------------------------------------

def make_cfg(spec: RunSpec, budget: Budget) -> tuple[Config, dict]:
    """Config for one run + the dict of fields overridden vs Config()."""
    base = Config()
    ov: dict = {
        "seed": spec.seed,
        "dt": spec.obs_dt,
        "t_train": spec.t_train,
        "t_eval": spec.t_train,
        "sde_n_paths": budget.n_paths,   # eval MC paths (also the bridge eval)
    }
    if spec.framework == "sde":
        ov.update(
            sde_true_noise=spec.noise,
            sde_true_sigma=spec.sigma if spec.noise != "none"
            else base.sde_true_sigma,
            sde_loss=spec.loss,
            sde_solver=spec.solver,
            # solver step stays <= obs_dt / 5 (contract, sigma-bias sweep)
            sde_dt=min(base.sde_dt, spec.obs_dt / 5.0),
        )
        if budget.sde_epochs is not None:
            ov["n_epochs"] = {m: budget.sde_epochs for m in METHODS_TORCH}
    else:
        if budget.torch_epochs is not None:
            ov["n_epochs"] = {m: budget.torch_epochs for m in METHODS_TORCH}
    if budget.name == "smoke":
        # plumbing-only run: tiny nets/batches and loose eval tolerances keep
        # it under the 3-min cap (a 3-epoch random drift makes tight adaptive
        # dopri5 crawl, and only the schemas matter here, not the numbers)
        ov.update(hidden=32, layers=3, sde_hidden=16, batch_size=8,
                  batch_size_mic=16, mic_num_segments=2, n_val=8,
                  n_phys_sample=16, rtol_eval=1e-4, atol_eval=1e-6)
        if spec.framework == "sde":
            ov["sde_dt"] = min(0.02, spec.obs_dt / 5.0)
    return replace(base, **ov), ov


# --------------------------------------------------------------------------
# json / logging helpers
# --------------------------------------------------------------------------

def _json_safe(obj):
    """Recursively convert to JSON-safe values; non-finite floats -> None."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _write_json(path: Path, obj) -> None:
    with open(path, "w") as f:
        json.dump(_json_safe(obj), f, indent=2)


class SuiteLog:
    """Timestamped prints mirrored to <root>/suite.log."""

    def __init__(self, path: Path | None):
        self.path = path

    def __call__(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if self.path is not None:
            with open(self.path, "a") as f:
                f.write(line + "\n")


class _Fork:
    """Write-through to two streams (console + file)."""

    def __init__(self, a, b):
        self._a, self._b = a, b

    def write(self, s):
        self._a.write(s)
        self._b.write(s)
        return len(s)

    def flush(self):
        self._a.flush()
        self._b.flush()


class _Tee:
    """Mirror everything printed inside the block (the trainer's own per-decile
    stdout/stderr, tracebacks, warnings) into ``path`` while still echoing to
    the console. Nothing the run prints is lost."""

    def __init__(self, path: Path):
        self.path = path
        self._f = None
        self._out = None
        self._err = None

    def __enter__(self):
        self._f = open(self.path, "a", buffering=1)
        self._out, self._err = sys.stdout, sys.stderr
        sys.stdout = _Fork(self._out, self._f)
        sys.stderr = _Fork(self._err, self._f)
        return self

    def __exit__(self, *exc):
        sys.stdout, sys.stderr = self._out, self._err
        self._f.close()
        return False


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


def _write_env(root: Path, device: torch.device) -> None:
    env = {
        "git_sha": _git_sha(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "versions": {p: _pkg_version(p) for p in ("torch", "numpy")},
        "torch_device": str(device),
        "cpu_count": os.cpu_count(),
    }
    _write_json(root / "env.json", env)


def _write_history_csv(run_dir: Path, hist: dict) -> None:
    cols = [("epoch", "ep"), ("total", "total"), ("data", "data"),
            ("phys", "phys"), ("cont", "cont"), ("val_mse", "val_mse"),
            ("lr", "lr")]
    present = [(h, k) for h, k in cols if isinstance(hist.get(k), list)]
    n = len(hist.get("ep", []))
    with open(run_dir / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([h for h, _ in present])
        for i in range(n):
            w.writerow([hist[k][i] if i < len(hist[k]) else ""
                        for _, k in present])


def _hist_summary(hist: dict) -> dict:
    eps = hist.get("ep") or []
    vals = hist.get("val_mse") or []
    out = {"n_epochs_run": len(eps), "best_epoch": None, "best_val": None}
    finite = [(float(v), e) for e, v in zip(eps, vals)
              if isinstance(v, (int, float)) and math.isfinite(v)]
    if finite:
        best_val, best_epoch = min(finite)
        out["best_epoch"] = int(best_epoch)
        out["best_val"] = best_val
    return out


# --------------------------------------------------------------------------
# eval_arrays.npz (shared writer + per-framework collectors)
# --------------------------------------------------------------------------

def write_eval_arrays(path: Path, ts: np.ndarray,
                      blocks: dict[str, dict[str, np.ndarray]],
                      sigma_block: dict[str, np.ndarray] | None = None) -> None:
    """Shared npz writer: ``ts`` once, prefixed per-IC arrays, optional
    sigma-recovery arrays; missing entries are simply absent (contract)."""
    arrays: dict[str, np.ndarray] = {"ts": np.asarray(ts, np.float32)}
    for prefix, arrs in blocks.items():
        for name, val in arrs.items():
            if val is not None:
                arrays[prefix + name] = np.asarray(val, np.float32)
    if sigma_block is not None:
        for name, val in sigma_block.items():
            arrays[name] = np.asarray(val, np.float32)
    np.savez_compressed(path, **arrays)


def _ham_rel(h_paths: np.ndarray, h0: float) -> np.ndarray:
    """(P, T) Hamiltonian values -> (T,) ensemble-mean relative drift."""
    rel = np.abs(h_paths - h0) / (abs(h0) + 1e-12)
    return rel.mean(axis=0)


@torch.no_grad()
def _sde_ensemble(field, z0, ts, base_seed, n_paths, cfg):
    """(n_paths, T, B, d) numpy: n_paths independent Brownian realisations.

    Delegates to the library's *batched* ensemble, which stacks the paths into
    the batch dim so ONE ``integrate_sde`` over ``n_paths * B`` rows replaces
    ``n_paths`` sequential rollouts. The old local loop here issued
    n_paths x 2 ICs x 2 fields = 1024 serial rollouts per run at the full
    budget, each 3000-6000 solver steps of tiny tensors — pure launch
    overhead, and the dominant cost of writing eval_arrays.npz.

    ``base_seed`` is spread by ``_ROLE_STRIDE`` because the batched helper
    seeds path i as ``seed + i``: adjacent roles (per-IC, true vs model) are
    only 1 apart, so without the stride two ICs' 256-path ensembles would
    overlap in all but one realisation. The stride (1000003 >> n_paths) keeps
    every role's Brownian stream disjoint, as the old ``*1000`` did.
    """
    ens = _lib_sde_ensemble(field, z0, ts, int(base_seed) * _ROLE_STRIDE,
                            n_paths, cfg)
    return ens.detach().cpu().numpy()


def _ham_np(system, arr: np.ndarray, device: torch.device) -> np.ndarray:
    """Hamiltonian of a (..., d) numpy state array -> (...) numpy."""
    t = torch.as_tensor(arr, dtype=torch.float32, device=device)
    return system.hamiltonian(t).detach().cpu().numpy()


@torch.no_grad()
def _collect_arrays_sde(field, system, cfg: Config, *, full_ensemble=False,
                        device: torch.device = torch.device("cpu")):
    field = field.to(device).eval()
    system = system.to(device).eval()
    ts = np.arange(0.0, cfg.t_eval + cfg.dt, cfg.dt, dtype=np.float32)
    ts_t = torch.arange(0, cfg.t_eval + cfg.dt, cfg.dt,
                        dtype=torch.float32, device=device)
    noise_on = cfg.sde_true_noise != "none"
    true_field = make_true_sde(system, cfg).to(device) if noise_on else None
    n_paths = max(1, cfg.sde_n_paths)

    blocks: dict[str, dict] = {}
    ref_means: list[np.ndarray] = []
    for i, ic in enumerate(REPR_ICS):
        z0 = torch.tensor([ic], dtype=torch.float32, device=device)
        h0 = float(system.hamiltonian(z0)[0].item())
        ode_ref = integrate_ode(
            system, z0, ts_t, rtol=cfg.rtol_eval,
            atol=cfg.atol_eval).detach().cpu().numpy()[:, 0]
        b: dict = {"ode_ref": ode_ref}
        if noise_on:
            ens_true = _sde_ensemble(
                true_field, z0, ts_t, cfg.seed + 100 + i,
                n_paths, cfg)[:, :, 0]                        # (P, T, d)
            ref_mean = ens_true.mean(axis=0)
            b["ref_mean"] = ref_mean
            b["true_q05"] = np.quantile(ens_true, 0.05, axis=0)
            b["true_q95"] = np.quantile(ens_true, 0.95, axis=0)
            b["ham_rel_true"] = _ham_rel(_ham_np(system, ens_true, device), h0)
            if full_ensemble:
                b["true_paths"] = ens_true          # full (P, T, d)
        else:
            ref_mean = ode_ref
            b["ref_mean"] = ode_ref
        ens_model = _sde_ensemble(
            field, z0, ts_t, cfg.seed + 200 + i,
            n_paths, cfg)[:, :, 0]                            # (P, T, d)
        b["model_mean"] = ens_model.mean(axis=0)
        b["model_q05"] = np.quantile(ens_model, 0.05, axis=0)
        b["model_q95"] = np.quantile(ens_model, 0.95, axis=0)
        # full ensemble under --full-logging; otherwise the plotting sample of 8
        b["model_paths"] = ens_model if full_ensemble else ens_model[:min(8, n_paths)]
        b["ham_rel_model"] = _ham_rel(_ham_np(system, ens_model, device), h0)
        blocks[f"ic{i}_"] = b
        ref_means.append(ref_mean)

    sigma_block = None
    if noise_on:
        states = np.concatenate(ref_means, axis=0)            # (2T, d)
        idx = np.unique(np.linspace(0, len(states) - 1,
                                    min(128, len(states))).astype(int))
        pts_np = states[idx]
        pts = torch.as_tensor(pts_np, dtype=torch.float32, device=device)
        t0 = torch.zeros((), dtype=torch.float32, device=device)
        sigma_block = {
            "sigma_states": pts_np,
            "g_true": true_field.g(t0, pts).detach().cpu().numpy(),
            "g_model": field.g(t0, pts).detach().cpu().numpy(),
        }
    return ts, blocks, sigma_block


@torch.no_grad()
def _collect_arrays_torch(model, system, cfg: Config, device: torch.device):
    ts = np.arange(0.0, cfg.t_eval + cfg.dt, cfg.dt, dtype=np.float32)
    ts_t = torch.arange(0, cfg.t_eval + cfg.dt, cfg.dt,
                        dtype=torch.float32, device=device)
    blocks: dict[str, dict] = {}
    for i, ic in enumerate(REPR_ICS):
        z0 = torch.tensor([ic], dtype=torch.float32, device=device)
        ode_ref = _torch_integrate(system, z0, ts_t, cfg)[:, 0]
        pred = _torch_integrate(model, z0, ts_t, cfg)[:, 0]
        h_pred = system.hamiltonian(pred).cpu().numpy()       # (T,)
        h0 = float(system.hamiltonian(z0)[0].item())
        blocks[f"ic{i}_"] = {
            "ode_ref": ode_ref.cpu().numpy(),
            "ref_mean": ode_ref.cpu().numpy(),   # noise=none: ref == ODE
            "model_mean": pred.cpu().numpy(),
            "ham_rel_model": _ham_rel(h_pred[None], h0),
        }
    return ts, blocks, None


# --------------------------------------------------------------------------
# run executors
# --------------------------------------------------------------------------

def run_sde(spec: RunSpec, cfg: Config, run_dir: Path, verbose: bool,
            *, ckpt_every: int = 0, log_param_stats: bool = False,
            full_ensemble: bool = False,
            device: torch.device = torch.device("cpu")) -> dict:
    system = LotkaVolterraJax(cfg.alpha, cfg.beta, cfg.gamma,
                              cfg.delta).to(device)
    field, hist = train_sde(spec.method, system, cfg,
                            log_dir=str(run_dir), verbose=verbose,
                            ckpt_every=ckpt_every,
                            log_param_stats=log_param_stats, device=device)
    _write_history_csv(run_dir, hist)
    metrics = dict(evaluate_sde(field, system, cfg, device=device))
    # Drift-only rollouts score against the tight dopri5 ODE (noise off):
    # with drift_only=True evaluate_sde collapses n_paths to 1, so a noisy
    # "reference mean" would degenerate to a single true-SDE sample path
    # (~0.225*32 = 7.2 MSE of reference noise on top of the 4.31
    # ||E[SDE]-ODE||^2 gap) — the ODE is the apples-to-apples target the
    # torch baselines use.  sigma_rel/sigma_mae come from the noisy eval.
    drift = dict(evaluate_sde(field, system,
                              replace(cfg, sde_true_noise="none"),
                              drift_only=True, device=device))
    drift["sigma_rel"] = metrics["sigma_rel"]
    drift["sigma_mae"] = metrics["sigma_mae"]
    metrics["drift_only"] = drift
    metrics.update(_hist_summary(hist))
    ts, blocks, sigma_block = _collect_arrays_sde(
        field, system, cfg, full_ensemble=full_ensemble, device=device)
    write_eval_arrays(run_dir / "eval_arrays.npz", ts, blocks, sigma_block)
    return metrics


def _bridge_eval(run_dir: Path, cfg: Config, system_dim: int,
                 device: torch.device) -> dict:
    """Torch->SDE bridge: drift_from_torch on best.pth, evaluated by
    evaluate_sde(drift_only=True) with true noise OFF, so the reference is
    the tight dopri5 ODE — apples-to-apples vs the SDE runs' drift_only
    block (same reference) and a free parity check vs the torch metrics
    (oos_mse should match up to solver error).  A noisy reference would
    collapse to a single true-SDE sample path under drift_only (n_paths=1)
    and bury the drift signal in reference noise."""
    sd = torch.load(run_dir / "best.pth", map_location="cpu",
                    weights_only=True)
    drift = drift_from_torch(sd, state_dim=system_dim, hidden=cfg.hidden,
                             layers=cfg.layers, neg_mode=cfg.neg_handling)
    head = DiffusionHead(system_dim, cfg.sde_hidden, cfg.sde_g0,
                         cfg.sde_g_min,
                         generator=torch.Generator().manual_seed(0))
    field = SDEField(drift, head)
    bcfg = replace(cfg, sde_true_noise="none")
    jsys = LotkaVolterraJax(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta)
    out = dict(evaluate_sde(field, jsys, bcfg, drift_only=True, device=device))
    # the torch model has no diffusion head — the placeholder head's sigma
    # numbers would be meaningless, so report them as missing
    out["sigma_rel"] = float("nan")
    out["sigma_mae"] = float("nan")
    return out


def run_torch(spec: RunSpec, cfg: Config, run_dir: Path,
              device: torch.device, verbose: bool, log: SuiteLog,
              *, ckpt_every: int = 0, log_param_stats: bool = False) -> dict:
    system = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma,
                           cfg.delta).to(device)
    model, hist = train(spec.method, system, cfg, log_dir=str(run_dir),
                        device=device, verbose=verbose,
                        ckpt_every=ckpt_every, log_param_stats=log_param_stats)
    _write_history_csv(run_dir, hist)
    metrics = dict(evaluate(model, system, cfg, device=device))
    if spec.method == "Structured" and hasattr(model, "params_dict"):
        metrics["params"] = model.params_dict()
    metrics.update(_hist_summary(hist))
    if spec.method != "Structured" and cfg.neg_handling == "clamp":
        try:
            metrics["sde_eval"] = _bridge_eval(run_dir, cfg,
                                               system.state_dim, device)
        except Exception as exc:  # bridge failure must not fail the run
            # record the gap in the artefacts (contract consumers read
            # metrics.json, not suite.log); Run.metric tolerates null
            metrics["sde_eval"] = None
            metrics["sde_eval_error"] = repr(exc)
            log(f"    bridge eval failed for {spec.run_id}: {exc!r}")
    ts, blocks, _ = _collect_arrays_torch(model, system, cfg, device)
    write_eval_arrays(run_dir / "eval_arrays.npz", ts, blocks)
    return metrics


# --------------------------------------------------------------------------
# dry run
# --------------------------------------------------------------------------

def _estimate_minutes(spec: RunSpec, budget: Budget) -> float:
    """Very rough wall-time estimate per run (laptop-class hardware)."""
    scale = spec.t_train / 30.0
    if spec.framework == "sde":
        epochs = budget.sde_epochs or Config().n_epochs[spec.method]
        mic = spec.method in ("MIC", "MPINODE")
        pinn = spec.method in ("PINN", "MPINODE")
        sde_dt = min(0.01, spec.obs_dt / 5.0)
        steps = spec.t_train / sde_dt
        # calibrated on the 2026-07 reduced run (M-series laptop, torch CPU):
        # NN/em_nll 307s @300 epochs, PINN 1247s @300 epochs (3000 solver steps)
        rollout = 0.0 if (not mic and not pinn and spec.loss == "em_nll") \
            else steps * 1.05e-3
        per_epoch = 0.85 * scale + rollout
        eval_s = 30.0 + 60.0 * (budget.n_paths / 64.0) * scale
    else:
        epochs = budget.torch_epochs or Config().n_epochs[spec.method]
        base = {"MIC": 0.7, "MPINODE": 0.7, "Structured": 0.15}
        per_epoch = base.get(spec.method, 0.35) * scale
        eval_s = 30.0                       # torch eval + SDE bridge eval
    return (epochs * per_epoch + eval_s) / 60.0


def _print_dry_run(grid: list[RunSpec], budget: Budget) -> None:
    print(f"[suite] budget={budget.name}  runs={len(grid)}  "
          f"seeds={list(budget.seeds)}  eval n_paths={budget.n_paths}")
    print(f"  epochs: sde={budget.sde_epochs or 'library default'} / "
          f"torch={budget.torch_epochs or 'library default'}")
    print(f"\n  {'#':>3}  {'axis':<10} {'run_id':<58} {'t_train':>7} "
          f"{'est_min':>8}")
    print("  " + "-" * 92)
    total = 0.0
    for i, spec in enumerate(grid):
        est = _estimate_minutes(spec, budget)
        total += est
        print(f"  {i:>3}  {spec.axis:<10} {spec.run_id:<58} "
              f"{spec.t_train:>7.1f} {est:>8.1f}")
    print("  " + "-" * 92)
    print(f"  estimated total: {total:.1f} min ({total / 60.0:.1f} h) — "
          "rough estimates only, not measured")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--budget", type=str, default="reduced",
                   choices=list(_BUDGETS),
                   help="budget profile (default: reduced)")
    p.add_argument("--logs-dir", type=str, default=None,
                   help="suite root (default: runs/sde_suite_<budget>)")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="torch device for both SDE and baseline runs")
    p.add_argument("--axes", type=str, nargs="+", default=None,
                   choices=list(AXES), help="restrict to these axes")
    p.add_argument("--methods", type=str, nargs="+", default=None,
                   choices=list(_ALL_METHODS),
                   help="restrict to these methods")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="override the budget's seed list")
    p.add_argument("--skip-existing", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="skip runs whose metrics.json already exists "
                        "(resumable; default: on)")
    p.add_argument("--framework", type=str, nargs="+", default=None,
                   choices=["sde", "torch"],
                   help="restrict to these frameworks. --methods cannot do "
                        "this: SDE and torch runs share method names, so "
                        "'--methods MPINODE' selects both. Use this to run "
                        "the SDE cells (which carry the sigma claim) before "
                        "the deterministic baselines.")
    p.add_argument("--shard", type=int, default=None, metavar="I",
                   help="run only grid[I::--num-shards] (0-based). Lets N "
                        "processes cover the grid concurrently: per-run "
                        "artefacts are already per-directory, so shards only "
                        "race on the root manifest/aggregate — re-run once "
                        "without --shard afterwards to rebuild both from the "
                        "per-run metrics.json (every run then 'skips').")
    p.add_argument("--num-shards", type=int, default=1, metavar="N",
                   help="total shard count (see --shard)")
    p.add_argument("--dry-run", action="store_true",
                   help="print the grid + estimated wall time and exit "
                        "(writes nothing)")
    p.add_argument("--full-logging", action="store_true",
                   help="log everything: per-epoch checkpoints (full "
                        "parameter-space trajectory), per-epoch grad/weight "
                        "stats, the complete MC ensemble in eval_arrays.npz, "
                        "and the trainer's full stdout/stderr to each run's "
                        "train.log. Large on disk (see the start-of-run "
                        "estimate); use --ckpt-every to subsample checkpoints.")
    p.add_argument("--ckpt-every", type=int, default=None,
                   help="per-epoch checkpoint stride; default 1 under "
                        "--full-logging (every epoch), else off. Set e.g. 25 "
                        "to keep the trajectory but cut checkpoint disk ~25x.")
    p.add_argument("--plot", action="store_true",
                   help="invoke plot_experiment_figures.py at the end")
    p.add_argument("--quiet", action="store_true",
                   help="suppress per-decile trainer progress output")
    return p


def _manifest_entry(spec: RunSpec, cfg_t_train: float) -> dict:
    return {"run_id": spec.run_id, "axis": spec.axis,
            "framework": spec.framework, "method": spec.method,
            "noise": spec.noise, "sigma": spec.sigma, "loss": spec.loss,
            "solver": spec.solver, "obs_dt": spec.obs_dt,
            "t_train": cfg_t_train, "seed": spec.seed,
            "status": "pending", "wall_time_s": 0.0,
            "log_dir": spec.log_dir}


def main() -> None:
    args = _build_parser().parse_args()
    budget = _BUDGETS[args.budget]
    if args.seeds is not None:
        budget = replace(budget, seeds=tuple(args.seeds))

    grid = build_grid(budget)
    if args.axes is not None:
        grid = [s for s in grid if s.axis in args.axes]
    if args.methods is not None:
        grid = [s for s in grid if s.method in args.methods]
    if args.framework is not None:
        grid = [s for s in grid if s.framework in args.framework]
    if args.shard is not None:
        if not 0 <= args.shard < args.num_shards:
            raise SystemExit(f"--shard must be in [0, {args.num_shards})")
        # Stride, not block: consecutive grid entries are the expensive/cheap
        # variants of the same method, so striding spreads cost across shards.
        grid = grid[args.shard::args.num_shards]

    if args.dry_run:
        _print_dry_run(grid, budget)
        return

    ckpt_every = (args.ckpt_every if args.ckpt_every is not None
                  else (1 if args.full_logging else 0))
    log_param_stats = args.full_logging
    full_ensemble = args.full_logging

    root = Path(args.logs_dir or f"runs/sde_suite_{budget.name}")
    root.mkdir(parents=True, exist_ok=True)
    log = SuiteLog(root / "suite.log")
    device = resolve_device(args.device)
    _write_env(root, device)
    log(f"suite start: budget={budget.name} runs={len(grid)} "
        f"torch device={device}")
    if args.full_logging:
        # rough per-checkpoint disk: ~0.13 MB per .pth at the default 128-wide
        # net (SDE and torch alike); multiply by kept epochs per run.
        kept = sum(math.ceil((budget.sde_epochs
                              or Config().n_epochs[s.method])
                             / max(1, ckpt_every))
                   for s in grid) if ckpt_every else 0
        log(f"full-logging ON: ckpt_every={ckpt_every} "
            f"(~{kept} checkpoints total, ~{kept * 0.13:.0f} MB of weights), "
            f"per-epoch grad/weight stats, full MC ensembles, per-run "
            f"train.log. Set --ckpt-every to trade disk for resolution.")

    manifest = {
        "suite": "sde_suite",
        "budget": budget.name,
        "created": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "contract_version": CONTRACT_VERSION,
        "experiments": [_manifest_entry(s, make_cfg(s, budget)[0].t_train)
                        for s in grid],
    }
    # Resuming with a filter (--axes/--methods/--seeds) must not clobber
    # prior entries: merge any existing manifest, keeping runs that are not
    # in the current grid (status/wall_time/error preserved).  The current
    # grid's entries stay FIRST so the positional zip below still holds.
    mpath_root = root / "manifest.json"
    if mpath_root.is_file():
        try:
            with open(mpath_root) as f:
                prior = json.load(f)
            grid_ids = {s.run_id for s in grid}
            manifest["experiments"] += [
                e for e in prior.get("experiments", [])
                if e.get("run_id") not in grid_ids]
        except Exception as exc:  # corrupt manifest -> rebuild from grid
            log(f"[warn] unreadable existing manifest.json ({exc!r}); "
                "rebuilding from the current grid")
    _write_json(mpath_root, manifest)

    aggregate: dict = {}
    apath = root / "aggregate.json"
    if apath.is_file():                      # resume: keep prior results
        try:
            with open(apath) as f:
                aggregate = json.load(f)
        except Exception as exc:  # re-derivable from per-run metrics.json
            log(f"[warn] unreadable aggregate.json ({exc!r}); rebuilding")
            aggregate = {}

    suite_t0 = time.perf_counter()
    n_done = n_failed = n_skipped = 0
    for i, (spec, entry) in enumerate(zip(grid, manifest["experiments"])):
        run_dir = root / spec.axis / spec.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        mpath = run_dir / "metrics.json"

        if args.skip_existing and mpath.is_file():
            try:
                with open(mpath) as f:
                    metrics = json.load(f)
            except Exception as exc:  # truncated write -> just re-run it
                log(f"[{i + 1}/{len(grid)}] corrupt metrics.json for "
                    f"{spec.run_id} ({exc!r}); re-running")
                metrics = None
            if metrics is not None:
                aggregate[spec.run_id] = metrics
                entry["status"] = "done"
                entry["wall_time_s"] = metrics.get("wall_time_s") or 0.0
                _write_json(root / "manifest.json", manifest)
                _write_json(apath, aggregate)
                n_skipped += 1
                log(f"[{i + 1}/{len(grid)}] skip (exists): {spec.run_id}")
                continue

        cfg, overrides = make_cfg(spec, budget)
        run_cfg = dict(asdict(cfg), overrides=overrides,
                       framework=spec.framework, method=spec.method,
                       axis=spec.axis)
        _write_json(run_dir / "config.json", run_cfg)

        entry["status"] = "running"
        _write_json(root / "manifest.json", manifest)
        log(f"[{i + 1}/{len(grid)}] start: {spec.run_id}")

        t0 = time.perf_counter()
        try:
            # Under --full-logging, mirror the trainer's own stdout/stderr into
            # <run_dir>/train.log so nothing printed during the run is lost.
            log_ctx = (_Tee(run_dir / "train.log") if args.full_logging
                       else contextlib.nullcontext())
            with log_ctx:
                if spec.framework == "sde":
                    metrics = run_sde(spec, cfg, run_dir, not args.quiet,
                                      ckpt_every=ckpt_every,
                                      log_param_stats=log_param_stats,
                                      full_ensemble=full_ensemble,
                                      device=device)
                else:
                    metrics = run_torch(spec, cfg, run_dir, device,
                                        not args.quiet, log,
                                        ckpt_every=ckpt_every,
                                        log_param_stats=log_param_stats)
            wall = time.perf_counter() - t0
            metrics["wall_time_s"] = wall
            _write_json(mpath, metrics)
            entry["status"] = "done"
            entry["wall_time_s"] = wall
            aggregate[spec.run_id] = _json_safe(metrics)
            _write_json(apath, aggregate)
            n_done += 1
            oos = metrics.get("oos_mse")
            oos_s = f"{oos:.3e}" if isinstance(oos, float) else str(oos)
            log(f"[{i + 1}/{len(grid)}] done in {wall:.1f}s: {spec.run_id}  "
                f"oos_mse={oos_s}")
        except Exception:
            wall = time.perf_counter() - t0
            tail = "".join(traceback.format_exc().splitlines(keepends=True)
                           [-12:])[-2000:]
            entry["status"] = "failed"
            entry["wall_time_s"] = wall
            entry["error"] = tail
            n_failed += 1
            log(f"[{i + 1}/{len(grid)}] FAILED after {wall:.1f}s: "
                f"{spec.run_id}\n{tail}")
        _write_json(root / "manifest.json", manifest)

    total = time.perf_counter() - suite_t0
    log(f"suite finished in {total:.1f}s "
        f"({total / 60.0:.1f} min): {n_done} done, {n_skipped} skipped, "
        f"{n_failed} failed -> {root}")

    if args.plot:
        plot_script = (_REPO_ROOT / "experiments" / "lotka_volterra"
                       / "plot_experiment_figures.py")
        if plot_script.is_file():
            log(f"invoking {plot_script}")
            proc = subprocess.run(
                [sys.executable, str(plot_script), str(root)], check=False)
            if proc.returncode != 0:
                log(f"[warn] plot_experiment_figures.py exited with "
                    f"code {proc.returncode}")
        else:
            log(f"--plot requested but {plot_script} does not exist yet")


if __name__ == "__main__":
    main()
