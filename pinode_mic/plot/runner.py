"""Standalone plot runner: reload checkpoints from logs/ and render all figures."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from dataclasses import replace as dc_replace

import torch

from ..config import METHODS, Config
from ..evaluate import evaluate_model
from ..models import LotkaVolterra
from ..train import make_model
from .figures import plot_all
from .legacy import infer_odemlp_arch
from .style import apply_style


def _checkpoint_path(log_dir: str) -> str | None:
    for n in ("best.pth", "best_model.pth"):
        p = os.path.join(log_dir, n)
        if os.path.isfile(p):
            return p
    return None


def _load_history(log_dir: str) -> dict | None:
    for fn in ("history.json", "training_history.json"):
        p = os.path.join(log_dir, fn)
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            h = json.load(f)
        if "ep" not in h and "epochs" in h: h["ep"] = h["epochs"]
        if "total" not in h and "total_loss" in h: h["total"] = h["total_loss"]
        if "data" not in h and "data_loss" in h: h["data"] = h["data_loss"]
        if "phys" not in h and "physics_loss" in h: h["phys"] = h["physics_loss"]
        h.setdefault("cont", [])
        return h
    return None


def _resolve_method_dir(method: str, logs: str,
                        logs_ori: str | None) -> tuple[str | None, str]:
    for label, root in (("logs", logs), ("logs_ori", logs_ori or "")):
        if not root:
            continue
        base = os.path.join(root, method)
        if _checkpoint_path(base) and _load_history(base) is not None:
            return base, label
    return None, ""


def _ablation_subs(root: str, category: str) -> set[str]:
    out: set[str] = set()
    p = os.path.join(root, category)
    if not os.path.isdir(p):
        return out
    for name in os.listdir(p):
        if name.startswith("."):
            continue
        d = os.path.join(p, name)
        if not os.path.isdir(d):
            continue
        if any(os.path.isfile(os.path.join(d, f))
               for f in ("training_history.json", "history.json",
                         "best_model.pth", "best.pth")):
            out.add(name)
    return out


def _merge_metrics(logs: str, logs_ori: str | None) -> dict:
    m: dict = {}
    if logs_ori and os.path.isfile(os.path.join(logs_ori, "metrics.json")):
        with open(os.path.join(logs_ori, "metrics.json"), encoding="utf-8") as f:
            m.update(json.load(f))
    mp = os.path.join(logs, "metrics.json")
    if os.path.isfile(mp):
        with open(mp, encoding="utf-8") as f:
            m.update(json.load(f))
    return m


def _build_merged_log_tree(logs: str, logs_ori: str | None) -> str:
    out = tempfile.mkdtemp(prefix="plot_merged_")
    ori = logs_ori or ""

    for method in METHODS:
        d, _ = _resolve_method_dir(method, logs, logs_ori)
        if d is None:
            continue
        os.symlink(os.path.abspath(d), os.path.join(out, method))

    pairs = [
        ("training_history.json", ("training_history.json", "history.json")),
        ("best_model.pth", ("best_model.pth", "best.pth")),
    ]
    for cat in ("time_comparison", "neg_comparison", "arch_search"):
        subs = _ablation_subs(logs, cat) | (_ablation_subs(ori, cat) if ori else set())
        for sub in sorted(subs):
            dest = os.path.join(out, cat, sub)
            os.makedirs(dest, exist_ok=True)
            for logical, candidates in pairs:
                tpath = os.path.join(dest, logical)
                if os.path.lexists(tpath):
                    continue
                chosen: str | None = None
                for root in (logs, ori):
                    if not root:
                        continue
                    for c in candidates:
                        p = os.path.join(root, cat, sub, c)
                        if os.path.isfile(p):
                            chosen = p
                            break
                    if chosen:
                        break
                if chosen:
                    os.symlink(os.path.abspath(chosen), tpath)

    for root in (logs, ori):
        if not root:
            continue
        csv_p = os.path.join(root, "arch_search", "arch_results.csv")
        if os.path.isfile(csv_p):
            d = os.path.join(out, "arch_search")
            os.makedirs(d, exist_ok=True)
            tp = os.path.join(d, "arch_results.csv")
            if not os.path.lexists(tp):
                os.symlink(os.path.abspath(csv_p), tp)
            break

    for root in (logs, ori):
        if not root: continue
        src = os.path.join(root, "hparam")
        if os.path.isdir(src):
            tp = os.path.join(out, "hparam")
            if not os.path.lexists(tp):
                os.symlink(os.path.abspath(src), tp)
            break

    return out


def _load_results_from_logs(methods: tuple[str, ...], logs: str,
                            logs_ori: str | None, device):
    cfg = Config()
    results: dict = {}
    lv = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)

    for method in methods:
        log_dir, src = _resolve_method_dir(method, logs, logs_ori)
        if log_dir is None:
            print(f"[{method}] SKIP — no checkpoint+history in {logs!r}"
                  + (f" or {logs_ori!r}" if logs_ori else ""))
            continue
        ck = _checkpoint_path(log_dir)
        hist = _load_history(log_dir)
        assert ck and hist
        sd = torch.load(ck, map_location=device, weights_only=True)
        if method == "Structured":
            model = make_model(method, cfg).to(device)
            try:
                model.load_state_dict(sd, strict=True)
            except RuntimeError:
                model.load_state_dict(sd, strict=False)
        else:
            h, nl = infer_odemlp_arch(sd)
            model = make_model(method, dc_replace(cfg, hidden=h, layers=nl)).to(device)
            model.load_state_dict(sd, strict=False)
        model.eval()
        print(f"[{method}] ← {log_dir} ({src})  {os.path.basename(ck)}")
        ev = evaluate_model(model, lv, cfg, device)
        results[method] = dict(model=model, history=hist, eval=ev)

    if not results:
        sys.exit("No methods could be loaded from the given logs directories.")
    return cfg, results


def run_from_logs(logs: str, plots: str, logs_ori: str | None = None,
                  methods: tuple[str, ...] | None = None,
                  write_metrics: bool = False) -> None:
    apply_style()
    device = torch.device("cpu")
    methods = methods or METHODS

    logs = os.path.abspath(logs)
    plots = os.path.abspath(plots)
    logs_ori = os.path.abspath(logs_ori) if logs_ori else None
    if logs_ori and not os.path.isdir(logs_ori):
        print(f"[warn] --logs-ori not found: {logs_ori} (ignoring)")
        logs_ori = None

    merged = _build_merged_log_tree(logs, logs_ori)
    try:
        cfg, results = _load_results_from_logs(tuple(methods), logs, logs_ori, device)

        m = _merge_metrics(logs, logs_ori)
        for name, data in results.items():
            m[name] = {k: data["eval"][k]
                       for k in ("in_mse", "oos_mse", "long_mse", "ham_drift")}
        with open(os.path.join(merged, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
        if write_metrics:
            os.makedirs(logs, exist_ok=True)
            with open(os.path.join(logs, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(m, f, indent=2)

        plot_all(results, plots, cfg, logs_root=merged, device=device)
        print(f"\nAll figures written to {plots}/")
    finally:
        shutil.rmtree(merged, ignore_errors=True)
