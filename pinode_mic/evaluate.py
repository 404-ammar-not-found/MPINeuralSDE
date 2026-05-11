from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .data import hamiltonian, integrate, make_times
from .train import make_model


@torch.no_grad()
def evaluate_model(model, lv, cfg: Config, device) -> dict:
    model.eval()
    t_train = make_times(cfg, cfg.t_train, device)
    t_long = make_times(cfg, cfg.t_eval, device)

    ics_in = torch.tensor(cfg.test_ic_in, dtype=torch.float32, device=device)
    ics_oos = torch.tensor(cfg.test_ic_oos, dtype=torch.float32, device=device)

    def mse(ics, times):
        p = integrate(model, ics, times, cfg)
        t = integrate(lv, ics, times, cfg)
        return F.mse_loss(p, t).item(), p.cpu(), t.cpu()

    in_mse, in_pred, in_true = mse(ics_in, t_train)
    oos_mse, oos_pred, oos_true = mse(ics_oos, t_train)
    long_mse, long_pred, long_true = mse(ics_oos, t_long)

    p = integrate(model, ics_oos[:1], t_long, cfg)[:, 0].cpu().numpy()
    t = integrate(lv, ics_oos[:1], t_long, cfg)[:, 0].cpu().numpy()
    H_pred = hamiltonian(p[:, 0], p[:, 1], cfg)
    H_true = hamiltonian(t[:, 0], t[:, 1], cfg)
    H0 = H_true[0]
    rel_drift = np.abs(H_pred - H0) / (abs(H0) + 1e-12)
    mean_drift = float(rel_drift[-len(rel_drift) // 3 :].mean())

    T = long_pred.shape[0]
    probe_idx = np.linspace(0, T - 1, 30, dtype=int)
    cum_mse = [
        F.mse_loss(long_pred[: i + 1], long_true[: i + 1]).item() for i in probe_idx
    ]
    probe_t = [t_long[i].item() for i in probe_idx]

    return dict(
        in_mse=in_mse,
        oos_mse=oos_mse,
        long_mse=long_mse,
        ham_drift=mean_drift,
        in_pred=in_pred.numpy(),
        in_true=in_true.numpy(),
        oos_pred=oos_pred.numpy(),
        oos_true=oos_true.numpy(),
        times_train=t_train.cpu().numpy(),
        times_long=t_long.cpu().numpy(),
        long_err_t=np.array(probe_t),
        long_err_mse=np.array(cum_mse),
        H_pred=H_pred,
        H_true=H_true,
        H_times=t_long.cpu().numpy(),
    )


def replot_results_from_logs(
    methods: tuple[str, ...], logs_dir: str, cfg: Config, device
) -> dict:
    from .models import LotkaVolterra

    results: dict = {}
    lv = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    for method in methods:
        log_dir = os.path.join(logs_dir, method)
        ckpt = os.path.join(log_dir, "best.pth")
        hist_path = os.path.join(log_dir, "history.json")
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(
                f"Missing {ckpt} — train first or pick --logs-dir with checkpoints."
            )
        if not os.path.isfile(hist_path):
            raise FileNotFoundError(
                f"Missing {hist_path} — train first or pick --logs-dir with histories."
            )
        model = make_model(method, cfg).to(device)
        model.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=True)
        )
        model.eval()
        with open(hist_path, encoding="utf-8") as f:
            hist = json.load(f)
        print(f"[{method}] loaded best.pth + history.json → re-evaluating…")
        ev = evaluate_model(model, lv, cfg, device)
        results[method] = dict(model=model, history=hist, eval=ev)
    return results
