"""Three-axis evaluation (in-sample, OOS, long-horizon, Hamiltonian drift)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

from mpinode_core.config import Config
from mpinode_core.systems import DynamicalSystem


def _integrate(model, z0, times, cfg):
    if z0.device.type == "mps":
        return odeint(model, z0, times, method="rk4",
                      options={"step_size": cfg.rk4_step})
    try:
        return odeint(model, z0, times, method="dopri5",
                      rtol=cfg.rtol_eval, atol=cfg.atol_eval)
    except (AssertionError, RuntimeError):
        return odeint(model, z0, times, method="rk4",
                      options={"step_size": cfg.rk4_step})


def _make_times(cfg, t_end, device):
    return torch.arange(0, t_end + cfg.dt, cfg.dt, dtype=torch.float32,
                        device=device)


@torch.no_grad()
def three_axis_report(
    model: nn.Module,
    system: DynamicalSystem,
    cfg: Config,
    device: torch.device | str = "cpu",
) -> dict:
    device = torch.device(device) if isinstance(device, str) else device
    model.eval()
    system = system.to(device).eval()

    t_train = _make_times(cfg, cfg.t_train, device)
    t_long  = _make_times(cfg, cfg.t_eval,  device)

    ics_in  = torch.tensor(cfg.test_ic_in,  dtype=torch.float32, device=device)
    ics_oos = torch.tensor(cfg.test_ic_oos, dtype=torch.float32, device=device)

    def _mse(ics, times):
        p = _integrate(model,  ics, times, cfg)
        t = _integrate(system, ics, times, cfg)
        return F.mse_loss(p, t).item(), p.cpu(), t.cpu()

    in_mse,  in_pred,  in_true  = _mse(ics_in,  t_train)
    oos_mse, oos_pred, oos_true = _mse(ics_oos, t_train)
    long_mse, long_pred, long_true = _mse(ics_oos, t_long)

    p_traj = _integrate(model,  ics_oos[:1], t_long, cfg)[:, 0]
    t_traj = _integrate(system, ics_oos[:1], t_long, cfg)[:, 0]
    H_pred = system.hamiltonian(p_traj).cpu().numpy()
    H_true = system.hamiltonian(t_traj).cpu().numpy()
    H0 = H_true[0]
    if np.isnan(H0):
        ham_drift = float("nan")
        rel_drift = np.full_like(H_pred, float("nan"))
    else:
        rel_drift = np.abs(H_pred - H0) / (abs(H0) + 1e-12)
        ham_drift = float(rel_drift[-len(rel_drift) // 3:].mean())

    T = long_pred.shape[0]
    probe_idx = np.linspace(0, T - 1, 30, dtype=int)
    cum_mse = [F.mse_loss(long_pred[: i + 1], long_true[: i + 1]).item()
               for i in probe_idx]
    probe_t = [t_long[i].item() for i in probe_idx]

    return dict(
        in_mse=in_mse, oos_mse=oos_mse, long_mse=long_mse,
        ham_drift=ham_drift,
        in_pred=in_pred.numpy(), in_true=in_true.numpy(),
        oos_pred=oos_pred.numpy(), oos_true=oos_true.numpy(),
        times_train=t_train.cpu().numpy(),
        times_long=t_long.cpu().numpy(),
        long_err_t=np.asarray(probe_t),
        long_err_mse=np.asarray(cum_mse),
        H_pred=H_pred, H_true=H_true,
        H_times=t_long.cpu().numpy(),
    )


def evaluate(
    model: nn.Module,
    system: DynamicalSystem,
    cfg: Config,
    device: torch.device | str = "cpu",
) -> dict:
    r = three_axis_report(model, system, cfg, device)
    return {k: r[k] for k in ("in_mse", "oos_mse", "long_mse", "ham_drift")}
