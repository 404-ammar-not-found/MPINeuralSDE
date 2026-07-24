"""Train MPINODE on LV, Lorenz-63, and FitzHugh–Nagumo (short schedule)."""
from __future__ import annotations

from dataclasses import replace

from mpinode_core import (
    Config,
    FitzHughNagumo,
    LotkaVolterra,
    Lorenz63,
)
from mpinode import evaluate, train


def short_cfg(**overrides) -> Config:
    base = Config()
    overrides.setdefault("n_epochs",
                         {m: 500 for m in ("NN", "PINN", "MIC", "MPINODE", "Structured")})
    overrides.setdefault("t_train", 10.0)
    overrides.setdefault("t_eval", 10.0)
    overrides.setdefault("hidden", 64)
    overrides.setdefault("layers", 3)
    return replace(base, **overrides)


def main() -> None:
    cfg_lv = short_cfg()
    sys_lv = LotkaVolterra()
    print("\n=== Lotka-Volterra ===")
    model_lv, _ = train("MPINODE", sys_lv, cfg_lv, log_dir="./runs/lv")
    metrics_lv = evaluate(model_lv, sys_lv, cfg_lv)
    print(f"  OOS MSE      = {metrics_lv['oos_mse']:.3e}")
    print(f"  long-horizon = {metrics_lv['long_mse']:.3e}")
    print(f"  H drift      = {metrics_lv['ham_drift']:.3e}")

    cfg_l = short_cfg(
        ic_lo=-5.0, ic_hi=5.0,
        mic_mixed_dist=False,
        test_ic_in=[[1.0, 1.0, 1.0], [-1.0, 2.0, 5.0], [3.0, -2.0, 8.0]],
        test_ic_oos=[[2.0, -1.0, 8.0], [-3.0, 3.0, 10.0], [0.5, 0.5, 0.5]],
    )
    sys_l = Lorenz63()
    print("\n=== Lorenz-63 ===")
    model_l, _ = train("MPINODE", sys_l, cfg_l, log_dir="./runs/lorenz")
    metrics_l = evaluate(model_l, sys_l, cfg_l)
    print(f"  OOS MSE      = {metrics_l['oos_mse']:.3e}")
    print(f"  long-horizon = {metrics_l['long_mse']:.3e}")
    print(f"  H drift      = {metrics_l['ham_drift']}")

    cfg_f = short_cfg(
        ic_lo=-2.0, ic_hi=2.0,
        mic_mixed_dist=False,
        test_ic_in=[[0.0, 0.0], [1.0, 0.5], [-0.5, -0.2]],
        test_ic_oos=[[-1.0, -0.5], [2.0, 1.0], [1.5, -1.0]],
    )
    sys_f = FitzHughNagumo()
    print("\n=== FitzHugh-Nagumo ===")
    model_f, _ = train("MPINODE", sys_f, cfg_f, log_dir="./runs/fhn")
    metrics_f = evaluate(model_f, sys_f, cfg_f)
    print(f"  OOS MSE      = {metrics_f['oos_mse']:.3e}")
    print(f"  long-horizon = {metrics_f['long_mse']:.3e}")
    print(f"  H drift      = {metrics_f['ham_drift']}")


if __name__ == "__main__":
    main()
