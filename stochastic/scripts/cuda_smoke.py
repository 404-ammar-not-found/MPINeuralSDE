#!/usr/bin/env python3
"""Pre-flight check for the GPU box: is this machine set up to run the suite?

Run this FIRST, before burning any credit. In well under a minute it:

  1. reports device / capability / TF32 / fused-Adam / torch.compile state;
  2. trains a few epochs of every SDE method at production width and reports
     per-epoch cost (so you can extrapolate the real run's wall time);
  3. checks the non-finite rollback guard still fires (forced NaN targets);
  4. checks ``evaluate_sde`` returns finite metrics;
  5. times the launch-bound fixed-step integrator under each torch.compile
     mode, so you can pick ``MPINODE_SDE_COMPILE_MODE`` with data instead of
     guesswork -- the CUDA-graph mode ("reduce-overhead") is the one that can
     only be judged on real hardware.

Also runs (slower) on cpu/mps, so it can be smoke-tested before you travel.

    python stochastic/scripts/cuda_smoke.py                 # auto device
    python stochastic/scripts/cuda_smoke.py --device cuda --epochs 5
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mpinode_core import Config, resolve_device            # noqa: E402
from mpinode_sde import (                                  # noqa: E402
    METHODS_SDE,
    LotkaVolterraJax,
    evaluate_sde,
    make_sde_field,
    train_sde,
)
from mpinode_sde.integrate import _COMPILE_MODE, integrate_sde  # noqa: E402

_ALL = ("NN", "PINN", "MIC", "MPINODE", "Structured")


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def _report_device(dev: torch.device, cfg: Config) -> None:
    print(f"torch {torch.__version__}  device={dev}")
    if dev.type == "cuda":
        i = dev.index or 0
        p = torch.cuda.get_device_properties(i)
        cap = torch.cuda.get_device_capability(i)
        print(f"  gpu           {p.name}  sm_{cap[0]}{cap[1]}  "
              f"{p.total_memory / 2**30:.0f} GiB  {p.multi_processor_count} SMs")
        print(f"  cuda/cudnn    {torch.version.cuda} / {torch.backends.cudnn.version()}")
        tf32_ok = cap[0] >= 8
        print(f"  tf32 capable  {tf32_ok}  (needs sm_80+; Ampere/Hopper)")
    else:
        print("  NOTE: not CUDA -- TF32, fused Adam and torch.compile are all "
              "no-ops here, so this run only proves correctness, not speed.")
    # enable_tf32 is what train_sde calls; show the state it actually produces.
    from mpinode_core.device import enable_tf32
    enable_tf32(dev, cfg.tf32)
    print(f"  cfg.tf32={cfg.tf32} -> matmul precision "
          f"'{torch.get_float32_matmul_precision()}'  "
          f"allow_tf32={torch.backends.cuda.matmul.allow_tf32}")
    print(f"  fused Adam    {dev.type == 'cuda'}   "
          f"cfg.sde_compile={cfg.sde_compile}  "
          f"MPINODE_SDE_COMPILE_MODE={_COMPILE_MODE!r}")


def _smoke_cfg(args) -> Config:
    """Production width/depth and solver step, tiny horizon and epoch count.

    Width and dt are what set the per-kernel cost, so keeping them at the real
    values is what makes the timing extrapolate; t_train is the only knob cut.
    """
    return replace(
        Config(),
        n_epochs={m: args.epochs for m in _ALL},
        t_train=args.t_train, t_eval=args.t_train,
        sde_true_noise="multiplicative", sde_loss="em_nll",
        sde_n_paths=8, n_val=8,
    )


def _train_table(cfg: Config, dev: torch.device, args) -> bool:
    print(f"\n[1/3] training {args.epochs} epochs of each method "
          f"(hidden={cfg.hidden}, t_train={cfg.t_train}, "
          f"sde_dt={cfg.sde_dt} -> {int(cfg.t_train / cfg.sde_dt)} solver steps)")
    if dev.type == "cuda" and cfg.sde_compile:
        print("  (NN's s/epoch includes one-time torch.compile of the SDE "
              "step; later methods are the steady-state cost)")
    print(f"  {'method':<9} {'s/epoch':>9} {'total':>10} {'data':>11} "
          f"{'oos_mse':>10} {'sigma_rel':>10}  ok")
    ok = True
    for m in METHODS_SDE:
        t0 = time.perf_counter()
        field, hist = train_sde(m, LotkaVolterraJax(), cfg, verbose=False,
                                device=dev)
        _sync(dev)
        per_ep = (time.perf_counter() - t0) / max(1, args.epochs)
        sc = evaluate_sde(field, LotkaVolterraJax(), cfg, device=dev)
        finite = (bool(hist["ep"])
                  and all(math.isfinite(v) for v in hist["total"])
                  and math.isfinite(sc["oos_mse"])
                  and math.isfinite(sc["sigma_rel"]))
        ok &= finite
        last = (hist["total"][-1], hist["data"][-1]) if hist["ep"] else (
            float("nan"), float("nan"))
        print(f"  {m:<9} {per_ep:9.3f} {last[0]:10.3e} "
              f"{last[1]:11.3e} {sc['oos_mse']:10.3e} "
              f"{sc['sigma_rel']:10.3e}  {'yes' if finite else 'NO'}")
    return ok


def _rollback_check(cfg: Config, dev: torch.device) -> bool:
    """A NaN sigma makes every target non-finite: every epoch must be rejected,
    no checkpoint written, and the returned parameters must stay finite."""
    print("\n[2/3] non-finite rollback guard (forced NaN targets)")
    bad = replace(cfg, sde_true_sigma=float("nan"), sde_loss="mse")
    field, hist = train_sde("NN", LotkaVolterraJax(), bad, verbose=False,
                            device=dev)
    rejected = hist["ep"] == []
    params_ok = all(bool(torch.isfinite(p).all()) for p in field.parameters())
    ok = rejected and params_ok
    print(f"  all epochs rejected: {rejected}   params still finite: {params_ok}"
          f"   -> {'PASS' if ok else 'FAIL'}")
    return ok


def _integrator_bench(cfg: Config, dev: torch.device, args) -> None:
    """Time the fixed-step rollout under each compile mode.

    This is the launch-bound inner loop of the whole pipeline; on CUDA it is
    kernel-launch latency, not FLOPs, so the compile mode matters a lot and
    can only be chosen on real hardware.
    """
    print("\n[3/3] fixed-step integrator, "
          f"{int(cfg.t_train / cfg.sde_dt)} steps x batch {cfg.batch_size_mic}")
    ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=torch.float32,
                      device=dev)
    z0 = torch.rand(cfg.batch_size_mic, 2, device=dev) * 2 + 0.5
    modes = ["eager"]
    if args.bench_compile and dev.type == "cuda":
        # Cold inductor compilation is tens of seconds per graph, which is why
        # this is opt-in: the default run must stay sub-minute.
        modes = ["eager", "default", "reduce-overhead"]
    if args.modes:
        modes = args.modes
    for mode in modes:
        os.environ["MPINODE_SDE_COMPILE_MODE"] = mode
        import mpinode_sde.integrate as _ig
        _ig._COMPILE_MODE = mode
        field = make_sde_field(2, cfg).to(dev)
        comp = mode != "eager"
        try:
            for _ in range(2):        # warm up / compile
                integrate_sde(field, z0, ts, dt=cfg.sde_dt,
                              solver=cfg.sde_solver, compile_step=comp,
                              generator=torch.Generator().manual_seed(0))
            _sync(dev)
            t0 = time.perf_counter()
            for _ in range(args.bench_reps):
                out = integrate_sde(field, z0, ts, dt=cfg.sde_dt,
                                    solver=cfg.sde_solver, compile_step=comp,
                                    generator=torch.Generator().manual_seed(0))
            _sync(dev)
            dtms = (time.perf_counter() - t0) / args.bench_reps * 1e3
            good = bool(torch.isfinite(out).all())
            print(f"  {mode:<16} {dtms:8.1f} ms/rollout   finite={good}")
        except Exception as exc:                       # noqa: BLE001
            print(f"  {mode:<16} FAILED: {type(exc).__name__}: {exc}")
    if len(modes) == 1:
        print("  -> add --bench-compile to A/B the torch.compile modes "
              "(costs ~1 min of cold inductor compilation)")
    else:
        print("  -> export MPINODE_SDE_COMPILE_MODE=<fastest> "
              "before the real run")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--t-train", type=float, default=3.0,
                   help="short horizon so the check stays sub-minute")
    p.add_argument("--bench-reps", type=int, default=3)
    p.add_argument("--bench-compile", action="store_true",
                   help="also time the torch.compile modes on cuda "
                        "(slow: cold inductor compilation)")
    p.add_argument("--modes", nargs="*", default=None,
                   help="explicit compile modes to time (default: eager)")
    p.add_argument("--skip-bench", action="store_true")
    args = p.parse_args(argv)

    dev = resolve_device(args.device)
    cfg = _smoke_cfg(args)
    wall = time.perf_counter()
    _report_device(dev, cfg)
    ok = _train_table(cfg, dev, args)
    ok &= _rollback_check(cfg, dev)
    if not args.skip_bench:
        _integrator_bench(cfg, dev, args)

    print(f"\n{'ALL CHECKS PASSED' if ok else 'CHECKS FAILED'} "
          f"in {time.perf_counter() - wall:.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
