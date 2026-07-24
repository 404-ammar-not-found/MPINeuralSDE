"""CUDA fast-path helpers + the bit-identical MC vectorization."""
from __future__ import annotations

import os
from dataclasses import replace

import torch

from mpinode_core import Config, LotkaVolterra
from mpinode_sde import resolve_device
from mpinode_sde.device import enable_tf32, maybe_compile
from mpinode_sde.evaluation import _gen, _sde_ensemble
from mpinode_sde.fields import make_sde_field
from mpinode_sde.integrate import integrate_sde


def test_resolve_device_passthrough_and_env():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    prev = os.environ.get("MPINODE_DEVICE")
    os.environ["MPINODE_DEVICE"] = "cpu"
    try:
        assert resolve_device("auto") == torch.device("cpu")   # env wins for auto
    finally:
        if prev is None:
            os.environ.pop("MPINODE_DEVICE", None)
        else:
            os.environ["MPINODE_DEVICE"] = prev


def test_tf32_and_compile_are_noops_off_cuda():
    cpu = torch.device("cpu")
    enable_tf32(cpu, True)                       # must not raise / touch cuda flags
    m = make_sde_field(2, Config()).drift
    # off cuda, or disabled: returns the SAME object (no wrapping, always safe)
    assert maybe_compile(m, enabled=True, device=cpu) is m
    assert maybe_compile(m, enabled=False, device=cpu) is m


def test_mc_vectorization_is_bit_identical_to_per_path_loop():
    """The batched ensemble must equal the old n_paths sequential rollouts."""
    cfg = replace(Config(), t_train=1.0, sde_n_paths=5)
    field = make_sde_field(2, cfg,
                           generator=torch.Generator().manual_seed(0)).eval()
    ics = torch.tensor([[1.0, 1.0], [0.5, 2.0]])
    times = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=torch.float32)
    seed, n_paths = 12345, cfg.sde_n_paths

    with torch.no_grad():
        batched = _sde_ensemble(field, ics, times, seed, n_paths, cfg)
        ref = torch.stack([
            integrate_sde(field, ics, times, dt=cfg.sde_dt,
                          solver=cfg.sde_solver, generator=_gen(seed + i))
            for i in range(n_paths)], dim=0)

    assert batched.shape == ref.shape == (n_paths, times.shape[0], 2, 2)
    assert torch.equal(batched, ref), (batched - ref).abs().max().item()
