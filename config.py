"""Configuration for PINODE-MIC experiments."""

import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Config:
    # Lotka-Volterra parameters
    alpha: float = 1.5
    beta: float = 1.0
    gamma: float = 3.0
    delta: float = 1.0

    # Time domain
    t0: float = 0.0
    t1: float = 30.0
    dt: float = 0.1

    # Network architecture
    hidden_dim: int = 128
    num_layers: int = 4
    input_dim: int = 2

    # Training
    num_iters: int = 2000
    structured_num_iters: int = 3000
    batch_size: int = 64
    lr: float = 5e-3
    structured_lr: float = 1e-2
    weight_decay: float = 0.0
    l1_reg: float = 1e-5

    # Physics-informed
    physics_weight: float = 10.0
    sampled_times: int = 20

    # MIC (Multiple Initial Conditions)
    mic_num_segments: int = 4
    mic_continuity_weight: float = 1.0

    # ODE solver
    method: str = "dopri5"
    train_rtol: float = 1e-5
    train_atol: float = 1e-6
    eval_rtol: float = 1e-8
    eval_atol: float = 1e-8
    fixed_step_size: float = 0.05

    # Initial condition sampling
    ic_low: float = 0.1
    ic_high: float = 10.0
    ic_edge_low: float = 1e-3
    ic_edge_high: float = 10.0

    # Validation ICs
    val_ic_count: int = 64

    # Test ICs (in-sample, near training distribution)
    test_ic: List[List[float]] = field(default_factory=lambda: [
        [1.0, 1.0], [2.0, 2.0], [3.0, 1.5], [4.0, 3.0],
        [1.5, 2.5], [2.5, 1.0], [5.0, 2.0], [3.5, 3.5]
    ])

    # Test ICs (out-of-sample, edge cases)
    test_ic_oos: List[List[float]] = field(default_factory=lambda: [
        [0.1, 0.1], [0.5, 8.0], [8.0, 0.5], [10.0, 10.0],
        [0.05, 5.0], [7.0, 0.1], [9.0, 9.0], [0.2, 0.2]
    ])

    # Architecture search grid
    arch_configs: List[Tuple[int, int]] = field(default_factory=lambda: [
        (32, 2), (64, 2), (128, 2), (256, 2),
        (32, 3), (64, 3), (128, 3), (256, 3),
        (32, 4), (64, 4), (128, 4), (256, 4),
        (32, 5), (64, 5), (128, 5), (256, 5),
        (32, 6), (64, 6), (128, 6), (256, 6),
    ])


def get_device():
    """Get available compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_ic(batch_size: int, device, cfg: Config):
    """Sample initial conditions uniformly from normal range."""
    return torch.empty(batch_size, 2, device=device).uniform_(cfg.ic_low, cfg.ic_high)


def mic_sample_ic(batch_size: int, device, cfg: Config):
    """Sample initial conditions with mixed curriculum (50% normal, 50% edge cases)."""
    half = batch_size // 2
    normal = torch.empty(half, 2, device=device).uniform_(cfg.ic_low, cfg.ic_high)
    
    # Log-uniform sampling for edge cases
    log_low = np.log(cfg.ic_edge_low)
    log_high = np.log(cfg.ic_edge_high)
    edge_log = torch.empty(batch_size - half, 2, device=device).uniform_(log_low, log_high)
    edge = torch.exp(edge_log)
    
    return torch.cat([normal, edge], dim=0)


def get_validation_ics(device, cfg: Config, use_mic: bool = False):
    """Generate fixed validation initial conditions."""
    torch.manual_seed(42)
    if use_mic:
        return mic_sample_ic(cfg.val_ic_count, device, cfg)
    return sample_ic(cfg.val_ic_count, device, cfg)