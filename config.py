from dataclasses import dataclass, field
from typing import List, Tuple
import math
import torch


@dataclass
class Config:
    # LV true parameters
    alpha: float = 1.5
    beta: float = 1.0
    gamma: float = 3.0
    delta: float = 1.0

    # time
    t0: float = 0.0
    t1: float = 30.0
    dt: float = 0.1

    # training
    num_iters: int = 3000
    batch_size: int = 64
    sampled_times: int = 20
    lr: float = 5e-3
    weight_decay: float = 1e-4
    physics_weight: float = 10.0
    l1_reg: float = 1e-5
    mic_num_segments: int = 6
    mic_continuity_weight: float = 1.0

    # model — restored to original capacity
    input_dim: int = 2
    hidden_dim: int = 128
    num_layers: int = 4

    # structured-specific (same optimizer as MLP, no LBFGS)
    structured_num_iters: int = 3000
    structured_lr: float = 5e-3

    # solver
    train_rtol: float = 1e-5
    train_atol: float = 1e-6
    eval_rtol: float = 1e-8
    eval_atol: float = 1e-8
    method: str = "dopri5"
    fixed_step_size: float = 0.05

    # validation
    val_seed: int = 1234
    val_size: int = 64

    # IC sampling
    ic_low: float = 0.1
    ic_high: float = 10.0
    mic_low: float = 1e-3
    mic_high: float = 10.0

    # test ICs (matching original)
    test_ic: List[List[float]] = field(default_factory=lambda: [
        [0.1, 0.0], [0.0, 0.1], [1.0, 0.1],
        [0.0, 1.0], [0.1, 0.1], [1.0, 1.0],
    ])
    test_ic_oos: List[List[float]] = field(default_factory=lambda: [
        [12.0, 12.0], [15.0, 15.0], [50.4, 8.7], [23.7, 47.8],
    ])

    # architecture search
    arch_configs: List[Tuple[int, int]] = field(default_factory=lambda: [
        (16, 2), (32, 2), (64, 2), (32, 3), (64, 3), (128, 3), (128, 4),
    ])


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample_ic(batch_size, device, cfg: Config):
    return torch.empty(batch_size, 2, device=device).uniform_(cfg.ic_low, cfg.ic_high)


def mic_sample_ic(batch_size, device, cfg: Config):
    normal_half = batch_size // 2
    edge_half = batch_size - normal_half
    normal_ic = torch.empty(normal_half, 2, device=device).uniform_(0.1, cfg.mic_high)
    edge_ic_log = torch.empty(edge_half, 2, device=device).uniform_(
        math.log(cfg.mic_low), math.log(cfg.mic_high))
    edge_ic = torch.exp(edge_ic_log)
    return torch.cat([normal_ic, edge_ic], dim=0)


def get_validation_ics(device, cfg: Config, use_mic: bool = False):
    torch.manual_seed(cfg.val_seed)
    if use_mic:
        return mic_sample_ic(cfg.val_size, device, cfg)
    return sample_ic(cfg.val_size, device, cfg)
