from dataclasses import dataclass, field
from typing import List, Tuple
import torch


@dataclass
class Config:
    # LV parameters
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
    lr: float = 3e-3
    weight_decay: float = 1e-4
    physics_weight: float = 10.0
    mic_num_segments: int = 6
    mic_continuity_weight: float = 1.0

    # model
    input_dim: int = 2
    hidden_dim: int = 32
    num_layers: int = 2

    # structured-specific
    structured_num_iters: int = 1500
    structured_lr_adam: float = 0.05
    structured_lr_lbfgs: float = 1.0
    structured_adam_iters: int = 500
    structured_weight_decay: float = 1e-5

    # solver
    train_rtol: float = 1e-5
    train_atol: float = 1e-6
    eval_rtol: float = 1e-8
    eval_atol: float = 1e-8
    method: str = "dopri5"
    fixed_step_size: float = 0.05

    # validation
    val_seed: int = 1234
    val_size: int = 32

    # test ICs
    test_ic: List[List[float]] = field(default_factory=lambda: [
        [0.5, 0.5], [1.0, 0.5], [0.5, 1.0],
        [1.0, 1.0], [2.0, 2.0], [3.0, 1.0],
    ])
    test_ic_oos: List[List[float]] = field(default_factory=lambda: [
        [12.0, 12.0], [15.0, 15.0], [20.0, 8.0], [8.0, 20.0],
    ])

    # architecture search
    arch_configs: List[Tuple[int, int]] = field(default_factory=lambda: [
        (16, 2), (32, 2), (64, 2), (32, 3), (64, 3), (128, 3), (128, 4),
    ])


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_validation_ics(device, cfg: Config):
    rng = torch.Generator(device="cpu").manual_seed(cfg.val_seed)
    return torch.empty(cfg.val_size, 2).uniform_(0.5, 8.0, generator=rng).to(device)
