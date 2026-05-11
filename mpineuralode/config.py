from __future__ import annotations

from dataclasses import dataclass, field


METHODS = ("NN", "PINN", "MIC", "MPINODE", "Structured")

METHOD_COMPARISON_SUBDIR = {
    "NN": "NN",
    "PINN": "PINN_NN",
    "MIC": "MIC_NN",
    "MPINODE": "MIC_PINN_NN",
    "Structured": "Structured",
}

ARCH_SEARCH_GRID = (
    (16, 2),
    (32, 2),
    (64, 2),
    (128, 2),
    (256, 2),
    (32, 3),
    (64, 3),
    (128, 3),
    (256, 3),
)


@dataclass
class Config:
    alpha: float = 1.5
    beta: float = 1.0
    gamma: float = 3.0
    delta: float = 1.0

    t_train: float = 30.0
    t_eval: float = 30.0
    dt: float = 0.1

    hidden: int = 64
    layers: int = 3

    n_epochs: dict = field(
        default_factory=lambda: dict(
            NN=3000,
            PINN=3000,
            MIC=3000,
            MPINODE=3000,
            Structured=3000,
        )
    )
    batch_size: int = 32
    lr_neural: float = 3e-3
    lr_structured: float = 5e-2
    grad_clip: float = 10.0

    physics_weight: float = 1.0
    continuity_weight: float = 1.0
    n_phys_pts: int = 256

    mic_segments: int = 3

    ic_lo: float = 0.5
    ic_hi: float = 3.0

    rtol: float = 1e-5
    atol: float = 1e-7
    rtol_eval: float = 1e-8
    atol_eval: float = 1e-8
    rk4_step: float = 0.05

    test_ic_in: list = field(
        default_factory=lambda: [
            [1.0, 1.0],
            [0.5, 2.0],
            [2.0, 0.5],
            [1.5, 0.1],
            [2.5, 2.2],
            [2.0, 1.0],
        ]
    )
    test_ic_oos: list = field(
        default_factory=lambda: [
            [0.1, 0.1],
            [0.5, 8.0],
            [3.0, 0.5],
            [10.0, 10.0],
            [6.7, 8.2],
            [15.0, 20.0],
        ]
    )
    n_val: int = 32
    seed: int = 42


def lv_equilibrium_point(cfg: Config) -> tuple[float, float]:
    """Interior equilibrium (γ/δ, α/β) for Lotka-Volterra parameters."""
    return cfg.gamma / cfg.delta, cfg.alpha / cfg.beta
