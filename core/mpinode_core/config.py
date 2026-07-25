"""Training and evaluation hyperparameters."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    alpha: float = 1.5
    beta:  float = 1.0
    gamma: float = 3.0
    delta: float = 1.0

    t_train: float = 30.0
    t_eval:  float = 30.0
    dt:      float = 0.1

    hidden:        int = 128
    layers:        int = 4
    time_split:    str = "full"          # full | expanding | sliding
    neg_handling:  str = "clamp"         # none | sigmoid | squared | clamp

    n_epochs: dict = field(
        default_factory=lambda: dict(
            NN=3000, PINN=3000, MIC=3000, MPINODE=3000, Structured=3000,
        )
    )
    n_epochs_ablation: int = 3000

    lr_neural:     float = 3e-3
    lr_structured: float = 5e-3
    grad_clip:     float = 10.0

    physics_weight:        float = 10.0
    mic_continuity_weight: float = 1.0
    l1_reg:                float = 1e-5

    n_phys_pts:        int = 256
    n_phys_traj_pts:   int = 20
    n_phys_sample:     int = 64

    batch_size:            int  = 32
    batch_size_mic:        int  = 128
    mic_num_segments:      int  = 4
    mic_mixed_dist:        bool = True

    ic_lo: float = 0.1
    ic_hi: float = 10.0
    ic_normal_lo: float = 0.1
    ic_normal_hi: float = 10.0
    ic_log_lo:    float = 1e-3
    ic_log_hi:    float = 10.0

    rtol:       float = 1e-5
    atol:       float = 1e-7
    rtol_eval:  float = 1e-8
    atol_eval:  float = 1e-8
    rk4_step:   float = 0.05

    # Neural SDE extension (mpinode_sde, pure-torch pipeline)
    sde_loss:   str   = "em_nll"   # em_nll | mse (mse = stage-0 sanity mode)
    sde_solver: str   = "heun"     # heun | euler (heun: order-2 drift accuracy)
    sde_dt:     float = 0.01       # SDE solver step
    sde_hidden: int   = 64         # width of the diffusion head MLP
    sde_g0:     float = 1e-3       # initial diffusion magnitude (g_theta ~ g0)
    sde_g_min:  float = 1e-5       # positivity floor on g_theta
    sde_var_eps: float = 1e-10     # variance floor inside the EM pseudo-NLL

    # CUDA/H100 fast-path knobs (all no-ops off CUDA, so cpu/mps numerics — and
    # the CPU-pinned test suites — stay bit-identical). tf32: allow TF32 matmuls
    # on Ampere+/Hopper; on by default (the H100 win far outweighs the fp32
    # parity loss for a 128-wide field). Both pipelines honour it. sde_compile:
    # torch.compile the drift/diffusion (stochastic fixed-step solver only;
    # graceful fallback if unavailable, e.g. Python 3.14). sde_val_every:
    # validate every N epochs (1 = every epoch, bit-identical).
    tf32:          bool = True
    sde_compile:   bool = True
    sde_val_every: int  = 1

    # Synthetic true noise for stochastic modelling (data is drawn from a
    # *true* SDE with this known diffusion, so there is a sigma to recover).
    sde_true_noise: str   = "none"  # none | additive | multiplicative
    sde_true_sigma: float = 0.05    # magnitude of the true diffusion
    sde_n_paths:    int   = 32      # Monte-Carlo paths for stochastic evaluation

    # --- which physics anchor the PINN/MPINODE methods impose -----------------
    # "drift"      ||f_theta - f_true||^2. The incumbent. Provably FLAT in
    #              g_theta: bit-identical for every diffusion multiplier, and
    #              it has no autograd path to the diffusion parameters at all.
    # "martingale" Dynkin residual E[phi(z_T) - phi(z_0) - int L phi ds] = 0,
    #              whose generator term 0.5*sum_i g_i^2 d_ii phi DOES carry g.
    #              Unbiased in the observation dt where em_nll is not, but it
    #              supplies only n_observables scalar moment conditions, so it
    #              regularises rather than replaces the data term.
    #              REQUIRES sde_solver="heun": Euler-Maruyama injects H at 16x
    #              the sigma^2 signal at sde_dt=0.01 and the anchor then reports
    #              a diffusion ~2x too large.
    # "both"       drift + martingale, weighted by sde_martingale_weight.
    sde_anchor: str = "drift"        # drift | martingale | both
    sde_martingale_weight: float = 1.0

    # --- how MIC multiple-shooting ties a segment end to the observation -----
    # "pointwise"  mean((endpoint - true_boundary)^2). The incumbent, and a
    #              variance-collapse term: under independent noise
    #              E||X-Y||^2 = ||mu_X-mu_Y||^2 + tr(Sigma_X) + tr(Sigma_Y), so
    #              the minimiser over the diffusion magnitude is exactly zero
    #              and the true model is not even a stationary point.
    # "crn"        same penalty, but model and data share one Brownian path, so
    #              the cross term is live and the minimiser sits AT the truth
    #              (exact quadratic bowl, zero at c=1). Costs the same as
    #              pointwise. SYNTHETIC DATA ONLY -- it needs the
    #              data-generating increments, which real observations do not
    #              come with. Any paper using it must say so.
    # "energy"     unbiased energy distance between the segment-end ENSEMBLE and
    #              the data ensemble. Correct on real data and hyperparameter-
    #              free, but costs sde_cont_paths rollouts per segment.
    sde_continuity: str = "crn"      # pointwise | crn | energy
    sde_cont_paths: int = 8          # ensemble size for sde_continuity="energy"

    test_ic_in: list = field(default_factory=lambda: [
        [1.0, 1.0], [0.5, 2.0], [2.0, 0.5],
        [1.5, 0.1], [2.5, 2.2], [2.0, 1.0],
    ])
    test_ic_oos: list = field(default_factory=lambda: [
        [0.1,  0.1], [0.5,  8.0], [3.0,  0.5],
        [10.0, 10.0], [6.7,  8.2], [15.0, 20.0],
    ])
    n_val: int = 32
    seed:  int = 42

    warm_start: bool = False
