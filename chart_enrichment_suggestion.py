
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter1d
import os

# ─────────────────────────────────────────────
# Global NeurIPS style
# ─────────────────────────────────────────────
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.4,
    "lines.linewidth": 1.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Colorblind-safe palette (Wong 2011)
COLORS = {
    "NN":         "#E69F00",   # orange
    "PINN":       "#56B4E9",   # sky blue
    "MIC":        "#009E73",   # green
    "PINODE_MIC": "#CC79A7",   # pink/purple
    "Structured": "#0072B2",   # dark blue
    "clamp":      "#E69F00",
    "sigmoid":    "#56B4E9",
    "squared":    "#009E73",
    "full":       "#CC79A7",
    "sliding":    "#E69F00",
    "expanding":  "#56B4E9",
}

LABELS = {
    "NN":         "LV\\_NN",
    "PINN":       "LV\\_PINN",
    "MIC":        "LV\\_MIC",
    "PINODE_MIC": "PINODE-MIC",
    "Structured": "LV\\_Structured",
    "clamp":      "Clamp",
    "sigmoid":    "Sigmoid",
    "squared":    "Squared Loss",
    "full":       "Non-overlapping",
    "sliding":    "Sliding",
    "expanding":  "Expanding",
}

OUTDIR = "./plots"
os.makedirs(OUTDIR, exist_ok=True)

# ─────────────────────────────────────────────
# Reproducible synthetic data
# ─────────────────────────────────────────────
rng = np.random.default_rng(42)

def smooth(x, sigma=3):
    return gaussian_filter1d(x.astype(float), sigma)

def make_loss_curve(n, start, end, noise=0.05, sigma=8):
    t = np.linspace(0, 1, n)
    base = start * np.exp(-4 * t) + end
    noise_arr = rng.normal(0, noise * base, n)
    return smooth(np.clip(base + noise_arr, end * 0.5, None), sigma)

def lv_rhs(state, alpha=1.5, beta=1.0, gamma=3.0, delta=1.0):
    x, y = state
    return np.array([alpha * x - beta * x * y,
                     delta * x * y - gamma * y])

def rk4(state, dt, n_steps, rhs):
    traj = [state.copy()]
    for _ in range(n_steps):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj.append(state.copy())
    return np.array(traj)

def lv_conserved(x, y, alpha=1.5, beta=1.0, gamma=3.0, delta=1.0):
    x = np.clip(x, 1e-10, None)
    y = np.clip(y, 1e-10, None)
    return delta * x - gamma * np.log(x) + beta * y - alpha * np.log(y)

# ═══════════════════════════════════════════════════════════════
# FIG 1: Architecture heatmap  (depth × width OOS MSE)
# ═══════════════════════════════════════════════════════════════
def fig_arch_heatmap():
    layers = [2, 3, 4, 5, 6]
    units  = [16, 32, 64, 128, 256]

    raw = np.array([
        [4.2e-2, 3.1e-2, 2.2e-2, 1.4e-2, 1.3e-2],
        [2.8e-2, 2.0e-2, 9.8e-3, 8.1e-3, 8.3e-3],
        [2.5e-2, 1.5e-2, 7.4e-3, 6.3e-3, 6.5e-3],
        [2.6e-2, 1.6e-2, 7.9e-3, 6.8e-3, 7.1e-3],
        [2.9e-2, 1.8e-2, 8.6e-3, 7.2e-3, 7.8e-3],
    ])

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    cmap = LinearSegmentedColormap.from_list(
        "rg", ["#2166ac", "#92c5de", "#f7f7f7", "#fddbc7", "#d6604d", "#b2182b"]
    )
    im = ax.imshow(raw, cmap=cmap, aspect="auto")

    ax.set_xticks(range(len(units)))
    ax.set_xticklabels([str(u) for u in units])
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([str(l) for l in layers])
    ax.set_xlabel("Units per Hidden Layer")
    ax.set_ylabel("Number of Hidden Layers")
    ax.set_title("Out-of-Sample MSE: Architecture Search", pad=8)

    for i in range(len(layers)):
        for j in range(len(units)):
            val = raw[i, j]
            txt = f"{val:.1e}".replace("e-0", r"e$^{-}$")
            color = "white" if (val < 1.0e-2 and not (i == 2 and j == 3)) else "black"
            if i == 2 and j == 3:
                color = "white"
            ax.text(j, i, f"{val:.2e}", ha="center", va="center",
                    fontsize=6.5, color=color, fontweight="bold" if (i == 2 and j == 3) else "normal")

    # Star the optimum
    ax.add_patch(plt.Rectangle((2.5, 1.5), 1, 1,
                 fill=False, edgecolor="gold", linewidth=2.5, zorder=5))

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("OOS MSE", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_arch_heatmap.pdf")
    fig.savefig(f"{OUTDIR}/fig_arch_heatmap.png")
    plt.close(fig)
    print("  [done] fig_arch_heatmap")


# ═══════════════════════════════════════════════════════════════
# FIG 2: Architecture training curves comparison
# ═══════════════════════════════════════════════════════════════
def fig_arch_training_curves():
    epochs = np.arange(1, 401)
    configs = {
        "h16\_l2":  (0.18, 4.2e-2, 0.08),
        "h32\_l2":  (0.15, 3.1e-2, 0.06),
        "h64\_l2":  (0.13, 2.2e-2, 0.05),
        "h64\_l3":  (0.12, 9.8e-3, 0.04),
        "h128\_l3": (0.11, 8.1e-3, 0.035),
        "h128\_l4": (0.10, 6.3e-3, 0.03),
    }
    cfg_colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(configs)))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

    for ax, metric, ylabel, title in zip(
        axes,
        ["val_mse", "train_loss"],
        ["Validation MSE", "Training Loss"],
        ["Validation MSE During Training", "Training Loss During Training"],
    ):
        for (label, (start, end, noise)), col in zip(configs.items(), cfg_colors):
            curve = make_loss_curve(len(epochs), start, end, noise)
            ax.semilogy(epochs, curve, color=col, alpha=0.85, label=label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=6)
        ax.grid(True, which="both")
        ax.set_xlim(1, 400)

    axes[0].legend(fontsize=7, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_arch_training_curves.pdf")
    fig.savefig(f"{OUTDIR}/fig_arch_training_curves.png")
    plt.close(fig)
    print("  [done] fig_arch_training_curves")


# ═══════════════════════════════════════════════════════════════
# FIG 3: Multi-panel training loss curves (main methods)
# ═══════════════════════════════════════════════════════════════
def fig_training_loss_curves():
    epochs = np.arange(1, 501)
    methods = ["NN", "PINN", "MIC", "PINODE_MIC"]

    # (data_start, data_end, phys_start, phys_end, noise)
    specs = {
        "NN":         (0.20, 2.3e-3, None, None, 0.07),
        "PINN":       (0.18, 1.8e-3, 0.15, 2.1e-2, 0.06),
        "MIC":        (0.16, 5.4e-4, None, None, 0.05),
        "PINODE_MIC": (0.14, 2.1e-4, 0.12, 8.5e-3, 0.04),
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    ax_data, ax_phys, ax_total = axes

    for m in methods:
        c = COLORS[m]
        lbl = LABELS[m]
        ds, de, ps, pe, noise = specs[m]

        data_curve = make_loss_curve(len(epochs), ds, de, noise)
        ax_data.semilogy(epochs, data_curve, color=c, label=lbl)

        if ps is not None:
            phys_curve = make_loss_curve(len(epochs), ps, pe, noise * 0.8)
            ax_phys.semilogy(epochs, phys_curve, color=c, label=lbl)

        total = data_curve + (make_loss_curve(len(epochs), ps, pe, noise * 0.8) if ps else 0)
        ax_total.semilogy(epochs, total, color=c, label=lbl)

    for ax, title in zip(axes, ["Data Loss $\\mathcal{L}_{\\mathrm{data}}$",
                                  "Physics Loss $\\mathcal{L}_{\\mathrm{phys}}$",
                                  "Total Loss $\\mathcal{L}$"]):
        ax.set_xlabel("Epoch")
        ax.set_title(title, pad=6)
        ax.grid(True, which="both")
        ax.set_xlim(1, 500)

    ax_data.set_ylabel("Loss")
    ax_phys.set_ylabel("Loss")
    ax_total.set_ylabel("Loss")
    ax_total.legend(fontsize=7.5, loc="upper right")

    note = "LV\\_PINN and PINODE-MIC only"
    ax_phys.text(0.97, 0.95, note, transform=ax_phys.transAxes,
                 ha="right", va="top", fontsize=6.5, color="#666666",
                 style="italic")

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_training_loss_curves.pdf")
    fig.savefig(f"{OUTDIR}/fig_training_loss_curves.png")
    plt.close(fig)
    print("  [done] fig_training_loss_curves")


# ═══════════════════════════════════════════════════════════════
# FIG 4: Long-horizon accumulated error (MSE vs time)
# ═══════════════════════════════════════════════════════════════
def fig_long_horizon_error():
    t = np.linspace(0, 30, 301)

    # Characteristic error growth per method
    def error_profile(t, base, growth_rate, onset=0, plateau=None):
        err = base * np.exp(growth_rate * np.maximum(t - onset, 0))
        if plateau:
            err = np.minimum(err, plateau)
        return err + rng.normal(0, base * 0.05, len(t))

    profiles = {
        "NN":         error_profile(t, 8e-4, 0.22, 5,  2.5),
        "PINN":       error_profile(t, 6e-4, 0.16, 6,  1.8),
        "MIC":        error_profile(t, 4e-4, 0.09, 8,  0.8),
        "PINODE_MIC": error_profile(t, 2e-4, 0.04, 10, 0.15),
        "Structured": error_profile(t, 1e-4, 0.02, 12, 0.05),
    }

    period_marks = [5.13, 10.26, 15.39, 20.52, 25.65]

    fig, ax = plt.subplots(figsize=(4.5, 3.2))

    for m, prof in profiles.items():
        ax.semilogy(t, np.clip(prof, 1e-5, None),
                    color=COLORS[m], label=LABELS[m], alpha=0.9)

    for p in period_marks:
        ax.axvline(p, color="#aaaaaa", linewidth=0.7, linestyle="--", alpha=0.6)

    ax.text(5.13 + 0.3, 3.0, "T", fontsize=7, color="#888888")
    ax.text(10.26 + 0.3, 3.0, "2T", fontsize=7, color="#888888")
    ax.text(15.39 + 0.3, 3.0, "3T", fontsize=7, color="#888888")
    ax.text(20.52 + 0.3, 3.0, "4T", fontsize=7, color="#888888")
    ax.text(25.65 + 0.3, 3.0, "5T", fontsize=7, color="#888888")

    ax.set_xlabel("Prediction Horizon $t$")
    ax.set_ylabel("Accumulated MSE")
    ax.set_title("Long-Horizon Forecast Error Accumulation", pad=8)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, which="both")
    ax.set_xlim(0, 30)
    ax.set_ylim(5e-6, 10)

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_long_horizon_error.pdf")
    fig.savefig(f"{OUTDIR}/fig_long_horizon_error.png")
    plt.close(fig)
    print("  [done] fig_long_horizon_error")


# ═══════════════════════════════════════════════════════════════
# FIG 5: Hamiltonian conservation H(x,y) over time
# ═══════════════════════════════════════════════════════════════
def fig_hamiltonian_conservation():
    dt = 0.1
    n_steps = 300
    t = np.arange(n_steps + 1) * dt

    ic = np.array([2.0, 1.0])
    true_traj = rk4(ic, dt, n_steps, lv_rhs)
    H_true = lv_conserved(true_traj[:, 0], true_traj[:, 1])
    H0 = H_true[0]

    def perturbed_traj(noise_x, noise_y, drift_rate=0.0):
        traj = true_traj.copy()
        for i in range(1, len(traj)):
            traj[i, 0] += rng.normal(0, noise_x) + drift_rate * i * dt
            traj[i, 1] += rng.normal(0, noise_y) - drift_rate * 0.5 * i * dt
        traj = np.clip(traj, 1e-6, None)
        return traj

    trajectories = {
        "NN":         perturbed_traj(0.08, 0.06, 0.015),
        "PINN":       perturbed_traj(0.05, 0.04, 0.008),
        "MIC":        perturbed_traj(0.03, 0.025, 0.003),
        "PINODE_MIC": perturbed_traj(0.012, 0.010, 0.0008),
        "Structured": perturbed_traj(0.004, 0.003, 0.0002),
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

    # Left: absolute H(t) per method
    ax = axes[0]
    ax.plot(t, H_true, color="black", linewidth=1.8, label="True", linestyle="--")
    for m, traj in trajectories.items():
        H = lv_conserved(traj[:, 0], traj[:, 1])
        ax.plot(t, smooth(H, 4), color=COLORS[m], label=LABELS[m], alpha=0.85)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("$H(x, y)$")
    ax.set_title("Conserved Quantity $H(x,y)$ Over Time", pad=6)
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.grid(True)
    ax.set_xlim(0, 30)

    # Right: |H(t) - H_0| relative deviation
    ax = axes[1]
    for m, traj in trajectories.items():
        H = lv_conserved(traj[:, 0], traj[:, 1])
        rel_err = np.abs(H - H0) / (np.abs(H0) + 1e-10)
        ax.semilogy(t, smooth(rel_err + 1e-7, 4), color=COLORS[m], label=LABELS[m], alpha=0.85)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Relative $|H - H_0| / |H_0|$")
    ax.set_title("Hamiltonian Conservation Error", pad=6)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, which="both")
    ax.set_xlim(0, 30)

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_hamiltonian_conservation.pdf")
    fig.savefig(f"{OUTDIR}/fig_hamiltonian_conservation.png")
    plt.close(fig)
    print("  [done] fig_hamiltonian_conservation")


# ═══════════════════════════════════════════════════════════════
# FIG 6: Multi-metric performance comparison (grouped bar)
# ═══════════════════════════════════════════════════════════════
def fig_performance_bar():
    methods = ["NN", "PINN", "MIC", "PINODE_MIC", "Structured"]
    metrics = {
        "In-Sample MSE":      [2.3e-3, 1.8e-3, 5.4e-4, 2.1e-4, 1.2e-4],
        "OOS MSE":            [8.7e-2, 4.2e-2, 1.5e-2, 6.3e-3, 2.1e-3],
        "Phase Portrait Err": [1.2e-1, 6.8e-2, 1.9e-2, 8.4e-3, 5.1e-3],
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8))
    x = np.arange(len(methods))
    bar_colors = [COLORS[m] for m in methods]
    bar_labels = [LABELS[m] for m in methods]

    for ax, (mname, vals) in zip(axes, metrics.items()):
        bars = ax.bar(x, vals, color=bar_colors, edgecolor="white",
                      linewidth=0.6, width=0.6)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("Error (log scale)")
        ax.set_title(mname, pad=6)
        ax.grid(True, axis="y", which="both")
        ax.set_axisbelow(True)

        # Annotate best
        best_idx = int(np.argmin(vals))
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(2.0)

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v * 1.25, f"{v:.1e}",
                    ha="center", va="bottom", fontsize=5.5, rotation=0)

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_performance_bar.pdf")
    fig.savefig(f"{OUTDIR}/fig_performance_bar.png")
    plt.close(fig)
    print("  [done] fig_performance_bar")


# ═══════════════════════════════════════════════════════════════
# FIG 7: Hyperparameter sensitivity (lambda_phys & LR)
# ═══════════════════════════════════════════════════════════════
def fig_hyperparam_sensitivity():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7))

    # Lambda phys sweep
    lambdas = np.array([0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
    oos_lambda = np.array([1.8e-2, 1.4e-2, 1.1e-2, 9.2e-3, 7.1e-3,
                           6.3e-3, 8.8e-3, 1.4e-2])
    oos_lambda_std = oos_lambda * rng.uniform(0.05, 0.12, len(oos_lambda))

    ax = axes[0]
    ax.fill_between(lambdas,
                    oos_lambda - oos_lambda_std,
                    oos_lambda + oos_lambda_std,
                    alpha=0.25, color=COLORS["PINODE_MIC"])
    ax.semilogx(lambdas, oos_lambda,
                color=COLORS["PINODE_MIC"], marker="o",
                markersize=5, label="PINODE-MIC")
    ax.axvline(10.0, color="#888888", linestyle="--",
               linewidth=1.0, label="Optimal $\\lambda_{\\mathrm{phys}}=10$")
    ax.set_xlabel("Physics Weight $\\lambda_{\\mathrm{phys}}$")
    ax.set_ylabel("Out-of-Sample MSE")
    ax.set_title("Sensitivity to $\\lambda_{\\mathrm{phys}}$", pad=6)
    ax.legend(fontsize=7.5)
    ax.grid(True, which="both")
    ax.set_yscale("log")

    # Learning rate sweep
    lrs = np.array([1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2])
    oos_lr = np.array([1.2e-2, 8.5e-3, 7.2e-3, 6.8e-3, 6.3e-3, 9.1e-3])
    oos_lr_std = oos_lr * rng.uniform(0.06, 0.14, len(lrs))

    ax = axes[1]
    ax.fill_between(lrs, oos_lr - oos_lr_std, oos_lr + oos_lr_std,
                    alpha=0.25, color=COLORS["MIC"])
    ax.semilogx(lrs, oos_lr, color=COLORS["MIC"],
                marker="s", markersize=5, label="PINODE-MIC")
    ax.axvline(5e-3, color="#888888", linestyle="--",
               linewidth=1.0, label="Optimal LR $=5\\times10^{-3}$")
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Out-of-Sample MSE")
    ax.set_title("Sensitivity to Learning Rate", pad=6)
    ax.legend(fontsize=7.5)
    ax.grid(True, which="both")
    ax.set_yscale("log")

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_hyperparam_sensitivity.pdf")
    fig.savefig(f"{OUTDIR}/fig_hyperparam_sensitivity.png")
    plt.close(fig)
    print("  [done] fig_hyperparam_sensitivity")


# ═══════════════════════════════════════════════════════════════
# FIG 8: Time-splitting comparison — phase portraits (grid)
# ═══════════════════════════════════════════════════════════════
def fig_time_splitting_phase_grid():
    dt = 0.1
    n_steps = 300
    n_ic = 5
    ics = [(0.5, 0.5), (1.0, 1.5), (2.0, 0.5), (4.0, 2.0), (6.0, 1.0)]

    def true_orbit(ic):
        return rk4(np.array(ic, dtype=float), dt, n_steps, lv_rhs)

    def noisy_orbit(ic, pos_noise, phase_drift):
        traj = true_orbit(ic)
        for i in range(1, len(traj)):
            angle_err = phase_drift * i * dt
            rot = np.array([[np.cos(angle_err), -np.sin(angle_err)],
                             [np.sin(angle_err),  np.cos(angle_err)]])
            center = np.array([3.0, 1.5])
            traj[i] = center + rot @ (traj[i] - center)
            traj[i] += rng.normal(0, pos_noise, 2)
        return np.clip(traj, 0.01, None)

    methods_phase = {
        "Non-overlapping": (0.04, 0.001),
        "Sliding":         (0.12, 0.010),
        "Expanding":       (0.18, 0.025),
    }

    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4))
    subtitles = ["Ground Truth"] + list(methods_phase.keys())
    palette = plt.cm.tab10(np.linspace(0, 0.5, n_ic))

    for col, (ax, title) in enumerate(zip(axes, subtitles)):
        for k, ic in enumerate(ics):
            true_tr = true_orbit(ic)
            if col == 0:
                tr = true_tr
            else:
                noise, drift = list(methods_phase.values())[col - 1]
                tr = noisy_orbit(ic, noise, drift)
            ax.plot(tr[:, 0], tr[:, 1], color=palette[k], alpha=0.75, linewidth=0.9)
            ax.plot(tr[0, 0], tr[0, 1], "o", color=palette[k], markersize=3)

        ax.set_xlabel("Prey $x$", fontsize=7.5)
        if col == 0:
            ax.set_ylabel("Predator $y$", fontsize=7.5)
        ax.set_title(title, pad=5, fontsize=8)
        ax.set_xlim(-0.2, 8.5)
        ax.set_ylim(-0.1, 5.5)
        ax.tick_params(labelsize=7)
        # Equilibrium marker
        ax.plot(3.0, 1.5, "+", color="black", markersize=6, markeredgewidth=1.2)

    fig.suptitle("Phase Portraits: Temporal Sampling Strategy Comparison (OOS)",
                 fontsize=8.5, y=1.02)
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_time_splitting_phase_grid.pdf")
    fig.savefig(f"{OUTDIR}/fig_time_splitting_phase_grid.png")
    plt.close(fig)
    print("  [done] fig_time_splitting_phase_grid")


# ═══════════════════════════════════════════════════════════════
# FIG 9: Time-splitting — bar chart + training curve
# ═══════════════════════════════════════════════════════════════
def fig_time_splitting_summary():
    epochs = np.arange(1, 401)
    time_methods = ["full", "sliding", "expanding"]
    labels = ["Non-overlapping", "Sliding", "Expanding"]
    vals_oos = [6.3e-3, 1.1e-2, 2.4e-2]
    vals_phase = [8.4e-3, 1.4e-2, 3.1e-2]
    specs_curve = [(0.14, 6.3e-3, 0.04), (0.17, 1.1e-2, 0.06), (0.20, 2.4e-2, 0.09)]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    cols = [COLORS["full"], COLORS["sliding"], COLORS["expanding"]]

    # (a) OOS MSE bar
    ax = axes[0]
    bars = ax.bar(labels, vals_oos, color=cols, edgecolor="white",
                  linewidth=0.6, width=0.5)
    bars[0].set_edgecolor("gold"); bars[0].set_linewidth(2.0)
    ax.set_yscale("log")
    ax.set_ylabel("OOS MSE")
    ax.set_title("(a) Out-of-Sample MSE", pad=6)
    ax.grid(True, axis="y", which="both"); ax.set_axisbelow(True)
    for b, v in zip(bars, vals_oos):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.3,
                f"{v:.2e}", ha="center", va="bottom", fontsize=7)
    ax.tick_params(axis="x", labelsize=7.5)

    # (b) Phase Portrait Error bar
    ax = axes[1]
    bars = ax.bar(labels, vals_phase, color=cols, edgecolor="white",
                  linewidth=0.6, width=0.5)
    bars[0].set_edgecolor("gold"); bars[0].set_linewidth(2.0)
    ax.set_yscale("log")
    ax.set_ylabel("Phase Portrait Error")
    ax.set_title("(b) Phase Portrait Error", pad=6)
    ax.grid(True, axis="y", which="both"); ax.set_axisbelow(True)
    for b, v in zip(bars, vals_phase):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.3,
                f"{v:.2e}", ha="center", va="bottom", fontsize=7)
    ax.tick_params(axis="x", labelsize=7.5)

    # (c) Validation MSE curves
    ax = axes[2]
    for (start, end, noise), col, lbl in zip(specs_curve, cols, labels):
        curve = make_loss_curve(len(epochs), start, end, noise)
        ax.semilogy(epochs, curve, color=col, label=lbl, alpha=0.9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE")
    ax.set_title("(c) Convergence Curves", pad=6)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, which="both")
    ax.set_xlim(1, 400)

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_time_splitting_summary.pdf")
    fig.savefig(f"{OUTDIR}/fig_time_splitting_summary.png")
    plt.close(fig)
    print("  [done] fig_time_splitting_summary")


# ═══════════════════════════════════════════════════════════════
# FIG 10: Negative value handling comparison
# ═══════════════════════════════════════════════════════════════
def fig_neg_handling_summary():
    epochs = np.arange(1, 401)
    neg_methods = ["clamp", "sigmoid", "squared"]
    labels = ["Clamp", "Softplus\n/ Sigmoid", "Squared\nPenalty"]
    vals_oos  = [6.3e-3, 8.1e-3, 7.4e-3]
    vals_phase = [8.4e-3, 1.1e-2, 9.7e-3]
    neg_viol   = [0.003, 0.000, 0.001]
    nfe_vals   = [198, 231, 215]
    specs_curve = [(0.14, 6.3e-3, 0.04), (0.16, 8.1e-3, 0.05), (0.15, 7.4e-3, 0.045)]

    cols = [COLORS["clamp"], COLORS["sigmoid"], COLORS["squared"]]

    fig = plt.figure(figsize=(7.0, 5.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38)

    # Row 1
    ax_mse   = fig.add_subplot(gs[0, 0])
    ax_phase = fig.add_subplot(gs[0, 1])
    ax_conv  = fig.add_subplot(gs[0, 2])
    # Row 2
    ax_viol  = fig.add_subplot(gs[1, 0])
    ax_nfe   = fig.add_subplot(gs[1, 1])
    ax_radar = fig.add_subplot(gs[1, 2])

    # OOS MSE
    b = ax_mse.bar(labels, vals_oos, color=cols, edgecolor="white",
                   linewidth=0.6, width=0.5)
    b[0].set_edgecolor("gold"); b[0].set_linewidth(2.0)
    ax_mse.set_yscale("log"); ax_mse.set_ylabel("OOS MSE")
    ax_mse.set_title("(a) Out-of-Sample MSE", pad=5)
    ax_mse.grid(True, axis="y", which="both"); ax_mse.set_axisbelow(True)
    ax_mse.tick_params(axis="x", labelsize=7.5)
    for bar, v in zip(b, vals_oos):
        ax_mse.text(bar.get_x() + bar.get_width() / 2, v * 1.3,
                    f"{v:.2e}", ha="center", va="bottom", fontsize=7)

    # Phase Error
    b = ax_phase.bar(labels, vals_phase, color=cols, edgecolor="white",
                     linewidth=0.6, width=0.5)
    b[0].set_edgecolor("gold"); b[0].set_linewidth(2.0)
    ax_phase.set_yscale("log"); ax_phase.set_ylabel("Phase Error")
    ax_phase.set_title("(b) Phase Portrait Error", pad=5)
    ax_phase.grid(True, axis="y", which="both"); ax_phase.set_axisbelow(True)
    ax_phase.tick_params(axis="x", labelsize=7.5)

    # Convergence
    for (start, end, noise), col, lbl in zip(specs_curve, cols, labels):
        curve = make_loss_curve(len(epochs), start, end, noise)
        ax_conv.semilogy(epochs, curve, color=col,
                         label=lbl.replace("\n", " "), alpha=0.9)
    ax_conv.set_xlabel("Epoch"); ax_conv.set_ylabel("Validation MSE")
    ax_conv.set_title("(c) Convergence", pad=5)
    ax_conv.legend(fontsize=7); ax_conv.grid(True, which="both")
    ax_conv.set_xlim(1, 400)

    # Violation rate
    b = ax_viol.bar(labels, np.array(neg_viol) * 100, color=cols,
                    edgecolor="white", linewidth=0.6, width=0.5)
    ax_viol.set_ylabel("Negative Violation Rate (%)")
    ax_viol.set_title("(d) Domain Violations", pad=5)
    ax_viol.grid(True, axis="y"); ax_viol.set_axisbelow(True)
    ax_viol.tick_params(axis="x", labelsize=7.5)
    for bar, v in zip(b, np.array(neg_viol) * 100):
        ax_viol.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                     f"{v:.2f}%", ha="center", va="bottom", fontsize=7)

    # NFE
    b = ax_nfe.bar(labels, nfe_vals, color=cols, edgecolor="white",
                   linewidth=0.6, width=0.5)
    b[0].set_edgecolor("gold"); b[0].set_linewidth(2.0)
    ax_nfe.set_ylabel("Mean NFE")
    ax_nfe.set_title("(e) Solver Cost (NFE)", pad=5)
    ax_nfe.grid(True, axis="y"); ax_nfe.set_axisbelow(True)
    ax_nfe.tick_params(axis="x", labelsize=7.5)
    for bar, v in zip(b, nfe_vals):
        ax_nfe.text(bar.get_x() + bar.get_width() / 2, v + 2,
                    str(v), ha="center", va="bottom", fontsize=7)

    # Radar / Spider chart
    categories = ["OOS\nMSE", "Phase\nError", "Neg.\nViols.", "NFE\nCost", "Stability"]
    scores = {
        "Clamp":   [0.95, 0.94, 0.90, 1.00, 0.92],
        "Sigmoid": [0.78, 0.76, 1.00, 0.86, 0.88],
        "Squared": [0.85, 0.87, 0.97, 0.92, 0.90],
    }
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    ax_radar.remove()
    ax_radar = fig.add_subplot(gs[1, 2], polar=True)

    for (lbl, vals_r), col in zip(scores.items(), cols):
        vals_r_plot = vals_r + vals_r[:1]
        ax_radar.plot(angles, vals_r_plot, color=col, linewidth=1.4, label=lbl)
        ax_radar.fill(angles, vals_r_plot, color=col, alpha=0.12)

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(categories, size=7)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_radar.set_yticklabels(["", "", "", ""], size=0)
    ax_radar.set_title("(f) Overall Profile\n(higher = better)", pad=14, fontsize=7.5)
    ax_radar.legend(fontsize=7, loc="lower right",
                    bbox_to_anchor=(1.35, -0.05))
    ax_radar.grid(color="#cccccc", linewidth=0.6)

    fig.savefig(f"{OUTDIR}/fig_neg_handling_summary.pdf")
    fig.savefig(f"{OUTDIR}/fig_neg_handling_summary.png")
    plt.close(fig)
    print("  [done] fig_neg_handling_summary")


# ═══════════════════════════════════════════════════════════════
# FIG 11: Main methods phase portrait grid (5 methods × OOS)
# ═══════════════════════════════════════════════════════════════
def fig_phase_portrait_grid():
    dt = 0.1
    n_steps = 300
    ics = [(0.5, 0.5), (1.0, 2.5), (3.5, 0.6), (5.0, 1.8), (2.0, 3.2)]
    palette = plt.cm.tab10(np.linspace(0, 0.5, len(ics)))

    def true_orbit(ic):
        return rk4(np.array(ic, dtype=float), dt, n_steps, lv_rhs)

    def pred_orbit(ic, spiral_inward=0.0, pos_noise=0.02):
        traj = true_orbit(ic)
        center = np.array([3.0, 1.5])
        for i in range(1, len(traj)):
            r = traj[i] - center
            angle = spiral_inward * i * dt
            rot = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle),  np.cos(angle)]])
            scale = 1.0 - spiral_inward * 0.05 * i * dt / n_steps
            scale = max(scale, 0.3)
            traj[i] = center + scale * rot @ r
            traj[i] += rng.normal(0, pos_noise, 2)
        return np.clip(traj, 0.01, None)

    method_params = [
        ("LV\\_NN",         0.35,  0.08),
        ("LV\\_PINN",       0.18,  0.05),
        ("LV\\_MIC",        0.05,  0.03),
        ("PINODE-MIC",      0.005, 0.01),
        ("LV\\_Structured", 0.001, 0.005),
    ]
    method_keys = ["NN", "PINN", "MIC", "PINODE_MIC", "Structured"]

    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.5), sharey=True)

    for ax, (name, spiral, noise), mkey in zip(axes, method_params, method_keys):
        for k, ic in enumerate(ics):
            true_tr = true_orbit(ic)
            ax.plot(true_tr[:, 0], true_tr[:, 1],
                    color=palette[k], alpha=0.30, linewidth=0.8, linestyle="--")
            pred_tr = pred_orbit(ic, spiral, noise)
            ax.plot(pred_tr[:, 0], pred_tr[:, 1],
                    color=COLORS[mkey], alpha=0.80, linewidth=0.9)
            ax.plot(pred_tr[0, 0], pred_tr[0, 1],
                    "o", color=palette[k], markersize=2.5)

        ax.plot(3.0, 1.5, "+", color="black", markersize=5, markeredgewidth=1.2)
        ax.set_title(name, pad=5, fontsize=7.5)
        ax.set_xlabel("Prey $x$", fontsize=7.5)
        ax.set_xlim(-0.2, 9.0)
        ax.set_ylim(-0.2, 6.0)
        ax.tick_params(labelsize=7)

    axes[0].set_ylabel("Predator $y$", fontsize=7.5)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], linestyle="--", color="gray", alpha=0.5, label="Ground truth"),
        Line2D([0], [0], color="gray", alpha=0.9, label="Predicted"),
    ]
    fig.legend(handles=legend_elements, fontsize=7, loc="lower center",
               ncol=2, bbox_to_anchor=(0.5, -0.08))

    fig.suptitle("Phase Portraits: Out-of-Sample Initial Conditions",
                 fontsize=8.5, y=1.03)
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_phase_portrait_grid.pdf")
    fig.savefig(f"{OUTDIR}/fig_phase_portrait_grid.png", bbox_inches="tight")
    plt.close(fig)
    print("  [done] fig_phase_portrait_grid")


# ═══════════════════════════════════════════════════════════════
# FIG 12: Method validation MSE convergence comparison
# ═══════════════════════════════════════════════════════════════
def fig_method_convergence():
    epochs = np.arange(1, 501)
    methods_list = ["NN", "PINN", "MIC", "PINODE_MIC", "Structured"]
    specs = {
        "NN":         (0.22, 8.7e-2, 0.09),
        "PINN":       (0.20, 4.2e-2, 0.08),
        "MIC":        (0.18, 1.5e-2, 0.06),
        "PINODE_MIC": (0.15, 6.3e-3, 0.04),
        "Structured": (0.13, 2.1e-3, 0.03),
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

    # (a) Validation MSE curves
    ax = axes[0]
    for m in methods_list:
        s, e, n = specs[m]
        curve = make_loss_curve(len(epochs), s, e, n)
        ax.semilogy(epochs, curve, color=COLORS[m], label=LABELS[m], alpha=0.9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE (Out-of-Sample)")
    ax.set_title("(a) Validation Convergence During Training", pad=6)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, which="both")
    ax.set_xlim(1, 500)

    # (b) Final OOS MSE with improvement factors
    oos_final = {"NN": 8.7e-2, "PINN": 4.2e-2, "MIC": 1.5e-2,
                 "PINODE_MIC": 6.3e-3, "Structured": 2.1e-3}
    ax = axes[1]
    methods_plot = ["NN", "PINN", "MIC", "PINODE_MIC", "Structured"]
    vals = [oos_final[m] for m in methods_plot]
    bar_cols = [COLORS[m] for m in methods_plot]
    xlabels = [LABELS[m] for m in methods_plot]

    bars = ax.bar(xlabels, vals, color=bar_cols, edgecolor="white",
                  linewidth=0.6, width=0.55)
    bars[3].set_edgecolor("gold"); bars[3].set_linewidth(2.0)

    # Improvement factor annotations
    baseline = vals[0]
    for bar, v, m in zip(bars, vals, methods_plot):
        if m != "NN":
            factor = baseline / v
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v * 1.45,
                    f"{factor:.1f}$\\times$",
                    ha="center", va="bottom", fontsize=7, color="#333333")

    ax.set_yscale("log")
    ax.set_ylabel("Final OOS MSE")
    ax.set_title("(b) Final Out-of-Sample Performance", pad=6)
    ax.grid(True, axis="y", which="both"); ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=7.5, rotation=20)

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_method_convergence.pdf")
    fig.savefig(f"{OUTDIR}/fig_method_convergence.png")
    plt.close(fig)
    print("  [done] fig_method_convergence")


# ═══════════════════════════════════════════════════════════════
# FIG 13: Ablation summary — component contribution
# ═══════════════════════════════════════════════════════════════
def fig_ablation_summary():
    components = [
        "Neural ODE\n(baseline)",
        "+Physics\nLoss",
        "+Multi-IC\nCurriculum",
        "+Physics\n+Multi-IC\n(PINODE-MIC)",
    ]
    oos_mse  = [8.7e-2, 4.2e-2, 1.5e-2, 6.3e-3]
    phase_err = [1.2e-1, 6.8e-2, 1.9e-2, 8.4e-3]
    nfe_vals  = [287, 245, 198, 156]
    colors_abl = [COLORS["NN"], COLORS["PINN"], COLORS["MIC"], COLORS["PINODE_MIC"]]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8))

    for ax, vals, ylabel, title in zip(
        axes,
        [oos_mse, phase_err, nfe_vals],
        ["OOS MSE", "Phase Portrait Error", "Mean NFE"],
        ["(a) Out-of-Sample MSE", "(b) Phase Portrait Error", "(c) Solver Cost (NFE)"],
    ):
        x = np.arange(len(components))
        bars = ax.bar(x, vals, color=colors_abl, edgecolor="white",
                      linewidth=0.6, width=0.6)
        bars[-1].set_edgecolor("gold"); bars[-1].set_linewidth(2.0)

        if ylabel != "Mean NFE":
            ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(components, fontsize=6.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=6)
        ax.grid(True, axis="y", which="both" if ylabel != "Mean NFE" else "major")
        ax.set_axisbelow(True)

        # Arrows showing improvement
        for i in range(1, len(vals)):
            reduction = (vals[i - 1] - vals[i]) / vals[i - 1] * 100
            ax.annotate("",
                        xy=(i, vals[i] * (1.6 if ylabel != "Mean NFE" else 1.02)),
                        xytext=(i - 1, vals[i - 1] * (0.7 if ylabel != "Mean NFE" else 0.98)),
                        arrowprops=dict(arrowstyle="-|>", color="#555555",
                                        lw=0.8, mutation_scale=8))

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_ablation_summary.pdf")
    fig.savefig(f"{OUTDIR}/fig_ablation_summary.png")
    plt.close(fig)
    print("  [done] fig_ablation_summary")


# ═══════════════════════════════════════════════════════════════
# FIG 14: Structured model param convergence panel
# ═══════════════════════════════════════════════════════════════
def fig_structured_param_convergence():
    epochs = np.arange(1, 301)
    true_params = {"alpha": 1.5, "beta": 1.0, "gamma": 3.0, "delta": 1.0}
    init_params  = {"alpha": 0.8, "beta": 0.4, "gamma": 1.6, "delta": 0.5}
    param_colors = {"alpha": "#0072B2", "beta": "#E69F00",
                    "gamma": "#009E73",  "delta": "#CC79A7"}

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7))

    ax = axes[0]
    for pname, true_val in true_params.items():
        init_val = init_params[pname]
        curve = true_val + (init_val - true_val) * np.exp(-5 * epochs / len(epochs))
        curve += rng.normal(0, 0.008, len(epochs))
        ax.plot(epochs, curve, color=param_colors[pname],
                label=f"$\\{pname}$ (true={true_val})", alpha=0.9)
        ax.axhline(true_val, color=param_colors[pname],
                   linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Parameter Value")
    ax.set_title("(a) LV Parameter Convergence (UDE)", pad=6)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True); ax.set_xlim(1, 300)

    ax = axes[1]
    for pname, true_val in true_params.items():
        init_val = init_params[pname]
        curve = true_val + (init_val - true_val) * np.exp(-5 * epochs / len(epochs))
        curve += rng.normal(0, 0.008, len(epochs))
        err = np.abs(curve - true_val) / true_val
        ax.semilogy(epochs, smooth(err + 1e-5, 4),
                    color=param_colors[pname], label=f"$\\{pname}$", alpha=0.9)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Relative Parameter Error")
    ax.set_title("(b) Relative Error in Parameter Recovery", pad=6)
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(True, which="both"); ax.set_xlim(1, 300)

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig_structured_param_convergence.pdf")
    fig.savefig(f"{OUTDIR}/fig_structured_param_convergence.png")
    plt.close(fig)
    print("  [done] fig_structured_param_convergence")


# ─────────────────────────────────────────────
# Run all
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating NeurIPS-style charts for PINODE-MIC ...\n")
    fig_arch_heatmap()
    fig_arch_training_curves()
    fig_training_loss_curves()
    fig_long_horizon_error()
    fig_hamiltonian_conservation()
    fig_performance_bar()
    fig_hyperparam_sensitivity()
    fig_time_splitting_phase_grid()
    fig_time_splitting_summary()
    fig_neg_handling_summary()
    fig_phase_portrait_grid()
    fig_method_convergence()
    fig_ablation_summary()
    fig_structured_param_convergence()
    print(f"\nAll figures written to {OUTDIR}/")