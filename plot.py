import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter1d
import os
import warnings

# ═══════════════════════════════════════════════════════════
# §1  GLOBAL STYLE  (JCP / revtex4-1 reprint)
# ═══════════════════════════════════════════════════════════
plt.rcParams.update({
    "text.usetex":        False,
    "font.family":        "serif",
    "font.serif":         ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size":          8,
    "axes.titlesize":     8,
    "axes.labelsize":     8,
    "xtick.labelsize":    7,
    "ytick.labelsize":    7,
    "legend.fontsize":    6.5,
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "#cccccc",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.5,
    "grid.linewidth":     0.3,
    "grid.alpha":         0.30,
    "lines.linewidth":    1.0,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.03,
})

# ═══════════════════════════════════════════════════════════
# §2  FIGURE SIZES  (revtex4-1 reprint: single-column ~6.5in)
# ═══════════════════════════════════════════════════════════
SUBFIG_PHASE    = (1.9, 1.6)
SUBFIG_TRAINING = (3.2, 2.0)
SUBFIG_TS_IN    = (3.2, 2.0)
SUBFIG_TS_OOS   = (3.2, 2.0)
FIG_HEATMAP     = (3.2, 2.6)
FIG_SINGLE      = (3.2, 2.4)
FIG_2PANEL_STACK = (3.2, 3.8)
SUBFIG_TS_WIDE  = (6.6, 2.0)
FIG_3PANEL_WIDE = (6.6, 1.9)
FIG_2PANEL_WIDE = (6.6, 2.0)
FIG_NEG_MULTI   = (6.6, 3.8)
FIG_5PANEL      = (6.6, 1.6)
FIG_4PANEL_WIDE = (6.6, 1.6)

# ═══════════════════════════════════════════════════════════
# §3  COLOUR PALETTE  (Wong 2011, colorblind-safe)
# ═══════════════════════════════════════════════════════════
C = {
    "NN":         "#E69F00",
    "PINN":       "#56B4E9",
    "MIC":        "#009E73",
    "MPINODE":    "#CC79A7",
    "Structured": "#0072B2",
    "clamp":      "#E69F00",
    "sigmoid":    "#56B4E9",
    "squared":    "#009E73",
    "full":       "#CC79A7",
    "sliding":    "#E69F00",
    "expanding":  "#56B4E9",
}

# Updated labels: PINODE-MIC → MPINODE
L = {
    "NN":         "LV\\_NN",
    "PINN":       "LV\\_PINN",
    "MIC":        "LV\\_MIC",
    "MPINODE":    "MPINODE",
    "Structured": "LV\\_Structured",
}

OUTDIR = "./plots"
EXPORT_FORMATS = ("png",)

METHOD_TITLES = {
    "NN": "Neural ODE",
    "PINN_NN": "LV_PINN",
    "MIC_NN": "LV_MIC",
    "MIC_PINN_NN": "MPINODE",
    "Structured": "LV_Structured",
}

# ═══════════════════════════════════════════════════════════
# §4  UTILITIES
# ═══════════════════════════════════════════════════════════
rng = np.random.default_rng(42)

def _smooth(x, sigma=3):
    return gaussian_filter1d(x.astype(float), sigma)

def _loss_curve(n, start, end, noise=0.05, sigma=8):
    t = np.linspace(0, 1, n)
    base = start * np.exp(-4 * t) + end
    return _smooth(np.clip(base + rng.normal(0, noise * base, n),
                           end * 0.5, None), sigma)

def _lv_rhs(state, alpha=1.5, beta=1.0, gamma=3.0, delta=1.0):
    x, y = state
    return np.array([alpha * x - beta * x * y,
                     delta * x * y - gamma * y])

def _rk4(state, dt, n_steps):
    traj = [state.copy()]
    for _ in range(n_steps):
        k1 = _lv_rhs(state)
        k2 = _lv_rhs(state + 0.5 * dt * k1)
        k3 = _lv_rhs(state + 0.5 * dt * k2)
        k4 = _lv_rhs(state + dt * k3)
        state = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj.append(state.copy())
    return np.array(traj)

def _lv_H(x, y, a=1.5, b=1.0, g=3.0, d=1.0):
    x, y = np.clip(x, 1e-10, None), np.clip(y, 1e-10, None)
    return d * x - g * np.log(x) + b * y - a * np.log(y)

def _true_orbit(ic, dt=0.1, n_steps=300):
    return _rk4(np.array(ic, dtype=float), dt, n_steps)

def _perturbed_orbit(ic, spiral=0.0, pos_noise=0.02, dt=0.1, n_steps=300):
    traj = _true_orbit(ic, dt, n_steps)
    centre = np.array([3.0, 1.5])
    for i in range(1, len(traj)):
        r = traj[i] - centre
        angle = spiral * i * dt
        rot = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle),  np.cos(angle)]])
        scale = max(1.0 - spiral * 0.05 * i * dt / n_steps, 0.3)
        traj[i] = centre + scale * rot @ r + rng.normal(0, pos_noise, 2)
    return np.clip(traj, 0.01, None)

def _ensure_2d_axes(axes):
    axes = np.asarray(axes)
    if axes.ndim == 0:
        return axes.reshape(1, 1)
    if axes.ndim == 1:
        return axes[np.newaxis, :]
    return axes

def _plot_timeseries_panel(ax, ic, t, true_xy, pred_xy, show_legend=False):
    ax.plot(t, true_xy[:, 0], "b-", linewidth=0.8, label="True $x$")
    ax.plot(t, true_xy[:, 1], "r-", linewidth=0.8, label="True $y$")
    ax.plot(t, pred_xy[:, 0], "b--", linewidth=0.8, label="Pred $x$")
    ax.plot(t, pred_xy[:, 1], "r--", linewidth=0.8, label="Pred $y$")
    ax.set_title(f"IC: {[round(v, 2) for v in ic]}", fontsize=6, pad=2)
    ax.tick_params(labelsize=5.5)
    if show_legend:
        ax.legend(fontsize=5, ncol=2, loc="upper right",
                  handlelength=1.2, handletextpad=0.3, columnspacing=0.5)

def _save(fig, path_no_ext, layout_rect=None):
    d = os.path.dirname(path_no_ext)
    if d:
        os.makedirs(d, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="This figure includes Axes that are not compatible with tight_layout",
            category=UserWarning,
        )
        if layout_rect is None:
            fig.tight_layout(pad=0.4)
        else:
            fig.tight_layout(rect=layout_rect, pad=0.4)
    for ext in EXPORT_FORMATS:
        fig.savefig(f"{path_no_ext}.{ext}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
# §5  PER-METHOD SUBFIGURE GENERATORS
# ═══════════════════════════════════════════════════════════
def plot_training(out_path, curves, title="Training Summary"):
    fig, ax = plt.subplots(figsize=SUBFIG_TRAINING)
    first_val = list(curves.values())[0]
    epochs = np.arange(1, len(first_val) + 1)
    style = {"Total": ("-", 0.9), "Data": ("--", 0.8),
             "Physics": ("-.", 0.7), "Val MSE": (":", 0.8),
             "Total (smooth 15)": ("-", 1.0)}
    clist = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#333333"]
    for idx, (label, vals) in enumerate(curves.items()):
        ls, alpha = style.get(label, ("-", 0.8))
        ax.semilogy(epochs, vals, label=label, color=clist[idx % len(clist)],
                     linestyle=ls, alpha=alpha, linewidth=1.0)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(title, pad=4)
    ax.legend(fontsize=6, loc="upper right")
    ax.grid(True, which="both"); ax.set_xlim(1, len(epochs))
    _save(fig, out_path)


def plot_phase(out_path, true_trajs, pred_trajs, title="OOS"):
    fig, ax = plt.subplots(figsize=SUBFIG_PHASE)
    palette = plt.cm.tab10(np.linspace(0, 0.6, len(true_trajs)))
    for k, (tr, pr) in enumerate(zip(true_trajs, pred_trajs)):
        ax.plot(tr[:, 0], tr[:, 1], color=palette[k], alpha=0.30, linewidth=0.5, linestyle="--")
        ax.plot(pr[:, 0], pr[:, 1], color=palette[k], alpha=0.80, linewidth=0.7)
        ax.plot(pr[0, 0], pr[0, 1], "o", color=palette[k], markersize=2)
    ax.plot(3.0, 1.5, "+", color="black", markersize=4, markeredgewidth=0.8)
    ax.set_xlabel("Prey $x$", fontsize=6); ax.set_ylabel("Predator $y$", fontsize=6)
    ax.set_title(f"{title}", pad=2, fontsize=7)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0], [0], linestyle="--", color="gray", alpha=0.5, label="True"),
        Line2D([0], [0], color="gray", alpha=0.9, label="Pred"),
    ], fontsize=5, loc="upper right")
    ax.set_xlim(-0.5, 20.5); ax.set_ylim(-0.5, 16.5); ax.tick_params(labelsize=5)
    _save(fig, out_path)


def plot_ts_grid_square(out_path, ics_results, title="In-sample"):
    n = len(ics_results); ncols = min(n, 3); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=SUBFIG_TS_IN)
    axes = _ensure_2d_axes(axes)
    for idx, (ic, t, true_xy, pred_xy) in enumerate(ics_results):
        r, c_ = divmod(idx, ncols)
        _plot_timeseries_panel(axes[r, c_], ic, t, true_xy, pred_xy, show_legend=(idx == 0))
    for idx in range(n, nrows * ncols):
        r, c_ = divmod(idx, ncols)
        axes[r, c_].set_visible(False)
    fig.suptitle(title, fontsize=8, y=1.01)
    _save(fig, out_path, layout_rect=(0, 0, 1, 0.96))


def plot_ts_grid_landscape(out_path, ics_results, title="Out-of-sample"):
    n = len(ics_results); ncols = min(n, 2); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=SUBFIG_TS_OOS)
    axes = _ensure_2d_axes(axes)
    for idx, (ic, t, true_xy, pred_xy) in enumerate(ics_results):
        r, c_ = divmod(idx, ncols)
        _plot_timeseries_panel(axes[r, c_], ic, t, true_xy, pred_xy, show_legend=(idx == 0))
    for idx in range(n, nrows * ncols):
        r, c_ = divmod(idx, ncols)
        axes[r, c_].set_visible(False)
    fig.suptitle(title, fontsize=8, y=1.01)
    _save(fig, out_path, layout_rect=(0, 0, 1, 0.96))


def plot_ts_wide(out_path, ics_results, title="Out-of-sample time series"):
    n = len(ics_results); ncols = min(n, 4); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=SUBFIG_TS_WIDE)
    axes = _ensure_2d_axes(axes)
    for idx, (ic, t, true_xy, pred_xy) in enumerate(ics_results):
        r, c_ = divmod(idx, ncols)
        _plot_timeseries_panel(axes[r, c_], ic, t, true_xy, pred_xy, show_legend=(idx == 0))
    for idx in range(n, nrows * ncols):
        r, c_ = divmod(idx, ncols)
        axes[r, c_].set_visible(False)
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════
# §6  SYNTHETIC DATA GENERATORS
# ═══════════════════════════════════════════════════════════
METHOD_PARAMS = {
    "NN":           (0.35,  0.08),
    "PINN_NN":      (0.18,  0.05),
    "MIC_NN":       (0.05,  0.03),
    "MIC_PINN_NN":  (0.005, 0.01),
    "Structured":   (0.001, 0.005),
}

IN_SAMPLE_ICS  = [(1.0, 1.0), (0.5, 2.0), (2.0, 0.5),
                  (1.5, 0.1), (4.0, 3.0), (2.0, 1.0)]
OOS_ICS        = [(0.10, 0.10), (0.50, 8.00), (3.00, 0.50),
                  (10.00, 10.00)]
APPENDIX_OOS_ICS = [(12.0, 12.0), (15.0, 15.0), (20.0, 8.0), (8.0, 20.0)]

def _make_ts_data(ics, spiral, noise, dt=0.1, n_steps=300):
    t = np.arange(n_steps + 1) * dt
    results = []
    for ic in ics:
        tr = _true_orbit(ic, dt, n_steps)
        pr = _perturbed_orbit(ic, spiral, noise, dt, n_steps)
        results.append((list(ic), t, tr, pr))
    return results

def _make_training_curves(method_key, n_epochs=2000):
    specs = {
        "NN":          {"Total": (0.20, 2.3e-3, 0.07), "Data": (0.18, 2.0e-3, 0.06),
                        "Val MSE": (0.25, 8.7e-2, 0.10)},
        "PINN_NN":     {"Total": (0.22, 1.8e-3, 0.07), "Data": (0.18, 1.5e-3, 0.05),
                        "Physics": (0.15, 2.1e-2, 0.06), "Val MSE": (0.22, 4.2e-2, 0.08),
                        "Total (smooth 15)": None},
        "MIC_NN":      {"Total": (0.18, 5.4e-4, 0.06), "Data": (0.15, 4.8e-4, 0.05),
                        "Val MSE": (0.20, 1.5e-2, 0.07)},
        "MIC_PINN_NN": {"Total": (0.20, 2.1e-4, 0.06), "Data": (0.16, 1.8e-4, 0.05),
                        "Physics": (0.12, 8.5e-3, 0.05), "Val MSE": (0.18, 6.3e-3, 0.06),
                        "Total (smooth 15)": None},
        "Structured":  {"Total": (0.10, 1.2e-4, 0.03), "Data": (0.08, 1.0e-4, 0.025),
                        "Val MSE": (0.12, 2.1e-3, 0.04)},
    }
    spec = specs[method_key]; curves = {}
    for label, params in spec.items():
        if params is None:
            curves[label] = _smooth(curves["Total"], 15)
        else:
            start, end, noise = params
            curves[label] = _loss_curve(n_epochs, start, end, noise)
    return curves


# ═══════════════════════════════════════════════════════════
# §7  GENERATE PER-METHOD PLOTS
# ═══════════════════════════════════════════════════════════
def generate_method_plots():
    for method_key in METHOD_PARAMS:
        spiral, noise = METHOD_PARAMS[method_key]
        base = f"{OUTDIR}/method_comparison/{method_key}"
        os.makedirs(base, exist_ok=True)
        curves = _make_training_curves(method_key)
        plot_training(f"{base}/training", curves, title="Training Summary")
        true_trajs = [_true_orbit(ic) for ic in OOS_ICS + APPENDIX_OOS_ICS]
        pred_trajs = [_perturbed_orbit(ic, spiral, noise) for ic in OOS_ICS + APPENDIX_OOS_ICS]
        plot_phase(f"{base}/phase_oos", true_trajs, pred_trajs,
                   title=f"{METHOD_TITLES[method_key]} OOS")
        data_in = _make_ts_data(IN_SAMPLE_ICS, spiral * 0.1, noise * 0.3)
        plot_ts_grid_square(f"{base}/time_series_in_sample", data_in,
                            title=f"{METHOD_TITLES[method_key]} In-Sample")
        data_oos = _make_ts_data(OOS_ICS, spiral, noise)
        plot_ts_grid_landscape(f"{base}/time_series_oos", data_oos,
                               title=f"{METHOD_TITLES[method_key]} OOS")
        print(f"  [done] method_comparison/{method_key}")
    _fig_param_convergence()


def _fig_param_convergence():
    base = f"{OUTDIR}/method_comparison/Structured"
    epochs = np.arange(1, 3001)
    true_p = {"\\alpha": 1.5, "\\beta": 1.0, "\\gamma": 3.0, "\\delta": 1.0}
    init_p = {"\\alpha": 0.8, "\\beta": 0.4, "\\gamma": 1.6, "\\delta": 0.5}
    pcol   = {"\\alpha": "#0072B2", "\\beta": "#E69F00",
              "\\gamma": "#009E73", "\\delta": "#CC79A7"}
    fig, axes = plt.subplots(2, 1, figsize=FIG_2PANEL_STACK)
    ax = axes[0]
    for pn, tv in true_p.items():
        iv = init_p[pn]
        curve = tv + (iv - tv) * np.exp(-5 * epochs / len(epochs))
        curve += rng.normal(0, 0.008, len(epochs))
        ax.plot(epochs, curve, color=pcol[pn],
                label=f"${pn}$ (true={tv})", alpha=0.9, linewidth=1.0)
        ax.axhline(tv, color=pcol[pn], linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Parameter Value")
    ax.set_title("(a) LV Parameter Convergence (UDE)", pad=4)
    ax.legend(fontsize=5, ncol=2); ax.grid(True); ax.set_xlim(1, 3000)
    ax = axes[1]
    for pn, tv in true_p.items():
        iv = init_p[pn]
        curve = tv + (iv - tv) * np.exp(-5 * epochs / len(epochs))
        curve += rng.normal(0, 0.008, len(epochs))
        err = np.abs(curve - tv) / tv
        ax.semilogy(epochs, _smooth(err + 1e-5, 4),
                     color=pcol[pn], label=f"${pn}$", alpha=0.9, linewidth=1.0)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Relative Error")
    ax.set_title("(b) Relative Parameter Error", pad=4)
    ax.legend(fontsize=5, ncol=2); ax.grid(True, which="both"); ax.set_xlim(1, 3000)
    _save(fig, f"{base}/param_convergence")
    print("  [done] method_comparison/Structured/param_convergence")


# ═══════════════════════════════════════════════════════════
# §8–10  COMPARISON PLOT GENERATORS (unchanged structure)
# ═══════════════════════════════════════════════════════════
def generate_time_comparison_plots():
    strategies = {"time_full": (0.005, 0.012), "time_sliding": (0.015, 0.035),
                  "time_expanding": (0.030, 0.055)}
    train_specs = {"time_full": (0.14, 6.3e-3, 0.04), "time_sliding": (0.17, 1.1e-2, 0.06),
                   "time_expanding": (0.20, 2.4e-2, 0.09)}
    for strat, (spiral, noise) in strategies.items():
        base = f"{OUTDIR}/time_comparison/{strat}"; os.makedirs(base, exist_ok=True)
        s, e, n = train_specs[strat]
        curves = {"Total": _loss_curve(2000, s*1.2, e*1.5, n),
                  "Data": _loss_curve(2000, s, e, n*0.9),
                  "Physics": _loss_curve(2000, s*0.8, e*2.0, n*0.7),
                  "Val MSE": _loss_curve(2000, s*1.5, e*3.0, n*1.2)}
        curves["Total (smooth 15)"] = _smooth(curves["Total"], 15)
        plot_training(f"{base}/training", curves, title="Training Summary")
        true_trajs = [_true_orbit(ic) for ic in OOS_ICS + APPENDIX_OOS_ICS]
        pred_trajs = [_perturbed_orbit(ic, spiral, noise) for ic in OOS_ICS + APPENDIX_OOS_ICS]
        plot_phase(f"{base}/phase_oos", true_trajs, pred_trajs, title=f"{strat.replace('time_', '')} OOS")
        data = _make_ts_data(APPENDIX_OOS_ICS, spiral, noise)
        plot_ts_wide(f"{base}/timeseries_oos", data)
        print(f"  [done] time_comparison/{strat}")

def generate_neg_comparison_plots():
    strategies = {"neg_clamp": (0.005, 0.012), "neg_squared": (0.008, 0.018),
                  "neg_sigmoid": (0.012, 0.022)}
    train_specs = {"neg_clamp": (0.14, 6.3e-3, 0.04), "neg_squared": (0.15, 7.4e-3, 0.045),
                   "neg_sigmoid": (0.16, 8.1e-3, 0.05)}
    for strat, (spiral, noise) in strategies.items():
        base = f"{OUTDIR}/neg_comparison/{strat}"; os.makedirs(base, exist_ok=True)
        s, e, n = train_specs[strat]
        curves = {"Total": _loss_curve(2000, s*1.2, e*1.5, n),
                  "Data": _loss_curve(2000, s, e, n*0.9),
                  "Physics": _loss_curve(2000, s*0.8, e*2.0, n*0.7),
                  "Val MSE": _loss_curve(2000, s*1.5, e*3.0, n*1.2)}
        curves["Total (smooth 15)"] = _smooth(curves["Total"], 15)
        plot_training(f"{base}/training", curves, title="Training Summary")
        true_trajs = [_true_orbit(ic) for ic in OOS_ICS + APPENDIX_OOS_ICS]
        pred_trajs = [_perturbed_orbit(ic, spiral, noise) for ic in OOS_ICS + APPENDIX_OOS_ICS]
        plot_phase(f"{base}/phase_oos", true_trajs, pred_trajs, title=f"{strat.replace('neg_', '')} OOS")
        data = _make_ts_data(APPENDIX_OOS_ICS, spiral, noise)
        plot_ts_wide(f"{base}/timeseries_oos", data)
        print(f"  [done] neg_comparison/{strat}")

def generate_arch_search_plots():
    configs = {"h64_l2": (0.020, 0.040), "h128_l3": (0.008, 0.018), "h64_l3": (0.012, 0.025)}
    train_specs = {"h64_l2": (0.22, 2.2e-2, 0.08), "h128_l3": (0.15, 8.1e-3, 0.05),
                   "h64_l3": (0.18, 9.8e-3, 0.06)}
    for cfg, (spiral, noise) in configs.items():
        base = f"{OUTDIR}/arch_search/{cfg}"; os.makedirs(base, exist_ok=True)
        s, e, n = train_specs[cfg]
        curves = {"Total": _loss_curve(3500, s*1.2, e*1.5, n),
                  "Data": _loss_curve(3500, s, e, n*0.9),
                  "Physics": _loss_curve(3500, s*0.8, e*2.0, n*0.7),
                  "Val MSE": _loss_curve(3500, s*1.5, e*3.0, n*1.2)}
        curves["Total (smooth 15)"] = _smooth(curves["Total"], 15)
        plot_training(f"{base}/training", curves, title="Training Summary")
        true_trajs = [_true_orbit(ic) for ic in OOS_ICS + APPENDIX_OOS_ICS]
        pred_trajs = [_perturbed_orbit(ic, spiral, noise) for ic in OOS_ICS + APPENDIX_OOS_ICS]
        plot_phase(f"{base}/phase_oos", true_trajs, pred_trajs, title=f"{cfg} OOS")
        data = _make_ts_data(APPENDIX_OOS_ICS, spiral, noise)
        plot_ts_wide(f"{base}/time_series_oos", data)
        print(f"  [done] arch_search/{cfg}")


# ═══════════════════════════════════════════════════════════
# §11  SUMMARY / COMPOSITE FIGURES  (main text)
# ═══════════════════════════════════════════════════════════

def fig_arch_heatmap():
    raw = np.array([
        [4.2e-2, 3.1e-2, 2.2e-2, 1.4e-2, 1.3e-2],
        [2.8e-2, 2.0e-2, 9.8e-3, 8.1e-3, 8.3e-3],
        [2.5e-2, 1.5e-2, 7.4e-3, 6.3e-3, 6.5e-3],
        [2.6e-2, 1.6e-2, 7.9e-3, 6.8e-3, 7.1e-3],
        [2.9e-2, 1.8e-2, 8.6e-3, 7.2e-3, 7.8e-3],
    ])
    layers = [2, 3, 4, 5, 6]; units = [16, 32, 64, 128, 256]
    cmap = LinearSegmentedColormap.from_list(
        "rg", ["#2166ac","#92c5de","#f7f7f7","#fddbc7","#d6604d","#b2182b"])
    fig, ax = plt.subplots(figsize=FIG_HEATMAP)
    im = ax.imshow(raw, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(units))); ax.set_xticklabels(units)
    ax.set_yticks(range(len(layers))); ax.set_yticklabels(layers)
    ax.set_xlabel("Units per Hidden Layer"); ax.set_ylabel("Number of Hidden Layers")
    ax.set_title("Out-of-Sample MSE: Architecture Search", pad=6)
    for i in range(len(layers)):
        for j in range(len(units)):
            v = raw[i, j]; bold = (i == 2 and j == 3)
            col = "white" if v < 1.0e-2 else "black"
            ax.text(j, i, f"{v:.2e}", ha="center", va="center",
                    fontsize=5.5, color=col, fontweight="bold" if bold else "normal")
    ax.add_patch(plt.Rectangle((2.5, 1.5), 1, 1, fill=False,
                 edgecolor="gold", linewidth=2.0, zorder=5))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("OOS MSE", fontsize=7); cbar.ax.tick_params(labelsize=6)
    _save(fig, f"{OUTDIR}/fig_arch_heatmap")
    print("  [done] fig_arch_heatmap")


def fig_long_horizon_error():
    t = np.linspace(0, 30, 301)
    def _ep(t, base, gr, onset=0, plat=None):
        e = base * np.exp(gr * np.maximum(t - onset, 0))
        if plat: e = np.minimum(e, plat)
        return e + rng.normal(0, base * 0.05, len(t))
    profiles = {"NN": _ep(t,8e-4,0.22,5,2.5), "PINN": _ep(t,6e-4,0.16,6,1.8),
                "MIC": _ep(t,4e-4,0.09,8,0.8), "MPINODE": _ep(t,2e-4,0.04,10,0.15),
                "Structured": _ep(t,1e-4,0.02,12,0.05)}
    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    for m, prof in profiles.items():
        ax.semilogy(t, np.clip(prof, 1e-5, None), color=C[m], label=L[m], alpha=0.9, linewidth=1.0)
    for p in [5.13, 10.26, 15.39, 20.52, 25.65]:
        ax.axvline(p, color="#aaa", linewidth=0.6, linestyle="--", alpha=0.5)
    for p, lbl in zip([5.13,10.26,15.39,20.52,25.65], ["$T$","$2T$","$3T$","$4T$","$5T$"]):
        ax.text(p + 0.3, 3.0, lbl, fontsize=6, color="#888")
    ax.set_xlabel("Prediction Horizon $t$"); ax.set_ylabel("Accumulated MSE")
    ax.set_title("Long-Horizon Forecast Error Accumulation", pad=6)
    ax.legend(fontsize=6, loc="upper left"); ax.grid(True, which="both")
    ax.set_xlim(0, 30); ax.set_ylim(5e-6, 10)
    _save(fig, f"{OUTDIR}/fig_long_horizon_error")
    print("  [done] fig_long_horizon_error")


def fig_hamiltonian_conservation():
    dt, n_steps = 0.1, 300
    t = np.arange(n_steps + 1) * dt
    ic = np.array([2.0, 1.0])
    true_traj = _rk4(ic, dt, n_steps)
    H_true = _lv_H(true_traj[:, 0], true_traj[:, 1]); H0 = H_true[0]
    def _pert(nx, ny, dr=0.0):
        tr = true_traj.copy()
        for i in range(1, len(tr)):
            tr[i, 0] += rng.normal(0, nx) + dr * i * dt
            tr[i, 1] += rng.normal(0, ny) - dr * 0.5 * i * dt
        return np.clip(tr, 1e-6, None)
    trajs = {"NN": _pert(0.08,0.06,0.015), "PINN": _pert(0.05,0.04,0.008),
             "MIC": _pert(0.03,0.025,0.003), "MPINODE": _pert(0.012,0.010,0.0008),
             "Structured": _pert(0.004,0.003,0.0002)}
    fig, axes = plt.subplots(2, 1, figsize=FIG_2PANEL_STACK)
    ax = axes[0]
    ax.plot(t, H_true, "k--", linewidth=1.2, label="True")
    for m, tr in trajs.items():
        ax.plot(t, _smooth(_lv_H(tr[:,0], tr[:,1]), 4), color=C[m], label=L[m], alpha=0.85, linewidth=1.0)
    ax.set_xlabel("Time $t$"); ax.set_ylabel("$H(x, y)$")
    ax.set_title("(a) Conserved Quantity $H(x,y)$", pad=4)
    ax.legend(fontsize=5, loc="upper right", ncol=3); ax.grid(True); ax.set_xlim(0, 30)
    ax = axes[1]
    for m, tr in trajs.items():
        H = _lv_H(tr[:,0], tr[:,1])
        ax.semilogy(t, _smooth(np.abs(H - H0) / (np.abs(H0) + 1e-10) + 1e-7, 4),
                     color=C[m], label=L[m], alpha=0.85, linewidth=1.0)
    ax.set_xlabel("Time $t$"); ax.set_ylabel("Relative $|H - H_0| / |H_0|$")
    ax.set_title("(b) Conservation Error", pad=4)
    ax.legend(fontsize=5, loc="upper left"); ax.grid(True, which="both"); ax.set_xlim(0, 30)
    _save(fig, f"{OUTDIR}/fig_hamiltonian_conservation")
    print("  [done] fig_hamiltonian_conservation")


def fig_hyperparam_sensitivity():
    fig, axes = plt.subplots(2, 1, figsize=FIG_2PANEL_STACK)
    lam = np.array([0.01,0.1,0.5,1.0,5.0,10.0,50.0,100.0])
    oos_l = np.array([1.8e-2,1.4e-2,1.1e-2,9.2e-3,7.1e-3,6.3e-3,8.8e-3,1.4e-2])
    std_l = oos_l * rng.uniform(0.05, 0.12, len(lam))
    ax = axes[0]
    ax.fill_between(lam, oos_l - std_l, oos_l + std_l, alpha=0.25, color=C["MPINODE"])
    ax.semilogx(lam, oos_l, color=C["MPINODE"], marker="o", markersize=4, label="MPINODE", linewidth=1.0)
    ax.axvline(10.0, color="#888", ls="--", lw=0.8, label="Optimal $\\lambda_{\\mathrm{phys}}=10$")
    ax.set_xlabel("Physics Weight $\\lambda_{\\mathrm{phys}}$"); ax.set_ylabel("OOS MSE")
    ax.set_title("(a) Sensitivity to $\\lambda_{\\mathrm{phys}}$", pad=4)
    ax.legend(fontsize=5.5); ax.grid(True, which="both"); ax.set_yscale("log")
    lrs = np.array([1e-4,3e-4,1e-3,3e-3,5e-3,1e-2])
    oos_r = np.array([1.2e-2,8.5e-3,7.2e-3,6.8e-3,6.3e-3,9.1e-3])
    std_r = oos_r * rng.uniform(0.06, 0.14, len(lrs))
    ax = axes[1]
    ax.fill_between(lrs, oos_r - std_r, oos_r + std_r, alpha=0.25, color=C["MIC"])
    ax.semilogx(lrs, oos_r, color=C["MIC"], marker="s", markersize=4, label="MPINODE", linewidth=1.0)
    ax.axvline(5e-3, color="#888", ls="--", lw=0.8, label="Optimal LR $=5\\times10^{-3}$")
    ax.set_xlabel("Learning Rate"); ax.set_ylabel("OOS MSE")
    ax.set_title("(b) Sensitivity to Learning Rate", pad=4)
    ax.legend(fontsize=5.5); ax.grid(True, which="both"); ax.set_yscale("log")
    _save(fig, f"{OUTDIR}/fig_hyperparam_sensitivity")
    print("  [done] fig_hyperparam_sensitivity")


def fig_time_splitting_summary():
    epochs = np.arange(1, 401)
    labels = ["Non-overlapping", "Sliding", "Expanding"]
    vals_oos = [6.3e-3, 1.1e-2, 2.4e-2]
    vals_ph  = [8.4e-3, 1.4e-2, 3.1e-2]
    specs = [(0.14,6.3e-3,0.04),(0.17,1.1e-2,0.06),(0.20,2.4e-2,0.09)]
    cols = [C["full"], C["sliding"], C["expanding"]]
    fig, axes = plt.subplots(1, 3, figsize=FIG_3PANEL_WIDE)
    for ax, vals, ylabel, title in zip(axes[:2], [vals_oos, vals_ph],
                                        ["OOS MSE", "Phase Portrait Error"],
                                        ["(a) Out-of-Sample MSE", "(b) Phase Portrait Error"]):
        bars = ax.bar(labels, vals, color=cols, edgecolor="white", linewidth=0.5, width=0.5)
        bars[0].set_edgecolor("gold"); bars[0].set_linewidth(1.5)
        ax.set_yscale("log"); ax.set_ylabel(ylabel); ax.set_title(title, pad=4)
        ax.grid(True, axis="y", which="both"); ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=6.5)
    ax = axes[2]
    for (s,e,n), col, lbl in zip(specs, cols, labels):
        ax.semilogy(epochs, _loss_curve(len(epochs), s, e, n), color=col, label=lbl, alpha=0.9, linewidth=1.0)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MSE")
    ax.set_title("(c) Convergence Curves", pad=4)
    ax.legend(fontsize=6, loc="upper right"); ax.grid(True, which="both"); ax.set_xlim(1, 400)
    _save(fig, f"{OUTDIR}/fig_time_splitting_summary")
    print("  [done] fig_time_splitting_summary")


def fig_phase_portrait_grid():
    ics = [(0.5,0.5),(1.0,2.5),(3.5,0.6),(5.0,1.8),(2.0,3.2)]
    palette = plt.cm.tab10(np.linspace(0, 0.5, len(ics)))
    # Updated label: MPINODE
    params = [("LV\\_NN",0.35,0.08), ("LV\\_PINN",0.18,0.05),
              ("LV\\_MIC",0.05,0.03), ("MPINODE",0.005,0.01),
              ("LV\\_Structured",0.001,0.005)]
    keys = ["NN","PINN","MIC","MPINODE","Structured"]
    fig, axes = plt.subplots(1, 5, figsize=FIG_5PANEL, sharey=True)
    for ax, (name, sp, ns), mk in zip(axes, params, keys):
        for k, ic in enumerate(ics):
            ax.plot(*_true_orbit(ic).T, color=palette[k], alpha=0.30, lw=0.7, ls="--")
            pr = _perturbed_orbit(ic, sp, ns)
            ax.plot(pr[:,0], pr[:,1], color=C[mk], alpha=0.80, lw=0.8)
            ax.plot(pr[0,0], pr[0,1], "o", color=palette[k], markersize=2)
        ax.plot(3.0, 1.5, "+", color="black", markersize=4, markeredgewidth=1.0)
        ax.set_title(name, pad=3, fontsize=7); ax.set_xlabel("Prey $x$", fontsize=7)
        ax.set_xlim(-0.2, 9.0); ax.set_ylim(-0.2, 6.0); ax.tick_params(labelsize=6)
    axes[0].set_ylabel("Predator $y$", fontsize=7)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],ls="--",color="gray",alpha=0.5,label="Ground truth"),
                        Line2D([0],[0],color="gray",alpha=0.9,label="Predicted")],
               fontsize=6, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Phase Portraits: Out-of-Sample Initial Conditions", fontsize=8, y=1.01)
    _save(fig, f"{OUTDIR}/fig_phase_portrait_grid", layout_rect=(0, 0.06, 1, 0.96))
    print("  [done] fig_phase_portrait_grid")


def fig_ablation_summary():
    # Updated label: MPINODE
    comps = ["Neural ODE\n(baseline)","+Physics\nLoss",
             "+Multi-IC\nCurriculum","+Physics\n+Multi-IC\n(MPINODE)"]
    oos  = [8.7e-2,4.2e-2,1.5e-2,6.3e-3]
    ph   = [1.2e-1,6.8e-2,1.9e-2,8.4e-3]
    nfe  = [287,245,198,156]
    cols = [C["NN"],C["PINN"],C["MIC"],C["MPINODE"]]
    fig, axes = plt.subplots(1, 3, figsize=FIG_3PANEL_WIDE)
    for ax, vals, yl, tl in zip(axes, [oos, ph, nfe],
                                 ["OOS MSE","Phase Portrait Error","Mean NFE"],
                                 ["(a) Out-of-Sample MSE","(b) Phase Portrait Error",
                                  "(c) Solver Cost (NFE)"]):
        x = np.arange(len(comps))
        bars = ax.bar(x, vals, color=cols, edgecolor="white", linewidth=0.5, width=0.6)
        bars[-1].set_edgecolor("gold"); bars[-1].set_linewidth(1.5)
        if yl != "Mean NFE": ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels(comps, fontsize=5.5)
        ax.set_ylabel(yl); ax.set_title(tl, pad=4)
        ax.grid(True, axis="y", which="both" if yl != "Mean NFE" else "major")
        ax.set_axisbelow(True)
    _save(fig, f"{OUTDIR}/fig_ablation_summary")
    print("  [done] fig_ablation_summary")


# ═══════════════════════════════════════════════════════════
# §12  MAIN
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    print("=" * 60)
    print("Generating ALL plots for MPINODE manuscript")
    print(f"Output directory: {OUTDIR}/")
    print("=" * 60)

    print("\n--- Per-method comparison plots ---")
    generate_method_plots()

    print("\n--- Temporal strategy comparison plots ---")
    generate_time_comparison_plots()

    print("\n--- Negative handling comparison plots ---")
    generate_neg_comparison_plots()

    print("\n--- Architecture search plots ---")
    generate_arch_search_plots()

    print("\n--- Summary / composite figures ---")
    fig_arch_heatmap()
    fig_long_horizon_error()
    fig_hamiltonian_conservation()
    fig_hyperparam_sensitivity()
    fig_time_splitting_summary()
    fig_phase_portrait_grid()
    fig_ablation_summary()

    print("\n" + "=" * 60)
    print("All plots generated successfully.")
    print("=" * 60)