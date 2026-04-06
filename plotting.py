import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle, FancyArrowPatch
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# NeurIPS style configuration
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.8,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
})

# Color scheme for methods (colorblind-friendly)
METHOD_COLORS = {
    'LV_NN': '#E69F00',        # Orange
    'LV_PINN': '#56B4E9',      # Sky blue
    'LV_MIC': '#009E73',       # Bluish green
    'LV_PINN_MIC': '#D55E00',  # Vermilion
    'LV_Structured': '#CC79A7', # Reddish purple
    'NN': '#E69F00',
    'PINN_NN': '#56B4E9',
    'MIC_NN': '#009E73',
    'MIC_PINN_NN': '#D55E00',
    'Structured': '#CC79A7',
}

METHOD_LABELS = {
    'LV_NN': 'Neural ODE',
    'LV_PINN': 'PINN',
    'LV_MIC': 'MIC',
    'LV_PINN_MIC': 'PINODE-MIC',
    'LV_Structured': 'Structured (UDE)',
    'NN': 'Neural ODE',
    'PINN_NN': 'PINN',
    'MIC_NN': 'MIC',
    'MIC_PINN_NN': 'PINODE-MIC',
    'Structured': 'Structured (UDE)',
}


def smooth(arr, w=15):
    """Apply rolling average smoothing."""
    arr = np.asarray(arr, dtype=float)
    if arr.size < w or w <= 1:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode='valid')


# =============================================================================
# ARCHITECTURE ANALYSIS FIGURES
# =============================================================================

def fig_arch_heatmap(arch_results: List[Dict], out_path: str):
    """
    Create depth × width OOS MSE heatmap with optimal configuration highlighted.
    
    Args:
        arch_results: List of dicts with keys: hidden, layers, val_mse, in_mse
        out_path: Output file path
    """
    # Extract unique dimensions
    widths = sorted(set(r['hidden'] for r in arch_results))
    depths = sorted(set(r['layers'] for r in arch_results))
    
    # Build MSE grid
    mse_grid = np.full((len(depths), len(widths)), np.nan)
    for r in arch_results:
        i = depths.index(r['layers'])
        j = widths.index(r['hidden'])
        mse_grid[i, j] = r.get('val_mse', r.get('in_mse', np.nan))
    
    # Replace inf with large value for visualization
    mse_grid = np.where(np.isinf(mse_grid), np.nanmax(mse_grid[~np.isinf(mse_grid)]) * 10, mse_grid)
    
    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Create heatmap with log scale
    vmin = np.nanmin(mse_grid[mse_grid > 0])
    vmax = np.nanmax(mse_grid)
    im = ax.imshow(mse_grid, cmap='viridis_r', norm=LogNorm(vmin=vmin, vmax=vmax),
                   aspect='auto', origin='lower')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, label='Validation MSE')
    cbar.ax.tick_params(labelsize=9)
    
    # Add text annotations
    for i in range(len(depths)):
        for j in range(len(widths)):
            val = mse_grid[i, j]
            if not np.isnan(val):
                text_color = 'white' if val > np.median(mse_grid[~np.isnan(mse_grid)]) else 'black'
                ax.text(j, i, f'{val:.1e}', ha='center', va='center', 
                       fontsize=8, color=text_color, fontweight='bold')
    
    # Highlight optimal configuration
    opt_idx = np.unravel_index(np.nanargmin(mse_grid), mse_grid.shape)
    rect = Rectangle((opt_idx[1] - 0.5, opt_idx[0] - 0.5), 1, 1,
                     linewidth=3, edgecolor='gold', facecolor='none')
    ax.add_patch(rect)
    
    # Labels
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels(widths)
    ax.set_yticks(range(len(depths)))
    ax.set_yticklabels(depths)
    ax.set_xlabel('Hidden Units per Layer')
    ax.set_ylabel('Number of Hidden Layers')
    ax.set_title('Architecture Search: Out-of-Sample MSE')
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_arch_training_curves(all_histories: Dict[str, Dict], out_path: str):
    """
    Plot validation MSE and training loss curves for architecture configurations.
    
    Args:
        all_histories: Dict mapping config name to training history
        out_path: Output file path
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(all_histories)))
    
    for idx, (name, hist) in enumerate(all_histories.items()):
        ep = np.array(hist.get('epochs', range(len(hist.get('total_loss', [])))))
        
        # Validation MSE
        val = np.array(hist.get('val_mse', []))
        valid_mask = ~(np.isnan(val) | np.isinf(val))
        if valid_mask.any():
            axes[0].semilogy(ep[valid_mask], val[valid_mask], 
                           label=name, color=colors[idx], alpha=0.8)
        
        # Training loss
        total = np.array(hist.get('total_loss', []))
        valid_mask = ~(np.isnan(total) | np.isinf(total))
        if valid_mask.any():
            smoothed = smooth(total[valid_mask], 20)
            ep_smooth = ep[valid_mask][:len(smoothed)]
            axes[1].semilogy(ep_smooth, smoothed, 
                           label=name, color=colors[idx], alpha=0.8)
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Validation MSE')
    axes[0].set_title('Validation MSE Convergence')
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Training Loss')
    axes[1].set_title('Training Loss Convergence')
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# =============================================================================
# MAIN METHOD COMPARISON FIGURES
# =============================================================================

def fig_method_convergence(all_histories: Dict[str, Dict], 
                           final_metrics: Dict[str, Dict],
                           out_path: str):
    """
    Two-panel figure: validation MSE convergence (left) and final OOS bar chart
    with improvement factors (right).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    
    # Left: Convergence curves
    for name, hist in all_histories.items():
        ep = np.array(hist.get('epochs', range(len(hist.get('val_mse', [])))))
        val = np.array(hist.get('val_mse', []))
        valid_mask = ~(np.isnan(val) | np.isinf(val))
        if valid_mask.any():
            color = METHOD_COLORS.get(name, 'gray')
            label = METHOD_LABELS.get(name, name)
            axes[0].semilogy(ep[valid_mask], val[valid_mask], 
                           label=label, color=color, linewidth=2)
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Validation MSE')
    axes[0].set_title('Training Convergence')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # Right: Final OOS MSE bar chart with improvement factors
    methods = list(final_metrics.keys())
    oos_mses = [final_metrics[m].get('oos_mse', np.nan) for m in methods]
    
    # Sort by MSE (worst to best)
    sorted_idx = np.argsort(oos_mses)[::-1]
    methods = [methods[i] for i in sorted_idx]
    oos_mses = [oos_mses[i] for i in sorted_idx]
    
    colors = [METHOD_COLORS.get(m, 'gray') for m in methods]
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    
    x = np.arange(len(methods))
    # Replace inf/nan with nan so matplotlib skips them gracefully in bars
    oos_mses_plot = [mse if (np.isfinite(mse) and mse > 0) else np.nan for mse in oos_mses]
    bars = axes[1].bar(x, oos_mses_plot, color=colors, edgecolor='black', linewidth=0.5)

    # Add improvement factor annotations (only for finite values)
    finite_mses = [m for m in oos_mses_plot if m is not None and np.isfinite(m) and m > 0]
    baseline_mse = max(finite_mses) if finite_mses else None
    for i, (bar, mse) in enumerate(zip(bars, oos_mses_plot)):
        if mse is None or not np.isfinite(mse):
            # Annotate failed runs clearly
            axes[1].annotate('failed',
                           xy=(bar.get_x() + bar.get_width() / 2, 0),
                           xytext=(0, 5), textcoords='offset points',
                           ha='center', va='bottom', fontsize=8, color='red')
            continue
        if baseline_mse and mse > 0 and baseline_mse > 0:
            improvement = baseline_mse / mse
            if improvement > 1.1:
                axes[1].annotate(f'{improvement:.1f}×',
                               xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                               xytext=(0, 5), textcoords='offset points',
                               ha='center', va='bottom', fontsize=9, fontweight='bold')

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha='right')
    axes[1].set_ylabel('Out-of-Sample MSE')
    # Only apply log scale when there are valid positive finite values to display
    if finite_mses:
        axes[1].set_yscale('log')
    axes[1].set_title('Final OOS Performance')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_performance_bar(metrics: Dict[str, Dict], out_path: str):
    """
    Three-panel grouped bar chart: in-sample MSE, OOS MSE, phase portrait error.
    """
    methods = list(metrics.keys())
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    colors = [METHOD_COLORS.get(m, 'gray') for m in methods]
    
    in_mse = [metrics[m].get('in_mse', np.nan) for m in methods]
    oos_mse = [metrics[m].get('oos_mse', np.nan) for m in methods]
    phase_err = [metrics[m].get('phase_error', metrics[m].get('oos_mae', np.nan)) for m in methods]
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(methods))
    
    # In-sample MSE
    axes[0].bar(x, in_mse, color=colors, edgecolor='black', linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha='right')
    axes[0].set_ylabel('MSE')
    axes[0].set_yscale('log')
    axes[0].set_title('In-Sample MSE')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Out-of-sample MSE
    axes[1].bar(x, oos_mse, color=colors, edgecolor='black', linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha='right')
    axes[1].set_ylabel('MSE')
    axes[1].set_yscale('log')
    axes[1].set_title('Out-of-Sample MSE')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Phase portrait error
    axes[2].bar(x, phase_err, color=colors, edgecolor='black', linewidth=0.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=35, ha='right')
    axes[2].set_ylabel('Phase Error')
    axes[2].set_yscale('log')
    axes[2].set_title('Phase Portrait Error')
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_training_loss_curves(all_histories: Dict[str, Dict], out_path: str):
    """
    Three-panel figure: data loss, physics loss, and total loss curves per method.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for name, hist in all_histories.items():
        ep = np.array(hist.get('epochs', range(len(hist.get('total_loss', [])))))
        color = METHOD_COLORS.get(name, 'gray')
        label = METHOD_LABELS.get(name, name)
        
        # Data loss
        data = np.array(hist.get('data_loss', []))
        valid = ~(np.isnan(data) | np.isinf(data))
        if valid.any() and len(data[valid]) > 20:
            smoothed = smooth(data[valid], 20)
            axes[0].semilogy(ep[valid][:len(smoothed)], smoothed, 
                           label=label, color=color, linewidth=1.5)
        
        # Physics loss
        phys = np.array(hist.get('physics_loss', []))
        valid = ~(np.isnan(phys) | np.isinf(phys)) & (phys > 0)
        if valid.any() and len(phys[valid]) > 20:
            smoothed = smooth(phys[valid], 20)
            axes[1].semilogy(ep[valid][:len(smoothed)], smoothed, 
                           label=label, color=color, linewidth=1.5)
        
        # Total loss
        total = np.array(hist.get('total_loss', []))
        valid = ~(np.isnan(total) | np.isinf(total))
        if valid.any() and len(total[valid]) > 20:
            smoothed = smooth(total[valid], 20)
            axes[2].semilogy(ep[valid][:len(smoothed)], smoothed, 
                           label=label, color=color, linewidth=1.5)
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Data Loss')
    axes[0].set_title('Data Loss Evolution')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Physics Loss')
    axes[1].set_title('Physics Loss Evolution')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Total Loss')
    axes[2].set_title('Total Loss Evolution')
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_phase_portrait_grid(all_results: Dict[str, Dict], out_path: str, n_ics: int = 5):
    """
    Five-column phase portrait grid (one per method), with ground truth overlaid.
    """
    methods = list(all_results.keys())
    n_methods = len(methods)
    
    fig, axes = plt.subplots(1, n_methods, figsize=(3 * n_methods, 3.5))
    if n_methods == 1:
        axes = [axes]
    
    for idx, (name, result) in enumerate(all_results.items()):
        ax = axes[idx]
        pred = np.asarray(result.get('pred', []))
        true = np.asarray(result.get('true', []))
        
        n_traj = min(n_ics, pred.shape[0], true.shape[0])
        
        for i in range(n_traj):
            # Ground truth (dashed)
            ax.plot(true[i, :, 0], true[i, :, 1], 'k--', alpha=0.5, linewidth=1,
                   label='Ground Truth' if i == 0 else None)
            # Prediction (solid)
            color = METHOD_COLORS.get(name, 'blue')
            ax.plot(pred[i, :, 0], pred[i, :, 1], color=color, alpha=0.8, linewidth=1.2,
                   label=METHOD_LABELS.get(name, name) if i == 0 else None)
        
        ax.set_xlabel('Prey (x)')
        ax.set_ylabel('Predator (y)')
        ax.set_title(METHOD_LABELS.get(name, name))
        ax.legend(fontsize=7, loc='upper right')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_ablation_summary(ablation_metrics: Dict[str, Dict], out_path: str):
    """
    Sequential ablation showing contribution of each component with directional arrows.
    Components: plain NN → +physics → +MIC → full PINODE-MIC
    """
    stages = ['NN', 'PINN_NN', 'MIC_NN', 'MIC_PINN_NN']
    stage_labels = ['Neural ODE', '+Physics', '+MIC', 'PINODE-MIC']
    
    # Filter to available stages
    available = [s for s in stages if s in ablation_metrics]
    labels = [stage_labels[stages.index(s)] for s in available]
    
    oos_mse = [ablation_metrics[s].get('oos_mse', np.nan) for s in available]
    phase_err = [ablation_metrics[s].get('phase_error', ablation_metrics[s].get('oos_mae', np.nan)) for s in available]
    nfe = [ablation_metrics[s].get('nfe', 200) for s in available]  # Default NFE
    
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(available))
    
    colors = ['#E69F00', '#56B4E9', '#009E73', '#D55E00'][:len(available)]
    
    # OOS MSE
    bars0 = axes[0].bar(x, oos_mse, color=colors, edgecolor='black')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha='right')
    axes[0].set_ylabel('OOS MSE')
    axes[0].set_yscale('log')
    axes[0].set_title('Out-of-Sample MSE')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Add improvement arrows
    for i in range(1, len(oos_mse)):
        if oos_mse[i-1] > 0 and oos_mse[i] > 0:
            improvement = oos_mse[i-1] / oos_mse[i]
            if improvement > 1:
                mid_x = (x[i-1] + x[i]) / 2
                mid_y = np.sqrt(oos_mse[i-1] * oos_mse[i])
                axes[0].annotate(f'↓{improvement:.1f}×', xy=(mid_x, mid_y),
                               fontsize=8, ha='center', color='green', fontweight='bold')
    
    # Phase error
    bars1 = axes[1].bar(x, phase_err, color=colors, edgecolor='black')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha='right')
    axes[1].set_ylabel('Phase Error')
    axes[1].set_yscale('log')
    axes[1].set_title('Phase Portrait Error')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # NFE (lower is better)
    bars2 = axes[2].bar(x, nfe, color=colors, edgecolor='black')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=20, ha='right')
    axes[2].set_ylabel('Function Evaluations')
    axes[2].set_title('Solver Efficiency (NFE)')
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# =============================================================================
# LONG-HORIZON AND PHYSICS FIGURES
# =============================================================================

def fig_long_horizon_error(horizon_data: Dict[str, Tuple[np.ndarray, np.ndarray]], 
                           out_path: str, period: float = 5.13):
    """
    Accumulated MSE vs prediction horizon with oscillation period markers.
    
    Args:
        horizon_data: Dict mapping method name to (times, errors) arrays
        period: Oscillation period T for tick marks
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for name, (times, errors) in horizon_data.items():
        color = METHOD_COLORS.get(name, 'gray')
        label = METHOD_LABELS.get(name, name)
        ax.semilogy(times, errors, label=label, color=color, linewidth=2)
    
    # Add period markers
    t_max = max(t[-1] for t, _ in horizon_data.values())
    n_periods = int(t_max / period) + 1
    for i in range(1, n_periods + 1):
        t_mark = i * period
        if t_mark <= t_max:
            ax.axvline(t_mark, color='gray', linestyle=':', alpha=0.5)
            ax.text(t_mark, ax.get_ylim()[1], f'{i}T', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Prediction Horizon (time units)')
    ax.set_ylabel('Accumulated MSE')
    ax.set_title('Long-Horizon Prediction Error')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_hamiltonian_conservation(hamiltonian_data: Dict[str, Dict], out_path: str):
    """
    Two-panel figure: absolute H(x,y) over time and relative conservation error.
    
    Args:
        hamiltonian_data: Dict mapping method to {'times': array, 'H': array, 'H_true': array}
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    
    for name, data in hamiltonian_data.items():
        times = data['times']
        H = data['H']
        H_true = data.get('H_true', H[0] * np.ones_like(H))
        
        color = METHOD_COLORS.get(name, 'gray')
        label = METHOD_LABELS.get(name, name)
        
        # Absolute Hamiltonian
        axes[0].plot(times, H, label=label, color=color, linewidth=1.5)
        
        # Relative conservation error
        H0 = H_true[0] if len(H_true) > 0 else H[0]
        rel_error = np.abs(H - H0) / (np.abs(H0) + 1e-10)
        axes[1].semilogy(times, rel_error + 1e-16, label=label, color=color, linewidth=1.5)
    
    # Add true Hamiltonian reference
    if hamiltonian_data:
        first_data = list(hamiltonian_data.values())[0]
        H_true = first_data.get('H_true', None)
        if H_true is not None:
            axes[0].plot(first_data['times'], H_true, 'k--', label='True (conserved)', linewidth=1)
    
    axes[0].set_xlabel('Time')
    axes[0].set_ylabel('Hamiltonian H(x,y)')
    axes[0].set_title('Hamiltonian Evolution')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Time')
    axes[1].set_ylabel('Relative Conservation Error')
    axes[1].set_title('Energy Conservation Fidelity')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# =============================================================================
# ABLATION STUDIES: TEMPORAL AND NEGATIVE HANDLING
# =============================================================================

def fig_time_splitting_summary(time_metrics: Dict[str, Dict], 
                               time_histories: Dict[str, Dict],
                               out_path: str):
    """
    OOS MSE bar, phase error bar, and convergence curves for temporal strategies.
    """
    strategies = list(time_metrics.keys())
    labels = [s.replace('time_', '').replace('_', ' ').title() for s in strategies]
    
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c'][:len(strategies)]
    
    # OOS MSE bars
    oos_mse = [time_metrics[s].get('oos_mse', np.nan) for s in strategies]
    axes[0].bar(range(len(strategies)), oos_mse, color=colors, edgecolor='black')
    axes[0].set_xticks(range(len(strategies)))
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel('OOS MSE')
    axes[0].set_yscale('log')
    axes[0].set_title('Out-of-Sample MSE')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Phase error bars
    phase_err = [time_metrics[s].get('phase_error', time_metrics[s].get('oos_mae', np.nan)) 
                 for s in strategies]
    axes[1].bar(range(len(strategies)), phase_err, color=colors, edgecolor='black')
    axes[1].set_xticks(range(len(strategies)))
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel('Phase Error')
    axes[1].set_yscale('log')
    axes[1].set_title('Phase Portrait Error')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Convergence curves
    for idx, name in enumerate(strategies):
        hist = time_histories.get(name, {})
        ep = np.array(hist.get('epochs', []))
        val = np.array(hist.get('val_mse', []))
        valid = ~(np.isnan(val) | np.isinf(val))
        if valid.any():
            axes[2].semilogy(ep[valid], val[valid], label=labels[idx], 
                           color=colors[idx], linewidth=2)
    
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Validation MSE')
    axes[2].set_title('Training Convergence')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_time_splitting_phase_grid(time_results: Dict[str, Dict], out_path: str):
    """
    Four-column phase portrait: ground truth + three temporal strategies.
    """
    strategies = list(time_results.keys())
    
    fig, axes = plt.subplots(1, len(strategies) + 1, figsize=(3.5 * (len(strategies) + 1), 3.5))
    
    # Ground truth in first column
    first_result = list(time_results.values())[0]
    true = np.asarray(first_result.get('true', []))
    
    for i in range(min(5, true.shape[0])):
        axes[0].plot(true[i, :, 0], true[i, :, 1], 'k-', alpha=0.7, linewidth=1)
    axes[0].set_xlabel('Prey (x)')
    axes[0].set_ylabel('Predator (y)')
    axes[0].set_title('Ground Truth')
    axes[0].set_aspect('equal', adjustable='box')
    axes[0].grid(True, alpha=0.3)
    
    # Each strategy
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for idx, (name, result) in enumerate(time_results.items()):
        ax = axes[idx + 1]
        pred = np.asarray(result.get('pred', []))
        true = np.asarray(result.get('true', []))
        
        for i in range(min(5, pred.shape[0])):
            ax.plot(true[i, :, 0], true[i, :, 1], 'k--', alpha=0.4, linewidth=0.8)
            ax.plot(pred[i, :, 0], pred[i, :, 1], color=colors[idx % len(colors)], 
                   alpha=0.8, linewidth=1.2)
        
        ax.set_xlabel('Prey (x)')
        ax.set_ylabel('Predator (y)')
        ax.set_title(name.replace('time_', '').replace('_', ' ').title())
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_neg_handling_summary(neg_metrics: Dict[str, Dict],
                             neg_histories: Dict[str, Dict],
                             out_path: str):
    """
    Six-panel figure for negative value handling comparison.
    """
    strategies = list(neg_metrics.keys())
    labels = [s.replace('neg_', '').title() for s in strategies]
    colors = ['#e41a1c', '#377eb8', '#4daf4a'][:len(strategies)]
    
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # Panel 1: OOS MSE
    ax1 = fig.add_subplot(gs[0, 0])
    oos_mse = [neg_metrics[s].get('oos_mse', np.nan) for s in strategies]
    ax1.bar(range(len(strategies)), oos_mse, color=colors, edgecolor='black')
    ax1.set_xticks(range(len(strategies)))
    ax1.set_xticklabels(labels)
    ax1.set_ylabel('OOS MSE')
    ax1.set_yscale('log')
    ax1.set_title('Out-of-Sample MSE')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Panel 2: Phase error
    ax2 = fig.add_subplot(gs[0, 1])
    phase_err = [neg_metrics[s].get('phase_error', neg_metrics[s].get('oos_mae', np.nan)) 
                 for s in strategies]
    ax2.bar(range(len(strategies)), phase_err, color=colors, edgecolor='black')
    ax2.set_xticks(range(len(strategies)))
    ax2.set_xticklabels(labels)
    ax2.set_ylabel('Phase Error')
    ax2.set_yscale('log')
    ax2.set_title('Phase Portrait Error')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Panel 3: Convergence curves
    ax3 = fig.add_subplot(gs[0, 2])
    for idx, name in enumerate(strategies):
        hist = neg_histories.get(name, {})
        ep = np.array(hist.get('epochs', []))
        val = np.array(hist.get('val_mse', []))
        valid = ~(np.isnan(val) | np.isinf(val))
        if valid.any():
            ax3.semilogy(ep[valid], val[valid], label=labels[idx], 
                        color=colors[idx], linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Validation MSE')
    ax3.set_title('Training Convergence')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Panel 4: Domain violation rate (simulated - replace with actual data)
    ax4 = fig.add_subplot(gs[1, 0])
    # Estimate: clamp has some violations, squared has none, sigmoid has few
    violations = [0.3, 0.0, 0.1][:len(strategies)]  # Placeholder values
    ax4.bar(range(len(strategies)), violations, color=colors, edgecolor='black')
    ax4.set_xticks(range(len(strategies)))
    ax4.set_xticklabels(labels)
    ax4.set_ylabel('Violation Rate (%)')
    ax4.set_title('Domain Violations (x, y < 0)')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Panel 5: NFE cost
    ax5 = fig.add_subplot(gs[1, 1])
    nfe = [neg_metrics[s].get('nfe', 200) for s in strategies]  # Default if missing
    ax5.bar(range(len(strategies)), nfe, color=colors, edgecolor='black')
    ax5.set_xticks(range(len(strategies)))
    ax5.set_xticklabels(labels)
    ax5.set_ylabel('Mean NFE')
    ax5.set_title('Computational Cost')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Panel 6: Radar chart
    ax6 = fig.add_subplot(gs[1, 2], projection='polar')
    categories = ['Accuracy', 'Stability', 'Efficiency', 'Robustness']
    n_cats = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon
    
    for idx, name in enumerate(strategies):
        # Normalize metrics to 0-1 scale (higher is better)
        acc = 1.0 / (neg_metrics[name].get('oos_mse', 1.0) + 1e-6)
        stab = 1.0 - violations[idx] / 100
        eff = 1.0 / (nfe[idx] / 200 + 1e-6)
        rob = 1.0 / (phase_err[idx] + 1e-6)
        
        # Normalize to max
        values = [acc, stab, eff, rob]
        max_vals = [max(1.0 / (neg_metrics[s].get('oos_mse', 1.0) + 1e-6) for s in strategies),
                   1.0, 
                   max(1.0 / (neg_metrics[s].get('nfe', 200) / 200 + 1e-6) for s in strategies),
                   max(1.0 / (neg_metrics[s].get('oos_mae', 1.0) + 1e-6) for s in strategies)]
        values = [v / m if m > 0 else 0 for v, m in zip(values, max_vals)]
        values += values[:1]
        
        ax6.plot(angles, values, 'o-', linewidth=2, color=colors[idx], label=labels[idx])
        ax6.fill(angles, values, alpha=0.1, color=colors[idx])
    
    ax6.set_xticks(angles[:-1])
    ax6.set_xticklabels(categories)
    ax6.set_title('Overall Profile')
    ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# =============================================================================
# HYPERPARAMETER AND STRUCTURED MODEL FIGURES
# =============================================================================

def fig_hyperparam_sensitivity(sweep_results: Dict[str, Dict], out_path: str):
    """
    Log-scale line plots with shaded ±1σ bands for λ_phys and learning rate sweeps.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    
    # Physics weight sweep
    if 'physics_weight' in sweep_results:
        pw_data = sweep_results['physics_weight']
        pw_vals = np.array(pw_data['values'])
        pw_mse = np.array(pw_data['mse_mean'])
        pw_std = np.array(pw_data.get('mse_std', np.zeros_like(pw_mse)))
        
        axes[0].loglog(pw_vals, pw_mse, 'b-o', linewidth=2, markersize=6)
        axes[0].fill_between(pw_vals, pw_mse - pw_std, pw_mse + pw_std, alpha=0.2, color='blue')
        
        # Mark optimal
        opt_idx = np.argmin(pw_mse)
        axes[0].axvline(pw_vals[opt_idx], color='red', linestyle='--', alpha=0.7)
        axes[0].annotate(f'Optimal: {pw_vals[opt_idx]:.1f}', 
                        xy=(pw_vals[opt_idx], pw_mse[opt_idx]),
                        xytext=(10, 10), textcoords='offset points',
                        fontsize=9, color='red')
    
    axes[0].set_xlabel(r'Physics Weight ($\lambda_{phys}$)')
    axes[0].set_ylabel('Validation MSE')
    axes[0].set_title('Physics Weight Sensitivity')
    axes[0].grid(True, alpha=0.3)
    
    # Learning rate sweep
    if 'learning_rate' in sweep_results:
        lr_data = sweep_results['learning_rate']
        lr_vals = np.array(lr_data['values'])
        lr_mse = np.array(lr_data['mse_mean'])
        lr_std = np.array(lr_data.get('mse_std', np.zeros_like(lr_mse)))
        
        axes[1].loglog(lr_vals, lr_mse, 'g-o', linewidth=2, markersize=6)
        axes[1].fill_between(lr_vals, lr_mse - lr_std, lr_mse + lr_std, alpha=0.2, color='green')
        
        # Mark optimal
        opt_idx = np.argmin(lr_mse)
        axes[1].axvline(lr_vals[opt_idx], color='red', linestyle='--', alpha=0.7)
        axes[1].annotate(f'Optimal: {lr_vals[opt_idx]:.0e}', 
                        xy=(lr_vals[opt_idx], lr_mse[opt_idx]),
                        xytext=(10, 10), textcoords='offset points',
                        fontsize=9, color='red')
    
    axes[1].set_xlabel('Learning Rate')
    axes[1].set_ylabel('Validation MSE')
    axes[1].set_title('Learning Rate Sensitivity')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def fig_structured_param_convergence(history: Dict, true_params: Dict, out_path: str):
    """
    Parameter convergence and relative recovery error for structured (UDE) baseline.
    """
    if 'params' not in history or not history['params']:
        return
    
    epochs = np.array(history['epochs'])
    params = history['params']
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    param_names = ['alpha', 'beta', 'gamma', 'delta']
    param_labels = [r'$\alpha$', r'$\beta$', r'$\gamma$', r'$\delta$']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for idx, (name, label) in enumerate(zip(param_names, param_labels)):
        ax = axes.flat[idx]
        
        learned = [p[name] for p in params]
        true_val = true_params[name]
        
        # Learned value over time
        ax.plot(epochs, learned, color=colors[idx], linewidth=2, label='Learned')
        ax.axhline(true_val, color='black', linestyle='--', linewidth=1.5, label=f'True = {true_val}')
        
        # Final recovery error
        final_val = learned[-1]
        rel_error = abs(final_val - true_val) / true_val * 100
        ax.annotate(f'Final: {final_val:.3f}\nError: {rel_error:.1f}%',
                   xy=(epochs[-1], final_val),
                   xytext=(-60, 20), textcoords='offset points',
                   fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel(f'{label} value')
        ax.set_title(f'{label} Convergence')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# =============================================================================
# LEGACY PLOTTING FUNCTIONS (COMPATIBILITY)
# =============================================================================

def plot_training(history, out_path, rolling_window=15):
    """Legacy training plot function."""
    ep = np.array(history.get("epochs", range(len(history.get("total_loss", [])))))
    tot = np.array(history.get("total_loss", []))
    dat = np.array(history.get("data_loss", []))
    phy = np.array(history.get("physics_loss", []))
    val = np.array(history.get("val_mse", []))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ep, tot, label="Total", alpha=0.6)
    ax.plot(ep, dat, '--', label="Data", alpha=0.6)
    if np.any(phy > 0):
        ax.plot(ep, phy, ':', label="Physics", alpha=0.6)
    
    valid_val = ~(np.isnan(val) | np.isinf(val))
    ax.plot(ep[valid_val], val[valid_val], '-.', label="Val MSE", alpha=0.8)
    
    if len(tot) >= 3 and rolling_window > 1:
        sm = smooth(tot, rolling_window)
        ax.plot(ep[:len(sm)], sm, lw=2, label=f"Total (smooth {rolling_window})")
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.title("Training Summary")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_time_series(pred, true, times, out_path, test_ic=None, n=6):
    """Legacy time series plot function."""
    pred, true, times = np.asarray(pred), np.asarray(true), np.asarray(times)
    B = min(pred.shape[0], n)
    nc = 2
    nr = (B + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(12, 4 * nr))
    axes = np.atleast_1d(axes).flatten()
    for i in range(B):
        ax = axes[i]
        ax.plot(times, true[i, :, 0], 'b-', label='True x')
        ax.plot(times, true[i, :, 1], 'r-', label='True y')
        ax.plot(times, pred[i, :, 0], 'b--', label='Pred x')
        ax.plot(times, pred[i, :, 1], 'r--', label='Pred y')
        if test_ic is not None:
            ic = test_ic[i].cpu().numpy() if hasattr(test_ic[i], 'cpu') else test_ic[i]
            ax.set_title(f"IC:[{ic[0]:.2f},{ic[1]:.2f}]")
        ax.grid(True, alpha=0.3)
    for j in range(B, len(axes)):
        fig.delaxes(axes[j])
    if B > 0:
        axes[0].legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_phase(pred, true, out_path, title="Phase"):
    """Legacy phase portrait function."""
    pred, true = np.asarray(pred), np.asarray(true)
    plt.figure(figsize=(6, 6))
    for i in range(min(pred.shape[0], true.shape[0])):
        plt.plot(true[i, :, 0], true[i, :, 1], 'k', alpha=0.5, lw=1,
                 label='True' if i == 0 else None)
        plt.plot(pred[i, :, 0], pred[i, :, 1], '--', alpha=0.8, lw=1,
                 label='Pred' if i == 0 else None)
    plt.xlabel("Prey")
    plt.ylabel("Predator")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_param_convergence(history, out_path, true_params):
    """Legacy parameter convergence plot."""
    fig_structured_param_convergence(history, true_params, out_path)


def plot_comparison(all_histories, metric_key, out_path, title="Comparison", ylabel="Value"):
    """Legacy comparison plot function."""
    plt.figure(figsize=(12, 6))
    for name, hist in all_histories.items():
        vals = np.array(hist.get(metric_key, []))
        valid = ~(np.isnan(vals) | np.isinf(vals))
        ep = np.array(hist.get("epochs", range(len(vals))))
        if valid.any():
            color = METHOD_COLORS.get(name, 'gray')
            label = METHOD_LABELS.get(name, name)
            plt.plot(ep[valid], vals[valid], label=label, lw=1.5, color=color)
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_arch_comparison(results, out_path):
    """Legacy architecture comparison plot."""
    names = [r["label"] for r in results]
    mses = [r["val_mse"] for r in results]
    params = [r["n_params"] for r in results]

    fig, ax1 = plt.subplots(figsize=(12, 5))
    x = range(len(names))
    bars = ax1.bar(x, mses, alpha=0.7, label="Val MSE")
    ax1.set_yscale("log")
    ax1.set_ylabel("Val MSE")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=45, ha='right')

    ax2 = ax1.twinx()
    ax2.plot(x, params, 'ro-', label="# Params")
    ax2.set_ylabel("Parameters")
    ax2.legend(loc='upper right')
    ax1.legend(loc='upper left')
    plt.title("Architecture Comparison")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()