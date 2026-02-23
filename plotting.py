import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def smooth(arr, w=15):
    arr = np.asarray(arr, dtype=float)
    if arr.size < w or w <= 1:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode='valid')


def plot_training(history, out_path, rolling_window=15):
    ep = np.array(history["epochs"])
    tot = np.array(history["total_loss"])
    dat = np.array(history["data_loss"])
    phy = np.array(history["physics_loss"])
    val = np.array(history["val_mse"])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ep, tot, label="Total", alpha=0.6)
    ax.plot(ep, dat, '--', label="Data", alpha=0.6)
    if np.any(phy > 0):
        ax.plot(ep, phy, ':', label="Physics", alpha=0.6)
    ax.plot(ep, val, '-.', label="Val MSE", alpha=0.8)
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
    pred, true, times = np.asarray(pred), np.asarray(true), np.asarray(times)
    B = min(pred.shape[0], n)
    nc = 2
    nr = (B + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(12, 4 * nr))
    axes = np.atleast_1d(axes).flatten()
    for i in range(B):
        ax = axes[i]
        ax.plot(times, true[i, :, 0], 'b-')
        ax.plot(times, true[i, :, 1], 'r-')
        ax.plot(times, pred[i, :, 0], 'b--')
        ax.plot(times, pred[i, :, 1], 'r--')
        if test_ic is not None:
            ic = test_ic[i].cpu().numpy() if hasattr(test_ic[i], 'cpu') else test_ic[i]
            ax.set_title(f"IC:[{ic[0]:.2f},{ic[1]:.2f}]")
    for j in range(B, len(axes)):
        fig.delaxes(axes[j])
    if B > 0:
        axes[0].legend(["True x", "True y", "Pred x", "Pred y"])
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_phase(pred, true, out_path, title="Phase"):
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
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_param_convergence(history, out_path, true_params):
    if "params" not in history or not history["params"]:
        return
    ep = np.array(history["epochs"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, name in enumerate(['alpha', 'beta', 'gamma', 'delta']):
        ax = axes.flat[i]
        vals = [p[name] for p in history["params"]]
        ax.plot(ep, vals, 'b-', lw=2, label='Learned')
        ax.axhline(true_params[name], color='r', ls='--', lw=2, label=f'True={true_params[name]}')
        ax.set(xlabel='Epoch', ylabel=name, title=f'{name} convergence')
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_comparison(all_histories, metric_key, out_path, title="Comparison", ylabel="Value"):
    plt.figure(figsize=(12, 6))
    for name, hist in all_histories.items():
        vals = np.array(hist[metric_key])
        valid = ~np.isnan(vals)
        ep = np.array(hist["epochs"])
        plt.plot(ep[valid], vals[valid], label=name, lw=1.5)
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
