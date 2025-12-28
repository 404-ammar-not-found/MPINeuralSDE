import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def smooth_curve(values, window=30):
    window = max(1, int(window))
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")

def reload_and_replot(log_dir: str, smooth_window: int = 30):
    log_dir = Path(log_dir)
    hist_file = log_dir / "training_history.json"
    with open(hist_file, "r") as f:
        hist = json.load(f)
        
    epochs = np.array(hist["epochs"])
    total = np.array(hist["total_loss"])
    data  = np.array(hist["data_loss"])
    phys  = np.array(hist["physics_loss"])

    # Apply smoothing
    total_s = smooth_curve(total, smooth_window)
    data_s  = smooth_curve(data,  smooth_window)
    phys_s  = smooth_curve(phys,  smooth_window)

    epochs_s = epochs[:len(total_s)]

    # -------------------------
    # Plot smoothed losses
    # -------------------------
    plt.figure(figsize=(10,6))

    plt.plot(epochs_s, total_s, linewidth=2.2, label=f"Total (smoothed w={smooth_window})")
    plt.plot(epochs_s, data_s,  linewidth=2.2, linestyle="--", label=f"Data (smoothed w={smooth_window})")
    plt.plot(epochs_s, phys_s,  linewidth=2.2, linestyle=":", label=f"Physics (smoothed w={smooth_window})")

    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Components (Smoothed)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out_path = log_dir / f"loss_components_smoothed_w{smooth_window}.png"
    plt.savefig(out_path, dpi=220)
    plt.close()

    print(f"[info] Saved smoothed loss plot to: {out_path}")
          

reload_and_replot("./logs/LV_PINN_MIC", smooth_window=50)

reload_and_replot("./logs/LV_NN", smooth_window=50)

reload_and_replot("./logs/LV_MIC", new_smooth_windowwindow=50)
