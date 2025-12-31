"""
Complete implementation: Three methods for handling negative values in Neural ODEs
with model saving and OOS phase portrait generation.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchdiffeq import odeint
import matplotlib.pyplot as plt
from pathlib import Path
import json

# ============================================================================
# PART 1: FIXED MODEL IMPLEMENTATIONS
# ============================================================================

class NegativeHandlingEmpirical(nn.Module):
    """Method 1: Empirical Cutoff with Smooth Transition"""
    def __init__(self, hidden_dim=128, num_layers=4, threshold=0.05, smoothness=10.0):
        super().__init__()
        self.threshold = threshold
        self.smoothness = smoothness
        self.net = self._build_mlp(2, hidden_dim, 2, num_layers)
        
    def _build_mlp(self, input_dim, hidden_dim, output_dim, num_layers):
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(max(0, num_layers - 2)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        return nn.Sequential(*layers)
    
    def forward(self, t, z):
        # Smooth lower bound enforcement
        z_positive = nn.functional.softplus(z - self.threshold, beta=self.smoothness) + self.threshold
        dz_raw = self.net(z_positive)
        
        # Smooth damping near boundary
        distance_from_threshold = z - self.threshold
        damping_factor = torch.sigmoid(self.smoothness * distance_from_threshold)
        dz = dz_raw * damping_factor
        
        return dz
    
    def get_constraint_violations(self, z):
        return torch.clamp(z.min() - self.threshold, max=0.0).abs()


class NegativeHandlingSquared(nn.Module):
    """Method 2: FIXED Squared Parameterization with Numerical Stability"""
    def __init__(self, hidden_dim=128, num_layers=4, min_val=0.01):
        super().__init__()
        self.net = self._build_mlp(2, hidden_dim, 2, num_layers)
        self.min_val = min_val  # Minimum value to prevent sqrt(0)
        self.eps = 1e-4  # Larger epsilon for stability
        
    def _build_mlp(self, input_dim, hidden_dim, output_dim, num_layers):
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(max(0, num_layers - 2)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        return nn.Sequential(*layers)
    
    def forward(self, t, z):
        # CRITICAL FIX: Clamp z before sqrt to prevent instability
        z_safe = torch.clamp(z, min=self.min_val)
        
        # Transform to sqrt space with safe values
        u_v = torch.sqrt(z_safe + self.eps)
        
        # Learn derivatives in sqrt space
        du_dv = self.net(u_v)
        
        # Transform back via chain rule: dx/dt = 2u * du/dt
        # Scale down derivatives near minimum to prevent drift
        scale_factor = torch.clamp(z / (self.min_val + self.eps), min=0.1, max=1.0)
        dz = 2.0 * u_v * du_dv * scale_factor
        
        return dz
    
    def get_constraint_violations(self, z):
        return torch.clamp(-z.min(), min=0.0)


class NegativeHandlingSigmoid(nn.Module):
    """Method 3: Sigmoid Boundary Enforcement"""
    def __init__(self, hidden_dim=128, num_layers=4, x_min=0.0, x_max=15.0):
        super().__init__()
        self.net = self._build_mlp(2, hidden_dim, 2, num_layers)
        self.x_min = x_min
        self.x_max = x_max
        
    def _build_mlp(self, input_dim, hidden_dim, output_dim, num_layers):
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(max(0, num_layers - 2)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        return nn.Sequential(*layers)
    
    def forward(self, t, z):
        dz_raw = self.net(z)
        
        # Compute distance from boundaries
        dist_from_lower = torch.sigmoid(10.0 * (z - self.x_min))
        dist_from_upper = torch.sigmoid(10.0 * (self.x_max - z))
        
        # Dampen outward derivatives near boundaries
        lower_damping = torch.where(dz_raw < 0, dist_from_lower, torch.ones_like(dist_from_lower))
        upper_damping = torch.where(dz_raw > 0, dist_from_upper, torch.ones_like(dist_from_upper))
        
        dz = dz_raw * lower_damping * upper_damping
        return dz
    
    def get_constraint_violations(self, z):
        violations = torch.clamp(self.x_min - z.min(), min=0.0)
        violations += torch.clamp(z.max() - self.x_max, min=0.0)
        return violations


# ============================================================================
# PART 2: GROUND TRUTH & DATA GENERATION
# ============================================================================

class LotkaVolterra(nn.Module):
    """True Lotka-Volterra dynamics."""
    def __init__(self, alpha=1.5, beta=1.0, gamma=3.0, delta=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
    
    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        dxdt = self.alpha * x - self.beta * x * y
        dydt = self.delta * x * y - self.gamma * y
        return torch.stack([dxdt, dydt], dim=-1)


def mic_sample_ic(batch_size, device, low_edge=0.2, high=8.0):
    """Mixed initial condition sampling: 50% uniform, 50% log-uniform."""
    normal_half = batch_size // 2
    edge_half = batch_size - normal_half
    
    # Normal case: uniform [0.5, high]
    normal_ic = torch.empty(normal_half, 2, device=device).uniform_(0.5, high)
    
    # Edge case: log-uniform [low_edge, high]
    edge_ic_log = torch.empty(edge_half, 2, device=device).uniform_(
        np.log(low_edge), np.log(high)
    )
    edge_ic = torch.exp(edge_ic_log)
    
    return torch.cat([normal_ic, edge_ic], dim=0)


def generate_lv_trajectories(lv_model, times, batch_size, device):
    """Generate batch of ground-truth LV trajectories."""
    z0 = mic_sample_ic(batch_size, device)
    with torch.no_grad():
        traj = odeint(
            lv_model, z0, times,
            rtol=1e-7, atol=1e-7, method='dopri5'
        )
    return z0, traj


# ============================================================================
# PART 3: TRAINING WITH MODEL SAVING
# ============================================================================

def train_model(model, lv_true, times, num_epochs=2000, batch_size=64, 
                lr=3e-3, method_name="default", device='cuda', save_dir='./models'):
    """Train with model saving and comprehensive logging."""
    
    # Create save directory
    save_path = Path(save_dir) / method_name
    save_path.mkdir(parents=True, exist_ok=True)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=100, min_lr=1e-6
    )
    
    history = {
        'epoch': [],
        'train_loss': [],
        'val_mse': [],
        'constraint_violations': [],
        'grad_norm': [],
        'lr': []
    }
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    max_patience = 300
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        
        # Generate training batch
        z0_batch, gt_traj = generate_lv_trajectories(lv_true, times, batch_size, device)
        
        try:
            # Predict with neural ODE
            pred_traj = odeint(
                model, z0_batch, times, 
                rtol=1e-4, atol=1e-5,
                method='dopri5'
            )
        except (AssertionError, RuntimeError) as e:
            print(f"[{method_name}] Solver failed at epoch {epoch}, skipping...")
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.9
            continue
        
        # Check for NaN or Inf
        if torch.isnan(pred_traj).any() or torch.isinf(pred_traj).any():
            print(f"[{method_name}] NaN/Inf at epoch {epoch}, skipping...")
            continue
        
        # Compute loss
        tidx = torch.randperm(times.shape[0], device=device)[:20]
        gt_samples = gt_traj[tidx].permute(1, 0, 2).reshape(-1, 2)
        pred_samples = pred_traj[tidx].permute(1, 0, 2).reshape(-1, 2)
        
        loss = nn.MSELoss()(pred_samples, gt_samples)
        
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step(loss.item())
        
        # Compute metrics
        violations = model.get_constraint_violations(pred_traj).item()
        
        # Validation
        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                z0_val, gt_traj_val = generate_lv_trajectories(lv_true, times, 32, device)
                try:
                    pred_traj_val = odeint(model, z0_val, times, rtol=1e-6, atol=1e-7)
                    val_mse = nn.MSELoss()(pred_traj_val, gt_traj_val).item()
                except:
                    val_mse = float('inf')
            
            # Save best model
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_mse': val_mse,
                }, save_path / 'best_model.pth')
                patience_counter = 0
            else:
                patience_counter += 1
            
            history['epoch'].append(epoch)
            history['train_loss'].append(loss.item())
            history['val_mse'].append(val_mse)
            history['constraint_violations'].append(violations)
            history['grad_norm'].append(grad_norm.item())
            history['lr'].append(optimizer.param_groups[0]['lr'])
            
            if epoch % 200 == 0:
                print(f"[{method_name}] Epoch {epoch:04d} | Loss: {loss.item():.6e} | "
                      f"Val: {val_mse:.6e} | Viol: {violations:.2e}")
        
        # Early stopping
        if patience_counter >= max_patience:
            print(f"[{method_name}] Early stopping at epoch {epoch}")
            break
    
    # Save final model and history
    torch.save(model.state_dict(), save_path / 'final_model.pth')
    with open(save_path / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, history


# ============================================================================
# PART 4: OOS EVALUATION & PHASE PORTRAITS
# ============================================================================

def evaluate_oos(model, lv_true, test_ic_oos, times, device):
    """Evaluate on out-of-sample initial conditions."""
    model.eval()
    with torch.no_grad():
        try:
            pred = odeint(model, test_ic_oos.to(device), times.to(device),
                         rtol=1e-6, atol=1e-7, method='dopri5')
            true = odeint(lv_true, test_ic_oos.to(device), times.to(device),
                         rtol=1e-8, atol=1e-8, method='dopri5')
        except:
            print("OOS evaluation failed - using looser tolerances")
            pred = odeint(model, test_ic_oos.to(device), times.to(device),
                         rtol=1e-4, atol=1e-5, method='dopri5')
            true = odeint(lv_true, test_ic_oos.to(device), times.to(device),
                         rtol=1e-6, atol=1e-7, method='dopri5')
    
    mse = ((pred - true) ** 2).mean().item()
    mae = torch.abs(pred - true).mean().item()
    
    return {
        'oos_mse': mse,
        'oos_mae': mae,
        'pred': pred.cpu().numpy(),
        'true': true.cpu().numpy(),
    }


def plot_oos_phase_portraits(results_dict, test_ic_oos, save_path='oos_phase_portraits.png'):
    """Plot OOS phase portraits for all methods."""
    n_methods = len(results_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=(6*n_methods, 5))
    
    if n_methods == 1:
        axes = [axes]
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(test_ic_oos)))
    
    for idx, (method_name, data) in enumerate(results_dict.items()):
        ax = axes[idx]
        pred = data['pred']  # (T, B, 2)
        true = data['true']
        
        # Plot each trajectory
        for i in range(pred.shape[1]):
            # True trajectory (solid)
            ax.plot(true[:, i, 0], true[:, i, 1], 
                   color=colors[i], linestyle='-', linewidth=2, 
                   label=f'True IC{i+1}' if idx == 0 else '', alpha=0.7)
            # Predicted trajectory (dashed)
            ax.plot(pred[:, i, 0], pred[:, i, 1], 
                   color=colors[i], linestyle='--', linewidth=2,
                   label=f'Pred IC{i+1}' if idx == 0 else '', alpha=0.7)
            # Mark starting point
            ax.plot(pred[0, i, 0], pred[0, i, 1], 'o', 
                   color=colors[i], markersize=8)
        
        ax.set_xlabel('Prey (x)', fontsize=12)
        ax.set_ylabel('Predator (y)', fontsize=12)
        ax.set_title(f'{method_name}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('auto')
        
        # Add MSE text
        mse = data.get('oos_mse', 0)
        ax.text(0.02, 0.98, f'MSE: {mse:.4e}', 
               transform=ax.transAxes, fontsize=10,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Legend only on first plot
    axes[0].legend(loc='upper right', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    return fig


def plot_training_comparison(histories, method_names, save_path='training_comparison.png'):
    """Plot training curves."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Comparison: Negative Handling Methods', fontsize=16)
    
    ax = axes[0, 0]
    for hist, name in zip(histories, method_names):
        ax.plot(hist['epoch'], hist['train_loss'], label=name, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    for hist, name in zip(histories, method_names):
        ax.plot(hist['epoch'], hist['val_mse'], label=name, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation MSE')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 0]
    for hist, name in zip(histories, method_names):
        ax.plot(hist['epoch'], hist['constraint_violations'], label=name, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Constraint Violations')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    for hist, name in zip(histories, method_names):
        ax.plot(hist['epoch'], hist['lr'], label=name, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    return fig


# ============================================================================
# PART 5: MAIN SCRIPT
# ============================================================================

def run_comprehensive_comparison():
    """Main script with model saving and OOS evaluation."""
    print("="*70)
    print("NEGATIVE VALUES HANDLING: COMPLETE COMPARISON")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32
    
    torch.manual_seed(42)
    np.random.seed(42)
    
    lv_true = LotkaVolterra().to(device, dtype)
    times = torch.arange(0, 20.1, 0.1, dtype=dtype, device=device)
    
    # Out-of-sample test ICs (challenging cases)
    test_ic_oos = torch.tensor([
        [12.0, 12.0],  # High populations
        [15.0, 15.0],  # Very high populations
        [0.1, 0.1],    # Very low populations
        [10.0, 0.5],   # Imbalanced
    ], dtype=dtype, device=device)
    
    # Initialize models
    models = {
        'Empirical_Cutoff': NegativeHandlingEmpirical(threshold=0.05, smoothness=10.0),
        'Squared_Param': NegativeHandlingSquared(min_val=0.01),
        'Sigmoid_Boundary': NegativeHandlingSigmoid(x_min=0.0, x_max=15.0),
    }
    
    for m in models.values():
        m.to(device, dtype)
    
    # Train all models
    print("\n" + "="*70)
    print("TRAINING PHASE")
    print("="*70 + "\n")
    
    trained_models = {}
    histories = []
    
    for method_name, model in models.items():
        print(f"Training {method_name}...")
        model, history = train_model(
            model, lv_true, times, num_epochs=2000, batch_size=64,
            lr=3e-3, method_name=method_name, device=device
        )
        trained_models[method_name] = model
        histories.append(history)
        print(f"✓ {method_name} Complete\n")
    
    # OOS Evaluation
    print("="*70)
    print("OUT-OF-SAMPLE EVALUATION")
    print("="*70 + "\n")
    
    oos_results = {}
    for method_name, model in trained_models.items():
        print(f"Evaluating {method_name}...")
        result = evaluate_oos(model, lv_true, test_ic_oos, times, device)
        result['oos_mse'] = result['oos_mse']
        oos_results[method_name] = result
        print(f"  MSE: {result['oos_mse']:.6e}, MAE: {result['oos_mae']:.6e}\n")
    
    # Generate plots
    print("="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70 + "\n")
    
    plot_training_comparison(histories, list(models.keys()), 
                            'negative_handling_training.png')
    plot_oos_phase_portraits(oos_results, test_ic_oos, 
                            'negative_handling_oos_phase_portraits.png')
    
    # Summary table
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    print(f"{'Method':<25} {'OOS MSE':<15} {'OOS MAE':<15}")
    print("-"*70)
    for method_name, result in oos_results.items():
        print(f"{method_name:<25} {result['oos_mse']:<15.6e} {result['oos_mae']:<15.6e}")
    print("="*70)
    print("\n✓ All models saved in './models/' directory")
    print("✓ Training histories saved as JSON files")
    print("✓ Phase portraits and training curves saved as PNG files\n")
    
    return trained_models, histories, oos_results


if __name__ == '__main__':
    models, histories, results = run_comprehensive_comparison()
    plt.show()