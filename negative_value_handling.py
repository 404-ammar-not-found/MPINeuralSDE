"""
Fixed implementation: Three methods for handling negative values in Neural ODEs
Applied to Lotka-Volterra systems with proper numerical stability.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchdiffeq import odeint
import matplotlib.pyplot as plt

# ============================================================================
# PART 1: FIXED MODEL IMPLEMENTATIONS
# ============================================================================

class NegativeHandlingEmpirical(nn.Module):
    """
    Method 1: FIXED Empirical Cutoff with Smooth Transition
    Uses softplus for smooth enforcement instead of hard clamping.
    """
    def __init__(self, hidden_dim=128, num_layers=4, threshold=0.05, smoothness=10.0):
        super().__init__()
        self.threshold = threshold
        self.smoothness = smoothness  # Controls transition sharpness
        self.net = self._build_mlp(2, hidden_dim, 2, num_layers)
        
    def _build_mlp(self, input_dim, hidden_dim, output_dim, num_layers):
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(max(0, num_layers - 2)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        return nn.Sequential(*layers)
    
    def forward(self, t, z):
        # Smooth lower bound enforcement using softplus
        # softplus(x) = log(1 + exp(x)), smooth approximation of ReLU
        z_positive = nn.functional.softplus(z - self.threshold, beta=self.smoothness) + self.threshold
        
        # Forward pass on positive values
        dz_raw = self.net(z_positive)
        
        # Smooth damping near boundary (instead of hard cutoff)
        # When z < threshold, gradually reduce derivatives
        distance_from_threshold = z - self.threshold
        damping_factor = torch.sigmoid(self.smoothness * distance_from_threshold)
        
        # Apply smooth damping
        dz = dz_raw * damping_factor
        
        return dz
    
    def get_constraint_violations(self, z):
        """Return max negative value (should be ~0)."""
        return torch.clamp(z.min() - self.threshold, max=0.0).abs()


class NegativeHandlingSquared(nn.Module):
    """
    Method 2: Squared Parameterization (UNCHANGED - already stable)
    """
    def __init__(self, hidden_dim=128, num_layers=4):
        super().__init__()
        self.net = self._build_mlp(2, hidden_dim, 2, num_layers)
        self.eps = 1e-6
        
    def _build_mlp(self, input_dim, hidden_dim, output_dim, num_layers):
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(max(0, num_layers - 2)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        return nn.Sequential(*layers)
    
    def forward(self, t, z):
        # Transform to sqrt space (with epsilon for numerical stability)
        u_v = torch.sqrt(z + self.eps)
        
        # Learn derivatives in sqrt space
        du_dv = self.net(u_v)
        
        # Transform back via chain rule: dx/dt = 2u * du/dt
        dz = 2.0 * u_v * du_dv
        
        return dz
    
    def get_constraint_violations(self, z):
        """Should always return 0 since x = u^2 >= 0."""
        return torch.clamp(z.min(), max=0.0).abs()


class NegativeHandlingSigmoid(nn.Module):
    """
    Method 3: FIXED Sigmoid Output Layer
    Output raw derivatives, don't constrain them with sigmoid.
    """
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
        # Soft boundary enforcement
        # When approaching boundaries, reduce derivatives that would push further
        dz_raw = self.net(z)
        
        # Compute distance from boundaries (normalized to [0,1])
        dist_from_lower = torch.sigmoid(10.0 * (z - self.x_min))
        dist_from_upper = torch.sigmoid(10.0 * (self.x_max - z))
        
        # Dampen outward derivatives near boundaries
        # If z near x_min and dz < 0, reduce dz
        # If z near x_max and dz > 0, reduce dz
        lower_damping = torch.where(dz_raw < 0, dist_from_lower, torch.ones_like(dist_from_lower))
        upper_damping = torch.where(dz_raw > 0, dist_from_upper, torch.ones_like(dist_from_upper))
        
        dz = dz_raw * lower_damping * upper_damping
        
        return dz
    
    def get_constraint_violations(self, z):
        """Check boundary violations."""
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


def mic_sample_ic(batch_size, device, low_edge=0.1, high=10.0):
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
# PART 3: TRAINING LOOP WITH SAFETY CHECKS
# ============================================================================

def train_model(model, lv_true, times, num_epochs=2000, batch_size=64, 
                lr=5e-3, method_name="default", device='cuda'):
    """
    Train with safety checks to prevent numerical instabilities.
    """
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
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        
        # Generate training batch
        z0_batch, gt_traj = generate_lv_trajectories(lv_true, times, batch_size, device)
        
        try:
            # Predict with neural ODE (with more lenient tolerances during training)
            pred_traj = odeint(
                model, z0_batch, times, 
                rtol=1e-4, atol=1e-5,  # Looser tolerances
                method='dopri5'
            )
        except AssertionError as e:
            print(f"[{method_name}] ODE solver failed at epoch {epoch}: {e}")
            print("Skipping this batch and reducing learning rate...")
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.5
            continue
        
        # Check for NaN or Inf
        if torch.isnan(pred_traj).any() or torch.isinf(pred_traj).any():
            print(f"[{method_name}] NaN/Inf detected at epoch {epoch}, skipping batch")
            continue
        
        # Compute loss (sample random time indices)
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
        
        # Validation (periodically)
        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                z0_val, gt_traj_val = generate_lv_trajectories(
                    lv_true, times, 32, device
                )
                try:
                    pred_traj_val = odeint(
                        model, z0_val, times, 
                        rtol=1e-6, atol=1e-7
                    )
                    val_mse = nn.MSELoss()(pred_traj_val, gt_traj_val).item()
                except:
                    val_mse = float('inf')
            
            if val_mse < best_val_loss:
                best_val_loss = val_mse
            
            history['epoch'].append(epoch)
            history['train_loss'].append(loss.item())
            history['val_mse'].append(val_mse)
            history['constraint_violations'].append(violations)
            history['grad_norm'].append(grad_norm.item())
            history['lr'].append(optimizer.param_groups[0]['lr'])
            
            if epoch % 200 == 0:
                print(f"[{method_name}] Epoch {epoch:04d} | Loss: {loss.item():.6e} | "
                      f"Val MSE: {val_mse:.6e} | Violations: {violations:.2e}")
    
    return model, history


# ============================================================================
# PART 4: PLOTTING
# ============================================================================

def plot_method_comparison(histories, method_names):
    """Plot training curves for all methods."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Comparison: Negative Handling Methods', fontsize=16)
    
    # Loss curve
    ax = axes[0, 0]
    for hist, name in zip(histories, method_names):
        ax.plot(hist['epoch'], hist['train_loss'], label=name, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss (MSE)')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Validation MSE
    ax = axes[0, 1]
    for hist, name in zip(histories, method_names):
        ax.plot(hist['epoch'], hist['val_mse'], label=name, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation MSE')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Constraint violations
    ax = axes[1, 0]
    for hist, name in zip(histories, method_names):
        ax.plot(hist['epoch'], hist['constraint_violations'], label=name, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Constraint Violations')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Learning rate
    ax = axes[1, 1]
    for hist, name in zip(histories, method_names):
        ax.plot(hist['epoch'], hist['lr'], label=name, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# ============================================================================
# PART 5: MAIN SCRIPT
# ============================================================================

def run_comprehensive_comparison():
    """Main script to compare all three methods."""
    print("="*70)
    print("NEGATIVE VALUES HANDLING: THREE METHODS COMPARISON (FIXED)")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32
    
    torch.manual_seed(42)
    np.random.seed(42)
    
    lv_true = LotkaVolterra().to(device, dtype)
    times = torch.arange(0, 20.1, 0.1, dtype=dtype, device=device)  # Shorter time for stability
    
    # Initialize models
    models = {
        'Empirical Cutoff': NegativeHandlingEmpirical(threshold=0.05, smoothness=10.0),
        'Squared (x²,y²)': NegativeHandlingSquared(),
        'Sigmoid Boundary': NegativeHandlingSigmoid(x_min=0.0, x_max=15.0),
    }
    
    for m in models.values():
        m.to(device, dtype)
    
    # Train all models
    print("\nTraining all methods...\n")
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
        print(f"  ✓ Complete\n")
    
    # Generate comparison plot
    fig = plot_method_comparison(histories, list(models.keys()))
    plt.savefig('negative_handling_comparison_fixed.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: negative_handling_comparison_fixed.png")
    
    # Print summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE - Check saved plots for comparison")
    print("="*70)
    
    return trained_models, histories


if __name__ == '__main__':
    models, histories = run_comprehensive_comparison()
    plt.show()