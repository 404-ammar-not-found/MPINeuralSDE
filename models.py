import torch
import torch.nn as nn
import torch.nn.functional as F


class LotkaVolterra(nn.Module):
    """Ground truth LV system."""
    def __init__(self, a, b, g, d):
        super().__init__()
        self.a, self.b, self.g, self.d = a, b, g, d

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        return torch.stack([self.a * x - self.b * x * y,
                            self.d * x * y - self.g * y], dim=-1)


class ODEFuncMLP(nn.Module):
    """Plain neural ODE."""
    def __init__(self, hidden_dim, num_layers, dim=2):
        super().__init__()
        layers = [nn.Linear(dim, hidden_dim), nn.Tanh()]
        for _ in range(max(0, num_layers - 2)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t, y):
        return self.net(y)


class StructuredLV(nn.Module):
    """Learnable LV coefficients (4 params) with softplus positivity."""
    def __init__(self, init_alpha=1.0, init_beta=0.5, init_gamma=2.0, init_delta=0.5):
        super().__init__()
        self.raw = nn.Parameter(torch.log(torch.tensor(
            [init_alpha, init_beta, init_gamma, init_delta]).clamp(min=0.1)))

    @property
    def params(self):
        return F.softplus(self.raw)

    def get_params_dict(self):
        p = self.params
        return dict(alpha=p[0].item(), beta=p[1].item(),
                    gamma=p[2].item(), delta=p[3].item())

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        a, b, g, d = self.params
        return torch.stack([a * x - b * x * y, d * x * y - g * y], dim=-1)


# --- Negative value handling variants ---

class NegClamp(nn.Module):
    """Clamp inputs to eps before feeding to network."""
    def __init__(self, hidden_dim, num_layers, dim=2, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.net = _build_mlp(dim, hidden_dim, dim, num_layers)

    def forward(self, t, y):
        return self.net(y.clamp(min=self.eps))


class NegSquared(nn.Module):
    """Squared parameterization: learn in sqrt-space, map back via chain rule."""
    def __init__(self, hidden_dim, num_layers, dim=2, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.net = _build_mlp(dim, hidden_dim, dim, num_layers)

    def forward(self, t, y):
        u = torch.sqrt(y.clamp(min=self.eps))
        return 2 * u * self.net(u)


class NegSigmoid(nn.Module):
    """Sigmoid correction near zero."""
    def __init__(self, hidden_dim, num_layers, dim=2, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.net = _build_mlp(dim, hidden_dim, dim, num_layers)

    def forward(self, t, y):
        y_s = y.clamp(min=self.eps)
        base = self.net(y_s)
        corr = torch.sigmoid(-y_s / (self.scale.abs() + 0.1))
        return base + corr * 0.1


def _build_mlp(in_dim, hidden_dim, out_dim, num_layers):
    layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
    for _ in range(max(0, num_layers - 2)):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


MODEL_REGISTRY = {
    "mlp": ODEFuncMLP,
    "structured": StructuredLV,
    "neg_clamp": NegClamp,
    "neg_squared": NegSquared,
    "neg_sigmoid": NegSigmoid,
}


def make_model(model_type: str, hidden_dim: int, num_layers: int, dim: int = 2):
    if model_type == "structured":
        return StructuredLV()
    cls = MODEL_REGISTRY[model_type]
    return cls(hidden_dim, num_layers, dim)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
