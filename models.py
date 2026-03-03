import torch
import torch.nn as nn
import torch.nn.functional as F


class LotkaVolterra(nn.Module):
    def __init__(self, a, b, g, d):
        super().__init__()
        self.register_buffer("a", torch.tensor(a, dtype=torch.float32))
        self.register_buffer("b", torch.tensor(b, dtype=torch.float32))
        self.register_buffer("g", torch.tensor(g, dtype=torch.float32))
        self.register_buffer("d", torch.tensor(d, dtype=torch.float32))

    def forward(self, t, z):
        x = z[..., 0]
        y = z[..., 1]
        return torch.stack(
            [
                self.a * x - self.b * x * y,
                self.d * x * y - self.g * y,
            ],
            dim=-1,
        )


class ODEFuncMLP(nn.Module):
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
    def __init__(self):
        super().__init__()
        true = torch.tensor([1.5, 1.0, 3.0, 1.0])
        init_log = torch.log(true * 0.1)
        self.log_coeff = nn.Parameter(init_log)

    @property
    def coeff(self):
        return F.softplus(self.log_coeff)

    def get_params_dict(self):
        c = self.coeff.detach()
        return dict(alpha=c[0].item(), beta=c[1].item(),
                    gamma=c[2].item(), delta=c[3].item())

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        a, b, c, d = self.coeff
        return torch.stack([a * x - b * x * y, d * x * y - c * y], dim=-1)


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


class NegClamp(nn.Module):
    def __init__(self, hidden_dim, num_layers, dim=2, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.net = _build_mlp(dim, hidden_dim, dim, num_layers)

    def forward(self, t, y):
        return self.net(y.clamp(min=self.eps))


class NegSquared(nn.Module):
    def __init__(self, hidden_dim, num_layers, dim=2, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.net = _build_mlp(dim, hidden_dim, dim, num_layers)

    def forward(self, t, y):
        u = torch.sqrt(y.clamp(min=self.eps))
        return 2 * u * self.net(u)


class NegSigmoid(nn.Module):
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