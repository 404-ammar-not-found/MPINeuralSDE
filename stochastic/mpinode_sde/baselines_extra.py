"""The two missing external baselines: MC-Dropout Neural ODE and Latent SDE.

Both plug into the ``baselines.score_predictor`` seam unchanged
(``predict(ics, times, n_paths, seed) -> (n_paths, T, B, d)``), so MPINODE-SDE
and every baseline are scored by *identical* code.

torchsde vs. our own integrator — decision: **our own** (route b)
------------------------------------------------------------------
``torchsde==0.2.6`` resolves cleanly (one extra dep, ``trampoline``), but
``sdeint_adjoint`` drives its own ``BrownianInterval``, which builds a
``torch.Generator(device)`` — unsupported on MPS (downstream projects monkey-patch
``torchsde._brownian.brownian_interval._randn`` to work around it) and
incompatible with this repo's contract that *every* random draw happens on a CPU
generator and is then moved to the device. Meanwhile ``logqp=True`` is, verbatim,
``u = (f - h) / g; f_logqp = .5 * (u ** 2).sum(dim=1, keepdim=True)`` appended as
one extra state dimension — which ``integrate_sde`` (differentiable, pre-drawable
noise, already batched for CUDA) runs as-is. Zero new dependency, the CUDA path
and the seeding stay ours.

Parameter counts (``Config()`` defaults: hidden=128, layers=4, sde_hidden=64;
measured by ``_selfcheck``, asserted by the test suite):

    MPINODE-SDE (SDEField)   33 666 drift  +   324 diffusion  =  33 990
    MCDropout                33 666 drift  (same topology, exactly)
    LatentSDE (4-d latent)   71 650 total = 36 446 generative (encoder + prior
                             drift + g + decoder; the only half that runs at
                             predict time) + 35 204 inference-only posterior
                             drift.

Budget knobs are read from the *same* ``Config`` the main method gets —
``n_epochs["MPINODE"]``, ``hidden``, ``layers``, ``lr_neural``, ``grad_clip``,
``batch_size``, ``sde_dt``, ``sde_solver`` — plus ``device=``. Per-epoch ICs and
true-SDE targets are drawn from the *same* generator streams as ``train_sde``
(the private role constants are imported deliberately), so a baseline sees the
identical training data the method under test sees.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from mpinode_core.config import Config
from torch import nn

from mpinode_sde.baselines import score_predictor
from mpinode_sde.device import enable_tf32, maybe_compile, resolve_device
from mpinode_sde.fields import DiffusionHead, DriftMLP
from mpinode_sde.integrate import integrate_ode, integrate_sde, sde_n_steps
from mpinode_sde.losses import data_mse
from mpinode_sde.systems import make_true_sde
from mpinode_sde.training import _ROLE_DATA, _ROLE_IC, _ROLE_NOISE, _mk_gen

# Epoch budget key: the headline method's, so a baseline is never given fewer
# epochs than the method it is compared against.
_BUDGET_KEY = "MPINODE"

# Roles disjoint from training.py's 1..4.
_ROLE_DROPOUT = 11
_ROLE_Z0 = 12


def _pgen(seed: int) -> torch.Generator:
    """CPU generator seeded deterministically (mirrors evaluation._gen)."""
    g = torch.Generator()
    g.manual_seed(int(seed) & 0x7FFF_FFFF)
    return g


def _mlp(d_in: int, d_out: int, hidden: int, layers: int) -> nn.Sequential:
    """NeuralODEField topology with free in/out dims. ``layers`` counts Linears."""
    mods: list[nn.Module] = [nn.Linear(d_in, hidden), nn.Tanh()]
    for _ in range(max(0, layers - 2)):
        mods += [nn.Linear(hidden, hidden), nn.Tanh()]
    mods.append(nn.Linear(hidden, d_out))
    net = nn.Sequential(*mods)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


def _sample_ics(cfg: Config, gen, n: int, dim: int, device, mixed: bool):
    """Mirrors ``train_sde._sample_ics``; ``mixed=False`` == the NN protocol."""
    if not mixed:
        return torch.empty(n, dim).uniform_(cfg.ic_lo, cfg.ic_hi,
                                            generator=gen).to(device)
    half = n // 2
    lo = torch.empty(half, dim).uniform_(cfg.ic_normal_lo, cfg.ic_normal_hi,
                                         generator=gen)
    log_lo, log_hi = math.log(cfg.ic_log_lo), math.log(cfg.ic_log_hi)
    hi = torch.empty(n - half, dim).uniform_(log_lo, log_hi, generator=gen).exp()
    return torch.cat([lo, hi], dim=0).to(device)


def _fit_loop(params, cfg: Config, system, ts, loss_fn, *, n_ep: int,
              device, mixed_ics: bool, verbose: bool, tag: str) -> dict:
    """Adam + cosine + grad-clip + non-finite rejection, as ``train_sde``.

    ``loss_fn(z0, gt, ep) -> scalar``. Targets come from the true SDE when
    ``cfg.sde_true_noise != "none"``, else the deterministic ODE — same role
    streams as the trainer, so the data stream is identical.

    ``hist["loss"]`` is the training loss (ICs, targets and model noise are
    resampled every epoch, so it is *not* comparable across epochs);
    ``hist["val"]`` re-evaluates ``loss_fn`` on a fixed batch at a fixed epoch
    index, so every draw inside it is identical and the numbers *are* comparable
    — the same reason ``train_sde`` keeps a fixed validation set. Computed every
    ``cfg.sde_val_every`` epochs.
    """
    params = list(params)
    lr = cfg.lr_neural
    opt = torch.optim.Adam(params, lr=lr, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, n_ep), eta_min=0.1 * lr)

    true_field = (make_true_sde(system, cfg).to(device)
                  if cfg.sde_true_noise != "none" else None)
    dim = system.state_dim
    hist: dict = {"ep": [], "loss": [], "val": []}

    @torch.no_grad()
    def targets(z0, ep):
        if true_field is not None:
            return integrate_sde(true_field, z0, ts, dt=cfg.sde_dt,
                                 solver=cfg.sde_solver,
                                 generator=_mk_gen(cfg.seed, _ROLE_DATA, ep))
        return integrate_ode(system, z0, ts, rtol=cfg.rtol_eval,
                             atol=cfg.atol_eval)

    z0_val = _sample_ics(cfg, _mk_gen(cfg.seed, _ROLE_IC, 0), cfg.n_val, dim,
                         device, mixed_ics)
    gt_val = targets(z0_val, 0).detach()
    val_every = max(1, cfg.sde_val_every)

    if verbose:
        n_p = sum(p.numel() for p in params if p.requires_grad)
        print(f"[{tag}] {n_p} params, {n_ep} epochs, lr={lr}, "
              f"n_ic={cfg.batch_size}, device={device}")

    last_val = float("nan")
    for ep in range(1, n_ep + 1):
        z0 = _sample_ics(cfg, _mk_gen(cfg.seed, _ROLE_IC, ep), cfg.batch_size,
                         dim, device, mixed_ics)
        gt = targets(z0, ep).detach()

        loss = loss_fn(z0, gt, ep)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        val = float(loss.detach().cpu())
        if math.isfinite(val):          # reject non-finite epochs, as train_sde
            opt.step()
        sched.step()

        if ep % val_every == 0 or ep == n_ep:
            with torch.no_grad():
                last_val = float(loss_fn(z0_val, gt_val, n_ep).detach().cpu())
        hist["ep"].append(ep)
        hist["loss"].append(val)
        hist["val"].append(last_val)
        if verbose and (ep == 1 or ep % max(1, n_ep // 10) == 0 or ep == n_ep):
            print(f"  ep {ep:5d}  loss={val:.3e}  val={last_val:.3e}")
    return hist


# --------------------------------------------------------------------------- #
# 1. MC-Dropout Neural ODE
# --------------------------------------------------------------------------- #
class _DropoutDrift(nn.Module):
    """``NeuralODEField`` topology with an inverted-dropout mask after each tanh.

    The mask is passed in, not sampled inside ``forward``: one *fixed* mask per
    ensemble member held constant along the whole rollout. Re-sampling per
    function evaluation would inject step noise into the dynamics (and break
    dopri5's adaptive controller) instead of sampling a model.
    """

    def __init__(self, state_dim: int, hidden: int, layers: int, p: float):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout p must be in [0, 1), got {p}")
        dims = [state_dim] + [hidden] * (layers - 1) + [state_dim]
        self.lins = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        for lin in self.lins:
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.hidden, self.p = hidden, float(p)

    def draw_masks(self, rows: int, gen, device, dtype=torch.float32):
        """``len(lins)-1`` masks of shape (rows, hidden), drawn on CPU."""
        keep = 1.0 - self.p
        return [((torch.rand(rows, self.hidden, generator=gen) < keep).to(dtype)
                 / keep).to(device) for _ in range(len(self.lins) - 1)]

    def forward(self, t, z, masks):
        h = z
        for lin, m in zip(self.lins[:-1], masks):
            h = torch.tanh(lin(h)) * m
        return torch.clamp(self.lins[-1](h), -20.0, 20.0)   # same wrapper as DriftMLP


class MCDropout:
    """MC-Dropout Neural ODE (Gal & Ghahramani, 2016) as a path predictor.

    Dropout stays **active at test time**: ``n_paths`` stochastic forward passes,
    each with its own mask held fixed along the trajectory, form the ensemble.

    Honest caveat: that spread is **epistemic** — Bernoulli weight noise, an
    approximate posterior over the *drift network* — not a learned diffusion.
    There is no g_theta anywhere in this model, so it **cannot report a sigma**
    and ``sigma_rel`` comes back NaN by construction. That asymmetry against the
    SDE family (ours, LatentSDE) is a result, not a missing feature.

    Same topology (and therefore the same parameter count) as the main method's
    ``DriftMLP``; budget knobs come from the shared ``Config``.
    """

    name = "MCDropout"

    def __init__(self, p: float = 0.05, mixed_ics: bool = False):
        self.p = float(p)
        self.mixed_ics = bool(mixed_ics)
        self.drift: _DropoutDrift | None = None
        self.device = torch.device("cpu")

    def fit(self, system, cfg: Config, *, device="auto", verbose=False):
        device = resolve_device(device)
        enable_tf32(device, cfg.tf32)
        torch.manual_seed(cfg.seed)
        self.device = device
        system = system.to(device)
        self.drift = _DropoutDrift(system.state_dim, cfg.hidden, cfg.layers,
                                   self.p).to(device)
        n_ep = cfg.n_epochs[_BUDGET_KEY]
        ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt,
                          dtype=torch.float32, device=device)

        def loss_fn(z0, gt, ep):
            masks = self.drift.draw_masks(
                z0.shape[0], _mk_gen(cfg.seed, _ROLE_DROPOUT, ep), device)
            pred = integrate_ode(lambda t, z: self.drift(t, z, masks), z0, ts,
                                 rtol=cfg.rtol, atol=cfg.atol)
            return data_mse(pred, gt)

        self.history = _fit_loop(self.drift.parameters(), cfg, system, ts,
                                 loss_fn, n_ep=n_ep, device=device,
                                 mixed_ics=self.mixed_ics, verbose=verbose,
                                 tag="MCDropout")
        self.drift.eval()   # no-op: masks are explicit, never module state
        return self

    @torch.no_grad()
    def predict(self, ics, times, n_paths, seed):
        """(n_paths, T, B, d) — one batched rollout, masks folded into the batch."""
        if self.drift is None:
            raise RuntimeError("MCDropout.predict before fit")
        B, d = ics.shape
        masks = self.drift.draw_masks(n_paths, _pgen(seed), ics.device,
                                      ics.dtype)
        # row p*B+b uses member p's mask and ics[b] -- matches ics.repeat(P, 1)
        masks = [m.repeat_interleave(B, dim=0) for m in masks]
        out = integrate_ode(lambda t, z: self.drift(t, z, masks),
                            ics.repeat(n_paths, 1), times)
        return out.reshape(out.shape[0], n_paths, B, d).permute(1, 0, 2, 3)

    def evaluate(self, system, cfg, *, device="auto"):
        # no sigma_fn: epistemic spread is not a diffusion (see class docstring)
        return score_predictor(self.predict, system, cfg, device=device)


# --------------------------------------------------------------------------- #
# 2. Latent SDE (Li et al., 2020, "Scalable Gradients for SDEs")
# --------------------------------------------------------------------------- #
class _LatentSDEModel(nn.Module):
    """Encoder -> posterior drift / prior drift (shared g) -> decoder.

    The diffusion is **shared** between prior and posterior — required for
    Girsanov, not a modelling choice. Neither drift is zero-initialised: the KL
    rate is proportional to u = (f_post - f_prior)/g and its gradient w.r.t.
    *either* drift is proportional to u, so a symmetric zero init is an exact
    saddle and the prior drift — which has no other gradient path — never starts
    moving.
    """

    def __init__(self, state_dim: int, cfg: Config, latent: int, ctx: int,
                 g0: float):
        super().__init__()
        self.latent, self.ctx_dim, self.state_dim = latent, ctx, state_dim
        # encoder: x0 -> [mu | logvar | context]
        self.enc = _mlp(state_dim, 2 * latent + ctx, cfg.sde_hidden, 2)
        # ponytail: autonomous drifts (repo convention -- every field here is
        # autonomous); add sin/cos(t) inputs if the posterior must track a
        # time-varying observation sequence.
        self.f_prior = DriftMLP(latent, cfg.hidden, cfg.layers)
        self.f_post = _mlp(latent + ctx, latent, cfg.hidden, cfg.layers)
        self.diffusion = DiffusionHead(latent, cfg.sde_hidden, g0, cfg.sde_g_min)
        self.dec = _mlp(latent, state_dim, cfg.sde_hidden, 2)

    def encode(self, x0):
        h = self.enc(x0)
        mu, logvar = h[:, :self.latent], h[:, self.latent:2 * self.latent]
        return mu, logvar.clamp(-10.0, 4.0), h[:, 2 * self.latent:]

    def g(self, t, z):
        return self.diffusion(t, z)

    def post_drift(self, t, z, ctx):
        return self.f_post(torch.cat([z, ctx], dim=-1))

    def prior_view(self):
        """A ``.f``/``.g`` duck-type for ``integrate_sde`` (generative model)."""
        return SimpleNamespace(f=self.f_prior, g=self.g)


class _AugmentedPosterior:
    """Posterior SDE + the Girsanov KL rate carried as one extra state dim.

    This is exactly torchsde's ``logqp=True`` augmentation for diagonal noise:
    ``u = (f_post - f_prior) / g``, ``f_logqp = 0.5 * (u ** 2).sum(-1)``, with the
    extra coordinate given zero diffusion so it integrates the KL *rate*
    deterministically along the sampled path. A plain ``.f``/``.g`` duck-type —
    ``integrate_sde`` wants nothing more.
    """

    def __init__(self, model: _LatentSDEModel, ctx: torch.Tensor):
        self.model, self.ctx = model, ctx

    def f(self, t, ya):
        z = ya[..., :-1]
        f_post = self.model.post_drift(t, z, self.ctx)
        f_prior = self.model.f_prior(t, z)
        g = self.model.g(t, z)
        u = (f_post - f_prior) / g          # g >= g_min > 0, so this is stable
        kl_rate = 0.5 * (u ** 2).sum(dim=-1, keepdim=True)
        return torch.cat([f_post, kl_rate], dim=-1)

    def g(self, t, ya):
        z = ya[..., :-1]
        return torch.cat([self.model.g(t, z),
                          torch.zeros_like(ya[..., -1:])], dim=-1)


class LatentSDE:
    """Latent SDE (Li et al., 2020) trained by the ELBO with a KL **path** term.

    Generative model: z0 ~ p(z0)=N(0,I), dz = f_prior(z) dt + g(z) dW, x = dec(z)
    + N(0, obs_std^2). Inference: q(z0 | x0) = N(mu(x0), diag exp(logvar(x0))) and
    an amortised posterior drift f_post(z, ctx(x0)) sharing the *same* diffusion.

        ELBO = E_q[log p(x | z)] - KL(q(z0) || p(z0))
               - E_q[ integral 0.5 * ||(f_post - f_prior) / g||^2 dt ]

    The path term is the Girsanov KL between posterior and prior measures; it is
    accumulated *inside* the solver by ``_AugmentedPosterior``, so f_prior receives
    gradient only through it (the test suite asserts that non-zero gradient — a
    detached or fake KL would leave f_prior with none).

    Conditioning: the scoring seam supplies an initial condition, not a full
    observed sequence, so the encoder is amortised on x0 and the context is
    static. Prediction samples z0 ~ q(.|x0) and rolls the **prior** (generative)
    SDE, i.e. p(future | x0).

    Unlike the ensemble/dropout baselines this one has an explicit diffusion, so
    it *can* report a sigma: ``sigma`` pushes the latent g through the decoder
    Jacobian (Ito), giving observation-space diffusion magnitudes comparable with
    the true g.
    """

    name = "LatentSDE"
    # ``predict`` needs the solver settings the model was fitted with, and the
    # seam does not pass cfg; ``fit`` overwrites these, the defaults keep a bare
    # ``build()`` usable.
    _dt, _solver = Config.sde_dt, Config.sde_solver

    def __init__(self, latent_dim: int = 4, ctx_dim: int = 8,
                 g0: float = 0.2, obs_std: float = 0.1,
                 kl_warmup_frac: float = 0.2, mixed_ics: bool = False):
        # g0 defaults far above cfg.sde_g0: the KL path term divides by g, so a
        # near-deterministic init makes the Girsanov ratio explode. Li et al. use
        # sigma ~ 0.1-0.5 for the same reason.
        self.latent_dim, self.ctx_dim = int(latent_dim), int(ctx_dim)
        self.g0, self.obs_std = float(g0), float(obs_std)
        self.kl_warmup_frac = float(kl_warmup_frac)
        self.mixed_ics = bool(mixed_ics)
        self.model: _LatentSDEModel | None = None
        self.device = torch.device("cpu")

    # -- construction ------------------------------------------------------- #
    def build(self, state_dim: int, cfg: Config, device="auto"):
        device = resolve_device(device)
        torch.manual_seed(cfg.seed)
        self.device = device
        self.model = _LatentSDEModel(state_dim, cfg, self.latent_dim,
                                     self.ctx_dim, self.g0).to(device)
        return self.model

    def n_params(self) -> dict:
        """Split by role: only the generative half runs at predict time."""
        m = self.model

        def cnt(mod):
            return sum(p.numel() for p in mod.parameters())

        gen = cnt(m.enc) + cnt(m.f_prior) + cnt(m.diffusion) + cnt(m.dec)
        return {"total": cnt(m), "generative": gen,
                "inference_only": cnt(m.f_post)}

    # -- training ----------------------------------------------------------- #
    def fit(self, system, cfg: Config, *, device="auto", verbose=False):
        device = resolve_device(device)
        enable_tf32(device, cfg.tf32)
        system = system.to(device)
        self._dt, self._solver = cfg.sde_dt, cfg.sde_solver
        m = self.build(system.state_dim, cfg, device)
        # CUDA fast path: the per-fine-step nets are the ones worth compiling.
        m.f_prior = maybe_compile(m.f_prior, enabled=cfg.sde_compile,
                                  device=device, state_dim=self.latent_dim)
        m.diffusion = maybe_compile(m.diffusion, enabled=cfg.sde_compile,
                                    device=device, state_dim=self.latent_dim)

        n_ep = cfg.n_epochs[_BUDGET_KEY]
        warm = max(1, int(self.kl_warmup_frac * n_ep))
        ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt,
                          dtype=torch.float32, device=device)
        log2pi = math.log(2.0 * math.pi)

        def loss_fn(z0_obs, gt, ep):
            mu, logvar, ctx = m.encode(z0_obs)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn(mu.shape, generator=_mk_gen(cfg.seed, _ROLE_Z0, ep),
                              dtype=mu.dtype).to(device)
            z0 = mu + std * eps
            aug0 = torch.cat([z0, torch.zeros_like(z0[:, :1])], dim=-1)
            ys = integrate_sde(_AugmentedPosterior(m, ctx), aug0, ts,
                               dt=cfg.sde_dt, solver=cfg.sde_solver,
                               generator=_mk_gen(cfg.seed, _ROLE_NOISE, ep))
            xs = m.dec(ys[..., :-1])                       # (T, B, d)
            kl_path = ys[-1, :, -1]                        # (B,)
            # Gaussian log-likelihood, summed over time+dims, mean over batch.
            logpx = (-0.5 * ((gt - xs) / self.obs_std) ** 2
                     - math.log(self.obs_std) - 0.5 * log2pi).sum(dim=(0, -1))
            kl0 = 0.5 * (mu ** 2 + logvar.exp() - 1.0 - logvar).sum(dim=-1)
            kl_w = min(1.0, ep / warm)
            return (-logpx + kl_w * (kl0 + kl_path)).mean()

        self.history = _fit_loop(m.parameters(), cfg, system, ts, loss_fn,
                                 n_ep=n_ep, device=device,
                                 mixed_ics=self.mixed_ics, verbose=verbose,
                                 tag="LatentSDE")
        m.eval()
        return self

    # -- prediction --------------------------------------------------------- #
    @torch.no_grad()
    def predict(self, ics, times, n_paths, seed):
        """(n_paths, T, B, d) — z0 ~ q(.|x0), prior SDE rolled out, decoded.

        Paths are folded into the batch dim (one rollout, per-path CPU
        generators) exactly as ``evaluation._sde_ensemble`` does.
        """
        m = self.model
        if m is None:
            raise RuntimeError("LatentSDE.predict before fit")
        B, d = ics.shape
        mu, logvar, _ = m.encode(ics)
        std = torch.exp(0.5 * logvar)
        L = self.latent_dim
        n_steps = sde_n_steps(times, self._dt)
        eps = torch.stack([torch.randn((B, L), generator=_pgen(seed + i),
                                       dtype=ics.dtype) for i in range(n_paths)],
                          dim=0).reshape(n_paths * B, L).to(ics.device)
        noise = torch.stack(
            [torch.randn((n_steps, B, L), generator=_pgen(seed + 977 + i),
                         dtype=ics.dtype) for i in range(n_paths)],
            dim=0).permute(1, 0, 2, 3).reshape(n_steps, n_paths * B, L)
        z0 = mu.repeat(n_paths, 1) + std.repeat(n_paths, 1) * eps
        zs = integrate_sde(m.prior_view(), z0, times, dt=self._dt,
                           solver=self._solver, noise=noise)      # (T, P*B, L)
        xs = m.dec(zs)
        return xs.reshape(xs.shape[0], n_paths, B, d).permute(1, 0, 2, 3)

    @torch.no_grad()
    def sigma(self, t, x):
        """Observation-space diffusion: |J_dec(z)| . g(z) with z = mu_enc(x).

        Ito: x = dec(z) => dx_i = ... + sum_j J_ij g_j dW_j, so the per-coordinate
        diffusion magnitude is ||J_i. * g||_2 -- directly comparable with the true
        diagonal g. ponytail: the encoder mean stands in for dec^-1 (the exact
        inverse does not exist for latent > state_dim); tighten by optimising z
        per point if the sigma axis ever becomes load-bearing.
        """
        m = self.model
        z = m.encode(x)[0]
        jac = torch.func.vmap(torch.func.jacrev(m.dec))(z)     # (N, d, L)
        g = m.g(t, z)                                          # (N, L)
        return torch.sqrt(((jac * g[:, None, :]) ** 2).sum(dim=-1) + 1e-24)

    def evaluate(self, system, cfg, *, device="auto"):
        return score_predictor(self.predict, system, cfg, sigma_fn=self.sigma,
                               device=device)


BASELINES_EXTRA = {"MCDropout": MCDropout, "LatentSDE": LatentSDE}

__all__ = ["BASELINES_EXTRA", "LatentSDE", "MCDropout"]


def _selfcheck():
    """Param counts + a 2-epoch end-to-end run of both baselines."""
    from dataclasses import replace

    from mpinode_core import LotkaVolterra

    from mpinode_sde.fields import make_sde_field

    cfg = Config()
    ours = make_sde_field(2, cfg)
    print(f"MPINODE-SDE  drift={sum(p.numel() for p in ours.drift.parameters())} diffusion={sum(p.numel() for p in ours.diffusion.parameters())} total={sum(p.numel() for p in ours.parameters())}")
    md = MCDropout()
    md.drift = _DropoutDrift(2, cfg.hidden, cfg.layers, md.p)
    print(f"MCDropout    total={sum(p.numel() for p in md.drift.parameters())}")
    ls = LatentSDE()
    ls.build(2, cfg, device="cpu")
    print("LatentSDE   ", ls.n_params())

    small = replace(cfg, t_train=1.0, t_eval=1.0, dt=0.1, sde_dt=0.05,
                    hidden=16, layers=2, sde_hidden=8, batch_size=8,
                    sde_n_paths=3, sde_true_noise="multiplicative",
                    sde_compile=False, n_phys_sample=16)
    small.n_epochs = {k: 2 for k in ("NN", "PINN", "MIC", "MPINODE", "Structured")}
    sysm = LotkaVolterra()
    for b in (MCDropout(), LatentSDE(latent_dim=3, ctx_dim=4)):
        b.fit(sysm, small, device="cpu", verbose=False)
        m = b.evaluate(sysm, small, device="cpu")
        assert math.isfinite(m["oos_mse"]) and m["path_std"] > 0.0, m
        print(b.name, {k: round(v, 4) for k, v in m.items()})
    print("baselines_extra self-check OK")


if __name__ == "__main__":
    _selfcheck()
