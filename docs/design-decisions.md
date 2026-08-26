# Design decisions

Each entry states a choice, the alternatives rejected, and the reason — including choices that
cost something. Entries are not deleted; a reversed decision gets a new entry referencing the old.

A choice defended only in a commit message does not exist. Several of these entries exist
specifically because a reviewer familiar with the deterministic predecessor will ask why something
was dropped, and the answer needs to be on the record rather than reconstructed.

Section references of the form `§n` in the source, together with the `F<n>` (failure mode),
`Tier n` and `axis n` labels, follow the internal specification the programme was written
against. That document is not part of this release, and the workshop paper's sections are not
numbered, so the references resolve as follows: §2 correctness gates -> docs/preregistration.md
section 7; §3 the contribution (paper, Method); §4 F<n> -> the failure-mode table at the end of
docs/design-decisions.md; §5 Tier n -> docs/preregistration.md section 2 (testbeds); §6 ->
docs/preregistration.md sections 3 (evaluation axes) and 4 (the ablation grid); §7 repository
layout -> docs/package_reference.md; §8.n reporting rules -> docs/preregistration.md section 6,
item n; §9 adversarial audits (baseline sandbagging, metric gaming, oracle confusion) are cited
by name where they apply.

**Where this sits in the literature.** The related-work positioning lives in the repository
[README](../README.md#related-work): SPINODE (O'Leary, Paulson & Mesbah, *J. Comput. Phys.*
**468**:111466, 2022, arXiv:2109.01621) is the nearest named method and is differentiated there;
fluctuation–dissipation-constrained learned diffusions (Sachs et al., *Mach. Learn.: Sci. Technol.*
**6** 015016, 2025) and drift-side physics-informed neural SDEs (Djeumou et al., CoRL 2023; Jiang &
Wan, *Bioinformatics* 2024) are the near-neighbours the entries below are written against. The
entries here record *choices*, not priority.

---

## D1 — `torchsde` (PyTorch) as the SDE stack, not JAX/diffrax

**Decision.** This is a PyTorch repository. The SDE stack is `torchsde`, the ODE stack
`torchdiffeq`, both driven through one shared `core/`.

**Rejected.** Port or extend the working, tested JAX + diffrax + equinox neural-SDE pipeline that
already exists in the sibling `mpineuralode/sde/` package. That code works and represents real
completed effort; this was not a cheap rejection.

**Reason.** First, **the required baselines are `torchsde`-native.** SDE-GAN, latent SDE,
reversible Heun and the stochastic adjoint all come from the Kidger, Foster, Li, Oberhauser & Lyons
(ICML 2021, [arXiv:2102.03657](https://arxiv.org/abs/2102.03657); NeurIPS 2021) and Li, Wong, Chen &
Duvenaud (AISTATS 2020, [arXiv:2001.01328](https://arxiv.org/abs/2001.01328)) line of work, whose
reference implementations *are* `torchsde` —
`reversible_heun`, `adjoint_reversible_heun`, `BrownianInterval` and `sdeint_adjoint` are shipped
by that library. Reimplementing them in JAX means reimplementing the exact code the baselines are
defined by, which turns equal treatment of baselines from a discipline into a research project.

Second, **Gate 2 would have to bridge two frameworks.** The deterministic predecessor is PyTorch.
A JAX SDE stack makes the `σ → 0` gate a comparison between a torch ODE integration and a JAX SDE
integration — different RNG semantics, different float defaults, different autodiff. The point of
Gate 2 is that it tests the *seam* where the two stacks could silently diverge; a gate whose own
apparatus straddles two frameworks cannot distinguish "the stacks disagree" from "the frameworks
disagree", which is precisely the failure it exists to detect.

**Cost accepted.** JAX/diffrax has better adaptive SDE solvers and `jit`-level speed. We give that
up. The existing JAX pipeline stays where it is, untouched and unimported.

## D2 — `signatory` rejected outright; `sigkernel` declared but not installed

**Decision.** `signatory` is not a dependency and must not become one. `sigkernel` is declared as
the optional `sig` extra so the dependency decision is on the record, but is not installed.

**Reason.** `signatory` is unmaintained and does not build against modern torch; adding it would
make the repository un-installable on a clean checkout. `sigkernel` is a genuine need — Issa,
Horvath, Lemercier & Salvi (NeurIPS 2023, [arXiv:2305.16274](https://arxiv.org/abs/2305.16274)) give
a strictly proper path-space scoring rule that is
likely both the best training objective and the best axis-1 metric — but it has no PyPI release at
all and installs only from its git URL, which is outside this repository's PyPI-only dependency
policy. Hand-rolling truncated signatures with `einsum` is rejected as reimplementing
a published library badly: the scoring rule's properness depends on the kernel being right.

**Fallback, registered in advance.** If `sigkernel` remains unavailable, the substitute is the
local-linearisation data loss, and the loss of a strictly-proper path-space scoring rule on axis 1
is stated explicitly rather than substituted silently. The strictly-proper option *not* taken is
Finite Dimensional Matching (Zhang, Viktorov, Jung & Pitler, ICLR 2025,
[arXiv:2410.03973](https://arxiv.org/abs/2410.03973)), which gives a strictly proper scoring rule
for continuous Markov processes at `O(D)` rather than the signature kernel's `O(D²)`; it postdates
the registered axis and is recorded here rather than added to it, alongside SDE Matching (Bartosh,
Vetrov & Naesseth, ICML 2025, [arXiv:2502.02472](https://arxiv.org/abs/2502.02472)) and DynGMA
(Zhu & Li, [arXiv:2402.14475](https://arxiv.org/abs/2402.14475)), which attacks the same
Euler–Maruyama transition bias with a Gaussian-mixture transition density.

## D3 — Lotka–Volterra is excluded from this repository entirely

**Decision.** LV appears nowhere: not as an SDE testbed, not as a Gate-2 fixture, not as a figure,
not in any reported number.

**Rejected.** Carry the predecessor's testbed forward as stochastic Lotka–Volterra — the obvious
choice for narrative continuity, phase-portrait reuse and direct ODE↔SDE comparability on one
system.

**Reason.** *The property that made LV a good deterministic testbed is exactly what makes it a bad
stochastic one.* Deterministically, LV is a neutrally stable centre with zero dissipation, so
vector-field error accumulates instead of decaying — a strict test. Add noise and that same neutral
centre is destroyed: under intrinsic noise, coexistence is lost on a timescale set by the
population size (Dobrinevski & Frey, *Phys. Rev. E* **85**, 051903, 2012,
[doi:10.1103/PhysRevE.85.051903](https://doi.org/10.1103/PhysRevE.85.051903)). The stochastic system
therefore has

- **no non-trivial stationary distribution** to recover → axis 2 has no target;
- **no invariant to preserve** → the conservation axis is gone rather than replaced;
- **an absorbing extinction state that every method reaches** → axes 1 and 3a degenerate.

Every method scores similarly badly and **the comparison carries no information** — failure mode
F12 by construction.

**Also rejected: LV as a Gate-2 fixture.** Tempting, since Gate 2 runs at `σ = 0` where extinction
does not arise, and LV's neutral stability makes discrepancies persist. Rejected because the
undamped pendulum (`H = ½p² − cos q`) has the identical neutral-stability property with none of the
baggage, and using LV anywhere would undercut the exclusion above.

## D4 — the 2-D coupled double well as the primary testbed

**Decision.** The primary testbed is

```
dx₁ = [−16(x₁+x₂)³ + 2x₁ + 6x₂] dt + σ dW₁
dx₂ = [−16(x₁+x₂)³ + 6x₁ + 2x₂] dt + σ dW₂
```

a gradient system `dz = −∇V dt + σ dW` with `V(x) = ([4(x₁+x₂)² − 1]² + 4(x₁−x₂)²)/4`, exact
invariant density `ρ_∞ ∝ exp(−2V/σ²)`, and wells at `(¼,¼)` and `(−¼,−¼)`. Tier 0 (OU) is the
correctness rig and is never a reported result.

**Rejected.** (a) A 1-D double well, simpler and analytically cleaner. (b) Going straight to the
chemical Langevin tier, where the novelty has its hardest target. (c) A higher-dimensional system,
for a scaling story.

**Reason.** Each property buys a specific evaluation axis:

- **2-D** → the phase-portrait figure transfers directly from the deterministic work; 1-D gives no
  phase portrait at all.
- **Exact closed-form invariant density** → axis 2 is an *exact* comparison against `ρ_∞`, not a
  comparison against a Monte-Carlo reference. This is sharper than the deterministic paper's
  Hamiltonian-drift axis, not merely a rename.
- **Bistable** → mean first-passage time and the Kramers rate are rare-event observables that **no
  training loss sees**. This is the direct stochastic descendant of the deterministic argument that
  one error number cannot tell you whether the model learned the *law*.
- **Gradient system** → detailed balance holds and the stationary entropy production rate is
  **exactly zero**, so a spurious non-gradient component in the learned field is measurable. Free,
  exact, elegant.
- **Tunable known non-equilibrium target** → a controlled divergence-free circulating perturbation
  breaks detailed balance by a *known* amount, turning axis 3b from "is it zero?" into a two-point
  calibration curve.
- **Multi-well structure** → does MIC recover the dynamics in regions of low stationary mass? That
  is the closure claim in its sharpest stochastic form. Note the tension with the bullet above: at
  the registered `σ = 0.5` the barrier is `2V‡/σ² = 2`, chosen so that axis 3a gets uncensored
  crossings, which is the same choice that makes data *confined* to one well impossible — over a
  20-unit window a trajectory crosses many times, and `ρ(saddle)/ρ(well) = e⁻² ≈ 0.135`. A
  confinement variant is a separate registration with its own σ, its own IC restriction and its own
  cost line, on which axis 3a is not evaluated.

(b) is rejected as *ordering*, not as judgement: starting there means debugging the chemical
Langevin equation, the Gillespie ground truth (the stochastic simulation algorithm — Gillespie,
*J. Phys. Chem.* **81**:2340, 1977, [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008))
and the system-size choice simultaneously with the
method. (c) is rejected because none of the exact targets survive into higher dimensions cheaply,
and a scaling story with no exact reference is a weaker paper than an exact story in 2-D.

## D5 — one shared `BaseSystem` ABC, not one per stack

**Decision.** Exactly one system ABC exists, `core.protocols.BaseSystem` — a concrete `nn.Module`
ABC carrying `drift` / `diffusion` plus the `torchsde` `f` / `g` adapter. `is_stochastic` is
*derived* (`type(self).diffusion is not BaseSystem.diffusion`), never a hand-maintained flag.

**Rejected.** (a) A separate deterministic ABC and stochastic ABC. (b) A `StochasticSystem` ABC
inheriting from a deterministic one. (c) A boolean `is_stochastic` attribute set by each subclass.

**Reason.** Gate 2 is a genuine differential test only if the ODE system and the SDE system are the
*same kind of object* integrated through the *same* interface. Two ABCs is the exact place where
the stacks would be free to drift apart, and the drift would be invisible: no run would fail. (c)
is rejected for the same reason at smaller scale — a subclass that forgets to flip the flag
produces a silent ODE/SDE mismatch, so the property is computed from the class instead.

## D6 — `softclamp(r) = L·tanh(r/L) + leak·r` with `leak = 0.01`, not pure tanh

**Decision.** The non-saturating output wrapper is `softclamp(r) = L·tanh(r/L) + leak·r` with
`L = 20`, `leak = 0.01`. Setting `leak = 0` recovers pure tanh.

**Rejected.** (a) Keep the published hard `clamp(−20, 20)`. (b) A pure tanh soft clamp. (c) No
wrapper at all.

**Reason.** F9's concern is that a saturating wrapper zeroes the gradient, and stochastic
excursions reach the boundary far more often than deterministic orbits — so a guard that was
provably inert in the ODE setting can be an active training killer here. **Pure tanh saturates
too.** Measured in float32 at `r = [−10⁶, 0, 10⁶]`, `L = 20`, via
`autograd.grad(y.sum(), r)`:

```
clamp                dy/dr = [0.0, 1.0, 0.0]
softclamp(leak=0.0)  dy/dr = [0.0, 1.0, 0.0]                    # pure tanh
softclamp(leak=0.01) dy/dr = [0.00999999977, 1.00999999, 0.00999999977]
```

Hard clamp and plain tanh give **exactly 0.0** far from the origin — bit-identical on the one
metric the wrapper exists to protect. Only the leaky form keeps a floor
(`dy/dr = sech²(r/L) + leak ≥ leak > 0` everywhere). The output still grows only linearly with
slope `leak`, so it remains a blow-up guard. `leak = 0` reproducing hard clamp exactly is the
negative control: the leak term is doing the work, not the tanh.

Hard clamp is kept as the default for the ODE stack solely to reproduce the published network.

## D7 — Gate 2 does not assert agreement with `dopri5` to solver tolerance

**Decision.** Gate 2 asserts either (i) the `σ = 0` SDE stack against a **fixed-step deterministic
reference at the same `dt`**, or (ii) the empirical **`O(dt)` convergence rate**.

**Rejected.** An absolute tolerance against an adaptive high-order ODE solve.

**Reason.** Euler–Maruyama has a first-order *drift* error present at `σ = 0` **exactly**, so the
two stacks disagree for reasons that have nothing to do with the ODE↔SDE contract the gate is
testing. Measured in float64 on 1-D OU `dz = −z dt` (so `g ≡ 0` and Itô ≡ Stratonovich; no
convention caveat applies), `t ∈ [0,1]`, against `dopri5` at `rtol = 1e-12, atol = 1e-14`:

```
dopri5 vs exact e^{-t}:   max = 2.0e-13        # the reference is at round-off
EM dt=1e-3   max|EM − dopri5| = 1.84e-04
EM dt=1e-4   max|EM − dopri5| = 1.84e-05
EM dt=1e-5   max|EM − dopri5| = 1.84e-06
```

Each tenfold refinement buys exactly one decade: a first-order floor, from the *drift* error, at
zero noise. The reference sits nine decades below the gap, so there is no `dt` at which they meet
at a cost anyone would pay. Asserting an absolute tolerance would make Gate 2 fail permanently for
a reason it is not about — and the natural "fix", loosening the tolerance until it passes, would
destroy the gate's sensitivity to the thing it *is* about.

**The replacement is stronger than what was originally asked for.** Form (i) — matched scheme, same
integrator, same `dt` — achieves **6.0e-14** over 3000 float64 steps on the pendulum (`t ≤ 30`,
`dt = 1e-2`) and **1.1e-16** on the double well (`t ≤ 10`). That is bit-level arithmetic agreement:
the two stacks are demonstrably executing the *same* operations, which is a strictly stronger
statement than "they agree to some tolerance". Form (ii) is asserted as a fitted exponent in
`(0.90, 1.10)` with the leading coefficient converged to 2% at the tail.

**Known limit of form (ii), and its actual boundary.** Checks (1)–(3) of the rate assertion are
ratios of errors and are scale-invariant: a uniformly rescaled `g_φ` passes all three. Check (4)
compares the leading coefficient `C = error/control` against a recorded value within 2%, so the
rate form *does* constrain the amplitude to 2% — a ×2 rescaling fails it ("10.7462 outside
5.37311 ± 2%"). What the rate form tests is the *order plus a 2% band on the coefficient*, not the
scale in general. Treating "Gate 2 passes" as certifying the diffusion amplitude is a misreading.

## D8 — time-first `(T, B, D)` shapes and Itô as the repository-wide defaults

**Decision.** All trajectories are `(T, B, D)` with `B` always present and `out[0] == z0` exactly.
All systems, losses and metrics are Itô unless their docstring says otherwise.

**Rejected.** (a) `(B, T, D)`, the more common ML batch-first convention. (b) Stratonovich as the
default, which would unlock `torchsde`'s `reversible_heun` (near-exact gradients, F6) without a
conversion.

**Reason.** Both `torchdiffeq.odeint` and `torchsde.sdeint` return time-first, so `(T, B, D)` needs
**zero permutes in either stack**; `(B, T, D)` would require a transpose in exactly one of them —
an asymmetry at the precise seam Gate 2 exists to police. Itô is the convention the
transition-density losses (F1), the Fokker–Planck generator `𝓛 = f·∇ + ½tr(g gᵀ∇²)` (F11 iii) and
the invariant-drift correction `½tr(g gᵀ∇²H)` (F4) are all derived in. The conventions differ by
`f_Itô,i = f_Strat,i + ½ Σ_{j,k} g_kj ∂g_ij/∂z_k`, which vanishes for additive noise and, more
generally, wherever that contraction is zero (e.g. a diagonal `g` whose `i`-th entry does not
depend on `z_i`) — mixing them silently changes the law being sampled, not just the solver.

**Consequence.** In `torchsde` only `euler`, `milstein` (Itô variant) and `srk` are Itô schemes;
every other method — `reversible_heun`, `midpoint`, `heun`, `euler_heun`, `log_ode` — is
Stratonovich-**only**. Pairing one with `sde_type="ito"` is a convention error and the solver
wrappers reject it loudly. Note the log-ODE scheme's runnable name
is `log_ode`, not `log_ode_midpoint`: `torchsde` dispatches on the *value* of
`settings.METHODS.log_ode_midpoint`, which is `'log_ode'` — the single entry whose name and value
differ. `SDE_METHODS` is derived from `METHODS.all()` so the runnable set cannot drift from
`torchsde` again.

## D9 — Monte-Carlo error is structurally mandatory, not a reporting convention

**Decision.** `MetricResult` has **no default** for `mc_stderr`. Every metric author supplies
either an estimated standard error or `0.0` meaning "closed form, no sampling". Training and
evaluation draw Brownian paths from **disjoint named entropy streams**, checked in
`RunConfig.__post_init__`.

**Rejected.** (a) `mc_stderr: float = 0.0` — one keyword and every metric compiles. (b) A
convention that evaluation uses a different seed, enforced by discipline.

**Reason.** Monte-Carlo error is a real error bar and a sub-spread gap is a null result, so a
default of `0.0` means the most likely value in a results table is a silent, wrong zero. And the
question *was the model evaluated on the noise realisation it trained on?* is blocked structurally
by disjoint streams rather than by remembering — because remembering is exactly what fails under
deadline.

## D10 — `mypy` configured with 8 explicit flags, not `strict = true`

**Decision.** `disallow_untyped_defs`, `disallow_incomplete_defs`, `check_untyped_defs`,
`no_implicit_optional`, `warn_redundant_casts`, `warn_unused_ignores`, `warn_unreachable`,
`strict_equality`. Type-checking runs at `python_version = "3.12"` while ruff targets `py310`.

**Reason.** `strict` enables `warn_return_any`, and torch types `nn.Module.__call__` as returning
`Any`, so every `return self.net(x)` would need a silencing annotation — a page of noise that
trains everyone to ignore mypy output. The 3.12 pin is forced from outside: numpy 2.5's stubs use
PEP 695 `type` statements, which mypy refuses to parse below 3.12. Ruff's `py310` target is what
keeps the *syntax* compatible with the declared `requires-python`.

## D11 — `MLPField(layers=4)`, 33,666 parameters

**Decision.** The reproduced ODE field is `MLPField(state_dim, hidden=128, layers=4)` — 4
`nn.Linear` layers, i.e. **3 hidden**, **33,666 parameters** at `state_dim = 2`.

**Reason, and why the entry exists.** The published description, *"MLP, 3 hidden layers × 128
units, ≈67k params"*, is internally inconsistent — the two halves of the sentence disagree.
Measured at `state_dim = 2, hidden = 128`:

```
layers=4 (=3 hidden)  params=33,666
layers=5 (=4 hidden)  params=50,178
layers=6 (=5 hidden)  params=66,690
```

"≈67k" is the **5**-hidden-layer network, not the 3-hidden-layer one. The **layer count** wins, for
three independent reasons: the architecture ablation in the predecessor selected `layers=4`;
`MLPField` was verified parameter-shape-identical and forward-exact against the published class at
that setting (max absolute difference **0.0**, not "agrees to tolerance"); and Gate 2 compares an
SDE at `g_φ = 0` against the ODE on the same system, which is a differential test only if the drift
is literally the same module.

**Consequence, and this is the point.** **A paper quoting 67k parameters for this architecture is
quoting the wrong network.** Axis 6 reports parameter counts as a headline comparison against
baselines, so a 2× error is not cosmetic — it would make the method look twice as expensive as it
is, in the one place equal treatment of baselines is adjudicated. Every `n_params` in a table is
generated from the instantiated model, never transcribed.

## D12 — correctness gates and derivation tests run on CPU; training may target MPS

**Decision.** CPU is the device of record for every gate, derivation test and metric check. MPS is
permitted **for training only**, and only where the run's dtype is float32 throughout.

**Rejected.** Move the whole pipeline to MPS for the step-time win, demoting the float64 paths to
float32 to make it possible.

**Reason 1 — MPS cannot represent float64 at all.** Not "is slow at", not "emulates": the tensor
cannot be constructed.

```
>>> torch.zeros(2, dtype=torch.float64, device='mps')
TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework
           doesn't support float64. Please use float32 instead.
```

**Reason 2 — the float64 paths are the ones that must not move.** float64 use is concentrated
exactly where precision is the point: the collapse test's Welch and Spearman statistics, the Gate-1
closed forms, the Gate-2 convergence-order fit and the metric estimators. A convergence-order fit
or a rank statistic silently demoted to float32 does not fail loudly — it returns a slightly
different number, which is the worst failure mode a correctness gate can have.

**Reason 3 — the measured speed-up is on the wrong workload to justify a move.** A raw MLP
(128 × 4, batch 2048, forward + backward) measures 2.43 ms/step on CPU against 0.52 ms/step on MPS,
a 4.7× win. But the training workload is that MLP called *sequentially, once per solver step*,
inside `torchsde` — a kernel-launch-bound pattern where per-launch overhead sets the wall clock. A
4.7× on one fused forward+backward says very little about a few hundred serialised small launches.
The end-to-end ratio through the solver is **not measured**, and no plan is sized on 4.7×.

**Consequence accepted deliberately.** Two device paths coexist. Any run that trains on MPS records
`device=mps`, because a discretisation-artefact audit must be able to see whether a result depends
on the device that produced it.

## D13 — MLX rejected as a compute target

**Decision.** Apple MLX is not a target. Local acceleration, where used, is PyTorch's MPS backend.

**Reason.** MLX is a **separate array framework**, not a PyTorch backend. `torchsde` — fixed by D1
— cannot target it. Adopting MLX would mean reimplementing, not configuring: the SDE solvers, the
Brownian machinery with its common-random-number provenance, and the stochastic adjoint. It would
also void **Gate 2**, which is a differential test of the SDE stack against the ODE stack *sharing
the same drift module* — a reimplementation on a different framework is no longer the same module,
and the gate stops testing what it was built to test. That is a rewrite of the parts whose
correctness is most expensive to establish, in exchange for a throughput factor that is not
measured even for the backend we already have.

## D14 — the entropic (Sinkhorn) W₂ estimator is deleted, not fixed and not pinned

**Decision.** `metrics.distributional.w2` has no estimator selector; exact network-simplex OT is the implementation. The entropic
implementation, its regularisation constant and its `reg=` parameter are removed from the tree; any
other `method` raises, quoting the evidence so it travels with the error a caller sees.

**Rejected.** (a) Raise the regularisation and keep it — a 7-configuration sweep found that this
works (0 failures at regularisation fraction ≥ 0.10). (b) Pin it behind a `slow` marker.

**Reason.** Fixing the crash would have left a *wide* estimator whose reported number cannot be
validated. It raised in 5 of 15 `(n, seed)` configurations at `n ≤ 384`; and — the load-bearing
finding — the debiasing that makes the divergence vanish at `P = Q` also cancels the entropic blur
for a translation, so its value moves only `0.982 → 0.970` across a 20× sweep in the
regularisation. A 100× error in the regularisation behind a published number is therefore
*undetectable by construction*, which makes "validated Sinkhorn W₂" unreachable rather than merely
unbuilt. Exact optimal transport's cap (`n = 4096`) clears the evaluation's `n_paths = 512` by 8×,
so nothing in the design needs the entropic path.

**Scope — what this does *not* decide.** The deleted code was a NumPy/POT/bootstrap *metric*;
"Sinkhorn on marginals" as a *differentiable training loss* is a separate, still-open option, which
this was never able to be. Deleting the metric is not evidence against the loss.

## D15 — the `Structured` oracle is exempt from the L1 penalty

**Decision.** `ode/train.py` forms no `L_reg` term for `method == "Structured"`: the term is
**absent** from the objective and from the history, not present-and-zero. The four neural methods
are unchanged in every bit. The exemption lives at the single site where a model's parameters are
handed to `l1_penalty`, so no caller can forget it and none can re-enable it.

**Reason.** `structured_oracle` initialises its free scalars at the system's own parameter values,
so at epoch 0 the oracle *is* the true system: `L_data` is exactly `0.0` with a gradient of exactly
`0.0`. With the data term flat, `λ_reg·d‖θ‖₁` is the **only** force acting, and L1 pulls a physical
constant toward zero — away from the truth it started on. `λ_reg` is a sparsity prior specified for
a 33k-parameter network; on four physical constants the same term is a shrink-to-zero **bias**. The
oracle's role is *ceiling for reference*, so it must not be degraded by its own regulariser.

Measured (FitzHugh–Nagumo, `a = 0.7`, `b = 0.8`, 40 epochs, seed 42) before the change:
`|a−truth|` `0 → 2.38e−3`, `|b−truth|` `0 → 1.22e−2`, `val_mse` `2.21e−9 → 5.59e−8` (**25×** worse),
`L_reg` `1.5 → 1.485` — the run was minimising the penalty and nothing else. After the change, same
fixture: both distances to truth are identically `0.0` and `val_mse` is identically `0.0` at every
one of the 40 epochs. The neural methods' loss trajectories are byte-for-byte identical before and
after (8 epochs, seed 42, per-epoch terms compared as `float.hex()`).

**Rejected.** (b) Perturb the oracle's initialisation so it demonstrates *recovery* — makes the
ceiling a fitted number whose value depends on the size of the perturbation. (c) Report the oracle
at epoch 0 only — hides the defect in a reporting convention. (d) Leave it and document — the
degradation is a function of the epoch budget, so no two oracle rows trained at different budgets
would be comparable.

**A tension recorded rather than resolved.** `Structured` is now the only method whose objective
differs from the others', which the equal-treatment-of-baselines rule can be read as prohibiting.
The reading taken here is that the oracle is a **ceiling**, not a baseline, and a ceiling degraded
by its own regulariser is not a ceiling. A reviewer reading equal treatment as covering the oracle
too would reach option (b) instead.

**Scope.** This says nothing about `λ_reg`'s value for the network, about whether L1 belongs in the
objective at all, or about the fact that a truth-initialised oracle has nothing to learn — a run
intended to demonstrate *recovery* must still perturb the initialisation.

## D16 — the chemical-Langevin tier is the **Brusselator**, not Schlögl

**Decision.** Tier 3's preset is the Brusselator. Schlögl is retained in `systems/`, in the tests,
and as the registered `D = 1` negative control — reported, not deleted.

**Reason, and it is the reason Tier 3 exists at all.** Tier 3 is required *iff* the drift–diffusion
coupling head is a headline claim, so the only thing that makes it worth its cost is that the
chemical-Langevin anchor constrains something there. **At Schlögl's `D = 1` the diffusion
covariance is a 1×1 scalar, so the propensity cone has no *shape* to constrain**, and the entire
feasibility residual degenerates to one inequality `Ω C ≥ |f|` with 43×–121× of slack, which a
quadratic-variation-initialised head starts well inside. Measured over its own initial-condition
box with the true drift held fixed: perturbing `C` to isotropic at equal trace is the **identity**
transformation at `D = 1` — the channel does not exist — while at the Brusselator's `D = 2` it
fires on 100% of a 225-point lattice at median relative residual 0.443. Halving `C` fires on 59% of
Brusselator points against one point in 225 of Schlögl's.

**Rejected: keep Schlögl and fix the loss instead.** Tested and falsified. The residual carries no
`D`-dependent normalisation (a synthetically doubled Schlögl at `D = 2` returns exactly `2.000000×`
the `D = 1` residual — no log-determinant, no trace, no division by `D`), it is machine-zero *at the
truth* on both presets as it should be, and rescaling the state does not move it. The inertness is
geometry, not units and not weighting.

**Rejected: another `D = 2` network (Schnakenberg).** Unimplemented, unvalidated against a
stochastic-simulation reference, and needing its own system-size justification and Hopf analysis.
The Brusselator already ships with SSA validation: means to 0.70 Monte-Carlo σ and standard
deviations to 1.1% relative, over one quasi-period at `Ω = 200`.

**What is given up, recorded so it is not rediscovered as a surprise.** Removing Schlögl from the
graded registry removes the project's only exact chemical-master-equation reference — the exact
birth–death rates, the master-equation stationary solution and the CLE stationary density all
require `D = 1` — and removes Tier-3 bistability.

**A limitation this does not repair.** Neither preset makes the diffusion a *function* of the
drift: the stoichiometry matrix `S` is rank-deficient for both, and the residual is blind to
inflating `C` by `1e6`. The swap upgrades the anchor from "no constraint at all" to "a hard
geometry constraint plus a weak magnitude floor", and the claim is stated at that strength.

---

## Appendix: approach families

Candidate approaches are grouped by the **underlying mathematical idea**, not by the file they
touch, so that it is visible when one family is dominating and so that two routes are not
rediscovered under different names. The source refers to routes by these labels.

| Family | Question it answers | Routes referenced in the source |
| --- | --- | --- |
| **A** | Which data loss? (F1) | A1 Euler–Maruyama transition pseudo-likelihood (`EulerMaruyamaNLL`); A2 local-linearisation / Ozaki (`LocalLinearizationNLL`; Ozaki 1992, Shoji & Ozaki 1998 — for the multiplicative-noise case see Jiménez, Mora & Selva, [arXiv:1506.05708](https://arxiv.org/abs/1506.05708)), which removes A1's `O(Δ)` diffusion bias **for state-independent diffusion** and reduces but does not remove it otherwise: A2's own residual is `Ĝ − G = (Δ/4) G:∇²G + O(Δ²)`, non-zero for any state-dependent `g`; A3 signature-kernel score, with a pre-declared fallback to A2 |
| **B** | Which form of physics anchor? (F11 i–v) | drift residual; drift–diffusion coupling; Fokker–Planck generator residual; martingale residual; stationary-measure matching. The first two are implemented. |
| **C** | Which continuity formulation? (F2) | C1 LNA transition density (`LNAContinuity`) — the stochastic multiple-shooting form of Zimmer & Sahle, *IET Syst. Biol.* **9**(5):181–192, 2015, [doi:10.1049/iet-syb.2014.0020](https://doi.org/10.1049/iet-syb.2014.0020), with `g_φ` learned rather than implied by known rate parameters; C1-boundary LNA scored at the shooting boundaries only (`lna_boundary`); C5 pointwise (`PointwiseContinuity`), retained as the known-bad control |
| **D** | Which solver and gradient scheme? (F5, F6) | backprop-through-solver; stochastic adjoint; reversible Heun. Resolved on measured gradient signal-to-noise, not on principle. |
| **E** | How is the diffusion parameterised? (F8, F3) | E1 scalar, E2 diagonal, E3 Cholesky, E4 rectangular/low-rank heads. E3/E4 carry the identifiability caveat that only `g gᵀ` is identifiable, so recovery metrics compare covariances, never factors; the observation-grid question is E8 (`Δt` sweep), with E7 (quadratic-variation initialisation) the discretisation-artefact caveat. |

**Known issue G20.** Selecting the A2 data loss together with the C1 continuity form makes
`L_cont` bitwise equal to `L_data` — they are the same term — so the composite objective silently
becomes `(1 + λ_cont)·L_data`. The combination is refused rather than allowed to double-count;
`lna_boundary` is the workable pairing. The check lives in `mpinde.sde.train`.

## Appendix: failure modes

The anticipated ways this method could fail, catalogued in advance. The source refers to these by
number.

| # | Failure mode |
| --- | --- |
| F1 | **Pathwise MSE is the wrong data loss.** Trajectories are random; per-timestep MSE against one realisation penalises the noise it was asked to learn. Candidates: transition pseudo-likelihood, signature kernel, MMD on marginals, Sinkhorn, ELBO, adversarial. |
| F2 | **Variance collapse through the continuity penalty.** `L_cont` stitches segment ends to a point value, which rewards a deterministic model — driving `g_φ → 0`. Registered *a priori*, with the pointwise form kept as the known-bad control. |
| F3 | **Identifiability depends on sampling frequency.** Drift and diffusion are jointly identifiable only at sufficient resolution; the estimator bias is `O(Δ)`. |
| F4 | **The conservation axis must be rebuilt, not renamed.** Under noise the deterministic invariant is not conserved; the Itô correction `½tr(g gᵀ∇²H)` is the replacement, derived rather than substituted. |
| F5 | **Solvers.** No `dopri5`. Euler–Maruyama is strong order 0.5; Milstein is order 1 but needs Lévy areas for non-commutative noise. |
| F6 | **Gradient variance, not bias, kills neural SDE training.** Backprop-through-solver vs. stochastic adjoint vs. reversible Heun is an empirical question about gradient signal-to-noise. |
| F7 | **The inherited `λ_phys` and learning rate do not transfer.** A log-likelihood, a kernel score and a squared residual are not on the same scale; hence the pluggable λ-balancing schemes. |
| F8 | **Diffusion parameterisation.** Diagonal vs. full Cholesky vs. low-rank; additive vs. multiplicative. |
| F9 | **The `[−20, 20]` clamp.** Saturating clamps zero the gradient, and stochastic excursions reach the boundary far more often than deterministic orbits. See D6. |
| F10 | **MIC sampling distribution.** Resampling initial conditions every epoch was cheap and effective deterministically; under noise it is in tension with the invariant measure. |
| F11 | **The physics anchor has at least five distinct forms:** (i) drift residual, (ii) drift–diffusion coupling, (iii) Fokker–Planck generator residual, (iv) martingale residual, (v) stationary-measure matching. Only (i) and (ii) are implemented. |
| F12 | **Testbed viability.** A testbed that goes extinct, explodes, or leaves its domain scores every method on garbage. See D3. |
