# DECISIONS

Every design choice, the alternatives that were rejected, and why. One entry per decision.

**Format.** `Dn — decision. Rejected: alternatives. Reason: why. Reversal condition: what evidence
would make us change our mind.` Entries are not deleted; a reversed decision gets a new entry that
references the old one and the old one gains a `SUPERSEDED BY Dn` line.

**Why this file is binding.** Brief §1 grants full research autonomy including the right to
contradict the brief — conditional on recording the contradiction and the evidence *here*. Brief
§9 audits the paper against this file. A choice defended only in a commit message does not exist.

---

## D1 — torchsde (PyTorch) as the SDE stack, not the existing JAX/diffrax pipeline

**Date:** 2026-07-26 · **Status:** active

**Decision.** MPINDE is a PyTorch repository. The SDE stack is built on `torchsde`, the ODE stack
on `torchdiffeq`, and both are driven through one shared `core/` (`core/protocols.py`).

**Rejected alternative.** Port / extend the JAX + diffrax + equinox Neural SDE pipeline that
already exists in the sibling `mpineuralode/sde/` package of this same repository. That code works,
is tested, and represents real completed effort — this was not a cheap rejection.

**Reason.**

1. **The required baselines are torchsde-native.** Brief §6 requires SDE-GAN and latent SDE, and
   §4 F5/F6 require reversible Heun and the stochastic adjoint. All four come from the Kidger et al.
   (ICML 2021, NeurIPS 2021) and Li et al. (AISTATS 2020) line of work, whose reference
   implementations *are* `torchsde` — `reversible_heun`, `adjoint_reversible_heun`,
   `BrownianInterval`, `sdeint_adjoint` are all shipped by that library. Reimplementing them in
   JAX means reimplementing the exact code the baselines are defined by, which converts "equal
   treatment of baselines" (brief §8.9) from a discipline into a research project, and hands a §9
   *baseline-sandbagging* attack to any reviewer who notices.
2. **Gate 2 would have to bridge two frameworks.** The deterministic predecessor is PyTorch
   (`torchdiffeq`, `dopri5`, backprop-through-solver). A JAX SDE stack makes the `σ → 0` gate a
   comparison between a torch ODE integration and a JAX SDE integration — i.e. a test that spans a
   framework boundary, different RNG semantics, different float defaults and different autodiff.
   The whole point of Gate 2 (brief §2) is that it tests the *seam* where the two stacks could
   silently diverge. A gate whose own apparatus straddles two frameworks cannot distinguish "the
   stacks disagree" from "the frameworks disagree", which is precisely the failure it exists to
   detect.
3. The existing JAX pipeline stays where it is, untouched and unimported. It is not deleted and
   not migrated; it is simply not this repository's stack.

**Cost accepted.** JAX/diffrax has better adaptive SDE solvers and `jit`-level speed, and on this
machine a Metal backend may be faster. We give that up.

**Reversal condition.** torchsde proves inadequate for a *required* §6 component (e.g. no
workable solver for Tier-2 non-commutative multiplicative noise) **and** the JAX equivalent is
demonstrated working on the same testbed. A speed argument alone does not reverse this: Gate 2 is
a correctness argument, not a performance one.

---

## D2 — `signatory` rejected outright; `sigkernel` declared but deferred to Wave 1

**Date:** 2026-07-26 · **Status:** active

**Decision.** `signatory` is **not** a dependency of this repository and must not become one.
`sigkernel` is declared in `pyproject.toml` as the optional `sig` extra — so the dependency
decision is on the record — but is deliberately **not installed** in Wave 0.

**Rejected alternatives.** (a) Add `signatory` and use its truncated-signature kernels. (b) Install
`sigkernel` now and build the signature-kernel scoring rule in Wave 0. (c) Hand-roll truncated
signatures with `torch.einsum`.

**Reason.** `signatory` is unmaintained and does not build against modern torch; adding it would
make the repository un-installable on a clean checkout, which brief §11(A) requires to work.
`sigkernel` is a genuine Wave 1 need — Issa, Horvath, Lemercier & Salvi (NeurIPS 2023) give a
strictly proper path-space scoring rule that is likely both the best training objective **and** the
best axis-1 metric — but Wave 0 trains nothing (brief §10), so installing it now would add an
unexercised dependency to the phase whose entire job is making later numbers trustworthy. (c) is
rejected as reimplementing a published library badly: the scoring rule's properness depends on the
kernel being right, and a hand-rolled truncation is exactly the kind of quiet error §9 hunts for.

**Reversal condition.** Wave 1's signature-kernel agent installs `sigkernel` and reports it working
on CPU on the Tier-0 rig. If `sigkernel` also fails to build, the fallback is MMD with an explicit,
documented statement that axis 1 lost its strictly-proper path-space scoring rule — recorded as a
PREREGISTRATION amendment, not a silent substitution (brief §8.6).

---

## D3 — Lotka–Volterra is excluded from this repository entirely

**Date:** 2026-07-26 · **Status:** active

**Decision.** LV appears **nowhere**: not as an SDE testbed, not as a Gate-2 test fixture, not as a
figure, not in any reported number. Brief §2 describes it only as context for the already-published
deterministic work.

**Rejected alternative.** Carry the predecessor's testbed forward as stochastic Lotka–Volterra —
the obvious choice for narrative continuity, phase-portrait figure reuse, and direct ODE↔SDE
comparability on one system.

**Reason (brief §5).** The property that made LV a *good* deterministic testbed is exactly what
makes it a *bad* stochastic one. Deterministically, LV is a neutrally stable centre with zero
dissipation, so vector-field error accumulates instead of decaying — a strict test. Add noise and
that same neutral centre is destroyed: under intrinsic noise coexistence is lost on a timescale set
by the population size (Dobrinevski & Frey, *Phys. Rev. E* **85**, 051903, 2012). Consequently the
stochastic LV system has

- **no non-trivial stationary distribution** to recover → axis 2 (long horizon → invariant measure)
  has no target;
- **no invariant to preserve** → the conservation axis is gone rather than replaced;
- **an absorbing extinction state that every method reaches** → axis 1 and axis 3a degenerate.

Every method therefore scores similarly badly and **the comparison carries no information**. That
is failure mode F12 (testbed viability) by construction: a testbed that goes extinct scores every
method on garbage.

**This entry exists because a reviewer who knows the ODE paper will ask why the predecessor's
testbed was dropped.** The answer is above, and it is a scientific answer, not a convenience one.
The testbeds were instead chosen for what stochastic dynamics actually make checkable: invariant
measures, transition rates, and time-reversal structure.

**Also rejected: LV as a Gate-2 fixture.** Tempting, since Gate 2 runs at `σ = 0` where the
extinction problem does not arise and LV's neutral stability makes discrepancies persist. Rejected
because the undamped pendulum (`H = ½p² − cos q`) has the identical neutral-stability property with
none of the baggage, and using LV anywhere would undercut the exclusion above.

**Reversal condition.** None foreseen. Reopening requires a mechanism by which stochastic LV
acquires a non-trivial stationary distribution over the reported horizon — a rephrasing does not
reopen it (brief §10, blocked routes).

---

## D4 — Tier-1 2D coupled double well as the primary testbed

**Date:** 2026-07-26 · **Status:** active

**Decision.** The primary testbed is the 2D coupled double well

```
dx₁ = [−16(x₁+x₂)³ + 2x₁ + 6x₂] dt + σ dW₁
dx₂ = [−16(x₁+x₂)³ + 6x₁ + 2x₂] dt + σ dW₂
```

a gradient system `dz = −∇V dt + σ dW` with `V(x) = ([4(x₁+x₂)² − 1]² + 4(x₁−x₂)²)/4`, exact
invariant density `ρ_∞ ∝ exp(−2V/σ²)`, and wells at `(¼,¼)` and `(−¼,−¼)`. Tier 0 (OU) is the
correctness rig and is never a reported result.

**Rejected alternatives.** (a) A 1D double well — simpler and analytically cleaner. (b) Going
straight to Tier 3 (chemical Langevin), where the §3 novelty has its hardest target. (c) A
higher-dimensional system, for a scaling story. (d) Stochastic LV (see D3).

**Reason (brief §5).** Each property buys a specific axis of the §6 evaluation:

- **2D** → the phase-portrait figure panels transfer directly from the deterministic poster; 1D
  would not give a phase portrait at all. (Rejects (a).)
- **Exact closed-form invariant density** → axis 2 becomes an *exact* comparison against `ρ_∞`
  rather than against a Monte-Carlo reference, which is sharper than the deterministic paper's
  "H drift" axis, not merely a rename.
- **Bistable** → MFPT and the Kramers transition rate (axis 3a) are rare-event observables that
  **no training loss sees**. A model can fit marginals well and get MFPT wrong by an order of
  magnitude. This is the direct stochastic descendant of the deterministic paper's argument that
  one error number cannot tell you whether the model learned the *law*, and it is the §9
  metric-gaming cross-check.
- **Gradient system** → detailed balance holds and the stationary entropy production rate is
  **exactly zero**. A learned model with a spurious non-gradient component produces measurable
  spurious entropy production (axis 3b). Free, exact, elegant.
- **Tunable known non-equilibrium target** → adding a controlled divergence-free circulating
  perturbation breaks detailed balance by a *known* amount, turning axis 3b from a
  one-point "is it zero?" check into a two-point calibration curve.
- **Multi-well structure gives MIC something real to do** → with training data confined to one
  well, does MIC recover the other? That is the closure claim of §2 in its sharpest stochastic
  form.

(b) is rejected as ordering, not as a judgement: Tier 3 is required *if* the drift–diffusion
coupling head is a headline claim, but starting there means debugging the CLE, the Gillespie SSA
ground truth and the system-size choice simultaneously with the method. (c) is rejected because
none of the exact targets above survive into higher dimensions cheaply, and a scaling story with no
exact reference is a weaker paper than an exact story in 2D.

**Precondition.** The potential `V` and the stationary density must be verified by **symbolic
differentiation in a unit test** before any number is reported from this system — see `FINDINGS.md`
ESTABLISHED, where the analytic verification is currently recorded as *numerical test pending*.

**Reversal condition.** The system proves degenerate in practice (domain escape, or a `σ` range
where no method separates), or a testbed is found that keeps every exact target and adds one.
Either way the replacement, and what the replaced option would have shown, is recorded here
(brief §1).

---

## D5 — one shared `BaseSystem` ABC in `core/protocols.py`, not a second one in `systems/base.py`

**Date:** 2026-07-26 · **Status:** active

**Decision.** There is exactly one system ABC in the repository, `core.protocols.BaseSystem`
(a concrete `nn.Module` ABC carrying `drift` / `diffusion` plus the torchsde `f` / `g` adapter).
`systems/base.py` re-exports it. `is_stochastic` is *derived*
(`type(self).diffusion is not BaseSystem.diffusion`), never a hand-maintained flag.

**Rejected alternatives.** (a) The literal brief §7 tree, which lists `systems/base.py` as the home
of a `DynamicalSystem` ABC — i.e. a second ABC. (b) A separate `StochasticSystem` ABC inheriting
from a deterministic one. (c) A boolean `is_stochastic` attribute set by each subclass.

**Reason.** Gate 2 is only a genuine differential test if the ODE system and the SDE system are the
*same* kind of object integrated through the *same* interface. Two ABCs is the exact place where
the two stacks would be free to drift apart, and the drift would be invisible: no run would fail.
(c) is rejected for the same reason at smaller scale — a subclass that forgets to flip the flag
produces a silent ODE/SDE mismatch, so the property is computed from the class instead.

**This contradicts the literal file layout in brief §7**, recorded here per brief §1.

**Reversal condition.** None foreseen.

---

## D6 — `softclamp(r) = L·tanh(r/L) + leak·r` with `leak = 0.01`, not pure tanh

**Date:** 2026-07-26 · **Status:** active

**Decision.** The non-saturating output wrapper of failure mode F9 is
`softclamp(r) = L·tanh(r/L) + leak·r` with `L = CoreConfig.wrapper_limit = 20`,
`leak = CoreConfig.softclamp_leak = 0.01`. Setting `leak = 0` recovers pure tanh.

**Rejected alternatives.** (a) Keep the published hard `clamp(−20, 20)`. (b) A pure tanh soft
clamp, which is what brief §4 F9's wording ("softclamp (tanh-based, non-saturating gradient)")
literally describes. (c) No wrapper at all.

**Reason.** F9's concern is that a saturating wrapper zeroes the gradient, and that stochastic
excursions reach the boundary far more often than deterministic orbits — so a guard that was
provably inert in the ODE setting can be an active training killer here. **Pure tanh saturates
too.** Measured this session, float32, at `r = [−10⁶, −25, 0, 25, 10⁶]`, `L = 20`:

```
$ .venv/bin/python  (mpinde.core.nets.wrap_output, autograd.grad of y.sum() w.r.t. r)
clamp     dy/dr = [0.0, 0.0, 1.0, 0.0, 0.0]
sigmoid   dy/dr = [0.0, 0.22044138610363007, 1.0, 0.22044138610363007, 0.0]
softclamp dy/dr = [0.009999999776482582, 0.29041483998298645, 1.0099999904632568,
                   0.29041483998298645, 0.009999999776482582]
```

Hard clamp and plain tanh both give **exactly 0.0** gradient far from the origin, i.e. they are
identical on the metric F9 actually cares about. Only the leaky form keeps a floor (`0.01`, and
`dy/dr = sech²(r/L) + leak ≥ leak > 0` everywhere). The output still grows only linearly with slope
`leak`, so it remains a blow-up guard. (a) is kept as the default for the ODE stack solely to
reproduce the published net.

**This contradicts the literal wording of brief §4 F9**, recorded here per brief §1. Stated
sharply, because it is the whole entry: **brief §4 F9's phrase "softclamp (tanh-based,
non-saturating gradient)" is self-contradictory** — a tanh-based wrapper *is* saturating, and at
`|r| = 10⁶` it is not merely small but exactly `0.0` in float32, bit-identical to hard clamp on the
one metric F9 exists to protect.

**Re-verified 2026-07-26 (Wave 0.5), independently of the measurement above.** `wrap_output`,
float32, `L = 20`, `r = [−10⁶, 0, 10⁶]`, `autograd.grad(y.sum(), r)`:

```
clamp                dy/dr = [0.0, 1.0, 0.0]
softclamp(leak=0.0)  dy/dr = [0.0, 1.0, 0.0]                                    # pure tanh
softclamp(leak=0.01) dy/dr = [0.009999999776482582, 1.0099999904632568, 0.009999999776482582]
```

`leak = 0` reproduces hard clamp's exactly-zero far-field gradient, which is the negative control
this decision needs: the leak term is doing the work, not the tanh.

**Reversal condition.** A measured training run where `leak > 0` causes divergence that `leak = 0`
does not.

---

## D7 — Gate 2 does not assert "agrees with `dopri5` to solver tolerance"

**Date:** 2026-07-26 · **Status:** active

**Decision.** Gate 2 asserts either (i) the `σ = 0` SDE stack against a **fixed-step deterministic
reference at the same `dt`**, or (ii) the empirical **`O(dt)` convergence rate** — not an absolute
tolerance against an adaptive high-order ODE solve.

**Rejected alternative.** The literal brief §2 wording: "confirm the SDE path agrees with the
`dopri5` path … to solver tolerance".

**Reason.** Euler–Maruyama has a first-order *drift* error that is present at `σ = 0` **exactly**,
so the two stacks disagree for reasons that have nothing to do with the ODE↔SDE contract the gate
is testing. Measured this session, float64, 1-D OU `dz = −z dt`, 8 ICs on `[0.5, 2.0]`,
`ts = linspace(0, 2, 21)`, against the exact solution `z₀e^{−t}`:

```
EM dt=0.001 : max|EM − exact| = 3.6803e-04
EM dt=0.0001: max|EM − exact| = 3.6789e-05
EM dt=1e-05 : max|EM − exact| = 3.6788e-06
```

A clean `O(dt)` floor, ten decades above any sensible `dopri5` tolerance. Asserting an absolute
tolerance would make Gate 2 fail permanently for a reason the gate is not about — and the natural
"fix" (loosen the tolerance until it passes) would destroy the gate's sensitivity to the thing it
*is* about.

**Re-measured 2026-07-26 (Wave 0.5) directly against `dopri5`, which is the comparison brief §2
actually names.** float64, 1-D OU `dz = −z dt` (`σ = 0` **exactly**, so `g ≡ 0` and Itô ≡
Stratonovich — no convention caveat applies), `z₀ = 1`, `t ∈ [0, 1]`, reference
`torchdiffeq.odeint(..., method="dopri5", rtol=1e-12, atol=1e-14)`:

```
dopri5 vs exact e^{-t}:   max = 2.0173e-13        # the reference is at round-off
EM dt=1e-3   max|EM − dopri5| = 1.8402e-04
EM dt=1e-4   max|EM − dopri5| = 1.8395e-05
EM dt=1e-5   max|EM − dopri5| = 1.8394e-06
```

Each tenfold refinement buys exactly one decade: a first-order floor, from EM's **drift** error,
present at zero noise. The reference itself sits at 2.0e-13, so the 1.8e-04 gap is EM's, not the
comparison's — the two numbers are nine decades apart and there is no `dt` at which they meet at a
cost anyone would pay.

**Resolution, and it is stronger than what §2 asked for.** Dropping the adaptive-solver comparison
was not a weakening. Form (i) — matched scheme, same integrator, same `dt` — achieves
**6.034e-14** over 3000 float64 steps on the pendulum (`t ≤ 30`, `dt = 1e-2`) and **1.110e-16** on
the double well (`t ≤ 10`). That is bit-level arithmetic agreement: the two stacks are demonstrably
executing the *same* operations, which is a strictly stronger statement than "they agree to some
tolerance". (Those two residues are recorded by `tests/test_gate2_limit.py` and `FINDINGS.md` G4;
they are attributed here, not re-measured in Wave 0.5.) Form (ii) is asserted as a fitted exponent
in `(0.90, 1.10)` with the leading coefficient converged to 2% at the tail.

**Known limit of form (ii), from the mutation audit** (`FINDINGS.md` E4, Hole 3): every check in
`_assert_first_order` is a *ratio of errors*, so a uniform rescaling of `g_φ` cancels out of all of
them and passes. The rate form tests the *order*, not the *scale*. Anyone treating "Gate 2 passes"
as certifying the diffusion amplitude is reading it wrong.

**This contradicts the literal wording of brief §2**, recorded here per brief §1.

**Reversal condition.** A strong-order-1+ solver is adopted for the deterministic limit, in which
case the absolute-tolerance form becomes affordable and is preferred.

---

## D8 — time-first `(T, B, D)` shapes and Itô as the repo-wide defaults

**Date:** 2026-07-26 · **Status:** active

**Decision.** All trajectories are `(T, B, D)` with `B` always present and `out[0] == z0` exactly.
All systems, losses and metrics are written in the **Itô** convention unless their docstring says
otherwise.

**Rejected alternatives.** (a) `(B, T, D)`, the more common ML batch-first convention. (b)
Stratonovich as the default, which would unlock torchsde's `reversible_heun` (near-exact gradients,
F6) without a conversion.

**Reason.** Both `torchdiffeq.odeint` and `torchsde.sdeint` return time-first, so `(T, B, D)` needs
**zero permutes in either stack**; `(B, T, D)` would require a transpose in exactly one of them —
an asymmetry at the precise seam Gate 2 exists to police. Itô is the convention the
transition-density losses (F1), the Fokker–Planck generator `𝓛 = f·∇ + ½tr(g gᵀ∇²)` (F11 iii) and
the invariant-drift correction `½tr(g gᵀ∇²H)` (F4) are all derived in; making Stratonovich the
default would require converting all three. The conventions differ by
`f_Itô,i = f_Strat,i + ½ Σ_{j,k} g_kj ∂g_ij/∂z_k`, which vanishes only for additive noise — so
mixing them silently changes the law being sampled, not just the solver.

**Consequence other agents are bound by.** torchsde's `reversible_heun`, `midpoint`, `heun`,
`log_ode` and `adjoint_reversible_heun` are Stratonovich-**only**. Pairing one with
`sde_type="ito"` is a convention error and solver wrappers must reject it loudly.

> **Erratum 2026-07-26 (Wave 0.5 integration).** This list said `log_ode_midpoint`, which is not a
> runnable method string. torchsde 0.2.6 dispatches on the *value* of `settings.METHODS`, and
> `METHODS.log_ode_midpoint == 'log_ode'` is the single entry whose name and value differ, so
> `'log_ode_midpoint'` is rejected under both `sde_type` values. Measured this session: `'log_ode'`
> runs under `stratonovich` and is rejected under `ito`, and with an explicit `bm` it requires
> `levy_area_approximation` in `('davie', 'foster')` (`'space-time'` is rejected, unlike `srk`).
> Two Wave-0.5 agents independently "corrected" this to *the scheme is unselectable*, which is the
> opposite error; `sde/solvers.py` derives `SDE_METHODS` from `METHODS.all()` so the runnable set
> cannot drift from torchsde again. Using reversible
Heun (F6) therefore requires an explicit, documented Itô↔Stratonovich conversion.

**Reversal condition.** None for shapes. For Itô: if the F6 gradient-variance evidence makes
reversible Heun mandatory, the conversion is implemented and unit-tested rather than the default
being flipped.

---

## D9 — Monte-Carlo error is structurally mandatory, not a reporting convention

**Date:** 2026-07-26 · **Status:** active

**Decision.** `MetricResult` (`core/protocols.py`) has **no default** for `mc_stderr`. Every metric
author must supply either an estimated standard error or `0.0` meaning "closed form, no sampling".
Training and evaluation draw Brownian paths from **disjoint named entropy streams** (`"train"` /
`"eval"`), fixed in `SDEConfig.brownian_stream` and `EvalConfig.brownian_stream`.

**Rejected alternatives.** (a) `mc_stderr: float = 0.0` — one keyword and every metric compiles.
(b) A repo convention that evaluation uses a different seed, enforced by discipline.

**Reason.** Brief §8.5 makes MC error a real error bar and §8.4 makes a sub-spread gap a null
result; a default of `0.0` means the most likely value in the ledger is a silent, wrong zero. And
the §9 *CRN-leakage* attack — was the model evaluated on the noise realisation it trained on? — is
blocked structurally by disjoint streams rather than by remembering, because "remembering" is
exactly what fails under deadline.

**Reversal condition.** None foreseen.

---

## D10 — `mypy` is configured with 8 explicit flags, not `strict = true`

**Date:** 2026-07-26 · **Status:** active

**Decision.** `pyproject.toml` sets `disallow_untyped_defs`, `disallow_incomplete_defs`,
`check_untyped_defs`, `no_implicit_optional`, `warn_redundant_casts`, `warn_unused_ignores`,
`warn_unreachable`, `strict_equality` — not `strict = true`. Type-checking runs at
`python_version = "3.12"` while ruff targets `py310`.

**Rejected alternative.** `strict = true`, the obvious choice for a "ruff + mypy clean" requirement.

**Reason.** `strict` enables `warn_return_any`, and torch types `nn.Module.__call__` as returning
`Any`, so every `return self.net(x)` in the repo would need a silencing annotation — a page of
noise that trains everyone to ignore mypy output. The flags above catch the bugs without it. The
3.12 pin is forced from outside: numpy 2.5's own stubs use PEP 695 `type` statements which mypy
refuses to parse below 3.12; ruff's `py310` target is what keeps the *syntax* compatible with the
declared `requires-python`.

**Reversal condition.** torch ships precise `__call__` return types, or numpy's stubs stop
requiring 3.12.

---

## D11 — `MLPField(layers=4)` (33,666 params), against brief §2's "≈67k"

**Date:** 2026-07-26 (Wave 0.5) · **Status:** active

**Decision.** The reproduced ODE field is `MLPField(state_dim, hidden=128, layers=4)` — 4 `nn.Linear`
layers, i.e. **3 hidden**, **33,666 parameters** at `state_dim = 2`. Brief §2's "≈67k params" is
**not** reproduced, because it does not describe the architecture the same sentence specifies.

**Rejected alternative.** Take "≈67k params" as the binding constraint and instantiate `layers=6`
(5 hidden) to hit it.

**Reason — the brief's §2 is internally inconsistent, and the two halves of the sentence disagree.**
Brief §2 says *"MLP, 3 hidden layers × 128 units, tanh, ≈67k params"*. Measured this session,
`state_dim = 2`, `hidden = 128`, counting `sum(p.numel() for p in MLPField(...).parameters())`:

```
$ .venv/bin/python  (mpinde.core.nets.MLPField)
layers=4 (=3 hidden)  params=33,666
layers=5 (=4 hidden)  params=50,178
layers=6 (=5 hidden)  params=66,690
```

"≈67k" is the **5**-hidden-layer net (66,690), not the 3-hidden-layer one. Only one of the two
descriptions can be the published model.

**Which half wins, and why.** The **layer count**, for three independent reasons:

1. The Phase-1 architecture ablation recorded in the predecessor repository selected `layers=4`,
   and brief §2 explicitly forbids re-deriving the settled ODE result — so the inherited winner is
   the specification, and the parameter total is a description *of* it.
2. `MLPField` was verified **parameter-shape-identical and forward-exact** against the published
   class at that setting — max abs difference **0.0**, i.e. bit-identical outputs, not
   "agrees to tolerance". A net matching the published one exactly cannot then be changed to match
   a parameter count the published one does not have.
3. Gate 2 compares an SDE at `g_φ = 0` against the ODE on the same system, and that is a
   differential test only if the drift is literally the same module. Widening the ODE field to hit
   a quoted total would silently make it a *different* module from the SDE drift.

**Consequence for the paper, and this is the point of the entry.** **If the paper quotes 67k
parameters for this architecture it is quoting the wrong network.** Axis 6 (efficiency: `n_params`,
wall-clock, NFE) reports parameter counts as a headline comparison against baselines, so a 2×
error here is not cosmetic — it would make the method look twice as expensive as it is, in the one
place §8.9's equal-treatment requirement is adjudicated. Every `n_params` in a table is generated
from the instantiated model, never transcribed from §2.

**This contradicts the literal wording of brief §2**, recorded here per brief §1. The measurement
is also carried in `core/nets.py::MLPField`'s docstring, so a reader who never opens this file still
meets it.

**Reversal condition.** Evidence from the published implementation that it instantiates 5 hidden
layers — in which case `layers=6` becomes the reproduction target, the Phase-1 record is wrong, and
the forward-exactness check above must be re-run against the corrected reference.

---

## D12 — device policy: correctness gates and derivation tests run on **CPU**; training **may** target MPS

**Date:** 2026-07-27 · **Status:** active

**Decision.** CPU is the device of record for every gate, derivation test and metric check. MPS is
permitted **for training only**, and only where the run's own dtype is float32 throughout.

**Rejected alternative.** Move the whole pipeline to MPS for the ~5× step-time win, and demote the
float64 paths to float32 to make it possible.

**Reason 1 — MPS cannot represent float64 at all.** Not "is slow at", not "emulates": the tensor
cannot be constructed. Measured this session:

```
$ .venv/bin/python -c "import torch; torch.zeros(2, dtype=torch.float64, device='mps')"
TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework
           doesn't support float64. Please use float32 instead.
```

(`torch.backends.mps.is_available()` → `True` on the same interpreter, so this is a capability
limit, not an absent backend.)

**Reason 2 — the float64 paths are the ones that must not move.** The repository's float64 use is
concentrated in exactly the places where precision is the point: `collapse_verdict`'s Welch and
Spearman statistics, the Gate-1 OU closed forms, the Gate-2 `σ → 0` convergence-order fit, and the
metric estimators. Counted this session:

```
$ grep -rl float64 --include='*.py' mpinde | wc -l     ->  21   files
$ grep -ro float64 --include='*.py' mpinde | wc -l     ->  216  occurrences
```

<sup>The harness session that set this task recorded the figure as *"180 files touch float64."* It
is not reproduced by either count above and is recorded here unreconciled — most plausibly a count
of **occurrences** at an earlier point in a repository that has changed during the session, rather
than of files. The discrepancy is in the *units of the count*; it does not touch the conclusion,
which rests on the `TypeError` above and not on any file total.</sup>

A convergence-order fit or a rank statistic silently demoted to float32 does not fail loudly — it
returns a slightly different number, which is the worst failure mode a correctness gate can have.
Gates stay on CPU.

**Reason 3 — the MPS speed-up is real but measured on the wrong workload to justify a move.**
Measured on the user's machine this session (12 cores, 24 GB unified memory), MLP 128-wide × 4
layers, batch 2048, forward + backward:

| device | ms/step | ratio |
|---|---|---|
| CPU | 2.43 | 1.0× |
| MPS | 0.52 | **4.7×** |

**That number is a raw MLP fwd+bwd and is not yet known to survive the SDE solver.** The training
workload is that MLP called sequentially, once per solver step, inside `torchsde` — a
kernel-launch-bound pattern where per-launch overhead, not arithmetic, sets the wall-clock. A 4.7×
on one fused fwd+bwd says very little about a few hundred serialised small launches. The end-to-end
MPS-vs-CPU ratio **through the solver** is **[NOT MEASURED]** and no plan may be sized on 4.7×.

**Consequence.** Two device paths coexist by design, which is a cost accepted deliberately: gates
and reported metric computation on CPU/float64, training optionally on MPS/float32. Any run that
trains on MPS records `device=mps` in its ledger row, because the §9 discretisation-artefact audit
must be able to see whether a result depends on the device it was produced on.

**Reversal condition.** PyTorch ships float64 on MPS (then the split disappears); **or** the
measured end-to-end torchsde step time on MPS is not better than CPU (then MPS is dropped entirely
and the second path is deleted rather than maintained).

---

## D13 — MLX rejected as a compute target

**Date:** 2026-07-27 · **Status:** active

**Decision.** Apple MLX is not a target for this repository. Local acceleration, where used, is
PyTorch's MPS backend (D12).

**Rejected alternative.** Port the training loop to MLX for Apple-silicon throughput.

**Reason.** MLX is a **separate array framework**, not a PyTorch backend. `torchsde` — fixed as the
SDE stack by **D1** — is PyTorch-only and cannot target it. Adopting MLX would mean reimplementing,
not configuring: the SDE solvers, the Brownian machinery together with its CRN provenance
(`sde/brownian.py`), and the stochastic adjoint. It would also void **Gate 2**, which is a
differential test of the SDE stack at `σ → 0` against the `torchdiffeq` ODE stack *sharing the same
drift module* — a reimplementation on a different framework is no longer the same module, and the
gate stops testing what it was built to test. The cost is a rewrite of the parts of the stack whose
correctness is most expensive to establish, in exchange for a throughput factor that D12 shows is
not yet measured even for the backend we already have.

**Reversal condition.** A maintained SDE solver on MLX with Brownian-interval-equivalent
reproducibility **and** a measured end-to-end speed-up over the D12 path large enough to change the
cost projection in `PREREGISTRATION.md` (2026-07-27 amendment, §6) — i.e. it must move the
feasibility verdict, not merely win a microbenchmark.

---

## D14 — the entropic ("Sinkhorn") W2 estimator is deleted, not fixed and not pinned

**Date:** 2026-07-27 · **Status:** active

**Decision.** `metrics.distributional.w2` supports `method="exact"` only. `_w2_sinkhorn`, the
`SINKHORN_REG_FRACTION` constant and the `reg=` parameter are removed from the tree; any other
`method` raises, quoting `_SINKHORN_REMOVED` so the evidence travels with the error a caller sees.

**Rejected alternatives.** (a) Raise the regularisation and keep it — a 7-config sweep found the
raising works (0 failures at reg-fraction ≥ 0.10). (b) Pin the estimator behind a `slow` marker.

**Reason.** Fixing the crash would have left a *wide* estimator whose reported number cannot be
validated. The two findings recorded verbatim in `_SINKHORN_REMOVED` (`metrics/distributional.py`)
are that it raised in 5 of 15 `(n, seed)` configurations at `n ≤ 384`, **and** — the load-bearing
one — that the debiasing which makes the divergence vanish at `P = Q` also cancels the entropic
blur for a translation, so its value moves only `0.982 → 0.970` across a 20× sweep in `reg`. A 100×
error in the regularisation behind a published number is therefore undetectable by construction on
the only rig the module has, which makes "validated Sinkhorn W2" unreachable rather than merely
unbuilt. It had no caller in `src/` and no test. Exact OT's cap (`W2_EXACT_MAX_N = 4096`) clears
`EvalConfig.n_paths = 512` by 8×, so nothing in §6 needs the entropic path.

**Scope — what this does *not* decide.** Registry route **A5 stays OPEN.** The deleted code is a
`.numpy()`/POT/bootstrap **metric**; §4 F1's "Sinkhorn on marginals" is a *differentiable training
loss*, which this was never able to be. Deleting the metric is not evidence against the loss, and
D14 must not be cited as though it were.

**Reversal condition.** A rig that can identify `reg` from a reported value — i.e. a discrepancy
that does *not* cancel under debiasing, so that a wrong regularisation is visible in the number —
**or** an evaluation that needs `n > 4096`, where exact OT stops being an option.

---

## D15 — the `Structured` oracle is exempt from the §2 L1 penalty

**Date:** 2026-07-28 · **Status:** active · **Closes:** open decision **O9**, as option (a)

**Decision.** `ode/train.py` forms no `L_reg` term for `method == "Structured"`: it passes
`reg=None` to `MPINeuralODELoss`, so the term is **absent** from the objective and from
`RunResult.history`, not present-and-zero. The four neural methods (`NN`, `PINN`, `MIC`,
`MPINODE`) are unchanged in every bit. The exemption lives at the single site where a model's
parameters are handed to `l1_penalty`, not behind a config field or a keyword argument, so no
caller can forget it and none can re-enable it.

**Rejected alternatives.** (b) Perturb the oracle's initialisation with `structured_oracle(init=)`
so it demonstrates *recovery* — makes the §9 ceiling a fitted number whose value depends on the
size of the perturbation, i.e. a second untraceable knob in front of the row every other row is
compared against. (c) Report `Structured` at epoch 0 only — hides the defect in a reporting
convention rather than removing it, and leaves the training loop able to produce a degraded
ceiling for anyone who reads the last epoch. (d) Leave it and document — rejected because the
degradation is a function of the epoch budget, so no two `Structured` rows trained at different
budgets are comparable.

**Reason.** `structured_oracle` initialises its free scalars at the system's own buffer values, so
at epoch 0 the oracle *is* the true system: `L_data` is exactly `0.0` with a gradient of exactly
`0.0`. With the data term flat, `λ_reg·d‖θ‖₁` is the **only** force acting, and L1 pulls a physical
constant toward zero — away from the truth it started on. §2's `λ_reg` is a sparsity prior specified
for a 33k-parameter network; the oracle's parameters are four physical constants, on which the same
term is a shrink-to-zero **bias**, not a prior. §9 assigns the oracle the role of *ceiling for
reference*, so it must not be degraded by its own regulariser.

Measured 2026-07-27 and independently re-measured 2026-07-28 at SHA `65e26df` before the change
(FitzHugh–Nagumo, `a = 0.7`, `b = 0.8`, 40 epochs, seed 42): `|a−truth|` `0 → 2.384e−3`,
`|b−truth|` `0 → 1.220e−2`, `val_mse` `2.212e−9 → 5.593e−8` (**25.3×** worse), `L_reg`
`1.5 → 1.4854` — the run was minimising the penalty and nothing else. After the change, same
fixture: both distances to truth are **identically `0.0`** and `val_mse` is **identically `0.0`** at
every one of the 40 epochs.

**Scope — what this does *not* decide.** L1 is untouched for every other method and for both
stacks: `NN`/`PINN`/`MIC`/`MPINODE` loss trajectories are **byte-for-byte identical** before and
after (8 epochs, seed 42, per-epoch `total`/`data`/`reg`/`val_mse` compared as `float.hex()`;
`diff` empty), and the SDE methods are not touched. This is not a statement about `λ_reg`'s value
for the network, about whether L1 belongs in §2's objective at all, or about the "flattering no-op"
warning in `structured_oracle`'s own docstring — a truth-initialised oracle still has nothing to
learn, and any run intended to demonstrate *recovery* must still perturb the initialisation via
`init=`. What D15 fixes is only that the ceiling no longer gets **worse** with epoch budget.

**A tension recorded rather than resolved.** `Structured` is now the only method whose objective
differs from the others', which brief §8.9 (equal treatment of baselines) can be read as
prohibiting. The reading taken here is §9's: the oracle is a **ceiling**, not a baseline, and a
ceiling degraded by its own regulariser is not a ceiling. A reviewer who reads §8.9 as covering the
oracle too would reach option (b) instead. That reading was put to the user on 2026-07-28 and
option (a) was chosen.

**Reversal condition.** A `Structured` run whose free scalars are *not* initialised at the truth
(`structured_oracle(..., init=)`) — there `L_data` is live, L1 is a genuine prior competing against
it rather than the only force, and exempting it is no longer justified by this reasoning. Such a
configuration needs its own decision and must flip the guard rather than surprise a run.

**Pinned by.** `tests/test_integration.py::test_the_truth_initialised_structured_oracle_stays_at_truth_with_l1_exempted`
— the inverted form of the O9 pin (was
`test_the_truth_initialised_structured_oracle_is_walked_away_from_truth_by_l1`; renamed, not
deleted, with the pre-fix numbers preserved verbatim in its docstring). Reverting the exemption in a
shadow tree under `PYTHONPATH` (`mpinde.__file__` verified inside the copy first) fails it at
`assert captured["reg"] is None` → `AssertionError: {'data': 0.0, 'reg': tensor(1.5000,
grad_fn=<SumBackward0>)}`, and fails its remaining legs at `{'a': 2.3837e-3, 'b': 1.2203e-2}` and
`max val_mse 8.604e-8`. A **second, independent** detector is the loss-term class guard, whose
transcribed active-term set for `Structured` is now `{"data"}`: because "off" there means *absent*,
that cell fails if L1 returns live **or** silently zero. The same mutation trips six tests in total.

**Independently verified.** Three adversarial verifiers (vacuity, blast radius, reproducibility)
were run against this change on 2026-07-28 and **none refuted it**; the blast-radius verifier
reproduced the bit-for-bit neural-method equality itself rather than accepting it, including model
parameters and `best_val_mse`, and the reproducibility verifier rebuilt the pre-change tree from
`git show` so that only the exemption differed.

**Not measured.** The effect of D15 on a real Stage-1 `Structured` row at the §2 budget
(`lr = 3e-3`, 3000 epochs) — only the 40-epoch `_tiny()` fixture was run. Expected neutral or
beneficial by the same argument, but **[NOT MEASURED]**.

---

## D16 — §5 Tier 3's Chemical-Langevin preset is the **Brusselator**, not Schlögl

**Decided 2026-07-29.** `RESEARCH_BRIEF.md` §5 offers Tier 3 as "Schlögl (bistable) **or**
Brusselator (noise-induced oscillation)" and leaves the choice open. Schlögl was the placeholder;
this entry takes the decision. `PREREGISTRATION.md` (2026-07-29, "Tier 3's Chemical-Langevin
preset") carries the registered measurement and the IC box.

**The reason is structural and it is the reason Tier 3 exists at all.** Tier 3 is registered as
required *iff* the drift–diffusion coupling head is a headline claim (brief §5), so the only thing
that makes it worth its cost is that the CLE anchor constrains something there. At Schlögl's
`D = 1` the diffusion covariance is a `1 x 1` scalar, so the propensity cone has no *shape* to
constrain and the entire feasibility residual degenerates to one inequality `Omega C >= |f|` with
43x–121x of slack, which a QV-initialised head starts well inside. Measured over its own IC box
with the true drift held fixed: perturbing `C` to isotropic at equal trace is the **identity**
transformation at `D = 1` — the channel does not exist — while at the Brusselator's `D = 2` it
fires on 100% of a 225-point lattice at median relative residual 0.4430. Halving `C` fires on 59%
of Brusselator points against one point in 225 of Schlögl's.

**Rejected alternatives.**

- **Keep Schlögl and fix the loss instead.** Tested and falsified: `cle_residual` carries no
  `D`-dependent normalisation (a synthetically doubled Schlögl at `D = 2, R = 8` returns exactly
  `2.000000x` the `D = 1` residual — no log-determinant, no trace, no division by `D`), the
  residual is machine-zero *at the truth* on both presets as it should be, and rescaling the state
  does not move it. The inertness is geometry, not units and not weighting.
- **Schnakenberg or another `D = 2` network.** Unimplemented, unvalidated against SSA, and needs
  its own `Omega` justification and Hopf analysis — a Wave-1 project, not a closure. The
  Brusselator already ships with SSA validation (means to 0.70 MC sigma, standard deviations to
  1.1% relative, over one quasi-period at `Omega = 200`).
- **Add the Brusselator as a fifth testbed and keep Schlögl graded.** Costs +350 enumerated and
  +50 implemented cells against a grid already projected at GBP 118.72 against a GBP 50 budget,
  and moves three `grid._selfcheck` literals. The `D = 1` null it would buy is obtainable for free
  from an ungraded control test.

**What is given up, recorded so it is not rediscovered as a surprise.** Removing Schlögl from the
graded registry removes the project's only exact chemical-master-equation reference —
`birth_death_rates`, `master_equation_stationary` and `cle_stationary_density` all raise for
`D != 1` — and Tier-3 bistability. No registered rule reads either (P4's rare-event axis is
evaluated on the Tier-1 headline cell). Schlögl stays in `systems/`, in `tests/test_cle.py`, and as
the registered `D = 1` negative control in `tests/test_physics_anchors.py`. It is reported, not
deleted.

**Consequence for §3's wording, which this decision does not repair.** Neither preset makes the
diffusion a *function* of the drift: `S` is rank-deficient for both, and the residual is blind to
inflating `C` by `1e6`. The swap upgrades the anchor from "no constraint at all" to "a hard
geometry constraint plus a weak magnitude floor". §3 is restated accordingly in the same
amendment. See `FINDINGS.md` **G19 (e)**.

---

## Open decisions — recorded now so they are not made by accident

These are known forks with no entry yet. Whoever resolves one writes the `Dn` entry.

| # | Fork | Blocked on |
|---|---|---|
| O1 | Which data loss is the default (F1 candidates) | Wave 1 comparison; see `REGISTRY.md` family A |
| O2 | Which continuity formulation replaces the pointwise `L_cont` (F2) | Wave 1; `REGISTRY.md` family C |
| O3 | Backprop-through-solver vs stochastic adjoint vs reversible Heun (F6) | needs measured gradient SNR; `REGISTRY.md` family D |
| O4 | Diffusion-head architecture (F8) — its own baseline-only sweep, since the inherited ODE Phase-1 sweep says nothing about it | Wave 1; `REGISTRY.md` family E |
| O5 | λ-weighting scheme (F7) — fixed vs GradNorm vs NTK vs uncertainty | needs per-term gradient norms from a real run |
| O6 | MIC IC distribution (F10) — uniform vs occupation-measure vs annealed, and the honest resolution of MIC's tension with the invariant measure | Wave 1 |
| O7 | Whether Tier 3 (chemical Langevin) is required — it is, iff the drift–diffusion coupling head becomes a headline claim | Wave 1 result on the coupling head. **2026-07-27: a scope decision was made, but O7 is NOT resolved and no `Dn` entry is owed yet** — wording corrected 2026-07-28, because "provisionally resolved" read as a closure it is not. `PREREGISTRATION.md` puts Tier 3 unconditionally in scope; pilot rule **P3** is registered as the test that could *un*-make that, and P3's own consequence clause reads "the contribution is **renamed** … and `DECISIONS.md` O7 is resolved on that basis". So O7 resolves on the pilot's P3 verdict, not before. **2026-07-28: P3 was measured to be unrunnable as registered** — both its Tier-3 arms error out (the `drift_diffusion` anchor is unimplemented, and the Schlögl arm has a `noise_dim` 1-vs-4 channel mismatch), so P3 returns `unavailable`, a value that can never pass. Both are being built; until they are, O7 cannot resolve in either direction |
| O8 | Whether the full run executes **concurrently** on one GPU, and at what multiplicity — the difference between the registered 1,380-run scope fitting GBP 50 and not | the concurrency probe and `experiments/costing.py`; **[NOT MEASURED]**, and to be measured rather than assumed in either direction |
| O9 | **RESOLVED 2026-07-28 → D15, option (a).** The row is kept unedited below because it states the defect D15 removes; note only that the pin it names has been *renamed and inverted*, not deleted — it is now `test_the_truth_initialised_structured_oracle_stays_at_truth_with_l1_exempted` in the same file. **The `Structured` oracle is degraded by its own L1 penalty.** `structured_oracle` initialises the free scalars at the system's buffer values, so at epoch 0 `L_data` is exactly `0.0` with exactly `0.0` gradient and the *only* remaining force is `λ_reg·d‖θ‖₁`, which pulls a physical constant toward zero — away from the truth it started on. The §9 "ceiling for reference" therefore gets monotonically worse with epoch budget. Measured 2026-07-27 (FitzHugh–Nagumo, 40 epochs, seed 42): `\|a−truth\|` `0 → 2.38e−3`, `\|b−truth\|` `0 → 1.22e−2`, `val_mse` `2.21e−9 → 5.59e−8` (25× worse), `L_reg` `1.5 → 1.485`. Pinned by `test_the_truth_initialised_structured_oracle_is_walked_away_from_truth_by_l1`. **Not fixed unilaterally: each option changes what every published `Structured` number means.** Options: (a) exempt the oracle from L1 — L1 on four physical constants is a shrink-to-zero bias, not a sparsity prior, and the §2 objective's `λ_reg` was specified for a 33k-parameter network; (b) perturb the initialisation so the oracle demonstrates *recovery* (its own docstring already offers `init=` for this) and the ceiling is a fitted rather than a handed-over number; (c) report `Structured` at epoch 0 only. | a preregistration call, since it fixes what the ceiling row in §6 means. (a) is the cheapest and is the option consistent with `structured_oracle`'s stated role as an upper bound; (b) is the option consistent with calling it a *baseline* that learns |
