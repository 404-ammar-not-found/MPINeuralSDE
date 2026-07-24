# Stochastic modelling: the mathematics

This document plans the maths for turning the **existing** Neural SDE code
(`stochastic/mpinode_sde/`, which already learns a drift + diffusion from
deterministic ODE targets) into a pipeline that actually *demonstrates
stochastic modelling*: it learns from data produced by a **true stochastic
process with a known noise level**, and it is scored on how well it recovers
both the dynamics **and** that noise.

Every numbered **Claim** below is written to be checked. They are verified in
`docs/sde_stochastic_math_verification.md` by an independent agent using
symbolic (SymPy) and numerical (NumPy/SciPy) computation. Nothing downstream
should be trusted until the claims it rests on are marked CONFIRMED.

Notation: state $z \in \mathbb{R}^d$ (for Lotka–Volterra $z=(x,y)$, $d=2$),
drift $f_\theta$, diagonal diffusion $g_\theta(z)\in\mathbb{R}^d_{>0}$,
time step $\Delta t$, independent standard Brownian motion $W\in\mathbb{R}^d$.

---

## 1. The true data-generating process

We stop generating targets from the deterministic ODE and instead integrate a
**true Itô SDE** with a *known* diffusion, so there is a real $\sigma$ to
recover:

$$
\mathrm{d}z \;=\; f_{\text{LV}}(z)\,\mathrm{d}t \;+\; \Sigma(z)\,\mathrm{d}W,
\qquad
\Sigma(z) = \operatorname{diag}\big(g_{\text{true}}(z)\big).
$$

We support two noise shapes:

| mode             | $g_{\text{true}}(z)$        | positivity-safe near $z=0$ | Itô = Stratonovich? |
|------------------|-----------------------------|-----------------------------|---------------------|
| `additive`       | $\sigma$ (constant vector)  | no (can dip below 0)        | **yes**             |
| `multiplicative` | $\sigma\,\lvert z\rvert$    | yes (noise vanishes at 0)   | no (correction $\tfrac12\sigma^2 z$) |

The **benchmark default is `multiplicative` noise** with a small
$\sigma$ (default $0.05$): it is the only mode that keeps LV populations
positive over the full training horizon (verified: 0% blow-ups at $t=30$,
versus **5.25%** of additive paths blown up by $t=30$ — 0% at $t=5$).
`additive` is retained for **short-horizon ($t\lesssim 5$) clean-$\sigma$
demonstrations**: for state-independent $\Sigma$ the Itô and Stratonovich
integrals coincide, so the Heun solver (`sde/integrate.py`, which reads noise
as Stratonovich) is **unbiased** — no $\tfrac12 g\,\partial_z g$ correction
term — which keeps the "learned drift = true drift" story exactly clean for
as long as the paths stay positive.

> **Claim 1 (Itô = Stratonovich for additive noise).** When $\Sigma$ does not
> depend on $z$, the Itô and Stratonovich solutions of the SDE coincide,
> because the correction term $\tfrac12 \sum_j \Sigma_{ij}\,\partial_{z_j}\Sigma$
> is identically zero. Hence a Stratonovich-consistent solver (Heun) integrates
> the intended Itô SDE with no drift bias.

> **Claim 2 (multiplicative correction is non-zero).** For
> $g_{\text{true},i}(z)=\sigma\lvert z_i\rvert$ the Stratonovich→Itô drift
> correction is $\tfrac12 g_i\,\partial_{z_i} g_i = \tfrac12 \sigma^2 z_i$
> (for $z_i>0$), which is **not** negligible at $\sigma=0.1$, $z\sim O(1)$.
> This bias is the accepted price of the multiplicative benchmark default: at
> $\sigma=0.05$ the relative drift correction is only
> $\sigma^2/2 = 1.25\times10^{-3}$ per unit time, far below the positivity
> failure that additive noise causes over $t_{\text{train}}=30$. It is flagged
> in code/docs.

---

## 2. Mean path of the SDE vs the deterministic ODE

Taking expectations of the Itô SDE and using $\mathbb{E}[\mathrm{d}W]=0$:

$$
\frac{\mathrm{d}}{\mathrm{d}t}\,\mathbb{E}[z]
\;=\; \mathbb{E}\!\left[f_{\text{LV}}(z)\right].
$$

For Lotka–Volterra the drift is **bilinear**,
$f_{\text{LV}}(z) = \big(\alpha x - \beta xy,\; \delta xy - \gamma y\big)$, so
$\mathbb{E}[f]$ does **not** equal $f(\mathbb{E}[z])$: the only nonlinear terms
are $\pm\,xy$, and $\mathbb{E}[xy] = \mathbb{E}[x]\mathbb{E}[y] + \operatorname{Cov}(x,y)$.
Therefore

$$
\frac{\mathrm{d}}{\mathrm{d}t}\,\mathbb{E}[z]
= f_{\text{LV}}\!\big(\mathbb{E}[z]\big)
+ \begin{pmatrix} -\beta\,\operatorname{Cov}(x,y)\\ +\,\delta\,\operatorname{Cov}(x,y)\end{pmatrix}.
$$

> **Claim 3 (mean-path correction is $O(\sigma^2)$).** The covariance
> $\operatorname{Cov}(x,y)$ obeys a moment ODE forced only by the diffusion, so
> $\operatorname{Cov}(x,y)=O(\sigma^2)$ for small $\sigma$. Hence the SDE mean
> path deviates from the deterministic ODE solution by $O(\sigma^2)$. At
> $\sigma=0.05$ the ODE is a good ($\lesssim 10^{-2}$ relative) proxy for
> $\mathbb{E}[z(t)]$ **only over short horizons, $T\lesssim 4$** — over the
> full $t_{\text{train}}=30$ phase diffusion decoheres the ensemble and the
> mean sits ~26% away from the ODE (see the verification doc), which is
> exactly why evaluation compares MC means and never trusts the ODE proxy.

**Consequence for evaluation.** We must **not** score a stochastic model by
pathwise MSE of one sample against the ODE — that measures irreducible noise,
not model error. Instead we compare **Monte-Carlo mean paths**:
estimate $\widehat{\mathbb{E}}[z]$ from $M$ model paths and compare against the
$M$-path mean of the *true* SDE. This is the honest first-moment metric.

> **Claim 4 (Monte-Carlo mean is unbiased, error $O(M^{-1/2})$).** The sample
> mean $\bar z_M=\frac1M\sum_{m} z^{(m)}$ over i.i.d. paths is an unbiased
> estimator of $\mathbb{E}[z]$ with standard error $\operatorname{sd}(z)/\sqrt M$.
> So the mean-path MSE floor between two *identical* processes shrinks like
> $1/M$; $M=32$ default keeps this floor well below the model-error signal.

---

## 3. The learning objective: EM transition pseudo-likelihood

For a step from $z_k$ to $z_{k+1}$ over $\Delta t_k$, the Euler–Maruyama
scheme makes the transition **Gaussian**:

$$
z_{k+1}\,\big|\,z_k \;\sim\; \mathcal{N}\!\Big(z_k + f_\theta(z_k)\,\Delta t_k,\;
\operatorname{diag}\!\big(g_\theta(z_k)^2\,\Delta t_k\big)\Big).
$$

With diagonal noise the coordinates are conditionally independent, so the
negative log-likelihood of one transition is a sum of independent Gaussian
NLLs (`em_nll_loss` computes the **mean** of these per-coordinate terms over
all $(T-1)\,d$ transition/coordinate pairs — i.e. the total NLL divided by the
constant $(T-1)\,d$, which rescales the objective but leaves the argmin
unchanged):

$$
-\log p(z_{k+1}\mid z_k)
= \sum_{i=1}^{d}\frac12\!\left[
\frac{\big(z_{k+1,i}-z_{k,i}-f_{\theta,i}(z_k)\Delta t_k\big)^2}
{g_{\theta,i}(z_k)^2\,\Delta t_k}
+ \log\!\big(2\pi\, g_{\theta,i}(z_k)^2\,\Delta t_k\big)\right].
$$

> **Claim 5 (loss = independent-Gaussian NLL).** `em_nll_loss` equals the mean
> over transitions and coordinates of $-\log \mathcal{N}$ with mean
> $z_k+f_\theta\Delta t$ and standard deviation $g_\theta\sqrt{\Delta t}$.
> (Guarded by the existing test `test_em_nll_matches_independent_gaussian_logpdf`.)

### 3.1 Drift identifiability

> **Claim 6 (true drift lowers the NLL).** For data drawn from the true SDE and
> a fixed diffusion, $\mathbb{E}[\text{NLL}]$ is minimised (over drifts) at
> $f_\theta = f_{\text{true}}$. Sketch: the quadratic term's expectation is
> $\tfrac{1}{2g^2\Delta t}\,\mathbb{E}\big[(z_{k+1}-z_k-f_\theta\Delta t)^2\big]$;
> substituting $z_{k+1}-z_k = f_{\text{true}}\Delta t + \sigma\sqrt{\Delta t}\,\xi$
> gives $\tfrac{\Delta t}{2g^2}(f_{\text{true}}-f_\theta)^2 + \text{const}$,
> uniquely minimised at $f_\theta=f_{\text{true}}$. (Guarded by
> `test_em_nll_prefers_true_drift`.)

### 3.2 Diffusion identifiability and the discretisation bias

Hold the drift at truth. The per-coordinate MLE of the variance from EM is

$$
\widehat{g^2}
= \frac{1}{\Delta t}\,\big\langle (z_{k+1}-z_k-f\,\Delta t)^2\big\rangle.
$$

Under the true SDE, $z_{k+1}-z_k = \int_{t_k}^{t_{k+1}} f\,\mathrm{d}t
+ \int_{t_k}^{t_{k+1}} \sigma\,\mathrm{d}W$. The stochastic integral has
variance $\sigma^2\Delta t$; the drift-integral's deviation from
$f(z_k)\Delta t$ is $O(\Delta t^2)$. Hence

$$
\mathbb{E}\big[(z_{k+1}-z_k-f(z_k)\Delta t)^2\big]
= \sigma^2\,\Delta t \;+\; O(\Delta t^2),
\qquad\Longrightarrow\qquad
\widehat{g^2} = \sigma^2 + O(\Delta t).
$$

The $O(\Delta t)$ label describes only the pure-noise part of the bias. On
curved LV orbits the *deterministic* Euler drift-curvature error dominates:
the drift integral's $O(\Delta t^2)$ deviation from $f(z_k)\Delta t$, once
squared, injects excess variance
$\approx \tfrac14\,(\ddot z_i/z_i)^2\,\Delta t^3$ into $\widehat{g^2}$ (in
multiplicative units, with $\ddot z = Jf$) — negligible near equilibrium,
large on the spiky part of an orbit.

> **Claim 7 (diffusion recovery: $\widehat g\to\sigma$ as $\Delta t\to0$, but
> the bias at the LV sampling grid is large).** The variance that minimises the
> EM pseudo-NLL equals the true $\sigma^2$ up to a discretisation bias that
> vanishes as $\Delta t\to 0$, dominated on LV orbits by the deterministic
> drift-curvature term above. Verified relative bias of $\widehat\sigma$ at
> observation $\Delta t=0.1$: **+52%** on a medium LV orbit (IC $(5,2)$;
> +5.7% near equilibrium), **+8%** at $\Delta t=0.05$, **+1%** at
> $\Delta t=0.025$. **Practical rule: keep the observation grid at
> $\Delta t\le 0.05$ for a $<10\%$ $\sigma$ bias; $\Delta t=0.1$ is fine for
> the drift but NOT for $\sigma$.**
> (The OU special case is guarded by `test_em_nll_recovers_ou_diffusion`.)

This is what makes the **σ-recovery metric** (§4) meaningful: the learned
$g_\theta$ has a well-defined target, $g_{\text{true}}$.

---

## 4. Evaluation axes for the stochastic model

Four scalars, reported together. Let the model roll out $M$ i.i.d. sample
paths per initial condition via the SDE solver; let the *reference* be $M$
paths of the true SDE (or the ODE when `sde_true_noise="none"`).

1. **`mean_oos_mse`** — MSE between the model's MC-mean path and the reference
   MC-mean path, on out-of-sample ICs over the training horizon. First-moment
   fidelity (Claim 4 keeps the estimator floor low).
2. **`mean_long_mse`** — same, over the long horizon $t_{\text{eval}}$.
3. **`ham_drift`** — Hamiltoni
an drift **in expectation**:
   $\mathbb{E}_{\text{paths}}\big[\,|H(z_t)-H(z_0)|/|H_0|\,\big]$ averaged over
   the tail third. For LV, $H(x,y)=\delta x-\gamma\ln x+\beta y-\alpha\ln y$.
4. **`sigma_rel`** — diffusion recovery:
   $\operatorname{mean}_{z\in\mathcal{Z}}
   \dfrac{\lVert g_\theta(z)-g_{\text{true}}(z)\rVert_1}
   {\lVert g_{\text{true}}(z)\rVert_1 + \varepsilon}$,
   over evaluation states $\mathcal{Z}$ sampled from the reference
   trajectories. `NaN` when there is no true noise.

> **Claim 8 (LV Hamiltonian is a deterministic invariant).**
> $H(x,y)=\delta x-\gamma\ln x+\beta y-\alpha\ln y$ satisfies
> $\nabla H\cdot f_{\text{LV}}=0$, so it is conserved by the **deterministic**
> flow. Under the SDE, Itô's lemma adds a bounded-variation drift
> $\tfrac12\sum_i g_i^2\,\partial^2_{z_i} H = O(\sigma^2)$ plus a martingale.
> Because the metric takes $|\cdot|$ *inside* the expectation, away from the
> equilibrium it is dominated by the $O(\sigma)$ martingale spread (verified
> floor $\approx 0.127$ at $\sigma=0.05$, IC $(0.1,0.1)$; the clean
> $O(\sigma^2)$ scaling appears only at the equilibrium, where $\nabla H=0$).
> Either way `ham_drift` measures stochastic leakage against a genuine
> conserved quantity — a real geometric test, not a tautology.

> **Claim 9 (`sigma_rel` is scale-correct and well-posed).** With
> $g_{\text{true}}$ constant ($=\sigma$) in additive mode, `sigma_rel` reduces
> to $\lVert g_\theta-\sigma\rVert_1/(\lVert\sigma\rVert_1)$, a dimensionless
> relative error that is $0$ iff $g_\theta\equiv\sigma$ on $\mathcal{Z}$, and is
> finite for any $\sigma>0$.

---

## 5. What stays exactly as it was (invariants of the change)

- The composite loss keeps its structure
  $L=L_{\text{data}}+\lambda_{\text{phys}}L_{\text{phys}}
  +\lambda_{\text{cont}}L_{\text{cont}}+\lambda_{\text{reg}}\lVert\theta\rVert_1$;
  only the *data* generation and the *evaluation* change.
- The physics residual, MIC continuity, and L1 act on the **drift** only
  (`SDEField.__call__` returns $f_\theta$), so they are untouched by adding a
  true diffusion.
- `sde_true_noise="none"` reproduces the current behaviour bit-for-bit
  (targets from the ODE, `sigma_rel=NaN`), so all existing tests keep passing.

---

## 6. Parameter defaults (and why)

| symbol | config field | default | rationale |
|--------|--------------|---------|-----------|
| noise mode | `sde_true_noise` | `none` | backward compatible; the benchmark demo sets `multiplicative` (`additive` only for short-horizon $t\lesssim 5$ demos) |
| $\sigma$ | `sde_true_sigma` | `0.05` | small enough for Claim 3 ($O(\sigma^2)$ mean drift) and to keep LV paths positive with high probability |
| $M$ | `sde_n_paths` | `32` | MC-mean floor $\ll$ signal (Claim 4) at modest cost |
| $\Delta t$ | `sde_dt` | `0.01` | solver step (distinct from the observation grid $\Delta t=0.1$, to which Claim 7's $\sigma$-bias rule applies); solver stability on LV spikes |

---

## 7. Verification checklist (for the subagent)

Confirm each claim by **both** symbolic and numerical means where possible:

- [ ] **Claim 1** — symbolic: correction term $=0$ for constant $\Sigma$.
- [ ] **Claim 2** — symbolic: correction $=\tfrac12\sigma^2 z$ for $g=\sigma|z|$; numeric magnitude at $\sigma=0.1,z=1$.
- [ ] **Claim 3** — numeric: MC mean of additive-noise LV SDE vs ODE, relative error scales like $\sigma^2$.
- [ ] **Claim 4** — numeric: mean-path MSE between two independent ensembles $\propto 1/M$.
- [ ] **Claim 5** — symbolic/numeric: NLL formula equals independent-Gaussian NLL (already unit-tested; re-derive).
- [ ] **Claim 6** — numeric: NLL(true drift) < NLL(perturbed) on simulated data.
- [ ] **Claim 7** — numeric: $\widehat{g^2}\to\sigma^2$ as $\Delta t\to0$; quantify the bias at observation $\Delta t\in\{0.025,0.05,0.1\}$.
- [ ] **Claim 8** — symbolic: $\nabla H\cdot f_{\text{LV}}=0$; Itô drift on $H$ is $O(\sigma^2)$.
- [ ] **Claim 9** — symbolic: `sigma_rel` reduces to relative error, $\ge 0$, $=0$ iff exact.
