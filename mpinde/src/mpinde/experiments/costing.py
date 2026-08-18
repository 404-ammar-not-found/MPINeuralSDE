r"""Turn **one** measured throughput into money, with the uncertainty carried through.

Paper section: §8.1 (*"never fabricate, extrapolate or hand-edit a number"*), §6 (the grid
being priced).

**This module does arithmetic; it does not know anything.**  Every number it multiplies
comes from ``scripts/probe_throughput.py`` on the hardware being priced, and the command
that produced it is stored next to it in :class:`Basis`.  A cost model fed a guessed per-run
time is worse than no cost model, because it will be believed -- so :func:`quote` takes an
explicit uncertainty and refuses to return a bare point estimate.

===============================================================================
ONE BASIS, ONE MODEL.
===============================================================================

An earlier version of this file carried **two** cost models that disagreed by 1.56x: a
`MEASURED` table whose concurrency figure was the measured 7.7x, and a `seconds_per_run` /
`saturation_workers` pair whose division by 12 quietly assumed *linear* scaling to the core
count.  The headline printed one and ``exp3_full`` consumed the other, so the same grid cost
GBP 50.80 or GBP 45.40 depending on which function you called.  There is now exactly one
:class:`Basis`; every other number in this module is derived from it by arithmetic that is
visible in one place.

The one that survived is the measured one.  **12 is the saturation process count, not the
saturation throughput.**  Four of this laptop's twelve cores are efficiency cores, so twelve
concurrent runs deliver ~7.7 runs' worth of throughput, not twelve.  Dividing a serial run
time by 12 books a 1.56x discount that the hardware never gives.

===============================================================================
THE COUNTER-INTUITIVE FACT: BUY THE CHEAPEST DEVICE, NOT THE FASTEST.
===============================================================================

MPINDE trains a 33,666-parameter MLP on a 2-D state, stepped **sequentially** by
Euler-Maruyama.  A single rollout is ~1000 dependent steps over tensors of a few hundred
floats: no step can start before the last finished, and none of them fills a GPU.  The wall
clock is set by *kernel-launch latency*, which barely differs between an L4 and an H100 --
the predecessor repo measured A100 ~= H100 for exactly this workload, and the local probe
reproduces the signature:

* Apple MPS, unpacked, is **5.8x slower than one CPU core** (4.09 vs 0.709 s/epoch on the
  probe's own epoch loop).  An accelerator that loses to a single core is paying pure launch
  latency.  Any figure derived from an earlier "MPS is 4.7x faster" claim is void -- that
  came from a dense batch-2048 MLP, which is not this workload.
* 8 torch threads cost **2.0x the core-seconds of 1** for no wall-clock gain.  One thread per
  process; concurrency goes across runs, never inside one.
* Folding 32 configs into one batch on MPS costs 1.36x the time of one (23.6x throughput).
  That is the launch-bound hypothesis proved -- and it is **not throughput anyone can
  spend**: ``exp3_full.run`` uses ``ProcessPoolExecutor`` and nothing in ``src/`` builds a
  stacked model.  It is not in any number below.

The consequence priced by :func:`compare`: **never pay the H100 premium.**  At equal
throughput it is 8.5x the price of a community 4090.  ``cost_ratio`` is the whole decision.

Rates below are cited on-demand list prices, each with its source and the date it was read.
They are a snapshot, not a constant: **re-read them before spending**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "FULL_GRID",
    "GBP_PER_USD",
    "MEASURED_CPU",
    "RATES",
    "TIER1_ONLY",
    "Basis",
    "Quote",
    "Rate",
    "affordable_runs",
    "compare",
    "quote",
    "runs_per_hour",
    "saturation_workers",
    "seconds_per_run",
    "solo_seconds_per_run",
]

#: GBP -> USD mid-market, **xe.com, 2026-07-27 07:03 UTC**, read 2026-07-27.
#:
#: One rate, cited once.  Two rates (1.3308 and 1.3357) were previously in use across this
#: module and ``docs/cloud_plan.md``, a 0.4% inconsistency -- negligible against the
#: throughput uncertainty, but it made two documents disagree about the same purchase for no
#: reason.  FX moves ~2% a month; that is an order of magnitude below the throughput band
#: and is deliberately not modelled.
USD_PER_GBP = 1.3348
GBP_PER_USD = 1.0 / USD_PER_GBP


@dataclass(frozen=True)
class Rate:
    """One rentable unit and its list price.

    ``usd_per_hour`` prices **the whole unit** -- one GPU with its host vCPUs, or one CPU
    instance with all of its cores.  ``runs_per_hour`` in :func:`quote` must be measured on
    that same unit at its saturation concurrency, or the two numbers are about different
    things and the product is meaningless.
    """

    name: str
    usd_per_hour: float
    source: str
    read_on: str
    verified: bool = True
    note: str = ""

    @property
    def gbp_per_hour(self) -> float:
        """List price converted at :data:`GBP_PER_USD`."""
        return self.usd_per_hour * GBP_PER_USD


# -- Cited on-demand list prices.  Re-read before spending; see the module docstring. -------
_RUNPOD = "runpod.io/pricing"
_VANTAGE = "instances.vantage.sh/aws/ec2/c7g.4xlarge (us-east-1, Linux)"

RATES: dict[str, Rate] = {
    # ---- GPU.  Ordered cheapest first, which for this workload is also best-value first.
    #      Every row below was read off runpod.io on the stated date, individually.
    "rtx4090_community": Rate(
        "RunPod RTX 4090 (Community Cloud)",
        0.34,
        _RUNPOD,
        "2026-07-27",
        note="Cheapest GPU that runs CUDA torch. Community tier = no availability SLA; fine "
        "for a checkpointing sweep, not for a deadline.",
    ),
    "l4": Rate(
        "RunPod L4 24GB (Secure Cloud)",
        0.39,
        _RUNPOD,
        "2026-07-27",
        note="Lowest-latency-per-pound datacentre card. Ada, 24GB -- far more memory than a "
        "33k-param model can use, which is the point: the constraint is launches, not VRAM.",
    ),
    "rtx4090_secure": Rate("RunPod RTX 4090 (Secure Cloud)", 0.69, _RUNPOD, "2026-07-27"),
    "a100_80_pcie": Rate(
        "RunPod A100 80GB PCIe (Secure Cloud)",
        1.39,
        _RUNPOD,
        "2026-07-27",
        note="4.1x the 4090-community price. Buys HBM bandwidth and FP64, neither of which a "
        "sequential 2-D SDE solve consumes.",
    ),
    "h100_80_pcie": Rate(
        "RunPod H100 80GB PCIe (Secure Cloud)",
        2.89,
        _RUNPOD,
        "2026-07-27",
        note="8.5x the 4090-community price for ~the same launch latency. Measured A100 ~= "
        "H100 on the predecessor workload: this row exists to be rejected, with a number.",
    ),
    # ---- CPU.  Not a fallback: at 1 thread per run this workload is embarrassingly parallel
    #      across cores, and it is the only device family for which a throughput has actually
    #      been measured.  Priced as a REAL instance size (c7g.4xlarge, 16 vCPU) rather than
    #      an interpolated 12-vCPU fiction -- AWS sells 8 or 16, not 12.
    "aws_c7g_4xl": Rate(
        "AWS c7g.4xlarge, Graviton3, 16 vCPU (on-demand)",
        0.58,
        _VANTAGE,
        "2026-07-27",
        note="USD 0.03625 per vCPU-hour. One run occupies exactly one vCPU: 1 torch thread "
        "is faster in wall clock AND 2.0x cheaper in core-seconds than 8, measured.",
    ),
    "aws_c7g_4xl_spot": Rate(
        "AWS c7g.4xlarge, 16 vCPU, spot",
        0.213,
        _VANTAGE + ", spot column",
        "2026-07-27",
        verified=False,
        note="Vantage's spot figure is a rolling average across regions, not a quote for "
        "us-east-1 at rental time. Confirm in the console before relying on it; a sweep "
        "that checkpoints per run loses at most one run to an interruption.",
    ),
}


# ===========================================================================================
# The single measured basis
# ===========================================================================================


@dataclass(frozen=True)
class Basis:
    r"""One machine's measured cost of one §6 run.  **The only input to this module.**

    The cost line is deliberately affine, not a single ``s/run`` scalar:

    .. math::
        t_{\text{solo}}(E) = \underbrace{t_{\text{fixed}}}_{\text{interpreter, imports,
        validation ground truth, QV init, the ~10 SNR diagnostics}}
        + E \cdot t_{\text{epoch}} + t_{\text{eval}}

    A single ``wall / epochs`` divide at a short epoch count charges the whole fixed term to
    the slope and then multiplies it by 3000.  At the measured 24-epoch point that error was
    ~+237 s per run (+11%): conservative, but attributed to the wrong term and therefore
    wrong at every epoch count except the one it was taken at.  ``epochs`` is the largest
    single cost lever in the plan and it only behaves like one if it multiplies the right
    term.

    Attributes:
        s_per_epoch: marginal wall-clock seconds per epoch, one run, one thread.
        fixed_s: wall-clock seconds a run costs at ``E = 0``.
        eval_s: one evaluation.  A **floor** -- see ``unpriced``.
        concurrency_n: processes launched to reach saturation (the pool width).
        concurrency_speedup: throughput multiple **actually delivered** at
            ``concurrency_n``.  Never assume this equals ``concurrency_n``.
        rel_uncertainty: fractional one-sided spread on throughput, wide enough to contain
            every repeat measurement of the same quantity.  It is dominated by
            ``concurrency_speedup``, which is the multiplier the whole model rests on and
            the one whose measurements disagree most.
        unpriced: named cost terms known to exist, known to be **one-sided upward**, and not
            in any number here.  A non-empty tuple is what makes a "FITS" verdict
            provisional -- see :meth:`Quote.verdict`.
    """

    label: str
    s_per_epoch: float
    fixed_s: float
    eval_s: float
    concurrency_n: int
    concurrency_speedup: float
    rel_uncertainty: float
    command: str
    measured_on: str
    unpriced: tuple[str, ...] = ()
    note: str = ""

    @property
    def efficiency(self) -> float:
        """Throughput delivered per concurrent process.  1.0 would be linear scaling."""
        return self.concurrency_speedup / self.concurrency_n

    def solo_seconds(self, epochs: int) -> float:
        """Wall-clock seconds for one run **alone** on the machine, training + evaluation."""
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        return self.fixed_s + epochs * self.s_per_epoch + self.eval_s

    def slot_seconds(self, epochs: int) -> float:
        """Wall clock one run takes **while ``concurrency_n`` of them run together**.

        This, not :meth:`solo_seconds`, is what ``exp3_full`` must be given: it prices the
        grid as ``runs x seconds / workers``, so with ``workers = concurrency_n`` the
        product is the true machine wall clock only if ``seconds`` already carries the
        measured efficiency.  It is a real observable, not a fudge -- it is what a stopwatch
        on any one of the twelve children reads.
        """
        return self.solo_seconds(epochs) / self.efficiency

    def runs_per_hour(self, epochs: int) -> float:
        """Completed runs per hour of the **whole unit** at saturation concurrency."""
        return 3600.0 * self.concurrency_n / self.slot_seconds(epochs)


#: Epochs in one run (``CoreConfig.epochs``).  Stated apart from the per-epoch cost because
#: it is a *science* choice, not a hardware fact, and it is the largest single cost lever
#: available: halving it halves the sweep.  Do not halve it without a convergence curve.
DEFAULT_EPOCHS = 3000

#: **THE** measurement.  Everything this module returns is arithmetic on this object.
#:
#: Taken on the user's 12-core (8 performance + 4 efficiency) Apple-silicon laptop, 24 GB
#: unified, torch 2.13.0 / torchsde 0.2.6, one torch thread per process, on the §6 grid's
#: own highest-priority cell -- ``exp3_full.run_config(min(enumerate_cells(), key=priority))``
#: -- with only the two unimplemented objectives substituted.
#:
#: **THE PREVIOUS NUMBER TIMED A CONFIG NOBODY RUNS.**  ``GRID_S_PER_EPOCH = 1.106`` came
#: from a hand-written probe config -- ``weighting="fixed"``, no ``f_phys``, ``snr_every=0``,
#: ``out_wrapper="clamp"``, uniform ICs -- and its claimed out-of-sample validation ("106.4 s
#: observed at E=60") has no artefact anywhere in the repo.  That config's real marginal cost
#: is ~0.54 s/epoch; the cell ``exp3_full`` actually trains costs 2.5x that, mostly because
#: ``weighting="gradnorm"`` backprops once per loss term instead of once, plus the physics
#: anchor, the softclamp wrapper and the MIC sampler.  1.106 sat between the two and was
#: validated against itself.  A cost model is only about the grid if it timed the grid.
MEASURED_CPU = Basis(
    label="Apple M-series laptop, 1 thread/process, §6 Tier-1 cell",
    # `--mode grid`, 3 epoch counts x 2 repeats, min-reduced, least-squares.  Max residual
    # from the affine model 0.98%, contention spread +/-0.094 s/epoch (+/-7%), load 5.1-8.7.
    #   E=20: 65.18 / 67.07 s    E=40: 93.20 / 90.68 s    E=80: 145.83 / 146.26 s
    s_per_epoch=1.3492,
    # From `--mode procs` at N=1, whose unit of work is a whole OS process -- so this carries
    # the ~12 s of interpreter startup and torch import that a sweep really does pay per run.
    # The in-process `--mode grid` fit puts the same term at 37.60 s; the 12.2 s difference is
    # exactly that startup, and booking it here is what stops it being charged to the slope.
    fixed_s=49.83,
    # `--mode eval`: 17.76 s measured at 1/64 of the paths, x64.  A FLOOR three times over
    # (see `unpriced`), and 3.9 GB if the trajectory is materialised whole.
    eval_s=1136.8,
    concurrency_n=12,
    # 12 concurrent processes deliver 7.45x, NOT 12x: four of these twelve cores are
    # efficiency cores.  Measured on a quiet machine, twice, independently: 7.66x and 7.45x
    # (91-92 ms/epoch/config), flat from N=12 to N=32.  The lower is used.
    #
    # RE-MEASURED TODAY AT LOAD 30-41 (other agents on the same laptop) IT WAS 4.89x -- and
    # the N=1 baseline of that same sweep was taken at load 6.1, so the ratio compares one
    # process against ~6 competitors with twelve against ~30.  That is not a property of the
    # hardware; it is a property of the afternoon.  It is not discarded, though: it is the
    # low end of `rel_uncertainty` below, because 4.89 vs 7.45 on the single most important
    # multiplier in the model is 1.52x, and no verdict finer than that is available.
    concurrency_speedup=7.45,
    # +/-35%, i.e. 4.84x-10.06x on concurrency.  NOT a default and not a guess: the low end
    # is today's contended re-measurement (4.89x) and the high end is the same distance up,
    # which a uniform-vCPU cloud instance with no efficiency cores could plausibly reach.
    # The per-epoch measurement is far tighter than this (1% residual, 7% contention spread);
    # concurrency is what the band is made of.
    rel_uncertainty=0.35,
    command=(
        "scripts/probe_throughput.py --mode grid  --device cpu --threads 1 "
        "--epochs 20,40,80 --repeats 2; "
        "scripts/probe_throughput.py --mode procs --device cpu --threads 1 --n 1,12 "
        "--epochs 20,40,80 --repeats 1; "
        "scripts/probe_throughput.py --mode eval  --device cpu --threads 1"
    ),
    measured_on="2026-07-27",
    unpriced=(
        "The §6 objective. 0 of the 1,400 enumerated cells are implemented "
        "(sde/train.py::_IMPLEMENTED); the timing substitutes `pathwise_mse`. The six real "
        "data losses are at least quadratic in the path batch (sinkhorn/mmd/sig_kernel) or "
        "add a network (elbo/gan). This term could be large.",
        "Metric computation. `eval_s` times the rollout only. EvalConfig.n_bootstrap=1000 "
        "and the W2 estimate (superlinear in n) are on top of it.",
        "§9's discretisation re-check: a second evaluation per run at a finer dt_eval.",
        "Storage. RunPod bills a stopped pod's volume at $0.20/GB/mo -- DOUBLE the running "
        "rate -- and no rate here is a storage rate. See docs/cloud_plan.md §4.3.",
        "Re-runs. §8.7 keeps diverged and NaN'd runs in the ledger; they consumed compute "
        "and their replacements consume it again.",
    ),
    note="Priced hardware is a 16-vCPU Graviton3; measured hardware is a 12-core Apple "
    "laptop. Neither the per-core speed ratio nor the concurrency efficiency of the former "
    "has been measured. That transfer, not the arithmetic, is what one pilot hour buys.",
)


# ===========================================================================================
# Derived quantities.  Nothing below introduces a number.
# ===========================================================================================

#: Concurrent processes ``exp3_full`` should launch: the measured saturation **count**.
#:
#: Paired with :func:`seconds_per_run`, which is the *slot* time, so ``runs x seconds /
#: workers`` reproduces the measured throughput exactly and does **not** silently assume
#: linear scaling.  Re-measure with ``probe_throughput.py --mode procs`` on the rented box:
#: this laptop's 8P+4E split is not a cloud instance's uniform vCPUs, and the efficiency it
#: yields is the one number here most likely to be different there.
saturation_workers = MEASURED_CPU.concurrency_n


def seconds_per_run(
    cfg: object = None, *, epochs: int | None = None, basis: Basis = MEASURED_CPU
) -> float:
    """Seconds one run occupies a worker slot **at saturation concurrency**.

    This is the ``exp3_full.load_cost_model`` contract, and it is deliberately *not* a solo
    run's wall clock: ``exp3_full`` divides by ``saturation_workers``, so the efficiency has
    to be in this term or the plan books a discount the hardware does not give.  Use
    :func:`solo_seconds_per_run` for "how long will one run take if I start one".

    Args:
        cfg: a ``RunConfig`` -- ``cfg.core.epochs`` is read when ``epochs`` is not given.
            Positional and untyped because this is called through ``exp3_full``'s duck-typed
            probe, which must not import ``core.config`` to price a plan.
        epochs: overrides ``cfg``.  Required when ``cfg`` is ``None``.
        basis: the machine being priced.  Swap it, do not edit it.

    Raises:
        ValueError: when neither ``cfg`` nor ``epochs`` supplies an epoch count.  There is
            no default: a per-run time is the number the whole GBP figure is sized from, and
            inventing its largest input is the §8.1 failure this module exists to prevent.
    """
    if epochs is None:
        core = getattr(cfg, "core", None)
        epochs = getattr(core, "epochs", None)
    if epochs is None:
        raise ValueError("seconds_per_run needs `epochs` or a cfg with `.core.epochs`")
    return basis.slot_seconds(epochs)


def solo_seconds_per_run(epochs: int = DEFAULT_EPOCHS, *, basis: Basis = MEASURED_CPU) -> float:
    """Wall clock for one run with the machine to itself.  What a human waits."""
    return basis.solo_seconds(epochs)


def runs_per_hour(basis: Basis = MEASURED_CPU, *, epochs: int = DEFAULT_EPOCHS) -> float:
    r"""Completed runs per hour of one whole rented unit, training **and** evaluation.

    .. math::
        r = \frac{3600 \cdot N_{\text{sat}}}{t_{\text{slot}}}
          = \frac{3600 \cdot \text{speedup}}{t_{\text{fixed}} + E\,t_{\text{epoch}}
                                             + t_{\text{eval}}}

    The evaluation term rides the same concurrency as training: an evaluation is a rollout of
    exactly the shape that was measured to scale across processes, so a unit that trains 12
    at once evaluates 12 at once.
    """
    return basis.runs_per_hour(epochs)


@dataclass(frozen=True)
class Quote:
    """What a sweep costs, with the band the measurement actually supports."""

    n_runs: int
    rate: Rate
    runs_per_hour: float
    rel_uncertainty: float
    hours: float
    hours_low: float
    hours_high: float
    unpriced: tuple[str, ...] = field(default=())

    @property
    def gbp(self) -> float:
        """Central estimate."""
        return self.hours * self.rate.gbp_per_hour

    @property
    def gbp_low(self) -> float:
        """Optimistic end of the band (throughput at its measured best)."""
        return self.hours_low * self.rate.gbp_per_hour

    @property
    def gbp_high(self) -> float:
        """Pessimistic end.  **This is the number to budget against.**"""
        return self.hours_high * self.rate.gbp_per_hour

    def fits(self, budget_gbp: float) -> bool:
        """Whether the *pessimistic* end of the **priced** band fits.

        Read with :meth:`verdict`: this ignores :attr:`unpriced`, which is exactly the set of
        terms that can only push the cost up.
        """
        return self.gbp_high <= budget_gbp

    def verdict(self, budget_gbp: float) -> str:
        """``"OVER"``, ``"FITS"``, or ``"UNRESOLVED"``.

        ``UNRESOLVED`` is the answer when the priced band fits but known one-sided costs are
        missing from it.  It is not hedging: an "it fits" that omits a term which can only
        make it not fit is a wrong answer dressed as a right one, and the decision this
        number informs -- spend GBP 50 or do not -- deserves to be told that the data does
        not settle it.  ``OVER`` needs no such caveat, since unpriced terms only add.
        """
        if not self.fits(budget_gbp):
            return "OVER"
        return "UNRESOLVED" if self.unpriced else "FITS"

    def __str__(self) -> str:
        # An unverified rate is labelled at every point of use, not only where it is defined:
        # this string is what gets pasted into a decision, and a price nobody has read off the
        # provider's own page has no business looking like one that was.
        flag = "" if self.rate.verified else "  [RATE UNVERIFIED]"
        return (
            f"{self.n_runs} runs @ {self.runs_per_hour:.2f} runs/h on {self.rate.name}: "
            f"{self.hours:.0f} h ({self.hours_low:.0f}-{self.hours_high:.0f}), "
            f"GBP {self.gbp:.2f} (GBP {self.gbp_low:.2f}-{self.gbp_high:.2f}){flag}"
        )


def quote(
    n_runs: int,
    runs_per_hour: float,
    rate: Rate | str,
    *,
    rel_uncertainty: float,
    unpriced: tuple[str, ...] = (),
) -> Quote:
    r"""Cost ``n_runs`` at a **measured** ``runs_per_hour`` on ``rate``.

    .. math:: \text{hours} = \frac{n}{r}, \qquad
              \text{GBP} = \text{hours} \times \text{USD/h} \times \text{GBP/USD}

    Args:
        n_runs: total training runs (§6: 1,400 for the four-testbed grid as enumerated).
        runs_per_hour: throughput of **one whole rented unit** at saturation concurrency --
            from :func:`runs_per_hour`, ultimately from ``scripts/probe_throughput.py``.
            Never ``1 / hours_per_run``: that prices serial execution of a workload that
            provably runs concurrently.
        rate: a :class:`Rate` or a key of :data:`RATES`.
        rel_uncertainty: fractional one-sided spread on ``runs_per_hour``, e.g. ``0.3`` for
            +/-30%.  **Required, with no default.**  A cost model whose error bar is a
            default is a cost model whose error bar was never measured, and §8.1 exists
            because that is exactly the number people go on to trust.
        unpriced: names of one-sided cost terms not in ``runs_per_hour``; carried into
            :meth:`Quote.verdict`.

    Returns:
        :class:`Quote`; budget against :attr:`Quote.gbp_high`, decide on
        :meth:`Quote.verdict`.

    Raises:
        ValueError: on a non-positive throughput, a non-positive run count, or an
            uncertainty outside ``[0, 1)`` -- at ``>= 1`` the optimistic branch divides by
            a non-positive throughput and the band becomes infinite rather than wrong-but-
            finite, which is worse than an exception.
    """
    r = RATES[rate] if isinstance(rate, str) else rate
    if n_runs <= 0:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")
    if runs_per_hour <= 0 or not math.isfinite(runs_per_hour):
        raise ValueError(f"runs_per_hour must be finite and > 0, got {runs_per_hour}")
    if not 0.0 <= rel_uncertainty < 1.0:
        raise ValueError(f"rel_uncertainty must be in [0, 1), got {rel_uncertainty}")
    hours = n_runs / runs_per_hour
    return Quote(
        n_runs=n_runs,
        rate=r,
        runs_per_hour=runs_per_hour,
        rel_uncertainty=rel_uncertainty,
        hours=hours,
        hours_low=n_runs / (runs_per_hour * (1.0 + rel_uncertainty)),
        hours_high=n_runs / (runs_per_hour * (1.0 - rel_uncertainty)),
        unpriced=unpriced,
    )


def affordable_runs(
    budget_gbp: float, runs_per_hour: float, rate: Rate | str, *, rel_uncertainty: float
) -> int:
    """Largest run count whose **pessimistic** cost still fits ``budget_gbp``.

    Inverts :func:`quote` on ``gbp_high``, so the answer is what can be committed to rather
    than what would fit if the measurement flattered itself.  Returns ``0`` when even one
    run does not fit.  Ignores ``unpriced`` for the same reason :meth:`Quote.fits` does --
    an unpriced term has no size, so it cannot be inverted; read the count as an upper bound.
    """
    r = RATES[rate] if isinstance(rate, str) else rate
    if not 0.0 <= rel_uncertainty < 1.0:
        raise ValueError(f"rel_uncertainty must be in [0, 1), got {rel_uncertainty}")
    worst = runs_per_hour * (1.0 - rel_uncertainty)
    return max(0, int(budget_gbp * worst / r.gbp_per_hour))


def compare(
    n_runs: int, runs_per_hour: float, *, rel_uncertainty: float, keys: tuple[str, ...] = ()
) -> list[Quote]:
    """Quote ``n_runs`` on every rate, cheapest first.

    **The same ``runs_per_hour`` on every row, deliberately.**  That is the launch-bound
    hypothesis stated as an arithmetic assumption: if throughput really is set by launch
    latency rather than FLOPs, an H100 does not run this sweep faster than an L4, and the
    price column is then the entire decision.

    The assumption is measured **only on CPU and only on Apple MPS**.  There is no CUDA
    device on the measuring machine, so every GPU row here is the CPU throughput priced at a
    GPU's rate -- a statement about relative prices, not a quote.  Do not spend against a
    GPU row until ``probe_throughput.py --mode procs`` has run on that card.
    """
    chosen = keys or tuple(RATES)
    quotes = [quote(n_runs, runs_per_hour, k, rel_uncertainty=rel_uncertainty) for k in chosen]
    return sorted(quotes, key=lambda q: q.gbp)


#: The §6 grid as ``experiments.grid.enumerate_cells`` actually enumerates it: 1,420, not the
#: 1,380 of the specification's arithmetic (5 anchors x 2 MIC x 6 losses + 9 baselines)
#: x 5 seeds x 4 testbeds.  Written as the number the runner will produce, because that
#: is the number that gets billed.  Verified against ``enumerate_cells`` in :func:`_selftest`.
#:
#: 1,400 -> 1,420 on 2026-08-14: the extrapolation arm (``grid.EXTRAP_*``) adds 20 Tier-1
#: cells -- the closure quartet retrained on a restricted IC support.  They are additional
#: runs, not a re-labelling: restricting the training support changes ``config_hash``, which
#: is the point (an arm cell and its full-support twin are different experiments and are
#: compared against each other), so they are billed.
FULL_GRID = 1420
#: Tier 1's share.  No longer ``FULL_GRID // 4``: the arm is Tier 1 only, so the four tiers
#: are not equal any more and the old division would have under-counted Tier 1 by 15 runs.
TIER1_ONLY = (FULL_GRID - 1400) + 1400 // 4


def report(budget_gbp: float = 50.0, *, basis: Basis = MEASURED_CPU) -> str:
    """The feasibility answer, computed from :data:`MEASURED_CPU` -- the module's headline.

    CPU rates only.  The GPU rows in :data:`RATES` cannot be quoted honestly without a CUDA
    measurement: the only accelerator on the measuring machine was Apple MPS, and it is
    *slower* than one CPU core here unless configs are packed into a batch, which the runner
    cannot do.
    """
    r = basis.runs_per_hour(DEFAULT_EPOCHS)
    lines = [
        f"Budget GBP {budget_gbp:.0f}.  §6 grid = {FULL_GRID} runs; Tier 1 alone = "
        f"{TIER1_ONLY}.",
        f"Basis: {basis.label}, measured {basis.measured_on}.",
        f"  {basis.s_per_epoch:.3f} s/epoch + {basis.fixed_s:.0f} s fixed + "
        f"{basis.eval_s:.0f} s eval  =  {basis.solo_seconds(DEFAULT_EPOCHS) / 3600:.2f} h/run "
        f"solo at {DEFAULT_EPOCHS} epochs",
        f"  concurrency {basis.concurrency_n} procs -> {basis.concurrency_speedup:.2f}x "
        f"({100 * basis.efficiency:.0f}% efficient)  =>  {r:.2f} runs/h per unit",
        f"  uncertainty +/-{100 * basis.rel_uncertainty:.0f}% on throughput -- almost all of "
        "it concurrency (4.89x contended vs 7.45x quiet); the per-epoch fit is +/-7%",
        "",
        "  UNIT MISMATCH, STATED RATHER THAN PRICED: the throughput above was measured on "
        f"{basis.concurrency_n} Apple cores (8 performance + 4 efficiency); the rates below "
        "buy 16 Graviton3 vCPUs.  Neither the per-core speed ratio nor the concurrency "
        "efficiency of that machine has been measured.  One rented hour measures both.",
        "",
    ]
    for rate_key in ("aws_c7g_4xl", "aws_c7g_4xl_spot"):
        q = quote(
            FULL_GRID,
            r,
            rate_key,
            rel_uncertainty=basis.rel_uncertainty,
            unpriced=basis.unpriced,
        )
        lines.append(f"  [{q.verdict(budget_gbp):<10}] {q}")
    if basis.unpriced:
        lines += ["", "NOT IN ANY NUMBER ABOVE (each can only increase the cost):"]
        lines += [f"  - {u}" for u in basis.unpriced]
    return "\n".join(lines)


def _selftest() -> None:  # pragma: no cover - runnable check, not part of the suite
    """Check the arithmetic, the band, and that the ONE model has stayed one model."""
    # The grid size is the runner's enumeration, not a re-typed total.  The brief's
    # arithmetic says 1,380; `enumerate_cells` produces 1,400; the bill follows the runner.
    from mpinde.experiments.grid import enumerate_cells

    cells = enumerate_cells()
    assert len(cells) == FULL_GRID, (len(cells), FULL_GRID)

    b = MEASURED_CPU
    # -- The single-model property.  `exp3_full` prices the grid as runs * seconds / workers;
    #    that product must equal the throughput this module reports, or there are two models
    #    again.  This is the assertion whose absence let a 1.56x discrepancy ship.
    exp3_hours = FULL_GRID * seconds_per_run(epochs=DEFAULT_EPOCHS) / saturation_workers / 3600
    module_hours = FULL_GRID / runs_per_hour()
    assert abs(exp3_hours - module_hours) < 1e-9, (exp3_hours, module_hours)

    # -- ...and it must be the MEASURED concurrency, not the process count.  If someone
    #    re-introduces linear scaling, `efficiency` goes to 1.0 and this fires.
    assert b.efficiency < 1.0, f"efficiency {b.efficiency}: linear scaling is not measured"
    linear_hours = FULL_GRID * solo_seconds_per_run() / b.concurrency_n / 3600
    assert module_hours > linear_hours, (module_hours, linear_hours)

    # -- The affine cost line: the fixed term must not scale with epochs, and must be
    #    material at the epoch counts it was measured at (else it was fitted out of noise).
    assert solo_seconds_per_run(2 * DEFAULT_EPOCHS) < 2 * solo_seconds_per_run(DEFAULT_EPOCHS)
    assert b.fixed_s > 0, f"negative fixed cost {b.fixed_s}: t(E) is superlinear, refit"
    for bad in (0, -1):
        try:
            solo_seconds_per_run(bad)
        except ValueError:
            continue
        raise AssertionError(f"solo_seconds_per_run accepted epochs={bad}")
    try:
        seconds_per_run()
    except ValueError:
        pass
    else:
        raise AssertionError("seconds_per_run invented an epoch count")
    # A cfg-shaped duck must work, since that is how exp3 calls it.
    assert seconds_per_run(type("C", (), {"core": type("K", (), {"epochs": 3000})})()) == (
        seconds_per_run(epochs=3000)
    )

    # -- quote: band, inverse, and the launch-bound price ordering.
    q = quote(1400, 10.0, "l4", rel_uncertainty=0.3)
    assert q.hours == 140.0, q.hours
    assert abs(q.gbp - 140.0 * 0.39 / USD_PER_GBP) < 1e-9, q.gbp
    # The band is one-sided in throughput, so it is ASYMMETRIC in cost: -23% / +43%.
    assert q.gbp_low < q.gbp < q.gbp_high, q
    assert abs(q.gbp_high / q.gbp - 1 / 0.7) < 1e-9, q.gbp_high
    assert not q.fits(50.0) and q.fits(60.0), (q.gbp_high, q)
    # An unpriced one-sided term downgrades FITS to UNRESOLVED but never rescues an OVER.
    assert q.verdict(60.0) == "FITS" and q.verdict(50.0) == "OVER"
    assert quote(1400, 10.0, "l4", rel_uncertainty=0.3, unpriced=("x",)).verdict(60.0) == (
        "UNRESOLVED"
    )
    n = affordable_runs(50.0, 10.0, "l4", rel_uncertainty=0.3)
    assert quote(n, 10.0, "l4", rel_uncertainty=0.3).fits(50.0), n
    assert not quote(n + 1, 10.0, "l4", rel_uncertainty=0.3).fits(50.0), n

    rows = compare(1400, 10.0, rel_uncertainty=0.3)
    assert rows[0].rate is RATES["aws_c7g_4xl_spot"], rows[0].rate.name
    h100 = next(r for r in rows if r.rate is RATES["h100_80_pcie"])
    cheapest_gpu = next(r for r in rows if r.rate is RATES["rtx4090_community"])
    assert h100.gbp / cheapest_gpu.gbp > 8.0, (h100.gbp, cheapest_gpu.gbp)

    for bad_q in ((0, 10.0, 0.3), (1, 0.0, 0.3), (1, 10.0, 1.0), (1, 10.0, -0.1)):
        try:
            quote(int(bad_q[0]), bad_q[1], "l4", rel_uncertainty=bad_q[2])
        except ValueError:
            continue
        raise AssertionError(f"quote accepted {bad_q}")

    print(
        f"costing selftest OK: one model, {module_hours:.0f} h either way; "
        f"{100 * b.efficiency:.0f}% concurrency efficiency (linear would say "
        f"{linear_hours:.0f} h)"
    )


if __name__ == "__main__":  # pragma: no cover
    _selftest()
    print()
    print(report())
