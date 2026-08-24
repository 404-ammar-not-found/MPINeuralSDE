"""Tests for ``mpinde.core``: config identity, seeding/CRN, the ledger, samplers, weighting.

Paper section: §7 (shared core), §8.1 (traceability), §8.4-8.5 (reproducibility), §4 F6
(common random numbers), §4 F7 (weight balancing), §4 F10 (IC distributions).

Everything here runs on CPU in seconds.  Statistical assertions use a fixed seed and a
tolerance stated as a multiple of the binomial/Monte-Carlo standard error of the estimator
being checked, so a failure means a real change in behaviour rather than an unlucky draw.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest
import torch

from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig
from mpinde.core.ic_samplers import (
    AnnealedSampler,
    MICSampler,
    OccupationMeasureSampler,
    UniformSampler,
)
from mpinde.core.ledger import (
    LEDGER_COLUMNS,
    LEDGER_PATH,
    PROJECT_ROOT,
    RUNS_ROOT,
    git_provenance,
    open_run,
    read_ledger,
    run_dir_for,
)
from mpinde.core.protocols import BROWNIAN_STREAMS, MetricResult
from mpinde.core.seeding import entropy_for, seed_everything
from mpinde.core.weighting import (
    LAMBDA_CEILING,
    FixedWeights,
    GradNormBalancer,
    NTKBalancer,
    PinnedTerms,
    UncertaintyWeights,
)


def _cfg(**kwargs: object) -> RunConfig:
    """A small, fully explicit RunConfig used across the ledger and hash tests."""
    return RunConfig(
        name="unit",
        method="MPINeuralSDE",
        system="double_well_2d",
        core=CoreConfig(seed=7, epochs=1, t1=1.0),
        eval=EvalConfig(n_paths=8, n_ics=2, seeds=(0, 1, 2, 3, 4)),
        **kwargs,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# §8.1 -- config identity must be stable across processes
# ---------------------------------------------------------------------------

_HASH_PROBE = """
import sys
from mpinde.core.config import CoreConfig, EvalConfig, RunConfig
cfg = RunConfig(
    name="unit", method="MPINeuralSDE", system="double_well_2d",
    core=CoreConfig(seed=7, epochs=1, t1=1.0),
    eval=EvalConfig(n_paths=8, n_ics=2, seeds=(0, 1, 2, 3, 4)),
)
sys.stdout.write(cfg.config_hash())
"""


@pytest.mark.parametrize("hashseed", ["0", "1", "12345", "random"])
def test_config_hash_is_stable_across_processes(hashseed: str) -> None:
    """The run-directory name must not depend on PYTHONHASHSEED (§8.1).

    Spawning a real subprocess is the point: ``hash()`` is salted per interpreter, so a
    config identity built on it would look perfectly stable inside one test process and
    silently differ between the training run and the analysis run that reads it back.
    """
    env = {**os.environ, "PYTHONHASHSEED": hashseed}
    out = subprocess.run(
        [sys.executable, "-c", _HASH_PROBE],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=120,
    )
    assert out.stdout == _cfg().config_hash()


def test_config_json_round_trip_preserves_hash() -> None:
    cfg = _cfg()
    back = RunConfig.from_dict(json.loads(cfg.to_json()))
    assert back == cfg
    assert back.config_hash() == cfg.config_hash()
    # Tuples survive JSON's list coercion; otherwise the reloaded config would hash
    # differently from the one that produced the run.
    assert isinstance(back.eval.seeds, tuple)
    assert isinstance(back.core.ic_low, tuple)


def test_dt_enters_the_hash() -> None:
    """§4 F3: a dt sweep must produce distinct run directories automatically."""
    a = CoreConfig(dt=1e-2)
    b = CoreConfig(dt=2e-2)
    assert a.config_hash() != b.config_hash()


# ---------------------------------------------------------------------------
# §8.4 / §4 F6 -- seeding and common random numbers
# ---------------------------------------------------------------------------


def test_seeding_is_reproducible_and_stream_separated() -> None:
    a = seed_everything(42)
    b = seed_everything(42)
    c = seed_everything(43)

    x = torch.randn(4, 2, generator=a.fork("ics"))
    y = torch.randn(4, 2, generator=b.fork("ics"))
    assert torch.equal(x, y)

    # A different stream is a different path even at the same seed -- this is what keeps
    # evaluation ICs independent of training randomness (§8.3).
    z = torch.randn(4, 2, generator=b.fork("eval_ics"))
    assert not torch.equal(x, z)
    assert not torch.equal(x, torch.randn(4, 2, generator=c.fork("ics")))


def test_fork_is_independent_of_consumption_order() -> None:
    """A forked stream must not depend on how much randomness was drawn before it.

    This is the property that makes held-out ICs identical across methods that consume
    different amounts of randomness during training.
    """
    a = seed_everything(42)
    first = torch.randn(3, generator=a.fork("ics"))
    torch.randn(1000, generator=a.generator)  # some other code burns entropy
    second = torch.randn(3, generator=a.fork("ics"))
    assert torch.equal(first, second)


def test_fork_is_a_cpu_generator_on_every_device() -> None:
    """A forked stream is CPU-bound whatever device the context lives on.

    Every consumer of ``fork`` draws indices or ICs and moves the result with ``.to()``:
    ``torch.randperm`` in ``sde/losses/physics.py::_subsample`` and in ``sde/train.py``'s
    g-norm state set, ``ic_sampler.sample`` for the IC batches.  When ``fork`` inherited the
    context's device, ``device="cuda"`` raised ``Expected a 'cpu' device type for generator
    but found 'cuda'`` at the first of them, so the CUDA path did not run at all -- and no
    test caught it, because every test ran on CPU where the two are the same object.

    It also pins the device-independence ``_subsample`` documents: the same ``(seed,
    stream)`` must give the same indices wherever the run executes, or a CPU/CUDA pair stops
    being comparable for reasons unrelated to the model.

    NON-VACUITY: the ``randperm`` below is exactly the call that raised, and it is executed
    here, not merely constructed.
    """
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        gen = seed_everything(42, device=device).fork("phys_colloc")
        assert gen.device.type == "cpu", (device, gen.device)
        # The call that used to raise.  Its result is a CPU index tensor by construction.
        idx = torch.randperm(64, generator=gen)[:8]
        assert idx.device.type == "cpu"
        # Device-independent: identical indices from a cpu- and a cuda-seeded context.
        assert torch.equal(idx, torch.randperm(
            64, generator=seed_everything(42, device="cpu").fork("phys_colloc"))[:8])


def test_entropy_is_deterministic_across_processes() -> None:
    out = subprocess.run(
        [sys.executable, "-c",
         "import sys;from mpinde.core.seeding import entropy_for;"
         "sys.stdout.write(str(entropy_for(42,'train')))"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": "1"},
        check=True,
        timeout=120,
    )
    assert int(out.stdout) == entropy_for(42, "train")
    assert entropy_for(42, "train") != entropy_for(42, "eval")


def test_brownian_crn_and_stream_separation() -> None:
    """Two models must be able to see the *same* Brownian path (§4 F6), addressed by name."""
    t0, t1, size = 0.0, 1.0, (4, 2)
    a = seed_everything(42).brownian(size, t0, t1, stream="train")
    b = seed_everything(42).brownian(size, t0, t1, stream="train")
    query = (0.0, 0.5)
    wa, wb = a(*query), b(*query)
    assert torch.equal(wa, wb)
    assert wa.shape == size

    # Training and evaluation streams must be genuinely different realisations, or an
    # evaluated path could be one the model trained on (§9 CRN leakage).
    e = seed_everything(42).brownian(size, t0, t1, stream="eval")
    assert not torch.equal(wa, e(*query))

    # Increments are additive over subintervals: a sanity check that we are querying a
    # Brownian *path* and not independent noise per call.
    torch.testing.assert_close(a(0.0, 0.25) + a(0.25, 0.5), a(0.0, 0.5))


def test_runconfig_rejects_a_shared_brownian_stream() -> None:
    """§9 CRN leakage: the *enforcement*, not just the defaults (``core.protocols`` Conv. 4).

    :func:`test_brownian_crn_and_stream_separation` above shows the mechanism -- that
    ``(seed, stream)`` addresses a realisation -- but a mechanism is not a guard.  The two
    sub-config defaults (``sde="train"``, ``eval="eval"``) only describe the config nobody
    edited, so the check that actually holds is the equality test in
    ``RunConfig.__post_init__``.  v0.5 added that check with no test behind it; this is
    it.

    NON-VACUITY.  The leak is asserted to be *real and exact* before the guard against it is
    asserted: colliding stream names yield a **byte-identical** path (``torch.equal``, not
    ``allclose``), that path is not all zeros, and distinct names genuinely differ.  Without
    those three the ``pytest.raises`` below would be guarding against nothing.
    """
    ctx = seed_everything(42)

    def path(stream: str) -> torch.Tensor:
        bm = ctx.brownian((3, 2), 0.0, 1.0, stream=stream)
        return torch.cat([bm(0.0, t) for t in (0.5, 1.0)])

    # The leak is exact, which is what makes it silent and therefore worth a hard guard.
    assert torch.equal(path("train"), path("train"))
    assert path("train").abs().max() > 1e-3  # not comparing zeros
    assert not torch.equal(path("train"), path("eval"))

    # Every legal name collides with itself, so every one of them must be rejected as a pair.
    for stream in BROWNIAN_STREAMS:
        with pytest.raises(ValueError, match="CRN leakage"):
            RunConfig(
                sde=SDEConfig(brownian_stream=stream),
                eval=EvalConfig(brownian_stream=stream),
            )

    # The name set is closed (Convention 4): a typo must fail loudly rather than silently
    # create a fourth stream that collides with nothing and looks fine.
    for bad in ("evel", "trian", "train ", "my-stream"):
        with pytest.raises(ValueError):
            SDEConfig(brownian_stream=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            EvalConfig(brownian_stream=bad)  # type: ignore[arg-type]

    # The disjoint default pair must still construct, or the guard is over-firing.
    assert RunConfig().sde.brownian_stream != RunConfig().eval.brownian_stream


def test_brownian_rejects_invalid_halfway_tree_combinations() -> None:
    ctx = seed_everything(0)
    with pytest.raises(ValueError):
        ctx.brownian((2, 2), 0.0, 1.0, halfway_tree=True, tol=0.0)
    with pytest.raises(ValueError):
        ctx.brownian((2, 2), 0.0, 1.0, halfway_tree=True, tol=1e-3, dt=1e-2)
    with pytest.raises(ValueError):
        ctx.brownian((2, 2), 1.0, 1.0)


# ---------------------------------------------------------------------------
# §8.1 / §8.7 -- the ledger
# ---------------------------------------------------------------------------


def test_ledger_round_trip(tmp_path) -> None:
    cfg = _cfg()
    root, ledger = tmp_path / "runs", tmp_path / "RESULTS_LEDGER.md"

    with open_run(cfg, root=root, ledger=ledger) as run:
        run.log(oos_mse=1.25, note="hello")
        run.log_result("w2", MetricResult(value=0.5, mc_stderr=0.01, n_samples=512))
        run_dir = run.dir

    assert run_dir == run_dir_for(cfg, root)
    assert run_dir.name.endswith(f"-{cfg.core.seed}")

    # The run directory is the source of truth and must re-identify its own config.
    reloaded = RunConfig.from_dict(json.loads((run_dir / "config.json").read_text()))
    assert reloaded.config_hash() == cfg.config_hash()

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["oos_mse"] == 1.25
    assert metrics["w2"] == 0.5
    assert metrics["w2_stderr"] == 0.01
    assert metrics["w2_n"] == 512

    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["status"] == "ok"
    assert meta["config_hash"] == cfg.config_hash()
    assert meta["seed"] == cfg.core.seed
    assert meta["git"]["sha"]

    rows = read_ledger(ledger)
    assert len(rows) == 1
    assert set(rows[0]) == set(LEDGER_COLUMNS)
    assert rows[0]["status"] == "ok"
    assert rows[0]["seed"] == cfg.core.seed
    assert rows[0]["method"] == cfg.method
    assert rows[0]["metrics"]["oos_mse"] == 1.25
    assert rows[0]["run_dir"] == str(run_dir)


def test_ledger_records_a_failed_run(tmp_path) -> None:
    """§8.7: a run that dies is recorded by the same code path as one that wins.

    There is no argument that suppresses the row -- the status is derived from the
    exception, so a losing run cannot be dropped by editing one flag.
    """
    cfg = _cfg()
    root, ledger = tmp_path / "runs", tmp_path / "RESULTS_LEDGER.md"

    with (
        pytest.raises(RuntimeError, match="diverged"),
        open_run(cfg, root=root, ledger=ledger) as run,
    ):
        run.log(epoch=3)
        raise RuntimeError("diverged: loss is nan")

    rows = read_ledger(ledger)
    assert len(rows) == 1
    assert rows[0]["status"] == "raised:RuntimeError"
    # Partial results measured before the failure survive; so does the reason.
    assert rows[0]["metrics"]["epoch"] == 3
    assert "diverged" in rows[0]["metrics"]["error"]
    meta = json.loads((run_dir_for(cfg, root) / "meta.json").read_text())
    assert meta["status"] == "raised:RuntimeError"


def test_repeat_run_never_overwrites(tmp_path) -> None:
    cfg = _cfg()
    root, ledger = tmp_path / "runs", tmp_path / "RESULTS_LEDGER.md"
    dirs = []
    for i in range(3):
        with open_run(cfg, root=root, ledger=ledger) as run:
            run.log(attempt=i)
            dirs.append(run.dir)
    assert len({str(d) for d in dirs}) == 3
    rows = read_ledger(ledger)
    assert [r["metrics"]["attempt"] for r in rows] == [0, 1, 2]


def test_ledger_cells_survive_pipes_and_newlines(tmp_path) -> None:
    """A ``|`` in a logged string must not shred the markdown table."""
    cfg = _cfg()
    ledger = tmp_path / "RESULTS_LEDGER.md"
    with open_run(cfg, root=tmp_path / "runs", ledger=ledger) as run:
        run.log(note="a|b\nc", path="C:\\tmp")
    rows = read_ledger(ledger)
    assert rows[0]["metrics"]["note"] == "a|b\nc"
    assert rows[0]["metrics"]["path"] == "C:\\tmp"


def test_read_ledger_ignores_prose_and_missing_file(tmp_path) -> None:
    assert read_ledger(tmp_path / "nope.md") == []
    cfg = _cfg()
    ledger = tmp_path / "RESULTS_LEDGER.md"
    with open_run(cfg, root=tmp_path / "runs", ledger=ledger) as run:
        run.log(x=1.0)
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write("\nA human note about why this run lost.\n\n| a | b |\n| --- | --- |\n")
    assert len(read_ledger(ledger)) == 1


def test_default_paths_point_at_the_project_root() -> None:
    """``runs/`` and the ledger must sit beside ``pyproject.toml``, not inside ``src/``.

    A path derived by counting ``parents[...]`` is exactly the kind of thing that is off by
    one and still looks plausible in a log line, so it is pinned against a file that only
    exists at the real project root.
    """
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    assert RUNS_ROOT == PROJECT_ROOT / "runs"
    assert LEDGER_PATH == PROJECT_ROOT / "RESULTS_LEDGER.md"


def test_git_provenance_is_pessimistic_and_populated() -> None:
    prov = git_provenance()
    assert prov.sha
    assert isinstance(prov.dirty, bool)
    # Unknown provenance must never be reported as clean.
    if prov.sha == "unavailable":
        assert prov.dirty
    assert prov.short.startswith(prov.sha[:7])


@pytest.mark.parametrize(
    ("porcelain", "want_dirty", "want_files"),
    [
        ("", False, ()),
        (" M mpinde/src/mpinde/core/ledger.py\n?? scratch/\n", True,
         (" M mpinde/src/mpinde/core/ledger.py", "?? scratch/")),
    ],
    ids=["clean", "dirty"],
)
def test_git_provenance_dirty_tracks_the_porcelain_output(
    monkeypatch: pytest.MonkeyPatch, porcelain: str, want_dirty: bool, want_files: tuple[str, ...]
) -> None:
    """``dirty`` must follow ``git status --porcelain``, in **both** directions.

    WHY.  ``ledger.py``'s ``dirty=bool(dirty_files)`` was reachable by no test: the only
    assertions naming ``dirty`` were ``isinstance(prov.dirty, bool)`` and one guarded by
    ``if prov.sha == "unavailable"``, a branch this repository never takes.  Replacing that
    line with the constant ``dirty=False`` left the whole suite green -- and a §8.1 ledger
    row stamped clean on a dirty worktree is a run whose SHA does not name the code that
    produced it, which is exactly the provenance failure G17 was closed to prevent.

    Both arms are needed and neither alone suffices: the dirty arm alone passes under a
    constant ``True``, the clean arm alone passes under a constant ``False``.

    ``_git`` is monkeypatched rather than a temporary repository being built, because
    ``git_provenance`` deliberately runs git in *this module's* directory (so the SHA is the
    SHA of the code that ran, not of the caller's cwd) and no fixture can move that.  The
    real-git path stays covered by the test above.
    """
    from mpinde.core import ledger as ledger_module

    responses = {("rev-parse", "HEAD"): "a" * 40,
                 ("status", "--porcelain"): porcelain,
                 ("rev-parse", "--show-toplevel"): "/somewhere"}
    monkeypatch.setattr(ledger_module, "_git", lambda *args: responses[args])

    prov = git_provenance()
    assert prov.dirty is want_dirty
    assert prov.dirty_files == want_files
    # The ledger's git column, which is what a reader of RESULTS_LEDGER.md actually sees.
    assert prov.short == "aaaaaaa" + ("*" if want_dirty else "")


# ---------------------------------------------------------------------------
# §4 F10 -- IC samplers
# ---------------------------------------------------------------------------


def _gen(seed: int = 0) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def test_uniform_sampler_respects_bounds_and_is_uniform() -> None:
    low, high = (-2.0, -1.0), (2.0, 3.0)
    s = UniformSampler(low, high)
    z = s.sample(20_000, generator=_gen())
    assert z.shape == (20_000, 2)
    assert bool((z >= torch.tensor(low)).all()) and bool((z <= torch.tensor(high)).all())
    # Mean of U[a,b] is (a+b)/2 with sd (b-a)/sqrt(12); 4 sigma of the *sample mean*.
    mid = torch.tensor([(low[i] + high[i]) / 2 for i in range(2)])
    sd = torch.tensor([(high[i] - low[i]) / math.sqrt(12) for i in range(2)])
    assert bool((z.mean(0) - mid).abs().lt(4 * sd / math.sqrt(20_000)).all())


def test_mic_sampler_splits_half_uniform_half_log_uniform() -> None:
    """§2's construction: half the batch in the uniform box, half spanning decades."""
    n = 20_000
    # Log bounds placed far outside the uniform box so membership identifies the component.
    s = MICSampler(low=(0.0, 0.0), high=(1.0, 1.0), log_low=(100.0, 100.0), log_high=(1e4, 1e4))
    z = s.sample(n, generator=_gen())
    in_box = ((z >= 0.0) & (z <= 1.0)).all(dim=1)
    assert int(in_box.sum()) == n // 2  # stratified split, not a Bernoulli draw

    mag = z[~in_box]
    assert bool((mag >= 100.0).all()) and bool((mag <= 1e4).all())
    # log-uniform <=> log(mag) uniform on [log a, log b]: the geometric mean sqrt(ab) is the
    # median, so half the mass sits below it.  Binomial sd at n=20000 is 0.0035.
    frac_below = float((mag < math.sqrt(100.0 * 1e4)).float().mean())
    assert abs(frac_below - 0.5) < 0.02
    # Uniform draws would put ~99% of the mass below the geometric mean; this separates them.
    assert abs(float((mag < (100.0 + 1e4) / 2).float().mean()) - 0.5) > 0.1


def test_mic_sampler_signed_covers_both_wells() -> None:
    """A sign-symmetric domain (§5 Tier 1) needs signed magnitudes, not a positive orthant."""
    s = MICSampler(
        low=(-2.0, -2.0), high=(2.0, 2.0),
        log_low=(1e-3, 1e-3), log_high=(10.0, 10.0),
        frac_uniform=0.0, signed=True,
    )
    z = s.sample(4000, generator=_gen())
    frac_neg = float((z[:, 0] < 0).float().mean())
    assert abs(frac_neg - 0.5) < 0.05
    assert bool(z.abs().max() > 1.0) and bool(z.abs().min() < 1e-2)  # decades of coverage


def test_mic_sampler_shuffles_its_components() -> None:
    """Unshuffled, any caller slicing the batch would get one component of the mixture."""
    s = MICSampler(low=(0.0,), high=(1.0,), log_low=(100.0,), log_high=(1e4,))
    z = s.sample(200, generator=_gen(3))
    first_half_in_box = int(((z[:100] >= 0.0) & (z[:100] <= 1.0)).all(dim=1).sum())
    assert 20 < first_half_in_box < 80


def test_mic_sampler_validates_bounds() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        MICSampler(low=(0.0,), high=(1.0,), log_low=(-1.0,), log_high=(1.0,))
    with pytest.raises(ValueError, match="same dimension"):
        MICSampler(low=(0.0, 0.0), high=(1.0, 1.0), log_low=(1.0,), log_high=(2.0,))
    with pytest.raises(ValueError, match="strictly below"):
        UniformSampler(low=(1.0,), high=(1.0,))


def test_occupation_sampler_draws_only_visited_states() -> None:
    paths = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)  # (T,B,D)
    s = OccupationMeasureSampler(paths)
    z = s.sample(500, generator=_gen())
    bank = paths.reshape(-1, 2)
    # Every sample is exactly a visited state: the support IS the occupation measure.
    assert bool((z.unsqueeze(1) == bank.unsqueeze(0)).all(-1).any(-1).all())
    # Uniform over the bank: each of the 12 states appears ~500/12 = 41.7 times.
    counts = (z.unsqueeze(1) == bank.unsqueeze(0)).all(-1).float().sum(0)
    assert int(counts.sum()) == 500
    assert bool((counts > 10).all())


def test_occupation_sampler_update_is_fifo_and_capped() -> None:
    s = OccupationMeasureSampler(torch.zeros(2, 3, 2), max_states=8)
    assert s.bank.shape == (6, 2)
    s.update(torch.ones(2, 3, 2))
    assert s.bank.shape == (8, 2)
    # FIFO: the oldest states are dropped, so a refreshed bank tracks the current model.
    assert bool((s.bank[-6:] == 1.0).all())
    with pytest.raises(ValueError, match="state_dim"):
        s.update(torch.zeros(2, 3, 5))
    with pytest.raises(ValueError, match="empty"):
        OccupationMeasureSampler(torch.zeros(0, 2))


def test_occupation_sampler_jitter_widens_support() -> None:
    s = OccupationMeasureSampler(torch.zeros(1, 1, 2), jitter=0.5)
    z = s.sample(4000, generator=_gen())
    assert abs(float(z.std()) - 0.5) < 0.05  # jitter is the stated standard deviation


def test_annealed_sampler_interpolates_broad_to_target() -> None:
    """broad at progress=0, target at progress=1; disjoint supports make it exact."""
    broad = UniformSampler(low=(10.0,), high=(11.0,))
    target = UniformSampler(low=(0.0,), high=(1.0,))
    s = AnnealedSampler(broad, target)

    assert bool((s.sample(100, generator=_gen(), progress=0.0) > 10.0).all())
    assert bool((s.sample(100, generator=_gen(), progress=1.0) < 1.0).all())
    mid = s.sample(100, generator=_gen(), progress=0.5)
    assert int((mid > 10.0).sum()) == 50

    # Schedule shape: gamma > 1 holds the broad phase longer.
    assert AnnealedSampler(broad, target, power=3.0).broad_fraction(0.5) == 0.125
    # Progress outside [0,1] must not produce a negative or >1 mixture weight.
    assert s.broad_fraction(1.5) == 0.0
    assert s.broad_fraction(-0.5) == 1.0


def test_samplers_are_reproducible_from_the_generator_alone() -> None:
    for sampler in (
        UniformSampler(low=(-1.0, -1.0), high=(1.0, 1.0)),
        MICSampler(low=(0.0, 0.0), high=(1.0, 1.0), log_low=(1e-3, 1e-3), log_high=(10.0, 10.0)),
        OccupationMeasureSampler(torch.randn(5, 4, 2), jitter=0.1),
    ):
        a = sampler.sample(16, generator=_gen(11))
        b = sampler.sample(16, generator=_gen(11))
        assert torch.equal(a, b), type(sampler).__name__
        assert not torch.equal(a, sampler.sample(16, generator=_gen(12)))


# ---------------------------------------------------------------------------
# §4 F7 -- weighting
# ---------------------------------------------------------------------------


def _linear_terms() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Two terms with analytically known gradients w.r.t. one parameter.

    ``L_a = 3 * sum(p)`` -> grad 3 everywhere; ``L_b = 0.5 * sum(p)`` -> grad 0.5 everywhere.
    Four parameter entries, so max|g| == mean|g| for each term and the closed forms below
    have no ambiguity between the two statistics.
    """
    p = torch.ones(4, requires_grad=True)
    return p, {"a": 3.0 * p.sum(), "b": 0.5 * p.sum()}


def test_fixed_weights_apply_exactly_and_report() -> None:
    p, terms = _linear_terms()
    w = FixedWeights({"a": 1.0, "b": 10.0})
    total = w(terms, params=[p])
    assert float(total.detach()) == pytest.approx(3.0 * 4 + 10.0 * 0.5 * 4)
    assert w.effective() == {"a": 1.0, "b": 10.0}
    total.backward()
    assert p.grad is not None


def test_effective_weights_are_nan_before_the_first_call() -> None:
    """"Not yet measured" must not be reportable as a number (§8.1)."""
    w = FixedWeights({"a": 1.0})
    assert math.isnan(w.effective()["a"])


def test_gradnorm_matches_its_closed_form() -> None:
    r"""lambda_b = max|grad L_a| / mean|grad L_b| = 3 / 0.5 = 6, with alpha=1 (no EMA)."""
    p, terms = _linear_terms()
    w = GradNormBalancer(["a", "b"], ref="a", alpha=1.0)
    w(terms, params=[p])
    eff = w.effective()
    assert eff["a"] == 1.0  # the reference term is pinned
    assert eff["b"] == pytest.approx(6.0)


def test_pinned_terms_hold_lambda_and_keep_it_out_of_the_balancer() -> None:
    r"""A pinned term keeps its constant lambda AND is invisible to the inner balancer.

    Both halves matter. Holding the constant is the point; keeping it out of the balancer is
    what makes the constant meaningful, because GradNorm normalises against the terms it is
    given and a pinned term left in that set would still perturb the others' lambdas.
    """
    p, terms = _linear_terms()
    terms["reg"] = 100.0 * p.sum()  # a big penalty, as ||theta||_1 is against a likelihood
    inner = GradNormBalancer(["a", "b"], ref="a", alpha=1.0)
    w = PinnedTerms(inner, {"reg": 1e-5})
    total = w(terms, params=[p])
    eff = w.effective()

    assert eff["reg"] == pytest.approx(1e-5)  # held, not balanced
    # ...and a/b are EXACTLY the lambdas the un-wrapped balancer produces on a/b alone, so
    # adding the penalty changed nothing about the terms that are balanced.
    assert eff["a"] == 1.0 and eff["b"] == pytest.approx(6.0)
    # Every name is reported (F7: effective weights are a reported quantity).
    assert set(eff) == {"a", "b", "reg"}
    expected = 1.0 * 3.0 * 4 + 6.0 * 0.5 * 4 + 1e-5 * 100.0 * 4
    assert float(total.detach()) == pytest.approx(expected)


def test_pinned_terms_delegates_forward_and_keeps_the_uncertainty_normaliser() -> None:
    r"""Wrapping must not silently change the inner objective (FINDINGS E17).

    ``UncertaintyWeights`` OVERRIDES ``forward`` to add ``+ 1/2 sum s_i``, the normaliser that
    stops ``s -> -inf`` when a loss term can be negative -- and ``em_nll`` routinely is.
    Reconstructing the total from ``lambdas()`` drops it, re-introducing the unbounded-below
    pathology the class exists to prevent: 0.9474 reconstructed against 2.9474 delegated.
    """
    p = torch.ones(4, requires_grad=True)
    terms = {"data": 3.0 * p.sum(), "phys": 0.5 * p.sum(), "reg": 100.0 * p.sum()}
    inner = UncertaintyWeights(["data", "phys"])
    # Away from the s = 0 init: the normaliser is 1/2 sum(s), which is exactly zero there, so
    # a test at the default would be vacuous in the direction it is trying to guard.
    with torch.no_grad():
        for q in inner.parameters():
            q.fill_(2.0)
    w = PinnedTerms(inner, {"reg": 1e-5})

    total = float(w(terms, params=[p]).detach())
    expected = float(
        inner({"data": terms["data"], "phys": terms["phys"]}, params=[p]).detach()
    ) + 1e-5 * float(terms["reg"].detach())
    assert total == pytest.approx(expected)
    # Non-vacuity: the normaliser must actually be a nonzero part of that total, or the
    # assertion above would hold for the broken reconstruction too.
    naive = sum(float(v) * float(terms[k].detach()) for k, v in w.effective().items())
    assert abs(total - naive) > 1e-6, "the normaliser contributes nothing; test is vacuous"
    # The inner strategy's learnable log-variances must still reach the optimiser.
    assert list(w.parameters())


def test_adaptive_lambda_is_capped_so_a_satisfied_term_cannot_run_away() -> None:
    r"""Every ratio here has the weighted term in its DENOMINATOR (FINDINGS E18).

    ``lambda_i = max|grad L_ref| / mean|grad L_i|``, so a term the model fits well drives its
    own weight to infinity. Measured on a real run before the cap: lambda_phys reached 53,146
    by epoch 299 and the data likelihood crossed from -1.14 to +26.7 while `best_val_mse`,
    captured before the blow-up, still looked healthy.
    """
    p = torch.ones(4, requires_grad=True)
    nearly_satisfied = {"data": 3.0 * p.sum(), "phys": 1e-9 * p.sum()}
    w = GradNormBalancer(["data", "phys"], ref="data", alpha=1.0)
    w(nearly_satisfied, params=[p])
    assert w.effective()["phys"] == pytest.approx(LAMBDA_CEILING)
    assert w.at_ceiling() == {"data": False, "phys": True}
    # Non-vacuity: an UNsatisfied term must be nowhere near the cap, or the assertion above
    # would pass on a balancer that simply pinned everything.
    w2 = GradNormBalancer(["data", "phys"], ref="data", alpha=1.0)
    w2({"data": 3.0 * p.sum(), "phys": 0.5 * p.sum()}, params=[p])
    assert w2.effective()["phys"] == pytest.approx(6.0) and not any(w2.at_ceiling().values())


def test_pinned_terms_refuses_a_term_that_is_both_pinned_and_balanced() -> None:
    """One weight or the other, never both -- an overlap is a silent contradiction."""
    inner = GradNormBalancer(["a", "reg"], ref="a")
    with pytest.raises(ValueError, match="both pinned and adaptively balanced"):
        PinnedTerms(inner, {"reg": 1e-5})
    with pytest.raises(ValueError, match="non-empty"):
        PinnedTerms(GradNormBalancer(["a", "b"], ref="a"), {})


def test_unpinned_l1_swamps_the_data_term_which_is_why_reg_is_pinned() -> None:
    r"""The defect this pinning exists to prevent, as an assertion (FINDINGS E14).

    GradNorm balancing ``||theta||_1`` against a data term assigns the penalty a lambda four
    orders of magnitude above its configured ``1e-5``. Measured on the real baseline that
    drove ``||theta||_1`` from 2782 to 0.895 over 1000 epochs while the data loss never moved,
    costing 17x in validation MSE. Here the same mechanism is shown in closed form.
    """
    p, terms = _linear_terms()
    terms["reg"] = 100.0 * p.sum()

    unpinned = GradNormBalancer(["a", "reg"], ref="a", alpha=1.0)
    unpinned({"a": terms["a"], "reg": terms["reg"]}, params=[p])
    lam_unpinned = unpinned.effective()["reg"]

    pinned = PinnedTerms(GradNormBalancer(["a"], ref="a", alpha=1.0), {"reg": 1e-5})
    pinned({"a": terms["a"], "reg": terms["reg"]}, params=[p])
    lam_pinned = pinned.effective()["reg"]

    # lambda_reg = max|grad L_a| / mean|grad L_reg| = 3 / 100 = 0.03, i.e. 3,000x the
    # configured 1e-5 -- and the raw term is ~2800 in the real run, so the weighted penalty
    # dwarfs a data likelihood of order 1.
    assert lam_unpinned == pytest.approx(0.03)
    assert lam_unpinned / lam_pinned == pytest.approx(3_000.0)
    # `pytest.approx`, not `==`: the pinned lambda is materialised in the loss's own
    # dtype (float32 here), where 1e-5 is 9.999999747e-06. That is correct -- the
    # weight must live in the same dtype as the term it multiplies.
    assert lam_pinned == pytest.approx(1e-5)


def test_gradnorm_ema_and_update_every() -> None:
    p, terms = _linear_terms()
    w = GradNormBalancer(["a", "b"], ref="a", alpha=0.5, update_every=2)
    w(terms, params=[p])
    assert w.effective()["b"] == pytest.approx(0.5 * 1.0 + 0.5 * 6.0)  # init 1.0, one EMA step
    p2, terms2 = _linear_terms()
    w(terms2, params=[p2])  # step 1: skipped by update_every
    assert w.effective()["b"] == pytest.approx(3.5)
    p3, terms3 = _linear_terms()
    w(terms3, params=[p3])  # step 2: updates again
    assert w.effective()["b"] == pytest.approx(0.5 * 3.5 + 0.5 * 6.0)


def test_ntk_matches_its_closed_form() -> None:
    r"""tr K_a = 4*9 = 36, tr K_b = 4*0.25 = 1; lambda_i = (36+1)/tr K_i."""
    p, terms = _linear_terms()
    w = NTKBalancer(["a", "b"], alpha=1.0)
    w(terms, params=[p])
    eff = w.effective()
    assert eff["a"] == pytest.approx(37.0 / 36.0)
    assert eff["b"] == pytest.approx(37.0 / 1.0)


def test_gradient_based_weights_are_detached() -> None:
    """The optimiser must not be able to minimise the loss by shrinking a weight."""
    p, terms = _linear_terms()
    w = GradNormBalancer(["a", "b"], alpha=1.0)
    lam = w.lambdas(terms, [p])
    assert not any(v.requires_grad for v in lam.values())


def test_gradient_based_weights_tolerate_unused_parameters() -> None:
    """A drift-only physics residual has no gradient w.r.t. the diffusion head's parameters."""
    p = torch.ones(4, requires_grad=True)
    q = torch.ones(4, requires_grad=True)  # touched by "b" only
    terms = {"a": 3.0 * p.sum(), "b": 0.5 * q.sum()}
    w = GradNormBalancer(["a", "b"], ref="a", alpha=1.0)
    w(terms, params=[p, q])
    # mean|grad L_b| averages over BOTH tensors: 4 zeros and 4 halves -> 0.25, so 3/0.25.
    assert w.effective()["b"] == pytest.approx(12.0)


def test_gradient_based_weights_require_params() -> None:
    _, terms = _linear_terms()
    with pytest.raises(ValueError, match="needs the model parameters"):
        NTKBalancer(["a", "b"])(terms)


def test_uncertainty_weights_are_learnable_and_regularised() -> None:
    r"""L = sum_i [ 1/2 e^{-s_i} L_i + 1/2 s_i ]; at s=0, lambda=1/2 and the extra term is 0."""
    p, terms = _linear_terms()
    w = UncertaintyWeights(["a", "b"])
    total = w(terms, params=[p])
    assert w.effective() == {"a": 0.5, "b": 0.5}
    # L_a = 12, L_b = 2 at p = ones(4); the log-sigma normaliser contributes 0 at s = 0.
    assert float(total.detach()) == pytest.approx(0.5 * 12.0 + 0.5 * 2.0)

    total.backward()
    assert w.log_var.grad is not None
    # dL/ds_i = -1/2 e^{-s_i} L_i + 1/2, i.e. -5.5 and -0.5 here. Both negative, so descent
    # raises both s (lowers both weights) -- but it raises the LARGER term's s ten times
    # faster, which is the downweight-the-noisy-task behaviour the scheme is for.
    assert float(w.log_var.grad[0]) == pytest.approx(-5.5)
    assert float(w.log_var.grad[1]) == pytest.approx(-0.5)
    assert float(w.log_var.grad[0]) < float(w.log_var.grad[1]) < 0.0
    assert list(w.parameters())  # must reach the optimiser


def test_uncertainty_weights_clamp_against_collapse() -> None:
    """A term that can go negative would otherwise drive s -> -inf and the loss to -inf."""
    p, terms = _linear_terms()
    w = UncertaintyWeights(["a", "b"], log_var_min=-1.0, log_var_max=1.0)
    with torch.no_grad():
        w.log_var.copy_(torch.tensor([-50.0, 50.0]))
    w(terms, params=[p])
    assert w.effective()["a"] == pytest.approx(0.5 * math.exp(1.0))
    assert w.effective()["b"] == pytest.approx(0.5 * math.exp(-1.0))


def test_weighting_rejects_missing_and_duplicate_terms() -> None:
    p, terms = _linear_terms()
    with pytest.raises(KeyError, match="missing"):
        FixedWeights({"a": 1.0, "missing": 1.0})(terms, params=[p])
    with pytest.raises(ValueError, match="duplicate"):
        GradNormBalancer(["a", "a"])


def test_weighting_state_dict_round_trip() -> None:
    """A resumed run must not silently restart the weight schedule."""
    p, terms = _linear_terms()
    w = GradNormBalancer(["a", "b"], alpha=1.0)
    w(terms, params=[p])
    fresh = GradNormBalancer(["a", "b"], alpha=1.0)
    fresh.load_state_dict(w.state_dict())
    assert torch.equal(fresh.lam, w.lam)
    assert int(fresh.steps) == int(w.steps)


def test_sde_config_does_not_inherit_the_ode_lambda_phys() -> None:
    """§4 F7: the published lambda_phys=10 is dimensionally meaningless for the SDE loss."""
    assert SDEConfig().lambda_phys != 10.0
