"""The extrapolation study's configuration -- the one the workshop paper reports.

Everything the paper's runs share lives here: the four cells of the 2x2 (baseline NeuralSDE,
+phys, +MIC, MPINSDE) and the :func:`build_cfg` that turns a cell and a seed into one
:class:`~mpinde.core.config.RunConfig`.  Nothing is hardcoded in the runner; anything not
named by the cell is a dataclass default from ``mpinde.core.config``.

The paper's shards were launched as (see ``scripts/run_queue.sh``)::

    python scripts/run_extrapolation.py --epochs 3000 --seeds S --cells CELL \
        [--lambda-phys L] --weighting pinned_phys --n-ics 32 --n-paths 32 \
        --out runs/<tag>/<cell>.s<seed>.json

with ``--lambda-phys`` omitted for the lambda_phys = 1.0 arm (``conv3000``) and set to
0.01 / 0.1 / 10 for the others.  ``tests/test_smoke_pipeline.py`` pins this module to the
stored ``config.json`` of a shipped run directory: if the config here drifts, the paper's run
directories stop being addressable and the test fails.
"""

from __future__ import annotations

from dataclasses import replace

from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig
from mpinde.core.protocols import ICRegionName

#: The four cells of the 2x2, as (label, physics anchor, MIC).  ``phys=None`` means the
#: physics term is absent from the objective, not merely down-weighted.
CELLS: tuple[tuple[str, str | None, bool], ...] = (
    ("NeuralSDE", None, False),
    ("NeuralSDE+phys", "drift", False),
    ("NeuralSDE+MIC", None, True),
    ("MPINeuralSDE", "drift", True),
)


def build_cfg(label: str, phys: str | None, mic: bool, seed: int, *, epochs: int,
              ic_region: ICRegionName, n_ics: int, n_paths: int,
              dt_eval: float, weighting: str = "gradnorm",
              device: str = "cpu", lambda_phys: float | None = None,
              t1: float | None = None, fixed_data: bool = False,
              n_traj: int | None = None, dt_obs: float | None = None, ic_sampler: str | None = None,
              physics_norm: str = "none",
              physics_mask: float = 0.0, ic_half_width: float = 1.0,
              wrapper_limit: float = 20.0, physics_colloc: float = 0.0,
              data_loss: str = "em_nll", continuity_loss: str = "lna",
              physics_anchor: str = "drift", physics_support: float = 0.0,
              mic_segments: int = 4) -> RunConfig:
    """One cell's config.  Everything not named by the cell is a dataclass default.

    ``t1`` (the training horizon) exists for the smoke test only; the paper never sets it.
    ``fixed_data``/``n_traj`` select the data-limited regime: a fixed dataset of ``n_traj``
    trajectories drawn once (ICs uniform over the training box for every cell) instead of a
    fresh batch from the true system every epoch.  ``ic_half_width``/``wrapper_limit`` select
    the extrapolation arm: training ICs in ``[-h, h]^2`` with the drift soft-clamp raised to
    ``L``, so the band outside the small box is both unvisited and representable.
    """
    return RunConfig(
        name=f"extrap.{label}" + ("" if ic_region == "full" else f".{ic_region}")
        + (f".fixed{n_traj}" if fixed_data else "")
        + (".resid2" if (physics_norm != "none" or physics_mask > 0) else "")
        + (f".box{ic_half_width:g}" if ic_half_width != 1.0 else "")
        + (f".L{wrapper_limit:g}" if wrapper_limit != 20.0 else "")
        + (f".colloc{physics_colloc:g}" if physics_colloc > 0 else "")
        + (f".{data_loss}" if data_loss != "em_nll" else "")
        + (f".{continuity_loss}" if continuity_loss != "lna" else "")
        + (".fdt" if (phys and physics_anchor == "drift_diffusion") else "")
        + (f".support{physics_support:g}" if physics_support > 0 else "")
        + (f".K{mic_segments}" if mic_segments != 4 else "")
        + (f".dtobs{dt_obs:g}" if dt_obs is not None else "")
        + (f".ic{ic_sampler}" if ic_sampler is not None else ""),
        method=("MPINeuralSDE" if (phys and mic) else "NeuralSDE+phys" if phys
                else "NeuralSDE+MIC" if mic else "NeuralSDE"),
        system="double_well_2d",
        notes=f"extrapolation study; anchor={phys}; mic={mic}; region={ic_region}",
        core=replace(
            CoreConfig(), seed=seed, epochs=epochs, out_wrapper="softclamp",
            mic=mic, ic_sampler=(ic_sampler or ("mic" if mic else "uniform")),
            mic_num_segments=mic_segments,
            ic_low=(-ic_half_width, -ic_half_width), ic_high=(ic_half_width, ic_half_width),
            ic_region=ic_region, wrapper_limit=wrapper_limit,
            device=device, fixed_data=fixed_data,
            **({} if t1 is None else {"t1": t1}),
            **({} if dt_obs is None else {"dt_obs": dt_obs}),
            **({} if n_traj is None else {"mic_batch": n_traj}),
        ),
        sde=replace(
            SDEConfig(), data_loss=data_loss, continuity_loss=continuity_loss,
            physics_anchor=(physics_anchor if phys else "drift"),
            lambda_phys=0.0 if phys is None else (
                SDEConfig().lambda_phys if lambda_phys is None else lambda_phys),
            weighting="gradnorm" if weighting == "pinned_phys" else weighting,
            pinned_terms=(("reg", "phys") if weighting == "pinned_phys" else ("reg",)),
            physics_norm=physics_norm, physics_mask=physics_mask,
            physics_colloc_half_width=physics_colloc,
            physics_support_bandwidth=physics_support,
        ),
        eval=replace(EvalConfig(), n_ics=n_ics, n_paths=n_paths, dt_eval=dt_eval, seeds=(seed,)),
    )
