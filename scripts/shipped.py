"""Shipped-checkpoint access shared by the eval_/fig_ scripts (and the tests that read them).

``results/`` keeps run directories under ``extrap/`` and eval artefacts under ``derived/``; a
scratch ``runs/`` is flat.  A run directory is admissible when it holds ``best.pt``, its
``meta.json`` says ``status == "ok"`` and it trained the full 3000-epoch budget.

scripts/ is not a package: import this the way ``sweep_report`` is imported
(``sys.path.insert(0, <scripts dir>); import shipped``).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import torch

from mpinde.core.config import RunConfig
from mpinde.sde.model import MPINeuralSDE

#: The training budget every shipped checkpoint in the paper was trained to.
EPOCHS = 3000


def subroot(runs_root: Path, name: str) -> Path:
    """``runs_root/name`` when that directory exists (results/ layout), else ``runs_root``."""
    return runs_root / name if (runs_root / name).is_dir() else runs_root


def iter_shipped_runs(root: Path, name_filter: str = "") -> Iterator[tuple[Path, RunConfig, dict]]:
    """Every admissible run directory under ``root`` (sorted by name), with its config and meta.

    ``name_filter``: only directories whose name contains it (``""`` keeps all).
    """
    for d in sorted(root.glob("extrap.*")):
        if name_filter not in d.name or not (d / "best.pt").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        cfg = RunConfig.from_dict(json.loads((d / "config.json").read_text()))
        if meta.get("status") != "ok" or cfg.core.epochs != EPOCHS:
            continue
        yield d, cfg, meta


def load_checkpoint(run_dir: Path,
                    cfg: RunConfig | None = None) -> tuple[MPINeuralSDE, RunConfig]:
    """The evaluated model of ``run_dir`` (``best.pt``) in eval mode, on CPU, plus its config."""
    if cfg is None:
        cfg = RunConfig.from_dict(json.loads((run_dir / "config.json").read_text()))
    model = MPINeuralSDE.from_config(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()
    return model, cfg


def shell_ics(lo: float, hi: float, n: int, gen: torch.Generator) -> torch.Tensor:
    """``n`` ICs uniform in sup-norm radius on the shell ``(lo, hi]``: two draws from ``gen``."""
    u = torch.rand((n, 2), generator=gen, dtype=torch.float64) * 2.0 - 1.0
    u = u / u.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    r = lo + (hi - lo) * torch.rand((n, 1), generator=gen, dtype=torch.float64)
    return (u * r).float()
