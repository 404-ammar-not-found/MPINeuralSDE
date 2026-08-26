"""Reviewer smoke test: the paper's pipeline end to end, on a tiny budget, in under a minute.

Two guarantees:

1. ``configs/extrapolation.py`` still describes the shipped runs.  Every run directory under
   ``results/extrap/extrap.*`` is rebuilt from its own ``config.json`` through ``build_cfg``
   and must reproduce the stored ``config_hash`` -- the 12-hex identity in the directory
   name.  If this fails, the paper's run directories are no longer addressable from the code.
2. ``scripts/run_extrapolation.py`` trains the baseline and MPINSDE for a handful of epochs on a
   short horizon into a temporary runs root, writes the shard JSON the tables are built from,
   and ``scripts/fig_workshop_setup.py`` draws Figure 1 from those checkpoints.  Nothing under
   ``runs/``, ``results/`` or the ledger is touched.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configs.extrapolation import CELLS, build_cfg  # noqa: E402

RESULTS = ROOT / "results"
PY = sys.executable


def _cell_of(method: str) -> tuple[str, str | None, bool]:
    return next(c for c in CELLS if c[0] == method)


@pytest.mark.skipif(not RESULTS.exists(), reason="results/ not present")
def test_every_shipped_run_is_addressable_from_the_config_module() -> None:
    dirs = sorted((RESULTS / "extrap").glob("extrap.*"))
    assert dirs, "no run directories under results/"
    for d in dirs:
        stored = json.loads((d / "config.json").read_text())
        meta = json.loads((d / "meta.json").read_text())
        label, phys, mic = _cell_of(stored["method"])
        cfg = build_cfg(
            label, phys, mic, stored["core"]["seed"],
            epochs=stored["core"]["epochs"], ic_region=stored["core"]["ic_region"],
            n_ics=stored["eval"]["n_ics"], n_paths=stored["eval"]["n_paths"],
            dt_eval=stored["eval"]["dt_eval"],
            weighting="pinned_phys" if "phys" in stored["sde"]["pinned_terms"]
            else stored["sde"]["weighting"],
            device=stored["core"]["device"],
            lambda_phys=stored["sde"]["lambda_phys"] if phys else None,
            fixed_data=stored["core"].get("fixed_data", False),
            n_traj=stored["core"]["mic_batch"] if stored["core"].get("fixed_data") else None,
            physics_norm=stored["sde"].get("physics_norm", "none"),
            physics_mask=stored["sde"].get("physics_mask", 0.0),
            ic_half_width=stored["core"]["ic_high"][0],
            wrapper_limit=stored["core"]["wrapper_limit"],
            physics_colloc=stored["sde"].get("physics_colloc_half_width", 0.0),
            data_loss=stored["sde"].get("data_loss", "em_nll"),
            continuity_loss=stored["sde"].get("continuity_loss", "lna"),
            mic_segments=stored["core"]["mic_num_segments"],
        )
        assert cfg.config_hash() == meta["config_hash"], d.name
        assert d.name.split("-")[1] == cfg.config_hash()[:12], d.name


def test_pipeline_smoke(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    shard = tmp_path / "smoke.json"
    cmd = [PY, "scripts/run_extrapolation.py", "--epochs", "6", "--seeds", "0",
           "--cells", "NeuralSDE", "MPINeuralSDE", "--t1", "2", "--n-ics", "4",
           "--n-paths", "4", "--weighting", "pinned_phys", "--lambda-phys", "0.01",
           "--runs-root", str(runs), "--ledger", str(tmp_path / "LEDGER.md"),
           "--out", str(shard)]
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=240)
    rows = json.loads(shard.read_text())
    assert [r["cell"] for r in rows] == ["NeuralSDE", "MPINeuralSDE"]
    assert all(set(r["strata"]) == {"interior", "boundary", "exterior"} for r in rows)
    run_dirs = {d.name.rsplit("-", 2)[0]: d for d in runs.glob("extrap.*")}
    assert set(run_dirs) == {"extrap.NeuralSDE", "extrap.MPINeuralSDE"}
    for d in run_dirs.values():
        for f in ("config.json", "meta.json", "metrics.json", "history.json", "best.pt"):
            assert (d / f).exists(), f"{d.name}/{f}"
        assert json.loads((d / "meta.json").read_text())["status"] == "ok"
    fig = tmp_path / "fig_setup.pdf"
    subprocess.run([PY, "scripts/fig_workshop_setup.py", "--mpinsde",
                    str(run_dirs["extrap.MPINeuralSDE"]), "--baseline",
                    str(run_dirs["extrap.NeuralSDE"]), "--t1", "2", "--out", str(fig)],
                   cwd=ROOT, check=True, timeout=120)
    assert fig.exists() and fig.with_suffix(".json").exists()


@pytest.mark.skipif(not (RESULTS / "derived" / "six_axis").exists(),
                    reason="results/derived/six_axis not present")
def test_six_axis_table_builds_from_shipped_artefacts(tmp_path: Path) -> None:
    out = tmp_path / "six_axis_table.tex"
    subprocess.run([PY, "scripts/build_six_axis_table.py",
                    "--in-dir", str(RESULTS / "derived" / "six_axis"),
                    "--lam", "0.01", "--out", str(out)], cwd=ROOT, check=True, timeout=120)
    macros = (tmp_path / "six_axis_table_macros.tex").read_text()
    assert r"\newcommand{\SixGerrMpinsde}" in macros
    assert r"\begin{table}" in out.read_text()
