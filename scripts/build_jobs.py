#!/usr/bin/env python
"""Rebuild the run_queue.sh job file for every shipped run, from the runs themselves.

    python scripts/build_jobs.py --out jobs_full.txt

Each shipped run directory records its exact ``argv`` in ``meta.json``; this script inverts
it back into the ``<tag> <cell> <seed> <lambda|-> [extra args]`` line that
``scripts/run_queue.sh`` executes, and checks the emitted lines cover exactly the shard
JSONs shipped in ``results/arms/`` — so the job file cannot drift from what actually ran.
``JOBS=jobs_full.txt bash scripts/run_queue.sh`` (or ``bash retrain.sh``) then retrains the
full study.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shipped  # scripts/ is not a package

# Flags run_queue.sh supplies on every invocation; everything else is the job line's extra.
STANDARD = {"--seeds": 1, "--cells": 1, "--lambda-phys": 1, "--weighting": 1,
            "--n-ics": 1, "--n-paths": 1, "--out": 1, "--ledger": 1, "--epochs": 1}
QUEUE_DEFAULTS = {"--weighting": "pinned_phys", "--n-ics": "32", "--n-paths": "32"}


def job_line(argv: list[str]) -> tuple[str, str]:
    """(sort key, job line) for one shipped run's recorded argv."""
    flags: dict[str, str] = {}
    extra: list[str] = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in STANDARD:
            flags[a] = argv[i + 1]
            i += 2
        else:
            extra.append(a)
            i += 1
    for k, v in QUEUE_DEFAULTS.items():
        assert flags.get(k) == v, f"{k}={flags.get(k)!r} differs from the queue default {v!r}"
    tag = Path(flags["--out"]).parent.name
    cell, seed = flags["--cells"], flags["--seeds"]
    lam = flags.get("--lambda-phys", "-")
    if flags["--epochs"] != "3000":                    # queue-wide default; override per line
        extra += ["--epochs", flags["--epochs"]]
    line = " ".join([tag, cell, seed, lam, *extra]).rstrip()
    return f"{tag} {cell} {int(seed):04d}", line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    root = shipped.subroot(args.runs_root, "extrap")

    jobs: dict[str, str] = {}
    for meta in sorted(root.glob("extrap.*/meta.json")):
        key, line = job_line(json.load(meta.open())["argv"])
        assert jobs.get(key, line) == line, f"two runs disagree on job {key}"
        jobs[key] = line

    # Coverage: the job lines must reproduce exactly the shard JSONs shipped in arms/.
    arms = args.runs_root / "arms"
    if arms.is_dir():
        shards = {f"{d.name} {f.stem.split('.s')[0].replace('_', '+')}"
                  f" {int(f.stem.rsplit('.s', 1)[1]):04d}"
                  for d in arms.iterdir() if d.is_dir() for f in d.glob("*.s*.json")}
        missing, orphan = shards - set(jobs), set(jobs) - shards
        assert not missing, f"shards with no job line: {sorted(missing)[:5]}"
        assert not orphan, f"job lines with no shipped shard: {sorted(orphan)[:5]}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(line for _, line in sorted(jobs.items())) + "\n")
    print(f"wrote {args.out}: {len(jobs)} jobs, covering every shard in {arms}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
