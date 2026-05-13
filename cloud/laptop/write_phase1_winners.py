#!/usr/bin/env python3
"""Emit logs/phase1_winners.json for fixed ablation hyperparameters."""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--time-split", default="full", choices=("full", "expanding", "sliding"))
    ap.add_argument(
        "--neg-handling",
        default="none",
        choices=("none", "sigmoid", "squared", "clamp"),
    )
    ap.add_argument("--logs-dir", default="./logs")
    args = ap.parse_args()

    from mpineuralode.config import Config

    cfg = replace(
        Config(),
        hidden=args.hidden,
        layers=args.layers,
        time_split=args.time_split,
        neg_handling=args.neg_handling,
    )
    winners = {
        "architecture": {"hidden": args.hidden, "layers": args.layers},
        "time_split": args.time_split,
        "neg_handling": args.neg_handling,
        "_cfg_snapshot": asdict(cfg),
    }
    os.makedirs(args.logs_dir, exist_ok=True)
    out = os.path.join(args.logs_dir, "phase1_winners.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(winners, f, indent=2)
    print(f"Wrote {out}")
    print(json.dumps(winners, indent=2))


if __name__ == "__main__":
    main()
