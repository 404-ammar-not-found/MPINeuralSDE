#!/usr/bin/env python
"""Macros from the residual diagnostic (results/diag_residual.json): where the drift residual
mass sits, the clamp gradient factor there, the lambda-weighted residual at epoch 0 against the
data term, and region-binned drift error (saddle / wells / basin / rim).

    python scripts/build_diag_macros.py --out paper/diag_macros.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TAG = {"NeuralSDE": "Base", "NeuralSDE+phys": "Phys", "NeuralSDE+MIC": "Mic",
       "MPINeuralSDE": "Mpinsde"}
LAMTAG = {0.0: "", 0.01: "LamSmall", 0.1: "LamTenth", 1.0: "LamReg"}
REG = {"saddle_r0.15": "Saddle", "wells_r0.15": "Wells", "basin_f<3": "Basin", "rim_f>20": "Rim"}
LARGE = ("30-100", ">100")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, default=Path("results/diag_residual.json"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    d = json.loads(args.inp.read_text())
    runs = d["per_run"]
    mac: dict[str, str] = {}
    for sampler, stag in (("uniform", "Unif"), ("mic", "Mic")):
        frac = np.mean([sum(r["binned"][sampler][b]["frac_states"] for b in LARGE) for r in runs])
        share = [sum(r["binned"][sampler][b]["share_residual"] for b in LARGE) for r in runs]
        mac[f"DiagFracLarge{stag}"] = f"{100*frac:.2f}"
        mac[f"DiagShareLarge{stag}Min"] = f"{100*min(share):.0f}"
        mac[f"DiagShareLarge{stag}Max"] = f"{100*max(share):.0f}"
        grad = [r["binned"][sampler]["30-100"]["mean_clamp_grad"] for r in runs]
        mac[f"DiagClampGrad{stag}Min"] = f"{min(grad):.2f}"
        mac[f"DiagClampGrad{stag}Max"] = f"{max(grad):.2f}"
    mac["DiagNRuns"] = str(len(runs))
    mac["DiagDataTermZero"] = f"{np.median([abs(r['loss_epoch0']['data']) for r in runs]):.2f}"
    for cell in ("NeuralSDE+phys", "MPINeuralSDE"):
        for lam in (0.01, 0.1, 1.0):
            sel = [r for r in runs if r["cell"] == cell and abs(r["lambda_phys"] - lam) < 1e-12]
            if not sel:
                continue
            v = np.array([r["loss_epoch0"]["lam_phys_x_phys"] for r in sel])
            mac[f"DiagPhysZero{TAG[cell]}{LAMTAG[lam]}Med"] = f"{np.median(v):.3g}"
            mac[f"DiagPhysZero{TAG[cell]}{LAMTAG[lam]}Min"] = f"{v.min():.3g}"
            mac[f"DiagPhysZero{TAG[cell]}{LAMTAG[lam]}Max"] = f"{v.max():.3g}"
            mac[f"DiagPhysZero{TAG[cell]}{LAMTAG[lam]}N"] = str(len(sel))
    for cell, tag in TAG.items():
        for lam in (0.0, 0.01, 1.0):
            sel = [r for r in runs if r["cell"] == cell and abs(r["lambda_phys"] - lam) < 1e-12]
            if not sel:
                continue
            for reg, rtag in REG.items():
                v = np.array([r["regions"][reg]["rms_rel"] for r in sel])
                mac[f"DiagRegion{rtag}{tag}{LAMTAG[lam]}"] = f"{np.nanmean(v):.2f}"
    # scientific notation for the big ones: 2.23e+06 -> 2.2\times 10^{6}
    def tex_num(s: str) -> str:
        if "e" not in s:
            return s
        m, e = s.split("e")
        return rf"{float(m):.1f}\times 10^{{{int(e)}}}"
    mac = {k: tex_num(v) for k, v in mac.items()}
    args.out.write_text("".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in mac.items()))
    print(f"wrote {args.out} ({len(mac)} macros)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
