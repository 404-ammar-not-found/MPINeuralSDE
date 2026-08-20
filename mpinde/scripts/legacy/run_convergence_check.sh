#!/bin/sh
# G27: re-run the admissible (pinned) comparison at a budget that converges every cell.
#
# At 300 epochs `NeuralSDE` (7/16 runs) and `NeuralSDE+MIC` (5/16) were still improving at
# >80% of budget while `NeuralSDE+phys` had converged in all 16 -- so the cells are compared
# at different points on their training curves. Expect this to help MPINeuralSDE's RIVALS
# more than MPINeuralSDE; run it anyway, because a comparison across unequal convergence is
# not a comparison whichever way it points.
#
# ~7 h on one machine at ~1.8 cores. Needs mains power and an idle machine.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=8
python scripts/run_extrapolation.py --epochs 1000 --seeds 0 1 2 3 4 \
  --n-ics 32 --n-paths 32 --weighting pinned_phys \
  --out runs/extrapolation_pinned_1000ep.json
