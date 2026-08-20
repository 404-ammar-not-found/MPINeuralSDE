#!/bin/bash
# G27: the convergence re-run E32's verdict is conditional on, sharded one process per cell.
#
# At 300 epochs the cells were compared at different points on their training curves --
# `NeuralSDE` (7/16 runs) and `NeuralSDE+MIC` (5/16) were still improving at >80% of budget
# while `NeuralSDE+phys` had converged in all 16. This runs the REGISTERED budget
# (`CoreConfig.epochs = 3000`), which is also the published ODE budget (arXiv:2605.13305
# Algorithm 1). Expect it to help MPINeuralSDE's RIVALS more than MPINeuralSDE.
#
# Sharded because the four cells cost very different wall-clock -- measured on this box at
# 1.11 / 4.83 / 3.83 / 7.40 s per epoch -- so running them serially inside one process per
# seed leaves cores idle for hours. 20 jobs over 7 slots x 2 threads: ~11 h makespan against
# a 10.2 h lower bound, longest single job 6.2 h.
#
# Each shard gets its OWN ledger file: `core/ledger.py` appends with a bare open("a") and no
# lock, so seven concurrent writers could interleave a row. Merged after the fact.
set -u
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-3000}
SEEDS=${SEEDS:-"0 1 2 3 4"}
SLOTS=${SLOTS:-7}
TAG=${TAG:-conv3000}
# LAMBDA_PHYS: empty means "the SDEConfig default" (1.0). Set it to replicate the published
# ODE value -- arXiv:2605.13305 Table II swept lambda_phys over [0.1, 100], found 10 optimal,
# and rated it the HIGHEST-sensitivity hyperparameter in the study (+/-42%). The SDE port has
# never swept it. Only the two physics cells respond: `NeuralSDE` and `NeuralSDE+MIC` carry no
# physics term (lambda_phys=0 by construction), so their rows are reusable across values.
LAMBDA_PHYS=${LAMBDA_PHYS:-}
CELLS=${CELLS:-"MPINeuralSDE NeuralSDE+phys NeuralSDE+MIC NeuralSDE"}
OUT=runs/$TAG
mkdir -p "$OUT/ledgers" "$OUT/logs"

# Longest cell first: LPT scheduling, or the 6.2 h MPINeuralSDE jobs start last and the
# makespan becomes (everything else) + 6.2 h.
JOBS="$OUT/jobs.txt"; : > "$JOBS"
for c in $CELLS; do
  for s in $SEEDS; do echo "$c $s"; done
done >> "$JOBS"

run_one() {
  cell=$1; seed=$2
  slug=$(echo "$cell" | tr '+' '_')
  base="$OUT/${slug}.s${seed}"
  [ -f "$base.json" ] && { echo "SKIP $cell s$seed (already done)"; return 0; }
  lp=""; [ -n "${LAMBDA_PHYS:-}" ] && lp="--lambda-phys $LAMBDA_PHYS"
  # shellcheck disable=SC2086  # $lp is deliberately word-split: empty means "omit the flag".
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 scripts/run_extrapolation.py \
    --epochs "$EPOCHS" --seeds "$seed" --cells "$cell" $lp \
    --weighting pinned_phys --n-ics 32 --n-paths 32 \
    --out "$base.json" --ledger "$OUT/ledgers/${slug}.s${seed}.md" \
    > "$OUT/logs/${slug}.s${seed}.log" 2>&1
  echo "EXIT=$? $cell s$seed" | tee -a "$OUT/status.txt"
}
export -f run_one; export OUT EPOCHS LAMBDA_PHYS

# `xargs -P` and not `wait`: a fixed pool keeps all seven slots busy as jobs finish, where a
# barrier per batch would idle every slot until the slowest of the batch returned.
xargs -a "$JOBS" -P "$SLOTS" -L 1 bash -c 'run_one $0 $1'
echo "ALL_DONE $(date -u +%FT%TZ)" | tee -a "$OUT/status.txt"
